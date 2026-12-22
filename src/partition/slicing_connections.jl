#=
Slices of the connections. A partition stores the synapses that end on its own neurons (the rows `r` of the weight matrix), so every
weight and every postsynaptic trace has one writer. The metaplasticity objects act on the incoming weights of each neuron and are sliced
like the synapses they refer to.

Inputs    a connection, the neurons `r` of a partition, and the populations of the partition.
Outputs   `_check_connection`, `min_delay_steps`, `_delay_for_slices`, `_slice_synapse` and `_slice_metaplasticity`.
=#

# ---- supported connections ------------------------------------------------------------------------------------------------------

_is_transmitting(c) = c isa SpikingSynapse

# Throw an `ArgumentError` naming the connection if the partition runner cannot run it.
function _check_connection(c::SpikingSynapse)
    c.param isa Union{SpikingSynapseParameter,SpikingSynapseDelayParameter} || throw(ArgumentError(
        "partition: synapse $(c.name) has the parameter type $(nameof(typeof(c.param))) (multi-receptor synapse): not supported by the " *
        "partition runner"))
    return _check_unmonitored(c)
end
_check_connection(c::Union{SynapseNormalization,AggregateScaling}) = _check_unmonitored(c)
_check_connection(::EmptySynapse) = nothing
function _check_connection(c::Turnover)
    c.param isa RandomTurnover || throw(ArgumentError(
        "partition: $(nameof(typeof(c.param))) takes a quantile over the activity of all synapses (a global reduction): not " *
        "supported by the partition runner"))
    return _check_unmonitored(c)
end
_check_connection(c) = throw(ArgumentError(
    "partition: connection type $(nameof(typeof(c))) is not supported by the partition runner " *
    "(supported: SpikingSynapse, SynapseNormalization, AggregateScaling, RandomTurnover)"))

_check_unmonitored(c) = isempty(get(c.records, :data, ())) ? nothing : throw(ArgumentError(
    "partition: monitors on the connection $(_owner_name(c)) are not supported (read the weights with `merged_weights` or `gather!`)"))

# ---- delays ---------------------------------------------------------------------------------------------------------------------

# Delay in steps of every stored delay (the rounding of `_delay_steps!`); empty for a synapse without delay parameter.
function _delay_steps_of(c::SpikingSynapse, dt::AbstractFloat)
    c.param isa SpikingSynapseDelayParameter || return Int[]
    return [max(0, ceil(Int, d / dt - oftype(dt, 1e-4))) for d in c.param.delaytime]
end

"""
    min_delay_steps(C, dt) -> Int

Smallest delay (steps of `dt`) over the spiking synapses of `C`; 0 if one has no delay, `typemax(Int)` if there is no synapse.
"""
function min_delay_steps(C, dt)
    smallest = typemax(Int)
    for c in C
        _check_connection(c)
        _is_transmitting(c) || continue
        delays = _delay_steps_of(c, dt)
        smallest = c.param isa SpikingSynapseDelayParameter ? min(smallest, minimum(delays; init = typemax(Int))) : 0
        smallest == 0 && return 0
    end
    return smallest
end

# ---- synapses -------------------------------------------------------------------------------------------------------------------

"""
    _restrict_csc(colptr, I, W, r) -> (matrix, keep)

Rows `r` of the CSC matrix `(colptr, I, W)` as a `length(r) x Npre` matrix. The entries of a column keep their order; `keep` holds the
positions, in the full storage, of the entries that remain.
"""
function _restrict_csc(colptr, I, W, r::UnitRange{Int})
    Npre = length(colptr) - 1
    keep = findall(in(r), I)

    local_colptr = Vector{Int}(undef, Npre + 1)
    local_colptr[1] = 1
    n = 0
    @inbounds for j in 1:Npre
        while n < length(keep) && keep[n+1] < colptr[j+1]
            n += 1
        end
        local_colptr[j+1] = n + 1
    end
    rows = [Int(I[s]) - first(r) + 1 for s in keep]
    return SparseMatrixCSC(length(r), Npre, local_colptr, rows, W[keep]), keep
end

# Target of a synapse or stimulus as (symbol, compartment): `targets[:sym]` is the receptor symbol of a point neuron and
# "<receptor>_<compartment>" for a multicompartment population.
function _target_symbols(post, sym)
    post isa AbstractDendriteIF || return sym, nothing
    str = String(sym)
    k = findlast('_', str)
    return Symbol(str[1:k-1]), Symbol(str[k+1:end])
end

"""
    _slice_synapse(c, proxy, post, r, delay) -> SpikingSynapse

Synapse from `proxy` onto the slice `post` (rows `r`) with the weights, efficacies, rules and rule state of `c`. `delay` is the delay
parameter of `c` prepared for the partitions, or `nothing` (see `_delay_for_slices`).
"""
function _slice_synapse(c::SpikingSynapse, proxy::Identity, post, r::UnitRange{Int}, delay)
    weights, keep = _restrict_csc(c.colptr, c.I, c.W, r)
    sym, comp = _target_symbols(post, c.targets[:sym])

    # `delay_dist` only selects the type of the parameter, which is then replaced
    delay_dist = delay === nothing ? nothing : Distributions.Dirac(zero(float_type(c)))
    q = SpikingSynapse(proxy, post, sym, comp; conn = weights, delay_dist, LTPParam = c.LTPParam, STPParam = c.STPParam, name = c.name)
    delay === nothing || (q.param = _slice_delay(delay, keep, r))

    _assign!(q.ρ, c.ρ[isempty(c.ρ) ? (1:0) : keep])
    _slice_rule!(q, c, :LTPVars, r, keep)
    _slice_rule!(q, c, :STPVars, r, keep)
    return q
end

_assign!(dest::Vector, src::AbstractVector) = copyto!(resize!(dest, length(src)), src)

# ---- delays of a slice ----------------------------------------------------------------------------------------------------------

"""
    _delay_for_slices(c, dt, shift) -> SpikingSynapseDelayParameter or nothing

Delay parameter of `c` from which the partitions are cut, or `nothing` if their synapses have no delay. `shift`: steps by which the
proxies are late (0 in `:in_step` mode). `c` is not modified.

In `:in_step` mode it has the delays in steps, the ring buffer and the spikes in flight. The partitions take the number of ring slots from
it, not from their own largest delay: the rings of all partitions turn together, as the ring of `c`, also when a synapse moves from one
partition to another.
"""
function _delay_for_slices(c::SpikingSynapse, dt::AbstractFloat, shift::Int)
    c.param isa SpikingSynapseDelayParameter || return nothing
    p = c.param
    if shift == 0
        # the arrays that `_delay_steps!` writes are copied; it replaces the buffer if its size changes
        q = _delay_parameter(p.delaytime; delaysteps = copy(p.delaysteps), dt = copy(p.dt), pos = copy(p.pos), drain = copy(p.drain),
                             buffer = p.buffer, spike_ring = p.spike_ring)
        _delay_steps!(q, dt, length(c.fireI))
        return q
    end

    (any(!iszero, p.buffer) || any(!isempty, p.spike_ring)) && throw(ArgumentError(
        "partition: synapse $(c.name) has spikes in flight: a model that has run can be partitioned only with exchange = :in_step"))
    delays = _delay_steps_of(c, dt)
    all(==(shift), delays) && return nothing                  # nothing left to wait for
    return _delay_parameter(eltype(p.delaytime)[(d - shift) * dt for d in delays])
end

_delay_parameter(delaytime::VFT; kwargs...) where {VFT} =
    SpikingSynapseDelayParameter(; VFT, MFT = Matrix{eltype(VFT)}, delaytime, kwargs...)

# Delay parameter of the synapses `keep` onto the rows `r`.
function _slice_delay(p::SpikingSynapseDelayParameter, keep, r::UnitRange{Int})
    return _delay_parameter(_slice_delay_values(p.delaytime, keep); delaysteps = _slice_delay_values(p.delaysteps, keep), dt = copy(p.dt),
                            pos = copy(p.pos), drain = copy(p.drain), spike_ring = map(copy, p.spike_ring),
                            buffer = isempty(p.buffer) ? copy(p.buffer) : p.buffer[r, :])
end

# One value means a delay common to all synapses: it is kept. A slice with one synapse out of several delays gets its value twice, so
# that it is not taken for a common delay (the second entry belongs to no synapse).
function _slice_delay_values(values::Vector, keep)
    length(values) <= 1 && return copy(values)           # empty: delays in steps not computed yet
    kept = values[keep]
    length(kept) == 1 && push!(kept, kept[1])
    return kept
end

# ---- state of the plasticity rules ----------------------------------------------------------------------------------------------

# Fields that a probe cannot tell: they are empty until the first use.
_declared_field_kinds(vars) = (;)
_declared_field_kinds(::Union{vSTDPVariables,vSTDPDenseVariables}) = (snap = :synapse, vbuf = :post_slots, Wcur = :scratch)

"""
    _rule_field_kinds(param, Npre) -> Dict{Symbol,Symbol}

Meaning of every vector of the state of the plasticity rule `param`: one entry per presynaptic neuron (`:pre`), postsynaptic neuron
(`:post`) or synapse (`:synapse`), several slots of one entry per postsynaptic neuron (`:post_slots`), a `:scratch` buffer, or a value
common to the synapse (`:shared`). Read from the state of a synapse with two sizes that differ.
"""
function _rule_field_kinds(param, Npre::Integer)
    Npost = Npre + 17                    # `Npre` is kept: a rule may have one parameter per presynaptic neuron
    probe = plasticityvariables(param, Npre, Npost)
    declared = _declared_field_kinds(probe)
    kinds = Dict{Symbol,Symbol}()
    for f in fieldnames(typeof(probe))
        x = getfield(probe, f)
        x isa AbstractVector || continue
        kinds[f] = get(declared, f, length(x) == Npre ? :pre : length(x) == Npost ? :post : :shared)
    end
    return kinds
end

_rule_param(c::SpikingSynapse, group::Symbol) = group === :LTPVars ? c.LTPParam : c.STPParam

# Copy to the slice `q` the state of a rule of `c` (`group`: `:LTPVars` or `:STPVars`).
function _slice_rule!(q::SpikingSynapse, c::SpikingSynapse, group::Symbol, r::UnitRange{Int}, keep)
    vars = getfield(c, group)
    vars isa NoVariables && return nothing
    for (f, kind) in _rule_field_kinds(_rule_param(c, group), length(c.colptr) - 1)
        kind === :scratch && continue
        x = getfield(vars, f)
        if kind === :post
            x = x[r]
        elseif kind === :synapse
            x = length(x) == length(c.W) ? x[keep] : similar(x, 0)      # empty: not used yet
        elseif kind === :post_slots
            x = vec(reshape(x, length(c.fireI), :)[r, :])
        end
        _assign!(getfield(getfield(q, group), f), x)
    end
    return nothing
end

# ---- post-side metaplasticity ---------------------------------------------------------------------------------------------------

# Targets of a metaplasticity object that acts on the sliced synapses `synapses` of the slice `post`.
_meta_targets(post, synapses) = Dict{Any,Any}(:post => post.id, :synapses => [s.id for s in synapses])

# `synapses`: slices of the synapses `c` refers to, in its order.
function _slice_metaplasticity(c::SynapseNormalization, synapses, post, r::UnitRange{Int})
    return SynapseNormalization(; VFT = typeof(c.W0), param = c.param, name = c.name, synapses, targets = _meta_targets(post, synapses),
                                t = copy(c.t), W0 = c.W0[r], W1 = c.W1[r], μ = c.μ[r])
end

function _slice_metaplasticity(c::AggregateScaling, synapses, post, r::UnitRange{Int})
    p = c.param
    param = AggregateScalingParameter(; VFT = typeof(p.Y), τ = p.τ, τa = p.τa, τe = p.τe, Y = p.Y[r], Wmin = p.Wmin, Wmax = p.Wmax)
    return AggregateScaling(; VFT = typeof(c.Wt), N = Int32(length(r)), param, synapses, targets = _meta_targets(post, synapses),
                            fire = post.fire, Wt = c.Wt[r], WT = c.WT[r], y = c.y[r], μ = c.μ[r])
end
