#=
Slices of the connections. A partition stores the synapses that end on its own neurons (the rows of the weight matrix in the list `r`), so every
weight and every postsynaptic trace has one writer. The metaplasticity objects act on the incoming weights of each neuron and are sliced
like the synapses they refer to.

Inputs    a connection, the neurons `r` of a partition, and the populations of the partition.
Outputs   `_check_connection`, `min_delay_steps`, `_delay_for_slices`, `_slice_synapse` and `_slice_metaplasticity`.
=#

# ---- supported connections ------------------------------------------------------------------------------------------------------

# Connections that carry the activity of a population to another one, by what they read from it: its spikes, or a value per neuron.
const SpikeReader = Union{SpikingSynapse,SpikeRateSynapse}
const RateReader = Union{RateSynapse,RateSpikeSynapse}
_is_transmitting(c) = c isa Union{SpikeReader,RateReader}

# Throw an `ArgumentError` naming the connection if the partition runner cannot run it.
function _check_connection(c::SpikingSynapse)
    c.param isa Union{SpikingSynapseParameter,SpikingSynapseDelayParameter,SpikingSynapseReceptorParameter} || throw(ArgumentError(
        "partition: synapse $(c.name) has the parameter type $(nameof(typeof(c.param))): not supported by the partition runner"))
    return nothing
end

# With one delay per pair the short-term state and the traces of a slice follow the emission or the arrival of the spikes, and a period of `:block` moves the
# emission only: this is not supported.
_check_block_connection(c) = nothing
_check_block_connection(c::SpikingSynapse) = _is_plastic(c) && _has_pair_delays(c.param) && !isempty(c.W) && throw(ArgumentError(
    "partition: synapse $(c.name) has a plasticity rule and a different delay for each pair: not supported with exchange = :block; use exchange = :in_step, or one " *
    "delay common to all its synapses"))

_check_connection(::Union{SynapseNormalization,AggregateScaling,SpikeRateSynapse,RateReader}) = nothing
_check_connection(::EmptySynapse) = nothing
function _check_connection(c::Turnover)
    c.param isa Union{RandomTurnover,ActivityDependentTurnover} || throw(ArgumentError(
        "partition: turnover rule $(nameof(typeof(c.param))): what it reads is not known, not supported by the partition runner (supported: RandomTurnover, " *
        "ActivityDependentTurnover)"))
    return _check_unmonitored(c)
end

# Connections of the library that cannot be split.
_check_connection(c::Union{FLSynapse,FLSparseSynapse,PINningSynapse,PINningSparseSynapse}) = throw(ArgumentError(
    "partition: connection $(c.name) of type $(nameof(typeof(c))) is not supported: every step sums over all its neurons (the readout and the recursive " *
    "least squares), so that the partitions would wait for each other several times per step. Use the serial simulation, or `neurons_per_thread` for the " *
    "other components of the model"))

_check_connection(c) = throw(ArgumentError(
    "partition: connection type $(nameof(typeof(c))) is not supported by the partition runner " *
    "(supported: SpikingSynapse, SpikeRateSynapse, RateSynapse, RateSpikeSynapse, SynapseNormalization, AggregateScaling, " *
    "RandomTurnover, ActivityDependentTurnover)"))

_check_unmonitored(c) = isempty(get(c.records, :data, ())) ? nothing : throw(ArgumentError(
    "partition: monitors on the connection $(_owner_name(c)) are not supported: the state of a turnover rule is held by the rule on the whole synapse, " *
    "which has no samples of its own (record the weights of the synapse that it rewires)"))

# ---- delays ---------------------------------------------------------------------------------------------------------------------

# Whether the synapses of `c` have delays; a multi-receptor synapse without delays holds none.
_has_delays(c::SpikingSynapse) = c.param isa SpikingSynapseDelayParameter ||
    c.param isa SpikingSynapseReceptorParameter && (isempty(c.W) || !isempty(c.param.delaytime))

# Delay in steps of every stored delay, rounded as the serial loop does: the step `dt` of the run is converted to the precision of the synapse first
# (`_step_dt`), which differs from that of the clock when a population of another precision is in the model. `dt` is converted here and in
# `_delay_for_slices`, the two places where the delays are rounded; the other users (`min_delay_steps`, `_receptors_for_slices`) come through them.
function _delay_steps_of(c::SpikingSynapse, dt::AbstractFloat)
    _has_delays(c) || return Int[]
    step = _step_dt(c, dt)
    return [Int(_delay_in_steps(d, step)) for d in c.param.delaytime]
end

"""
    min_delay_steps(C, dt) -> Int

Smallest delay (steps of `dt`, in the precision of each synapse as in the serial loop) over the synapses of `C`; 0 if one has no delay, `typemax(Int)` if there is no synapse.
"""
function min_delay_steps(C, dt)
    smallest = typemax(Int)
    for c in C
        _check_connection(c)
        _is_transmitting(c) || continue
        c isa SpikingSynapse || return 0                 # the connections of rate units have no delay
        delays = _delay_steps_of(c, dt)
        smallest = _has_delays(c) ? min(smallest, minimum(delays; init = typemax(Int))) : 0
        smallest == 0 && return 0
    end
    return smallest
end

# ---- synapses -------------------------------------------------------------------------------------------------------------------

"""
    _restrict_csc(colptr, I, W, r) -> (matrix, keep)

Rows in the ascending list `r` of the CSC matrix `(colptr, I, W)` as a `length(r) x Npre` matrix. The entries of a column keep their order; `keep` holds the
positions, in the full storage, of the entries that remain.
"""
function _restrict_csc(colptr, I, W, r::NeuronList)
    Npre = length(colptr) - 1
    keep = findall(i -> i in r, I)

    local_colptr = Vector{Int}(undef, Npre + 1)
    local_colptr[1] = 1
    n = 0
    @inbounds for j in 1:Npre
        while n < length(keep) && keep[n+1] < colptr[j+1]
            n += 1
        end
        local_colptr[j+1] = n + 1
    end
    rows = Int[_local_index(r, I[s]) for s in keep]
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

# The partitions find the target of a connection by its name, `synaptic_target(targets, post, sym, comp)`. A population of a user that defines only the form
# without a name (the one that a connection built from `(pre, post)` uses) cannot be asked for it: say which method to define.
function _check_named_target(c, post, sym, comp)
    hasmethod(synaptic_target, Tuple{Dict{Symbol,Any},typeof(post),typeof(sym),typeof(comp)}) && return nothing
    throw(ArgumentError(
        "partition: connection $(_owner_name(c)) ends on the $(_describe(post)) ($(nameof(typeof(post)))), whose target the partitions find by its name " *
        "`:$sym`: define `SNNModels.synaptic_target(targets::Dict, post::$(nameof(typeof(post))), sym::Symbol, target)`, which returns the vector of the " *
        "target and the potential, as the form with two arguments does and sets `targets[:sym]`"))
end

"""
    _slice_synapse(c, layout, proxy, post, r, delay) -> SpikingSynapse

Synapse from `proxy` onto the slice `post` (neurons `r`) with the weights, efficacies, rules and rule state of `c`, whose layout is `layout`. `delay` is
the delay parameter of `c` prepared for the partitions, or `nothing` (see `_delay_for_slices`).

The structure of the slice and its references to the two populations come from the constructor, the other fields from the layout.
"""
function _slice_synapse(c::SpikingSynapse, layout::PartitionLayout, proxy::Identity, post, r::NeuronList, delay)
    c.param isa SpikingSynapseReceptorParameter && return _slice_receptor_synapse(c, layout, proxy, post, r, delay)
    weights, keep = _restrict_csc(c.colptr, c.I, c.W, r)
    cut = Cut(length(c.fireI), r; synapses = keep, nsynapses = length(c.W))
    slice(f, x = getfield(c, f)) = _slice_field(layout.roles[f], x, cut, "synapse $(c.name).$f")

    # `delay_dist` only selects the type of the parameter, which is then replaced
    delay_dist = delay === nothing ? nothing : Distributions.Dirac(zero(float_type(c)))
    sym, comp = _target_symbols(post, c.targets[:sym])
    _check_named_target(c, post, sym, comp)
    q = SpikingSynapse(proxy, post, sym, comp; conn = weights, delay_dist, LTPParam = slice(:LTPParam), STPParam = slice(:STPParam), name = c.name)

    delay === nothing || (q.param = slice(:param, delay))
    q.LTPVars, q.STPVars = slice(:LTPVars), slice(:STPVars)
    q.ρ = slice(:ρ)

    what = "synapse $(c.name)"
    _check_slice(layout, c, q, cut, what; skipped = (:param,))
    delay === nothing || _check_part(layout.roles.param, delay, q.param, cut, "$what.param")
    return q
end

_assign!(dest::Vector, src::AbstractVector) = copyto!(resize!(dest, length(src)), src)

# ---- delays of a slice ----------------------------------------------------------------------------------------------------------

"""
    _delay_for_slices(c, dt, shift) -> parameter or nothing

Delay parameter of `c` from which the partitions are cut, or `nothing` if their synapses have no delay; that of a multi-receptor
synapse holds the receptors too (`slicing_receptors.jl`). `shift`: steps by which the
proxies are late (0 in `:in_step` mode). `c` is not modified.

In `:in_step` mode it has the delays in steps, the ring buffer and the spikes in flight. The partitions take the number of ring slots from
it, not from their own largest delay: the rings of all partitions turn together, as the ring of `c`, also when a synapse moves from one
partition to another.
"""
function _delay_for_slices(c::SpikingSynapse, dt::AbstractFloat, shift::Int)
    dt = _step_dt(c, dt)                                      # the step of the serial loop for this synapse
    c.param isa SpikingSynapseReceptorParameter && return _receptors_for_slices(c, dt, shift)
    c.param isa SpikingSynapseDelayParameter || return nothing
    p = c.param
    if shift == 0
        # the arrays that `_delay_steps!` writes are copied; it replaces the buffer if its size changes
        q = _delay_parameter(p.delaytime; delaysteps = copy(p.delaysteps), dt = copy(p.dt), pos = copy(p.pos), drain = copy(p.drain),
                             buffer = p.buffer, spike_ring = copy(p.spike_ring), efficacy_ring = copy(p.efficacy_ring), p.weights_change, p.pair_traces)
        _delay_steps!(q, dt, length(c.fireI))
        return q
    end

    (any(!iszero, p.buffer) || any(!isempty, p.spike_ring)) && _refuse_spikes_in_flight(c)
    delays = _delay_steps_of(c, dt)
    all(==(shift), delays) && return nothing                  # nothing left to wait for
    return _delay_parameter(eltype(p.delaytime)[(d - shift) * dt for d in delays]; p.weights_change)
end

_delay_for_slices(c, dt::AbstractFloat, shift::Int) = nothing

_refuse_spikes_in_flight(c) = throw(ArgumentError(
    "partition: synapse $(c.name) has spikes in flight: a model that has run can be partitioned only with exchange = :in_step"))

_slice_field(::Rebuilt, x::ArrivalEvents, cut::Cut, what) = typeof(x)()

_delay_parameter(delaytime::VFT; kwargs...) where {VFT} =
    SpikingSynapseDelayParameter(; VFT, MFT = Matrix{eltype(VFT)}, delaytime, kwargs...)

# ---- post-side metaplasticity ---------------------------------------------------------------------------------------------------

# Targets of a metaplasticity object that acts on the sliced synapses `synapses` of the slice `post`.
_meta_targets(post, synapses) = Dict{Any,Any}(:post => post.id, :synapses => [s.id for s in synapses])

# `synapses`: slices of the synapses `c` refers to, in its order. Their types may differ from those of the original synapses, hence `VST`.
_slice_metaplasticity(c::SynapseNormalization, layout::PartitionLayout, synapses, post, r::AbstractVector{Int}) =
    _slice_component(layout, c, Cut(length(c.W0), r), "connection $(_owner_name(c))"; synapses, targets = _meta_targets(post, synapses),
                     VST = Vector{<:AbstractSparseSynapse})
_slice_metaplasticity(c::AggregateScaling, layout::PartitionLayout, synapses, post, r::AbstractVector{Int}) =
    _slice_component(layout, c, Cut(c.N, r), "connection $(_owner_name(c))"; synapses, targets = _meta_targets(post, synapses),
                     fire = post.fire, VST = Vector{<:AbstractSparseSynapse})
