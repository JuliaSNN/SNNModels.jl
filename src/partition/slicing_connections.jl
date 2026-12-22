#=
Slices of the connections. A partition stores the synapses that end on its own neurons (the rows `r` of the weight matrix), so every
weight and every postsynaptic trace has one writer. The metaplasticity objects act on the incoming weights of each neuron and are sliced
like the synapses they refer to.
=#

# ---- supported connections ------------------------------------------------------------------------------------------------------

_is_transmitting(c) = c isa SpikingSynapse

# Throw an `ArgumentError` naming the connection if the partition runner cannot run it.
function _check_connection(c::SpikingSynapse)
    c.param isa Union{SpikingSynapseParameter,SpikingSynapseDelayParameter} || throw(ArgumentError(
        "partition: synapse $(c.name) has the parameter type $(nameof(typeof(c.param))) (multi-receptor synapse): not supported by the partition runner"))
    isempty(get(c.records, :data, ())) || throw(ArgumentError(
        "partition: monitors on the connection $(c.name) are not supported (read the weights with `merged_weights` or `gather!`)"))
    return nothing
end
_check_connection(::Union{SynapseNormalization,AggregateScaling,EmptySynapse}) = nothing
function _check_connection(c::Turnover)
    c.param isa RandomTurnover || throw(ArgumentError(
        "partition: $(nameof(typeof(c.param))) takes a quantile over the activity of all synapses (a global reduction): not supported by the partition runner"))
    return nothing
end
_check_connection(c) = throw(ArgumentError(
    "partition: connection type $(nameof(typeof(c))) is not supported by the partition runner " *
    "(supported: SpikingSynapse, SynapseNormalization, AggregateScaling, RandomTurnover)"))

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
    _slice_synapse(c, proxy, post, r, dt, shift) -> SpikingSynapse

Synapse from `proxy` onto the slice `post` (rows `r`) with the weights, delays and rules of `c`. `shift` is the number of steps by
which the spikes of the proxy are late (0 in `:in_step` mode, `D` in `:block` mode): the delays are shortened by it.
"""
function _slice_synapse(c::SpikingSynapse, proxy::Identity, post, r::UnitRange{Int}, dt, shift::Int)
    FT = float_type(c)
    weights, keep = _restrict_csc(c.colptr, c.I, c.W, r)
    sym, comp = _target_symbols(post, c.targets[:sym])

    delays = _delay_steps_of(c, dt)
    # nothing left to wait for (block mode), or a synapse without delay parameter (in-step mode)
    undelayed = shift > 0 ? all(==(shift), delays) : isempty(delays)
    delay_dist = undelayed ? nothing : Distributions.Dirac(zero(FT))     # selects the delay parameter; its delays are set below

    q = SpikingSynapse(proxy, post, sym, comp; conn = weights, delay_dist, LTPParam = c.LTPParam, STPParam = c.STPParam, name = c.name)
    undelayed || (q.param.delaytime = _slice_delays(c.param.delaytime, delays, keep, dt, shift))
    return q
end

# Delays (ms) of the kept synapses; a delay common to all synapses is stored once.
function _slice_delays(delaytime::Vector{FT}, delays, keep, dt, shift::Int) where {FT}
    kept = length(delaytime) == 1 ? (1:1) : keep
    shift == 0 && return delaytime[kept]
    return FT[(delays[s] - shift) * dt for s in kept]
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

# Every partition rewires its own synapses onto its own neurons, with its own random stream (`Partition.rng_local`).
function _slice_metaplasticity(c::Turnover, synapses, post, r::UnitRange{Int})
    synapse = only(synapses)
    return Turnover(; VFT = typeof(c.pre), MFT = typeof(c.p), ST = typeof(synapse), param = c.param, name = c.name, synapse,
                    targets = _meta_targets(post, synapses), pre = copy(c.pre), post = c.post[r], p = c.p[r, :],
                    p_rewire = copy(c.p_rewire), p_values = zeros(Float32, length(synapse.W)))
end
