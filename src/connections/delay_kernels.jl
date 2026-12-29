#=
Delivery of a synapse with one transmission delay common to all pairs, and the change between a common delay and one per synapse.

Purpose   The spike list emitted `d` steps ago (`arriving_spikes`, arrival/spike_ring.jl) is scattered into the target `g`, with the weight `W` and the
          efficacy `ρ` of the arrival step.

Inputs    the ring of spike lists of the delay parameter, filled for this step by `_store_emitted_spikes!`.
Outputs   `_forward_spike_ring!` (one step); `_delay_buffer!`, which prepares the ring buffer of increments used by `forward!` with one delay per pair and
          constant weights.

A threaded chunk writes only to its own targets, and every target receives its additions in the serial order: the results do not depend on the threads.
`ivdep` is valid because the targets `I[s]` of one CSC column are distinct. No `@fastmath`: it would contract `g + W * ρ` into an FMA.
=#

# `n` transmission delays (ms) from `delay_dist`, truncated at 0 if it has negative values.
# Delays given by the user are checked by `_check_delay_values`.
function _draw_delays(delay_dist, n::Integer)
    maximum(delay_dist) >= 0 || throw(ArgumentError("`delay_dist` has only negative values: $delay_dist"))
    p_negative = minimum(delay_dist) < 0 ? cdf(delay_dist, prevfloat(0.0)) : 0.0      # P(delay < 0)
    if p_negative > 0
        delay_dist = truncated(delay_dist; lower = 0)
        p_negative > 1e-3 && @warn "$(round(100 * p_negative, digits = 1)) % of `delay_dist` is below 0: it is truncated at 0, and the mean delay is " *
            "$(round(mean(delay_dist), digits = 3)) ms. Give the truncated distribution to avoid this warning, e.g. `truncated(Normal(μ, σ); lower = 0)`."
    end
    delays = rand(delay_dist, n)
    wrong = findfirst(!isfinite, delays)
    wrong === nothing || throw(ArgumentError("the synaptic delays must be finite, got $(delays[wrong])"))
    return delays
end

snn_kw_finalize(::Type{<:SpikingSynapseDelayParameter}, f::NamedTuple) = merge(f, (; delaytime = _check_delay_values(f.delaytime)))

# common delay in steps (`-1`: one delay per synapse, empty connection, or not yet computed by `_delay_steps!`)
_dconst(param::SpikingSynapseDelayParameter) = length(param.delaysteps) == 1 ? Int(param.delaysteps[1]) : -1

# ---- one step ---------------------------------------------------------------------------------------------------------------------------

function _forward_spike_ring!(c::SpikingSynapse, param::SpikingSynapseDelayParameter, Npost::Int)
    @unpack colptr, I, W, g = c
    _start_drain!(param)

    spikes = arriving_spikes(c)
    ptr = _delivery_chunk_ptr(c, Npost, spikes, 0)
    _ring_deliver!(g, W, _efficacy_or_nothing(c), I, colptr, ptr, spikes, Npost)   # function barrier on the efficacy

    param.drain[1] > 0 && _drain_buffer!(g, param)
    return _turn_spike_ring!(param)
end

function _ring_deliver!(g, W, ρ, I, colptr, ptr, spikes, Npost)
    if ptr === nothing
        @inbounds for q ∈ eachindex(spikes)
            _prefetch_column!(colptr, I, W, spikes, q)
            j = spikes[q]
            @simd ivdep for s ∈ colptr[j]:(colptr[j+1]-1)
                g[I[s]] += _wρ(W, ρ, s)
            end
        end
    else
        foreach_chunk_c(Npost) do ch, rng
            _ring_chunk!(g, W, ρ, I, ptr, ch, spikes)
        end
    end
    return nothing
end

@inline function _ring_chunk!(g, W, ρ, I, ptr, ch, spikes)
    @inbounds for q ∈ eachindex(spikes)
        _prefetch_subcolumn!(ptr, ch, I, W, spikes, q)
        j = spikes[q]
        @simd ivdep for s ∈ ptr[ch, j]:(ptr[ch+1, j]-1)
            g[I[s]] += _wρ(W, ρ, s)
        end
    end
    return nothing
end

# ---- increments left in the buffer --------------------------------------------------------------------------------------------------------
# The buffer of a synapse that had different delays and constant weights, or that was read from a file of an earlier version, can hold increments in flight when
# the synapse comes to the spike lists. They are delivered at their arrival step, the buffer is then released. `pos` counts buffer columns and ring slots alike.

# Whether a plastic synapse has increments in flight whose spikes are not in the ring, not yet begun to be delivered: only so in a file of SNNModels 2.6.3 or
# earlier, where a synapse with a rule kept no spike lists.
_holds_unseen_spikes(component) = false
_holds_unseen_spikes(c::SpikingSynapse) = _holds_unseen_spikes(c, c.param)
_holds_unseen_spikes(c, ::AbstractSpikingSynapseParameter) = false
_holds_unseen_spikes(c, param::SpikingSynapseDelayParameter) = _is_plastic(c) && param.drain[1] == 0 && any(!iszero, param.buffer)

@inline function _start_drain!(param)
    buffer = param.buffer
    size(buffer, 1) > 0 && param.drain[1] == 0 || return nothing
    # All columns: if the synapse with the longest delay has been removed, the buffer has been cut to the columns that hold increments, the last one included.
    param.drain[1] = length(param.spike_ring)
    return nothing
end

function _release_buffer!(param, nslots::Int)
    param.buffer = zeros(eltype(param.buffer), 0, nslots)
    _forget_removed_delays!(param)
    return nothing
end

function _drain_buffer!(g, param)
    buffer, column = param.buffer, param.pos[1] + 1
    @inbounds @simd for i ∈ axes(buffer, 1)
        g[i] += buffer[i, column]
        buffer[i, column] = 0
    end
    param.drain[1] -= 1
    _count_removed_steps!(param)
    param.drain[1] == 0 && _release_buffer!(param, length(param.spike_ring))
    return nothing
end

# ---- increments of synapses that have been removed ------------------------------------------------------------------------------------------
# An increment in the buffer does not tell with which delay it was sent. A new time step needs this delay (`_keeps_delay_steps`), so that of a removed synapse is
# kept until the last increment that it can have sent has arrived.

# `delays` belong to synapses that are being removed, with increments in flight, after a step of `param.dt` and before the next one.
function _remember_removed_delays!(param, delays)
    dt = param.dt[1]
    for delay in unique(delays)
        steps = _delay_in_steps(Int, delay, dt)                   # a spike of the last step arrives in the `steps`-th step from now
        steps > 0 || continue
        push!(param.removed_delays, delay)
        push!(param.removed_steps, steps)
    end
    return nothing
end

# at the end of a step
@inline function _count_removed_steps!(param)
    isempty(param.removed_steps) && return nothing
    param.removed_steps .-= 1
    arrived = findall(iszero, param.removed_steps)
    deleteat!(param.removed_steps, arrived)
    deleteat!(param.removed_delays, arrived)
    return nothing
end

_forget_removed_delays!(param) = (empty!(param.removed_delays); empty!(param.removed_steps); nothing)

# ---- one delay per pair, constant weights --------------------------------------------------------------------------------------------------

# Allocate the `Npost` rows of the buffer. If the synapse kept spike lists until now, the spikes in flight go to the buffer column of their arrival, with the
# current weights and efficacies, and the lists are dropped.
@inline function _delay_buffer!(c::SpikingSynapse, param::SpikingSynapseDelayParameter, Npost::Int)
    size(param.buffer, 1) == Npost || (param.buffer = zeros(eltype(param.buffer), Npost, size(param.buffer, 2)))
    param.drain[1] = 0
    isempty(param.spike_ring) && return nothing
    length(param.spike_ring) == size(param.buffer, 2) && Npost > 0 && _lists_to_buffer!(c, param, Npost)
    empty!(param.spike_ring)
    empty!(param.efficacy_ring)
    return nothing
end

# the oldest spikes first, the order in which the increments are added at the emission
function _lists_to_buffer!(c, param, Npost::Int)
    @unpack colptr, I, W = c
    ρ, buffer, delaysteps = _efficacy_or_nothing(c), param.buffer, param.delaysteps
    now, nslots = param.pos[1], size(buffer, 2)
    for age in (nslots-1):-1:1, j in param.spike_ring[mod(now - age, nslots)+1], s in colptr[j]:(colptr[j+1]-1)
        ahead = _dstep(delaysteps, s) - age
        ahead < 0 || (buffer[I[s], mod(now + ahead, nslots)+1] += _wρ(W, ρ, s))
    end
    return nothing
end
