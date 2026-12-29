#=
Spikes in flight of a synapse with transmission delays.

Purpose   The delivery and the plasticity rules use the presynaptic spikes when they arrive. A ring keeps the spike lists of the last `d + 1` steps, with `d` the
          longest delay in steps. With one delay common to all pairs, the spikes that arrive now are those emitted `d` steps ago, and every kernel reads this
          list. With one delay per pair the lists are the state from which the queues of `arrival_events.jl` are made.

Inputs    the spikes of the presynaptic population in this step, the delay parameter.
Outputs   `arriving_spikes(c)`, `arriving_flags(c)`: what the rules and the delivery read; `_store_emitted_spikes!`, `_turn_spike_ring!`: the ring.

Order in one step (`param.pos` is the slot of the step, 0-based)
  0. `prepare_spikes!` resets `param.stored`.
  1. `update_traces!` (in `train!`) or `forward!`, whichever comes first, stores the spikes of the step in the slot `pos` and sets `param.stored`.
     The slot after `pos` then holds the oldest list, emitted `d` steps ago (the same slot if `d = 0`): it arrives in this step.
  2. `forward!` delivers this list and turns the ring: `pos` moves to the slot of the arrived list, which the next step overwrites. `stored` is reset.
  3. `plasticity!` reads the slot `pos`, still the list that has arrived in this step.
=#

# ---- what the rules read -----------------------------------------------------------------------------------------------------------------

"""
    arriving_spikes(c)

Ascending `Int32` indices of the presynaptic neurons whose spike reaches the synapses of `c` in this step: the spikes of this step without transmission
delay, those emitted `d` steps ago with a delay of `d` steps common to all synapses. This is what a plasticity rule reads (see [`sees_arrivals`](@ref)).
With one delay per pair there is no such list (`ArgumentError`): a spike reaches the synapses of a neuron in different steps.
Valid in `update_traces!`, `forward!` and `plasticity!` of the step.
"""
arriving_spikes(c::AbstractSparseSynapse) = presynaptic_spikes(c)
arriving_spikes(c::SpikingSynapse) = _arriving_spikes(c, c.param)

_arriving_spikes(c, ::AbstractSpikingSynapseParameter) = presynaptic_spikes(c)
@inline function _arriving_spikes(c, param::SpikingSynapseDelayParameter)
    length(param.delaytime) > 1 && _refuse_arriving_list()
    (isempty(param.spike_ring) || isempty(param.delaytime)) && return @inbounds view(c.pre_spikes.idx, 1:0)   # no step yet, or no synapse: nothing arrives
    list = param.spike_ring[_arriving_slot(param)+1]
    return @inbounds view(list, 1:length(list))                      # a view, as `presynaptic_spikes`: one type for all kernels
end

@noinline _refuse_arriving_list() = throw(ArgumentError(
    "arriving_spikes: with one transmission delay per pair a spike reaches the synapses of a neuron in different steps, there is no list of arriving spikes"))

# slot (0-based) of the list that arrives in this step: before the ring has turned the one after `pos`, afterwards `pos`
@inline _arriving_slot(param) = param.stored ? _next_slot(param) : param.pos[1]
@inline _next_slot(param) = param.pos[1] + 1 == length(param.spike_ring) ? 0 : param.pos[1] + 1

"""
    arriving_flags(c)

The spikes of [`arriving_spikes`](@ref) as one flag per presynaptic neuron, for the rules that visit all neurons in every step. Without transmission delay
this is `c.fireJ`; otherwise a vector of the synapse, overwritten by the next call.
"""
arriving_flags(c::AbstractSparseSynapse) = c.fireJ
arriving_flags(c::SpikingSynapse) = _arriving_flags(c, c.param)

_arriving_flags(c, ::AbstractSpikingSynapseParameter) = c.fireJ
function _arriving_flags(c, param::SpikingSynapseDelayParameter)
    flags = param.flags
    length(flags) == length(c.fireJ) || resize!(flags, length(c.fireJ))
    fill!(flags, false)
    @inbounds for j in arriving_spikes(c)
        flags[j] = true
    end
    return flags
end

# ---- the ring ---------------------------------------------------------------------------------------------------------------------------

# whether the synapse keeps spike lists: one delay common to all pairs
@inline _use_spike_ring(c::SpikingSynapse) = _dconst(c.param) >= 0

# Start of a step (`prepare_spikes!`): nothing is stored yet. The flag is still set only if the last step was stopped by an error before the delivery; its
# spikes are then overwritten, so that the later arrivals are those of the completed steps. Only the arrivals are repaired: what the rules had changed until the
# error (`u`, `x`, the traces and weights of `vSTDPParameter`) is not taken back.
_open_step!(::AbstractSpikingSynapseParameter) = nothing
@inline function _open_step!(param::SpikingSynapseDelayParameter)
    param.stored = false
    param.events.queued && (param.events.queued = param.events.valid = false)      # its queues hold the spikes of that step
    return nothing
end

# Store the spikes of this step, once per step (see "Order in one step"). Called at the start of the plastic step, for any connection.
_store_emitted_spikes!(c::AbstractSparseSynapse, dt) = nothing
_store_emitted_spikes!(c::SpikingSynapse, dt) = _store_emitted_spikes!(c, c.param, dt)
_store_emitted_spikes!(c, ::AbstractSpikingSynapseParameter, dt) = nothing
@inline function _store_emitted_spikes!(c, param::SpikingSynapseDelayParameter, dt)
    param.stored && return nothing
    _delay_steps!(param, dt, length(c.fireI))
    _use_spike_ring(c) || _uses_arrival_events(c, param) || return nothing
    _resize_spike_ring!(param)

    spikes, slot = presynaptic_spikes(c), param.pos[1] + 1
    list = param.spike_ring[slot]
    resize!(list, length(spikes))
    copyto!(list, spikes)
    _efficacy_travels(c) && _open_efficacies!(param, slot, length(spikes))
    param.stored = true
    return nothing
end

# One slot per step of the delay and one for the step itself. At the first call, or when the delay in steps changes: empty lists (the spikes in flight are
# dropped, their arrival steps no longer exist).
@inline function _resize_spike_ring!(param)
    ring, nslots = param.spike_ring, size(param.buffer, 2)
    length(ring) == nslots && return nothing
    resize!(ring, nslots)
    for k in eachindex(ring)
        ring[k] = Int32[]
    end
    return nothing
end

# The list that arrives in this step has been delivered: its slot becomes the one of the next step. Returns the new position.
@inline function _turn_spike_ring!(param)
    param.pos[1] = _next_slot(param)
    param.stored = false
    return param.pos[1]
end
