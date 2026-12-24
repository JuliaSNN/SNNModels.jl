#=
Spikes in flight of `exchange = :block`, written into the delay state of the original synapses by `gather!`.

Inputs    a `PartitionedModel` with `exchange = :block` that has run a whole number of periods.
Outputs   `_check_block_gather` (refusal of what cannot be gathered), `_deliver_spikes_in_flight!` (delay buffer or ring of spike lists of every
          delayed synapse, as the serial run has them).

In a period the partitions read the spikes that the last period has emitted (`D` steps late) and delay them by the delay of their synapse minus `D`.
So at the end of a run:
  - the spikes of the last period (steps n-D+1 .. n) are only in the outboxes;
  - the spikes of the steps n-d .. n-D, still in flight in the serial run, are in the delay buffers of the slices (increments, with arrival
    steps) or in their rings of spike lists, which turn with the clock of the partitions;
  - nothing else is in flight.
The serial state is made from both: the buffers of the slices are copied to the whole buffer, and the spikes of the last period are added after them,
step by step and by ascending neuron, which is the order of the serial run, so that the sums of the increments have the same rounding.
Increments are kept only for constant weights; the spike lists are delivered with the weight at the arrival.
=#

# ---- what cannot be gathered ---------------------------------------------------------------------------------------------------

function _check_block_gather(pm::PartitionedModel)
    for c in pm.conns
        c isa SpikingSynapse && c.param isa SpikingSynapseReceptorParameter && throw(ArgumentError(
            "gather!: synapse $(c.name) is a multi-receptor synapse: with exchange = :block its spikes in flight are in queues of the slices that " *
            "cannot be put back into those of the whole synapse; run with exchange = :in_step"))
    end
    return nothing
end

# ---- spikes emitted in the last periods ----------------------------------------------------------------------------------------

# Neurons that fired in step `k` of the buffer `b` of the outboxes of source `source`, in ascending order.
function _emitted_in_step(pm::PartitionedModel, source::Int, b::Int, k::Int)
    spikes = Int32[]
    for outbox in pm.outboxes[source]
        ids, last = outbox.ids[b], outbox.last[b]
        append!(spikes, view(ids, (Int(last[k])+1):Int(last[k+1])))
    end
    return sort!(spikes)
end

# Spikes of the source emitted `m` steps before the end of the run, for `m` in `0:D-1` (the last period) and `m` in `D:2D-1` (the one before, if it
# has run). Empty lists for the steps before the model was partitioned.
function _emitted_before_end(pm::PartitionedModel, source::Int, m::Int)
    period, k = divrem(m, pm.D)                         # periods back, steps back within the period
    pm.nblocks > period || return Int32[]
    b = ((pm.nblocks - period) & 1) + 1                 # buffer written in that period
    return _emitted_in_step(pm, source, b, pm.D - k)
end

# Delay parameter of the slice with the longest spike lists (that with the longest delay), or `nothing` if all delays are the period (the slices have none).
function _delayed_slice(pm::PartitionedModel, k::Int)
    params = [part.C[k].param for part in pm.parts if part.C[k].param isa SpikingSynapseDelayParameter]
    return isempty(params) ? nothing : argmax(param -> length(param.spike_ring), params)
end

# Spike lists of the last `nslots` steps, the most recent first: those of the last period come from the outboxes, the older ones from the rings of the
# slices (spike-list path) or, if the slices have no delay, from the outbox of the period before.
function _spike_history(pm::PartitionedModel, source::Int, slice, nslots::Int, ring_path::Bool)
    lists = Vector{Vector{Int32}}(undef, nslots)
    for m in 0:(nslots-1)
        lists[m+1] = m < pm.D || slice === nothing ? _emitted_before_end(pm, source, m) : _slice_ring_list(slice, slice.spike_ring, m - pm.D)
    end
    return lists
end

# Entry of `back` steps before the end of the run in a ring of a slice (spike lists, or their efficacies), whose current slot is `pos`.
function _slice_ring_list(slice::SpikingSynapseDelayParameter, ring, back::Int)
    length(ring) > back || return eltype(ring)()        # the slice has not run: nothing in flight
    return copy(ring[mod(slice.pos[1] - 1 - back, length(ring))+1])
end

# ---- delay state of the whole synapse ------------------------------------------------------------------------------------------

function _deliver_spikes_in_flight!(pm::PartitionedModel)
    for (k, c) in enumerate(pm.conns)
        c isa SpikingSynapse && c.param isa SpikingSynapseDelayParameter && _deliver_synapse!(pm, c, k)
    end
    return nothing
end

# The delay state of `c` is rebuilt with the ring slot 0 as the current one: a ring turns, only the distance of the slots matters.
function _deliver_synapse!(pm::PartitionedModel, c::SpikingSynapse, k::Int)
    param = c.param
    _delay_steps!(param, _step_dt(c, pm.dt), length(c.fireI))
    nslots = Int(maximum(param.delaysteps; init = 0)) + 1
    param.pos[1], param.drain[1] = 0, 0

    pre = findfirst(p -> p.id == c.targets[:pre], pm.pops)
    source = findfirst(==(pre), pm.sources)
    slice = _delayed_slice(pm, k)
    if _use_spike_ring(c) || _uses_arrival_events(c, param)
        lists = _spike_history(pm, source, slice, nslots, true)
        _store_spike_ring!(param, lists, nslots)
        _advance_emissions!(pm, c, slice, lists)            # short-term rule with one delay per pair (`arrival_state.jl`)
    else
        _store_delay_buffer!(pm, c, k, source, slice, nslots)
    end
    return nothing
end

# Ring of spike lists: the list of the step `n - m` is in slot `-1 - m` (mod nslots), where slot 0 is the one of the next step.
function _store_spike_ring!(param, lists, nslots::Int)
    ring = param.spike_ring
    resize!(ring, nslots)
    for (m, list) in enumerate(lists)
        ring[mod(-m, nslots)+1] = list
    end
    param.buffer = zeros(eltype(param.buffer), 0, nslots)
    param.events.valid = false
    return nothing
end

# Buffer of increments: the increments of the slices, whose columns are counted from their current slot, then those of the last period.
function _store_delay_buffer!(pm::PartitionedModel, c::SpikingSynapse, k::Int, source::Int, slice, nslots::Int)
    param = c.param
    post = _target_position(pm, c)
    buffer = zeros(eltype(param.buffer), length(c.fireI), nslots)

    for (part, neurons) in zip(pm.parts, pm.slices[post])
        q = part.C[k].param
        (q isa SpikingSynapseDelayParameter && size(q.buffer, 1) > 0) || continue
        slots = size(q.buffer, 2)
        for ahead in 0:(slots-1), (row, i) in enumerate(neurons)
            buffer[i, ahead+1] = q.buffer[row, mod(q.pos[1] + ahead, slots)+1]
        end
    end
    _add_last_period!(buffer, pm, c, source)
    _forget_removed_delays!(param)                          # all increments were sent by the synapses of the slices

    param.buffer = buffer
    empty!(param.spike_ring)
    return nothing
end

# Increments of the steps n-D+1 .. n, oldest first, each with the delay of its synapse; `ahead` counts the steps after the next one.
function _add_last_period!(buffer, pm::PartitionedModel, c::SpikingSynapse, source::Int)
    (; colptr, I, W) = c
    efficacy, steps = _efficacy_or_nothing(c), c.param.delaysteps
    for m in (pm.D-1):-1:0
        for j in _emitted_before_end(pm, source, m), s in colptr[j]:(colptr[j+1]-1)
            ahead = _dstep(steps, s) - m - 1
            buffer[I[s], ahead+1] += _wρ(W, efficacy, s)
        end
    end
    return nothing
end
