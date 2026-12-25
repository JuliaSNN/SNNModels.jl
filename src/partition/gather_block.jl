#=
Spikes in flight of `exchange = :block`, written into the delay state of the original synapses by `gather!`.

Inputs    a `PartitionedModel` with `exchange = :block` that has run a whole number of periods.
Outputs   `_deliver_spikes_in_flight!` (delay buffer, ring of spike lists or queues of every delayed synapse, as the serial run has them).

In a period the partitions read the spikes that the last period has emitted (`D` steps late) and delay them by the delay of their synapse minus `D`.
So at the end of a run:
  - the spikes of the last period (steps n-D+1 .. n) are only in the outboxes;
  - the spikes of the steps n-d .. n-D, still in flight in the serial run, are in the delay buffers of the slices (increments, with arrival
    steps), in their rings of spike lists or, for a multi-receptor synapse with several delays, in their queues of synapses (positions in the
    slice, by arrival step); all of them turn with the clock of the partitions;
  - nothing else is in flight.
The serial state is made from both: the buffers of the slices are copied to the whole buffer, and the spikes of the last period are added after them,
step by step and by ascending neuron, which is the order of the serial run, so that the sums of the increments have the same rounding. The queues are
put together in the same way. Increments are kept only for constant weights; the spike lists are delivered with the weight at the arrival.

The state of a synapse is of the kind that its own delays ask for, not those of a slice: a slice can have one delay, or no synapse, in a synapse that has
several.
=#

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
function _spike_history(pm::PartitionedModel, source::Int, slice, nslots::Int)
    lists = Vector{Vector{Int32}}(undef, nslots)
    for m in 0:(nslots-1)
        lists[m+1] = m < pm.D || slice === nothing ? _emitted_before_end(pm, source, m) : _slice_ring_list(slice, slice.spike_ring, m - pm.D)
    end
    return lists
end

# Entry of `back` steps before the end of the run in a ring of a slice (spike lists, or their efficacies), whose current slot is `pos`.
function _slice_ring_list(slice, ring, back::Int)
    length(ring) > back || return eltype(ring)()        # the slice has not run: nothing in flight
    return copy(ring[mod(first(slice.pos) - 1 - back, length(ring))+1])         # `pos` is a number or a vector with one
end

# ---- delay state of the whole synapse ------------------------------------------------------------------------------------------

function _deliver_spikes_in_flight!(pm::PartitionedModel)
    for (k, c) in enumerate(pm.conns)
        c isa SpikingSynapse && _deliver_synapse!(pm, c, k, c.param)
    end
    return nothing
end

_deliver_synapse!(pm::PartitionedModel, c::SpikingSynapse, k::Int, ::SpikingSynapseParameter) = nothing

# Position of the presynaptic population of `c` among the sources, whose spikes are in the outboxes.
_source_of(pm::PartitionedModel, c) = findfirst(==(findfirst(p -> p.id == c.targets[:pre], pm.pops)), pm.sources)

# The delay state of `c` is rebuilt with the ring slot 0 as the current one: a ring turns, only the distance of the slots matters.
function _deliver_synapse!(pm::PartitionedModel, c::SpikingSynapse, k::Int, param::SpikingSynapseDelayParameter)
    _delay_steps!(param, _step_dt(c, pm.dt), length(c.fireI))
    nslots = Int(maximum(param.delaysteps; init = 0)) + 1
    param.pos[1], param.drain[1] = 0, 0

    source, slice = _source_of(pm, c), _delayed_slice(pm, k)
    if _use_spike_ring(c) || _uses_arrival_events(c, param)
        # a synapse without entries has no delay and one slot, but its short-term rule needs the spikes of the whole last period
        lists = _spike_history(pm, source, slice, max(nslots, pm.D))
        _store_spike_ring!(param.spike_ring, first(lists, nslots))
        param.buffer = zeros(eltype(param.buffer), 0, nslots)
        param.events.valid = false
        _advance_emissions!(pm, c, slice, lists, nslots)    # short-term rule with one delay per pair (`arrival_state.jl`)
    else
        _store_delay_buffer!(pm, c, k, source, slice, nslots)
    end
    return nothing
end

# Ring of spike lists: the list of the step `n - m` is in slot `-1 - m` (mod nslots), where slot 0 is the one of the next step.
function _store_spike_ring!(ring, lists)
    nslots = length(lists)
    resize!(ring, nslots)
    for (m, list) in enumerate(lists)
        ring[mod(-m, nslots)+1] = list
    end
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

# ---- multi-receptor synapse ----------------------------------------------------------------------------------------------------

# The tables of the delays are made again from those of the whole synapse, with empty queues whose current slot is 0. One common delay: spike lists,
# which every slice has (all of them turn, also without synapses). Several delays: queues of synapses.
function _deliver_synapse!(pm::PartitionedModel, c::SpikingSynapse, k::Int, param::SpikingSynapseReceptorParameter)
    isempty(param.delaytime) && return nothing                                # no synapse: the period needs a delay in every other one
    param.dt = oftype(param.dt, NaN)
    _receptor_tables!(c, param, _step_dt(c, pm.dt))

    source = _source_of(pm, c)
    if param.dconst >= 0
        _store_spike_ring!(param.spike_ring, _spike_history(pm, source, first(pm.parts).C[k].param, param.nslots))
    else
        param.pending = [_whole_queues(pm, c, k)]
        _queue_last_period!(only(param.pending), pm, c, source)
    end
    return nothing
end

# Queues of the slices with the positions of the whole synapse, from the slot of the next step on, and empty ones for the longer delays.
function _whole_queues(pm::PartitionedModel, c::SpikingSynapse, k::Int)
    queues = [Int32[] for _ in 1:c.param.nslots]
    params = [part.C[k].param for part in pm.parts]
    any(q -> isempty(q.pending), params) && return queues                     # the partitions have not run

    in_step_order = [[circshift(chunk, -q.pos) for chunk in q.pending] for q in params]
    synapses, neurons = _slices_of_synapse(pm, k)
    merged = only(_merge_parts(PerSynapseQueues(), in_step_order, Pieces(length(c.fireI), neurons, synapses)))
    queues[eachindex(merged)] = merged
    return queues
end

# The synapses reached by the spikes of the steps n-D+1 .. n, behind those of older spikes; the oldest first, as `_add_last_period!`.
function _queue_last_period!(queues, pm::PartitionedModel, c::SpikingSynapse, source::Int)
    (; colptr, param) = c
    for m in (pm.D-1):-1:0
        for j in _emitted_before_end(pm, source, m), s in colptr[j]:(colptr[j+1]-1)
            ahead = Int(param.dsteps[s]) - m - 1
            push!(queues[ahead+1], s)
        end
    end
    return nothing
end
