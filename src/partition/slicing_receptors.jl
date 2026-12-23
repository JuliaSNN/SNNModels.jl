#=
Slices of the multi-receptor synapses (`SpikingSynapseReceptorParameter`): one connection whose synapses end on several receptors, with their own delays.

Inputs    the synapse, the neurons of a partition, and the parameter of the whole synapse with its delays in steps (`_receptors_for_slices`).
Outputs   `_receptors_for_slices`, `_slice_receptor_synapse`; the parts of the queues of the synapses in flight (`PerSynapseQueues`).

How a synapse is delivered depends on all of its delays: one common delay repeats the spike lists, several ones queue the synapses and sum those that arrive
together before they are added, which is rounded differently. The partitions therefore take the kind of delivery and the number of slots from the tables of
the whole synapse, not from those of their own synapses.
=#

"""
    _receptors_for_slices(c, dt, shift) -> SpikingSynapseReceptorParameter

Parameter from which the partitions of the multi-receptor synapse `c` are cut, with the tables of the delays for the step `dt`. `shift`: steps by which the
proxies are late (0 in `:in_step` mode). `c` is not modified.
"""
function _receptors_for_slices(c::SpikingSynapse, dt::AbstractFloat, shift::Int)
    p = c.param
    isempty(p.delaytime) && return p                                       # no delay, no table
    if shift > 0
        (any(!isempty, p.spike_ring) || any(queues -> any(!isempty, queues), p.pending)) && _refuse_spikes_in_flight(c)
        delays = eltype(p.delaytime)[(d - shift) * dt for d in _delay_steps_of(c, dt)]
        q = SpikingSynapseReceptorParameter(p.nrec, p.receptor, delays)
    else
        # the tables are made again if the time step has changed: in vectors that `c` does not hold
        q = typeof(p)(p.nrec, p.receptor, p.delaytime, p.dt, copy(p.dsteps), p.dconst, p.nslots, copy(p.spike_ring), p.pending, p.pos, p.acc, ChunkPtr())
    end
    _receptor_tables!(c, q, dt)
    return q
end

# Slice of `c` onto the neurons `r`, from the edge list of its synapses, whose order the constructor keeps. `whole`: see `_receptors_for_slices`.
function _slice_receptor_synapse(c::SpikingSynapse, layout::PartitionLayout, proxy::Identity, post, r::NeuronList, whole)
    keep = findall(i -> i in r, c.I)
    cut = Cut(length(c.fireI), r; synapses = keep, nsynapses = length(c.W))
    presynaptic_neurons = _column_index(c.colptr)
    q = SpikingSynapse(proxy, post; i = Int[_local_index(r, c.I[s]) for s in keep], j = presynaptic_neurons[keep], w = c.W[keep],
                       receptor = whole.receptor[keep], name = c.name)

    q.param = _slice_field(layout.roles.param, whole, cut, "synapse $(c.name).param")
    _check_slice(layout, c, q, cut, "synapse $(c.name)"; skipped = (:param,))
    _check_part(layout.roles.param, whole, q.param, cut, "synapse $(c.name).param")

    # A synapse without delays has an empty vector, and its queues would stand still: in a partition without synapses they turn with those of the others.
    isempty(q.param.delaytime) && !isempty(whole.delaytime) && push!(q.param.delaytime, 0)
    return q
end

# ---- queues of the synapses in flight ------------------------------------------------------------------------------------------
# `pending[chunk][slot]` lists synapses by their position in the storage. The sums of a neuron depend on the order of its own synapses only: that of the
# synapses of different partitions is free.

function _slice_field(::PerSynapseQueues, pending, cut::Cut, what)
    isempty(pending) && return empty(pending)
    position = zeros(Int32, cut.nsynapses)
    position[cut.synapses] .= 1:length(cut.synapses)
    return [[Int32[position[s] for queues in pending for s in queues[slot] if position[s] > 0] for slot in eachindex(first(pending))]]
end

_is_part(role::PerSynapseQueues, x, y, cut::Cut) = _same_value(_slice_field(role, x, cut, ""), y)

function _merge_parts(::PerSynapseQueues, parts, pieces::Pieces)
    all(isempty, parts) && return copy(first(parts))
    # the synapses of all partitions are numbered one after the other; `position`: where they are in the whole synapse
    counts = [length(c.W) for c in pieces.synapses]
    offsets = [0; cumsum(counts)[1:end-1]]
    numbers = [collect(offset .+ (1:n)) for (offset, n) in zip(offsets, counts)]
    position = invperm(_merge_columns(pieces.synapses, numbers, pieces.order))
    slots = eachindex(first(first(parts)))
    return [[Int32[position[offset+s] for (pending, offset) in zip(parts, offsets) for queues in pending for s in queues[slot]] for slot in slots]]
end

# The cache of the threaded kernels is not used by the partitions.
_slice_field(::Rebuilt, x::ChunkPtr, cut::Cut, what) = ChunkPtr()
