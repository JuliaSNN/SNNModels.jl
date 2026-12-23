#=
Slices of the connections of rate units. As for the synapses, a partition stores the connections that end on its own neurons.

Inputs    a connection, what the partition knows of its whole presynaptic population, and the slice of its postsynaptic population.
Outputs   `_slice_synapse` for these connections.

The additions into a neuron are made in ascending order of the presynaptic neuron, as in the serial loop: the sums are rounded in the same way.
=#

# Slice of `c` onto the neurons `r`, with its weights. `references`: the vectors that it reads and writes, by field.
function _slice_rate_connection(c, layout::PartitionLayout, post, r::NeuronList; references...)
    matrix, keep = _restrict_csc(c.colptr, c.I, c.W, r)
    cut = Cut(length(c.g), r; synapses = keep, nsynapses = length(c.W))
    targets = Dict{Symbol,Any}(c.targets..., :post => post.id)
    return _slice_component(layout, c, cut, "connection $(c.name)"; colptr = Vector{Int32}(matrix.colptr), I = Vector{Int32}(matrix.rowval),
                            targets, references...)
end

# Target variable of `c` in the slice `post`; an `Identity` counts the connections that write to it.
_target_in_slice(c, post) = first(synaptic_target(Dict{Symbol,Any}(), post, _target_symbols(post, c.targets[:sym])...))

# The proxy holds the spikes of the whole presynaptic population.
_slice_synapse(c::SpikeRateSynapse, layout::PartitionLayout, proxy::Identity, post, r::NeuronList, delay) =
    _slice_rate_connection(c, layout, post, r; fireJ = proxy.fire, rI = post.r, g = _target_in_slice(c, post))
