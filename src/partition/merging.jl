#=
Per-synapse arrays of the partitions put together in the CSC order of the unsliced synapse: columns by presynaptic neuron and, within a
column, the partitions in order, i.e. ascending postsynaptic neuron. `synapses` are the slices of one synapse, in partition order.

Inputs    the slices of a synapse and one array per slice (weights, efficacies, delays, state of a rule).
Outputs   the array of the whole synapse; `_merge_colptr` and `_merge_targets` give its structure.
=#

function _merge_columns(synapses, arrays)
    merged = similar(first(arrays), 0)
    sizehint!(merged, sum(length, arrays))
    for j in 1:(length(first(synapses).colptr)-1), (c, array) in zip(synapses, arrays)
        append!(merged, view(array, c.colptr[j]:(c.colptr[j+1]-1)))
    end
    return merged
end

# Array of the `k`-th connection; `getter(synapse)` returns that of a partition.
function _merge_per_synapse(parts, k::Integer, getter::F) where {F}
    synapses = [part.C[k] for part in parts]
    return _merge_columns(synapses, [getter(c) for c in synapses])
end

_merge_colptr(synapses) = Vector{Int32}(sum(c.colptr .- 1 for c in synapses) .+ 1)

# Postsynaptic neuron of every synapse; `slices`: neurons of every partition.
_merge_targets(synapses, slices) = _merge_columns(synapses, [c.I .+ Int32(first(r) - 1) for (c, r) in zip(synapses, slices)])

# The efficacies are empty where they are not stored.
_merge_efficacy(synapses) =
    all(c -> isempty(c.ρ), synapses) ? similar(first(synapses).ρ, 0) : _merge_columns(synapses, [c.ρ for c in synapses])

# One value is a delay common to all synapses (see `_slice_delay_values`).
function _merge_delaytime(synapses)
    delays = [c.param.delaytime for c in synapses]
    k = findfirst(d -> length(d) == 1, delays)
    return k === nothing ? _merge_columns(synapses, delays) : copy(delays[k])
end
