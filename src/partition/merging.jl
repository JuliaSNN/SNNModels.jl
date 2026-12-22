#=
What the partitions hold, put together in the order of the whole population: spikes by ascending neuron, synapses in the CSC order of the whole
synapse (columns by presynaptic neuron, ascending postsynaptic neuron within a column).

Inputs    ascending runs, one per partition; the slices of a synapse and one array per slice (weights, efficacies, delays, state of a rule).
Outputs   `_merge_runs!` (sorted list from ascending runs), `MergeBuffer`; `_column_order`, `_merge_columns`, `_merge_colptr` and
          `_merge_targets` (arrays and structure of the whole synapse).

If the slices of the population follow one another in ascending order (`_in_order`), concatenation gives this order and nothing is merged.
=#

# ---- ascending runs -------------------------------------------------------------------------------------------------------------

"""
    MergeBuffer(capacity, nruns)

Work arrays of the merge of up to `nruns` runs with at most `capacity` entries together: `ends[k]` is the position of the last entry of run `k`.
"""
mutable struct MergeBuffer                # mutable: passed by reference to a dynamically dispatched function, as `Outbox`
    const spare::Vector{Int32}
    const ends::Vector{Int}
end
MergeBuffer(capacity::Integer, nruns::Integer) = MergeBuffer(Vector{Int32}(undef, capacity), Vector{Int}(undef, nruns))

"""
    _merge_runs!(list, spare, start, ends, nruns)

Sort the entries of `list` from `start`, which are `nruns` ascending runs that end at the positions `ends`: neighbouring runs are merged two by two
until one is left. `ends` is overwritten; `spare` has room for all the entries.
"""
function _merge_runs!(list::Vector{T}, spare::Vector{T}, start::Int, ends::Vector{Int}, nruns::Int) where {T}
    while nruns > 1
        first_entry = start
        for k in 1:(nruns÷2)
            middle, last_entry = ends[2k-1], ends[2k]
            _merge_two_runs!(list, spare, first_entry, middle, last_entry)
            ends[k] = last_entry
            first_entry = last_entry + 1
        end
        isodd(nruns) && (ends[nruns÷2+1] = ends[nruns])
        nruns = cld(nruns, 2)
    end
    return nothing
end

# Merge the runs `a:b` and `b+1:c` of `list`. Only the first one is moved aside: the entries written never reach the unread ones of the second.
function _merge_two_runs!(list::Vector{T}, spare::Vector{T}, a::Int, b::Int, c::Int) where {T}
    (a > b || b == c || @inbounds(list[b] < list[b+1])) && return nothing        # a run is empty, or they are in order
    left, last_left, right = 1, b - a + 1, b + 1
    copyto!(spare, 1, list, a, last_left)
    @inbounds for n in a:c
        left > last_left && break                                               # the rest of the second run is in place
        if right <= c && list[right] < spare[left]
            list[n] = list[right]
            right += 1
        else
            list[n] = spare[left]
            left += 1
        end
    end
    return nothing
end

# ---- columns of a synapse -------------------------------------------------------------------------------------------------------

_merge_colptr(synapses) = Vector{Int32}(sum(c.colptr .- 1 for c in synapses) .+ 1)

"""
    _column_order(synapses, neurons) -> Vector{Int} or nothing

Order of the synapses of the whole among those of the slices `synapses`, whose columns are first put one after the other in the order of the
partitions: entry `n` of the whole is entry `order[n]` of these. `nothing` if both orders are the same. `neurons`: neurons of every partition.
"""
function _column_order(synapses, neurons)
    _in_order(neurons) && return nothing
    colptrs = [c.colptr for c in synapses]
    targets = _concatenate_targets!(Int32[], synapses, neurons)

    # one sorting key per synapse: postsynaptic neuron in the high bits, position in the low bits
    keys = Int[(Int(targets[n]) << 32) | n for n in eachindex(targets)]
    spare, ends = similar(keys), Vector{Int}(undef, length(colptrs))
    last_entry = 0
    for j in 1:(length(first(colptrs))-1)
        start = last_entry + 1
        for (k, colptr) in enumerate(colptrs)
            last_entry += colptr[j+1] - colptr[j]
            ends[k] = last_entry
        end
        _merge_runs!(keys, spare, start, ends, length(ends))
    end
    return keys .& (1 << 32 - 1)
end

"""
    _merge_columns(synapses, arrays, order) -> Vector

Array of the whole synapse from those of its slices `synapses`; `order` is that of `_column_order`.
"""
_merge_columns(synapses, arrays, order) = _merge_columns!(similar(first(arrays), 0), synapses, arrays, order)
function _merge_columns!(merged, synapses, arrays, order)
    _concatenate_columns!(merged, [c.colptr for c in synapses], arrays)
    return _reorder!(merged, order)
end

# Postsynaptic neuron of every synapse, as a number of the whole population.
_merge_targets(synapses, neurons, order) = _merge_targets!(Int32[], synapses, neurons, order)
_merge_targets!(targets, synapses, neurons, order) = _reorder!(_concatenate_targets!(targets, synapses, neurons), order)

_reorder!(x, ::Nothing) = x
_reorder!(x, order::Vector{Int}) = copyto!(x, x[order])

# The columns of the slices put one after the other, by presynaptic neuron and partition. Values are copied, no operation changes their bits.
function _concatenate_columns!(merged, colptrs, arrays)
    resize!(merged, sum(colptr -> Int(colptr[end]) - 1, colptrs))
    n = 0
    @inbounds for j in 1:(length(first(colptrs))-1), k in eachindex(colptrs)
        colptr, array = colptrs[k], arrays[k]
        for s in colptr[j]:(colptr[j+1]-1)
            merged[n+=1] = array[s]
        end
    end
    return merged
end

function _concatenate_targets!(targets, synapses, neurons)
    colptrs, rows = [c.colptr for c in synapses], [c.I for c in synapses]
    resize!(targets, sum(length, rows))
    n = 0
    @inbounds for j in 1:(length(first(colptrs))-1), k in eachindex(colptrs)
        colptr = colptrs[k]
        count = Int(colptr[j+1] - colptr[j])
        _write_neurons!(targets, n, view(rows[k], colptr[j]:(colptr[j+1]-1)), count, neurons[k])
        n += count
    end
    return targets
end
