#=
Neurons of the partitions: for every population, the list of the neurons that belong to each partition, as numbers of the whole population.

Purpose   one type of list for contiguous slices (a `UnitRange`) and for scattered neurons, with the questions that the runner asks: whether a
          neuron is in the list, its position in the slice, and whether the lists of a population follow one another in ascending order.
Inputs    the size of a population and the number of partitions, or the `assignment` of `partition`.
Outputs   `_slices` (contiguous lists), `_assigned_neurons` (lists of an assignment), `ScatteredNeurons`, `_local_index`, `_in_order`,
          `_warn_inexact_slices`.

Every list is ascending. The numbers of the neurons are those of the whole population in all that the user sees; the position of a neuron in
its slice is used inside a partition only.
=#

# ---- lists ----------------------------------------------------------------------------------------------------------------------

"""
    OwnerMap(owner, position)

Partition `owner[i]` of the neuron `i` of a population, and its position `position[i]` in the slice of this partition.
"""
struct OwnerMap
    owner::Vector{Int32}
    position::Vector{Int32}
end

"""
    ScatteredNeurons(neurons, partition, map)

Ascending list `neurons` of the neurons of a partition that are not contiguous. `map` is common to all the partitions of the population: its memory
does not depend on their number, and a neuron is found in constant time.
"""
struct ScatteredNeurons <: AbstractVector{Int}
    neurons::Vector{Int}
    partition::Int32
    map::OwnerMap
end

Base.size(r::ScatteredNeurons) = size(r.neurons)
Base.IndexStyle(::Type{ScatteredNeurons}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(r::ScatteredNeurons, k::Int) = r.neurons[k]
Base.dataids(r::ScatteredNeurons) = Base.dataids(r.neurons)
# The whole list, as an index into a view, is the list itself, as for a range: a view of one sample of the records then copies nothing. The list has
# no `setindex!`, so nothing can tell the two apart.
Base.getindex(r::ScatteredNeurons, all::Base.Slice{Base.OneTo{Int}}) = length(all) == length(r) ? r : throw(BoundsError(r, all))
Base.in(i::Integer, r::ScatteredNeurons) = checkbounds(Bool, r.map.owner, i) && @inbounds r.map.owner[i] == r.partition

const NeuronList = Union{UnitRange{Int},ScatteredNeurons}

# Position in the slice of the neuron `i`, which is in the list.
@inline _local_index(r::UnitRange{Int}, i::Integer) = Int(i) - first(r) + 1
@inline _local_index(r::ScatteredNeurons, i::Integer) = Int(@inbounds r.map.position[i])

# Write in `dest`, after the position `n`, the neurons whose positions in the slice are the first `count` entries of `positions`.
@inline function _write_neurons!(dest, n::Int, positions, count::Int, r::UnitRange{Int})
    offset = first(r) - 1
    @inbounds for q in 1:count
        dest[n+q] = positions[q] + offset
    end
    return nothing
end
@inline function _write_neurons!(dest, n::Int, positions, count::Int, r::ScatteredNeurons)
    neurons = r.neurons
    @inbounds for q in 1:count
        dest[n+q] = neurons[positions[q]]
    end
    return nothing
end

"""
    _in_order(lists) -> Bool

Whether the lists of the partitions, put one after the other, are the whole population in ascending order. What the partitions hold for their
neurons is then put together by concatenation; otherwise it must be merged.
"""
_in_order(lists) = all(r -> r isa UnitRange, lists) && all(p -> last(lists[p]) < first(lists[p+1]), 1:(length(lists)-1))

# ---- contiguous slices ----------------------------------------------------------------------------------------------------------

"""
    _slices(N, nparts, align) -> Vector{UnitRange{Int}}

Split `1:N` in `nparts` contiguous, non-empty slices of similar size. With `align > 1` the interior bounds are multiples of `align`:
the SIMD loops of the population update then treat the neurons of a slice as the serial loop does. The alignment is halved when
the population is too small for it.
"""
function _slices(N::Integer, nparts::Integer, align::Integer = 1)
    nparts >= 1 || throw(ArgumentError("partition: the number of partitions must be at least 1, got $nparts"))
    align >= 1 || throw(ArgumentError("partition: align must be at least 1, got $align"))
    N >= nparts || throw(ArgumentError("partition: $N neurons cannot be split in $nparts partitions"))
    while true
        last_of(p) = p == nparts ? N : min(N, round(Int, N * p / nparts / align) * align)
        bounds = [p == 0 ? 0 : last_of(p) for p in 0:nparts]
        all(p -> bounds[p+1] > bounds[p], 1:nparts) && return [(bounds[p]+1):bounds[p+1] for p in 1:nparts]
        align == 1 && return [(div(N * (p - 1), nparts)+1):div(N * p, nparts) for p in 1:nparts]
        align = align ÷ 2
    end
end

# ---- lists of an assignment ----------------------------------------------------------------------------------------------------

"""
    _assigned_neurons(pops, nparts, assignment) -> Vector{Vector{NeuronList}}

Neurons of every partition for each population of `pops`. `assignment` has one vector per population, in the same order, with the partition of
every neuron. An `ArgumentError` names the population whose vector is not valid.
"""
function _assigned_neurons(pops, nparts::Integer, assignment)
    nparts >= 1 || throw(ArgumentError("partition: the number of partitions must be at least 1, got $nparts"))
    assignment isa Union{AbstractVector,Tuple} && all(owners -> owners isa AbstractVector{<:Integer}, assignment) || throw(ArgumentError(
        "partition: assignment must hold one vector of partition numbers per population, got a value of type $(typeof(assignment))"))
    length(assignment) == length(pops) || throw(ArgumentError(
        "partition: assignment has $(length(assignment)) vectors for $(length(pops)) populations: one per population is needed"))
    return Vector{NeuronList}[_neurons_of_partitions(owners, Int(nparts), p) for (owners, p) in zip(assignment, pops)]
end

_assigned_neurons(pops, nparts::Integer, assignment::NamedTuple) = throw(ArgumentError(
    "partition: assignment by the names of the populations needs a model made by `compose`; give one vector per population, in their order"))

# Neurons of every partition in the population `p`, whose neuron `i` belongs to the partition `owners[i]`.
function _neurons_of_partitions(owners::AbstractVector{<:Integer}, nparts::Int, p)
    _check_owners(owners, nparts, p)
    lists = [Int[] for _ in 1:nparts]
    position = Vector{Int32}(undef, length(owners))
    for (i, partition) in enumerate(owners)
        push!(lists[partition], i)
        position[i] = length(lists[partition])
    end

    map = OwnerMap(Vector{Int32}(owners), position)          # a copy: the user may change `owners` later
    is_contiguous(list) = last(list) - first(list) + 1 == length(list)
    return NeuronList[is_contiguous(list) ? (first(list):last(list)) : ScatteredNeurons(list, k, map) for (k, list) in enumerate(lists)]
end

function _check_owners(owners, nparts::Int, p)
    refuse(why) = throw(ArgumentError("partition: assignment of the population $(p.name): $why"))
    length(owners) == p.N || refuse("it has $(length(owners)) entries for $(p.N) neurons")
    invalid = findfirst(k -> !(1 <= k <= nparts), owners)
    invalid === nothing || refuse("the neuron $invalid is given to the partition $(owners[invalid]), which is not in 1:$nparts")
    empty_ones = setdiff(1:nparts, owners)
    isempty(empty_ones) || refuse("the partition(s) $(join(empty_ones, ", ")) have no neuron: every partition needs at least one neuron of every " *
                                  "population")
    return nothing
end

# `assignment` of a model whose populations have the names `names`, in the order of the populations.
_by_position(assignment, names) = assignment
function _by_position(assignment::NamedTuple, names)
    names isa Tuple{Vararg{Symbol}} && Set(keys(assignment)) == Set(names) || throw(ArgumentError(
        "partition: assignment names the populations $(join(keys(assignment), ", ")), the model has $(join(names, ", "))"))
    return [assignment[name] for name in names]
end

# ---- rounding -------------------------------------------------------------------------------------------------------------------
# Kernels compiled with `@fastmath` (the synaptic update of `SingleExpSynapse` and `CurrentSynapse`, the filters of `vSTDPParameter`) round
# the vectorised part of a loop and its scalar remainder differently. A neuron has the bits of the serial run if it is on the same side in the
# slice as in the whole population. With vectors of `width` neurons the remainder is the last `N % width` neurons of the population, and the last
# `length(r) % width` of the slice. The width depends on the processor and on the kernel: the condition is required for all of them. A loop over
# fewer than 32 neurons may not be vectorised at all.
const _VECTOR_WIDTHS = (2, 4, 8, 16)
const _EXACT_LENGTH = 32

"""
    _is_exact_slice(r, N) -> Bool

Whether the kernels round the neurons `r` of a population of `N` as in the serial run. For contiguous slices that cover the population: every
slice starts on a multiple of 16 neurons and has at least 32 of them.
"""
_is_exact_slice(r, N::Integer) = length(r) >= _EXACT_LENGTH && all(_VECTOR_WIDTHS) do width
    first_of_remainder = N - N % width + 1
    in_remainder = length(r) - searchsortedfirst(r, first_of_remainder) + 1
    in_remainder == length(r) % width
end

function _warn_inexact_slices(pops, slices)
    inexact = [p for (p, lists) in zip(pops, slices) if length(lists) > 1 && !all(r -> _is_exact_slice(r, p.N), lists)]
    names = [p.name for p in inexact]
    isempty(names) || @warn "partition: slices of fewer than $_EXACT_LENGTH neurons, or not made of blocks of 16 as the whole population: the " *
                            "results may differ from the serial run by rounding errors" populations = names maxlog = 1 _id = Symbol("inexact slices of ", join(("$(p.name) ($(p.N))" for p in inexact), ", "))
    return nothing
end
