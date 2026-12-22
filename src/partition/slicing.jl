#=
Slices of the populations: bounds of the slices and construction of a smaller population from some neurons of a population.

Inputs    a population, the number of partitions and the alignment of the bounds.
Outputs   `_slices` (the bounds), `_population_layout_of` (what the fields hold), `_slice_population` (a population of some of the neurons).
=#

# ---- bounds ---------------------------------------------------------------------------------------------------------------------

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

# Kernels compiled with `@fastmath` (the synaptic update of `SingleExpSynapse` and `CurrentSynapse`, the filters of `vSTDPParameter`) round
# the vectorised and the scalar part of a loop differently. A slice is treated as in the serial loop when it starts on a multiple of 16
# neurons and has at least 32 of them; otherwise the last bit of a neuron may differ from the serial run.
const _EXACT_ALIGN = 16
const _EXACT_LENGTH = 32

_is_exact_slice(r) = (first(r) - 1) % _EXACT_ALIGN == 0 && length(r) >= _EXACT_LENGTH

function _warn_inexact_slices(pops, slices)
    names = [p.name for (p, s) in zip(pops, slices) if length(s) > 1 && !all(_is_exact_slice, s)]
    isempty(names) || @warn "partition: slices of fewer than $_EXACT_LENGTH neurons, or not aligned on $_EXACT_ALIGN: the results may " *
                            "differ from the serial run by rounding errors" populations = names
    return nothing
end

# ---- populations ----------------------------------------------------------------------------------------------------------------

"""
    _population_layout_of(p) -> PartitionLayout

Completed layout of the population `p`; `ArgumentError` if it cannot be split.
"""
function _population_layout_of(p::AbstractPopulation)
    reason = _refusal(p)
    reason === nothing || throw(ArgumentError("partition: population type $(nameof(typeof(p))) $reason"))
    return _complete_layout(p)
end

"""
    _slice_population(p, neurons, layout = _population_layout_of(p)) -> population of `length(neurons)` neurons

Population with the parameters of `p` and a copy of the state of the neurons `neurons`. It shares no array that a step writes with `p`.
"""
_slice_population(p::AbstractPopulation, neurons::AbstractVector{Int}, layout::PartitionLayout = _population_layout_of(p)) =
    _slice_component(layout, p, Cut(p.N, neurons), _describe(p))
