#=
Slices of the populations: construction of a smaller population from some neurons of a population.

Inputs    a population and an ascending list of its neurons.
Outputs   `_population_layout_of` (what the fields hold), `_slice_population` (a population of some of the neurons).
=#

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
