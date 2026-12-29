#=
Slices of the populations: construction of a smaller population from some neurons of a population.

Inputs    a population and an ascending list of its neurons.
Outputs   `_population_layout_of` (what the fields hold), `_slice_population` (a population of some of the neurons), `_reset_rebuilt_state!`.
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
    _slice_component(layout, p, Cut(p.N, neurons), _describe(p); _rebuilt_state(p)...)

# ---- state that is made again ---------------------------------------------------------------------------------------------------

# Values of `Rebuilt` fields for which the default of the constructor is not right in a slice of a population that has run.
_rebuilt_state(::AbstractPopulation) = (;)
# `fire` may hold spikes that are not in the new list: the first step is dense and finds them
_rebuilt_state(::Identity) = (; tracked = false)

# The same for the original population, after `gather!` has written its other fields.
_reset_rebuilt_state!(::AbstractPopulation) = nothing
function _reset_rebuilt_state!(p::Identity)
    p.tracked = false
    p.inbox.n = 0
    p.spikes.n, p.spikes.fed = 0, false                  # until the next step the list is read from `fire`
    return nothing
end
