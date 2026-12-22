#=
Checks of what a layout cannot prove, for the fields and the draws that are not declared.

Purpose   an inferred layout rests on the sizes of the fields. Whether a common value stays common, and whether the update draws random numbers,
          shows only during a run: both are checked, and an error names the component and what to declare.
Inputs    the slices of a component and its completed layout; the random stream around the update of a population.
Outputs   `_check_common_values` (end of a run, `gather!`), `_same_stream` and `_refuse_draws` (steps of the populations).
=#

"""
    _check_common_values(slices, layout, what)

Throw an error if a field of `slices` that was inferred to be common to all neurons differs between the partitions.
"""
function _check_common_values(slices, layout::PartitionLayout, what::String)
    for (f, role) in pairs(layout.roles)
        if role isa PartitionLayout
            _check_common_values([getfield(slice, f) for slice in slices], role, "$what.$f")
        elseif role isa Constant
            _check_common_values([getfield(slice, f) for slice in slices], role.layout, "$what.$f")
        elseif role isa Union{Shared,PerPre} && f in layout.inferred
            values = [getfield(slice, f) for slice in slices]
            all(value -> _same_value(value, values[1]), values) || _refuse_reduction(slices[1], f, what)
        end
    end
    return nothing
end

_refuse_reduction(owner, field, what) = error(
    "partition: $what: the field `$field` of $(nameof(typeof(owner))) was taken as common to all neurons, but its value differs between the " *
    "partitions: the update changes it with a part of the neurons (e.g. a sum over the population, a global reduction), which the partition " *
    "runner does not support. The results of the partitions are not those of the whole model: discard them")

# Whether the task-local stream is at the state `before`.
_same_stream(before::Random.Xoshiro) = before == Random.default_rng()

_refuse_draws(p::AbstractPopulation) = error(
    "partition: the update of the $(_describe(p)) ($(nameof(typeof(p)))) draws random numbers, but its layout does not say so: declare it with " *
    "`SNNModels.partition_layout(::$(nameof(typeof(p)))) = PartitionLayout(; draws = SNNModels.PrivateDraws())` (each number belongs to one " *
    "neuron) or `SNNModels.CommonDraws()`, or do so for the type of its parameter")
