#=
Checks of what a layout cannot prove, for the fields and the draws that are not declared.

Purpose   an inferred layout rests on the sizes of the fields. Whether a common value stays common, and whether the update draws random numbers,
          shows only during a run: both are checked, and an error names the component and what to declare.
Inputs    the slices of a component and its completed layout; the random stream around the update of a population.
Outputs   `_check_common_values` (end of a run, `gather!`), `_same_stream` and `_refuse_draws` (steps of the populations).
=#

"""
    _check_common_values(whole, slices, layout, what)

Throw an error if a field of `slices` that was inferred to be common to all neurons differs between the partitions, or if it holds an array that was empty in the
component `whole` from which they were cut: its size, which only the update knows, may be that of the slice.
"""
function _check_common_values(whole, slices, layout::PartitionLayout, what::String)
    for (f, role) in pairs(layout.roles)
        if role isa PartitionLayout
            _check_common_values(getfield(whole, f), [getfield(slice, f) for slice in slices], role, "$what.$f")
        elseif role isa Constant
            _check_common_values(getfield(whole, f), [getfield(slice, f) for slice in slices], role.layout, "$what.$f")
        elseif role isa Union{Shared,PerPre} && f in layout.inferred
            values = [getfield(slice, f) for slice in slices]
            all(value -> _same_value(value, values[1]), values) || _refuse_reduction(slices[1], f, what)
            _was_allocated(getfield(whole, f), values[1]) && _refuse_late_array(slices[1], f, what)
        end
    end
    return nothing
end

# Whether `y` holds an array with entries where `x`, the same value before the run, has an empty one.
_was_allocated(x::AbstractArray, y::AbstractArray) = isempty(x) && !isempty(y)
_was_allocated(x, y) = _has_layout(x) && typeof(x) === typeof(y) && any(k -> _was_allocated(getfield(x, k), getfield(y, k)), 1:nfields(x))

_refuse_late_array(owner, field, what) = error(
    "partition: $what: the field `$field` of $(nameof(typeof(owner))) was empty when the model was split, and the update has given it entries: whether they belong to " *
    "the neurons cannot be told. Allocate it in the constructor, or declare its role in the `partition_layout` of the type, e.g. `SNNModels.Scratch()` if it has no " *
    "meaning between two steps, or `SNNModels.Shared()` if it is common to all neurons. Discard the results of the partitions")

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
