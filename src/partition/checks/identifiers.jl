#=
Identifiers of the components.

Purpose   synapses, stimuli and rules know their populations and synapses by the field `id`: two components with one identifier would be wired as if
          they were the same. The serial simulation does not read the identifiers.
Inputs    the populations and connections of a model.
Outputs   `_check_identifiers`, which throws an `ArgumentError` naming both components.
=#

# The identifiers of the stimuli and of the rules that act on synapses are not used to wire a partition: they may be repeated.
function _check_identifiers(P, C)
    _check_unique_ids(P, "populations")
    _check_unique_ids(filter(_is_transmitting, C), "synapses")
    return nothing
end

function _check_unique_ids(components, kind::String)
    position = Dict{String,Int}()
    for (k, x) in enumerate(components)
        first_one = get!(position, x.id, k)
        first_one == k || throw(ArgumentError(
            "partition: the $kind $(components[first_one].name) (number $first_one) and $(x.name) (number $k) have the same `id` $(repr(x.id)), " *
            "by which the components of a model refer to each other. Give each its own: a type of yours needs a default such as " *
            "`id::String = randstring(12)`; after a `deepcopy` of a population set `id` in the copy, then build its synapses and stimuli"))
    end
    return nothing
end
