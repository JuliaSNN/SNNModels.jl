#=
Refusal of a field whose meaning cannot be told: what it holds, and which declaration describes it.

Inputs    the struct that holds the field, the value, and what the inference knows (`Probed`).
Outputs   `_refuse_undecided`, which throws an `ArgumentError` that names the component and the field. A role is proposed only if it accepts the value.
=#

"""
    _refuse_undecided(owner, field, value, probed, what; sizes_follow = false)

Throw the `ArgumentError` for the field `field` of `owner`, at the place `what`. `sizes_follow`: the size of the value changes with the number of neurons,
as shown by the probes, but not as one row per neuron.
"""
function _refuse_undecided(owner, field, value, probed::Probed, what; sizes_follow = false)
    type = nameof(typeof(owner))
    note = isempty(probed.note) ? "" : " ($(probed.note))"
    throw(ArgumentError("partition: $what: the field `$field` of $type holds $(_describe_content(value)), " *
                        "$(_describe_doubt(value, probed, sizes_follow)): $(_remedy(owner, field, value, probed, sizes_follow))$note"))
end

# ---- what the field holds ------------------------------------------------------------------------------------------------------

_describe_content(x::Integer) = "the number $x"
_describe_content(x::AbstractString) = "a text of $(length(x)) characters"
_describe_content(x::AbstractArray) = _is_view(x) ? "a view of size $(size(x)) of another array" : "an array of size $(size(x))"
_describe_content(x::Union{AbstractDict,AbstractSet,Tuple}) = "a $(nameof(typeof(x))) with $(length(x)) entries"
_describe_content(x) = "a value of type $(typeof(x))"

function _describe_doubt(value, probed::Probed, sizes_follow::Bool)
    value isa Integer && sizes_follow && return "which changes with the number of neurons (N = $(probed.N)) but is not this number"
    value isa Integer && return "which may be the number of neurons (N = $(probed.N)) or be common to all neurons"
    sizes_follow && return "whose size changes with the number of neurons (N = $(probed.N)) in another way than one row per neuron"
    _may_be_per_synapse(value, probed) &&
        return "which may have one entry per synapse ($(probed.nsynapses) synapses) or be common to all of them"
    return "which may have one entry per neuron (N = $(probed.N)) or be common to all neurons"
end

# ---- what to do ----------------------------------------------------------------------------------------------------------------

# Roles per neuron or per synapse that can cut `value`: the partition refuses the others also when they are declared.
_fitting_role(value, probed::Probed) = nothing
_fitting_role(value::Integer, probed::Probed) = value == probed.N ? "NeuronCount" : nothing
function _fitting_role(value::AbstractArray, probed::Probed)
    (; N, nsynapses) = probed
    (_is_view(value) || ndims(value) == 0) && return nothing
    value isa AbstractVector && length(value) == nsynapses > 1 && return "PerSynapse"
    _elements_may_be_per_neuron(value, probed) && return nothing
    size(value, 1) == N && return "PerNeuron"
    size(value, ndims(value)) == N && return "PerNeuronColumn"
    return value isa AbstractVector && _is_multiple(length(value), N) ? "PerNeuronSlots" : nothing
end

function _remedy(owner, field, value, probed::Probed, sizes_follow::Bool)
    owner isa Union{NamedTuple,Function} && return "declare it in the layout of the struct that holds it"
    declaration(role) = "`SNNModels.partition_layout(::$(nameof(typeof(owner)))) = PartitionLayout(; roles = (; $field = SNNModels.$role()))`"

    value isa Integer && sizes_follow && return "a partition would keep the value of the whole population. Compute it from `N` in the update, or, if the update needs the " *
                                                "value of the whole population, declare it `SNNModels.Shared()` in the `partition_layout` of $(nameof(typeof(owner)))"
    role = _fitting_role(value, probed)
    role === nothing || return "declare it, e.g. $(declaration(role)), or `SNNModels.Shared()` if it is common"

    # a work array is made again by the constructor of the population
    scratch = sizes_follow && owner isa AbstractPopulation ? "; `SNNModels.Scratch()` if it has no meaning between two steps" : ""
    return "no role cuts such a value into partitions. Store what belongs to a neuron in an array with one row per neuron. If all of the value is " *
           "common to the neurons, whatever the partition, declare $(declaration("Shared"))$scratch"
end
