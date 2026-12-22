#=
Monitors of the populations, split among the partitions: which of them records which rows of a sample.

Inputs    the monitors of an original population (`monitor!`), its layout, and the neurons of the partitions.
Outputs   `MonitoredVariable` (one per recorded variable except `:fire`), `_monitored_variables`, `_mirror_monitors!` (monitors of a slice),
          `_monitor_settings` (to find monitors that were changed after the call of `partition`).

A sample is what the serial recorder stores for one time. If the variable has values per neuron, every partition records the rows of its own neurons, among
those that the monitor lists; a partition without a listed neuron records nothing. A value common to all neurons is recorded by the first partition. The
recorder itself is that of the serial simulation: only the monitors of the slices and the arrays they write to differ.
=#

# ---- rows of a sample -----------------------------------------------------------------------------------------------------------

"""
    RowList(rows)

Ascending rows that are not contiguous. As for `ScatteredNeurons`, taking all of them returns the list: a view of one sample copies nothing.
"""
struct RowList <: AbstractVector{Int}
    rows::Vector{Int}
end
Base.size(x::RowList) = size(x.rows)
Base.IndexStyle(::Type{RowList}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(x::RowList, k::Int) = x.rows[k]
Base.getindex(x::RowList, all::Base.Slice{Base.OneTo{Int}}) = length(all) == length(x) ? x : throw(BoundsError(x, all))

const SampleRows = Union{UnitRange{Int},ScatteredNeurons,RowList}

# `rows` (ascending) as a range if they are contiguous.
_as_rows(rows::Vector{Int}) = last(rows) - first(rows) + 1 == length(rows) ? (first(rows):last(rows)) : RowList(rows)

# ---- description of a monitor --------------------------------------------------------------------------------------------------

"""
    MonitoredVariable

Variable `key` recorded in a population. `dense`: its samples are the columns of an array of `Float32`; otherwise they are the elements of a vector. `role`
tells which dimension of a sample is the neurons, or that the value is common to them (`Shared`), and `count` the size of this dimension.
`rows[p]` are the rows of a sample that partition `p` records, and `listed[p]` the list of its monitor, in the numbers of the slice (empty: all);
`rows[p]` is `nothing` if the partition records nothing.
"""
struct MonitoredVariable
    key::Symbol
    dense::Bool
    role::Union{PerNeuron,PerNeuronColumn,Shared}
    count::Int
    rows::Vector{Union{Nothing,SampleRows}}
    listed::Vector{Vector{Int}}
end

"""
    _monitored_variables(p, layout, lists) -> Vector{MonitoredVariable}

Recorded variables of the population `p`, whose partitions own the neurons `lists`. A monitor that cannot be split is an `ArgumentError`.
"""
function _monitored_variables(p::AbstractPopulation, layout::PartitionLayout, lists)
    haskey(p.records, :data) || return MonitoredVariable[]
    :fire in p.records[:data] && _check_fire_monitor(p)
    return MonitoredVariable[_monitored_variable(p, key, layout, lists) for key in p.records[:data] if key !== :fire]
end

function _monitored_variable(p::AbstractPopulation, key::Symbol, layout::PartitionLayout, lists)
    dense = get(p.records[:meta][:mode], key, :legacy) === :dense
    value = get_model_field(p, key, p.records[:meta][:var_map], Time())
    role = _sample_role(p, key, value, layout)
    subset = _recorded_subset(p, key)
    nparts = length(lists)

    if role isa Shared
        rows = Union{Nothing,SampleRows}[k == 1 ? (1:0) : nothing for k in 1:nparts]       # the rows are not used
        return MonitoredVariable(key, dense, role, 0, rows, fill(something(subset, Int[]), nparts))
    end
    # the list of a monitor counts along the first dimension, which is the neurons unless they are the last one of a matrix
    if subset === nothing || (role isa PerNeuronColumn && ndims(value) > 1)
        return MonitoredVariable(key, dense, role, Int(p.N), Union{Nothing,SampleRows}[lists...], fill(something(subset, Int[]), nparts))
    end

    _check_subset(p, key, subset)
    places = [findall(i -> i in neurons, subset) for neurons in lists]
    listed = [Int[_local_index(neurons, i) for i in subset[k]] for (neurons, k) in zip(lists, places)]
    rows = Union{Nothing,SampleRows}[isempty(k) ? nothing : _as_rows(k) for k in places]
    return MonitoredVariable(key, dense, PerNeuron(), length(subset), rows, listed)
end

# Neurons that the monitor of `key` lists, `nothing` if it records all of them.
function _recorded_subset(p::AbstractPopulation, key::Symbol)
    subset = get(p.records[:indices], key, nothing)
    return subset === nothing || (isempty(subset) && key !== :fire) ? nothing : subset
end

# ---- what can be recorded ------------------------------------------------------------------------------------------------------

_refuse_monitor(p, key, why) = throw(ArgumentError("partition: the monitor of $key of the population $(p.name) is not supported: $why"))

_check_subset(p, key, subset) = foreach(subset) do i
    1 <= i <= p.N || _refuse_monitor(p, key, "it lists the neuron $i, which is not in 1:$(p.N)")
end

function _check_fire_monitor(p::AbstractPopulation)
    get(p.records[:meta][:mode], :fire, :legacy) === :dense ||
        _refuse_monitor(p, :fire, "its spikes are stored in the format of an earlier version")
    hasfield(typeof(p), :spikes) || _refuse_monitor(p, :fire, "it needs the field `spikes` (`owned_spike_index(N)`)")
    subset = _recorded_subset(p, :fire)
    subset === nothing || _check_subset(p, :fire, subset)
    return nothing
end

# Values that the recorder stores.
const Recordable = Union{Real,Vector{<:Real},Matrix{<:Real},Array{<:Real,3},Vector{<:Vector{<:Real}}}

"""
    _sample_role(p, key, value, layout) -> PerNeuron, PerNeuronColumn or Shared

Which dimension of the samples of the variable `key`, which now holds `value`, is the neurons; `Shared` if they are common to all neurons.
"""
function _sample_role(p::AbstractPopulation, key::Symbol, value, layout::PartitionLayout)
    role = _monitored_role(p, key, layout)
    role isa Scratch && _refuse_monitor(p, key, "the variable has no value per neuron nor a common one, it is a work array without a meaning between " *
                                                "two steps")
    role isa NeuronCount && _refuse_monitor(p, key, "it is a number of neurons, which in a partition is that of its slice")
    role isa Union{Rebuilt,FedSpikes} && _refuse_monitor(p, key, "it belongs to the implementation of the update, every partition has its own")
    role isa PerNeuronSlots && _refuse_monitor(p, key, "it holds several values per neuron in one vector")
    value isa Recordable && role isa Union{PerNeuronRole,Shared} ||
        _refuse_monitor(p, key, "the recorder does not store a value of type $(typeof(value))")

    # one number for all the neurons, or a quantity that is not stored
    role isa PerNeuronRole && value isa AbstractArray && !isempty(value) && return role
    return Shared()
end

# Role of the variable recorded as `key` in the layout of the population.
function _monitored_role(p::AbstractPopulation, key::Symbol, layout::PartitionLayout)
    variable = get(p.records[:meta][:var_map], key, nothing)
    if variable !== nothing
        struct_field, name = variable
        role = layout.roles[struct_field]
        # a role given to a `NamedTuple` holds for its entries
        inner = role isa Constant ? role.layout : role
        return inner isa PartitionLayout ? inner.roles[name] : inner
    end
    # a quantity that a model derives while it is recorded (`syn_curr_exc`) has one value per neuron
    return get(layout.roles, key, PerNeuron())
end

# ---- monitors of a slice -------------------------------------------------------------------------------------------------------

"""
    _mirror_monitors!(q, p, variables, k, r) -> FireLog or nothing

Set on `q`, the slice of the population `p` in partition `k` with the neurons `r`, the monitors of the recorded `variables` of `p`; returns the log of its
spikes if `p` records them.
"""
function _mirror_monitors!(q::AbstractPopulation, p::AbstractPopulation, variables, k::Int, r::NeuronList)
    for variable in variables
        (; key) = variable
        variable.rows[k] === nothing && continue         # a derived quantity (`syn_curr_exc`) is still stored, as in `p`
        # variable of a struct field, e.g. `g` of `synvars_d1`: recorded under a composed name, mapped to (field, variable)
        struct_field, name = get(p.records[:meta][:var_map], key, (:none, key))
        monitor!(q, [(name, variable.listed[k])]; variables = struct_field, sr = p.records[:sr][key])
    end

    :fire in get(p.records, :data, ()) || return nothing
    subset = _recorded_subset(p, :fire)
    return FireLog(r, subset === nothing ? nothing : RecordedSubset(subset, r))
end

# The recorded variables with their lists of neurons, in a copy that later changes of the monitors do not reach.
_monitor_settings(p::AbstractPopulation) =
    Dict{Symbol,Vector{Int}}(key => copy(get(p.records[:indices], key, Int[])) for key in get(p.records, :data, ()))
