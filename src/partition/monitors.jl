#=
Monitors of the populations, connections and stimuli, split among the partitions: which of them records which rows of a sample.

Inputs    the monitors of an original component (`monitor!`), its layout, and the neurons and synapses of the partitions (`SampleOwners`).
Outputs   `MonitoredVariable` (one per recorded variable except `:fire`), `_monitored_variables`, `_mirror_monitors!` (monitors of a slice),
          `_monitor_settings` (to find monitors that were changed after the call of `partition`).

A sample is what the serial recorder stores for one time. If the variable has values per neuron, every partition records the rows of its own neurons, among
those that the monitor lists; one with a value per synapse records the rows of its own synapses, at their places in the storage of the whole synapse. A value
common to all neurons, or one that every partition holds whole (a trace per presynaptic neuron), is recorded by the first partition. The recorder itself is
that of the serial simulation: only the monitors of the slices and the arrays they write to differ. The connections and stimuli are in `component_monitors.jl`.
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

Base.in(i::Integer, x::RowList) = insorted(i, x.rows)
_local_index(r::RowList, i::Integer) = searchsortedfirst(r.rows, i)

const SampleRows = Union{UnitRange{Int},ScatteredNeurons,RowList}

"""
    SampleOwners(N, neurons, nsynapses, synapses)

Who records the rows of a sample of one component: `neurons[p]` are the neurons of partition `p` among the `N` of the postsynaptic population, and
`synapses[p]` its synapses among the `nsynapses` stored by the component (empty for a component without synapses). `moving`: the synapses change places
in the storage during a run (turnover), so that a value per synapse has no fixed rows.
"""
struct SampleOwners
    N::Int
    neurons::Vector{NeuronList}
    nsynapses::Int
    synapses::Vector{RowList}
    moving::Bool
end
SampleOwners(N::Integer, neurons) = SampleOwners(Int(N), neurons, 0, RowList[], false)

# `rows` (ascending) as a range if they are contiguous; `nothing` if there are none.
_as_rows(rows::Vector{Int}) = isempty(rows) ? nothing : last(rows) - first(rows) + 1 == length(rows) ? (first(rows):last(rows)) : RowList(rows)

# ---- description of a monitor --------------------------------------------------------------------------------------------------

"""
    MonitoredVariable

Variable `key` recorded in a component. `dense`: its samples are the columns of an array of `Float32`; otherwise they are the elements of a vector. `role`
tells which dimension of a sample is the neurons (or the synapses: `PerNeuron` then means the first dimension), that the value is common to them (`Shared`), or
that it is the number of neurons (`NeuronCount`, of the whole population: the partitions hold that of their slice), and `count` the size of this dimension.
`rows[p]` are the rows of a sample that partition `p` records, and `listed[p]` the list of its monitor, in the numbers of the slice (empty: all);
`rows[p]` is `nothing` if the partition records nothing.
"""
struct MonitoredVariable
    key::Symbol
    dense::Bool
    role::Union{PerNeuron,PerNeuronColumn,Shared,NeuronCount}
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
    return _monitored_variables(p, key -> _monitored_role(p, key, layout), SampleOwners(p.N, lists))
end

"""
    _monitored_variables(obj, role_of, owners) -> Vector{MonitoredVariable}

Recorded variables of any component `obj` except `:fire`; `role_of(key)` is the role of the variable `key` in its layout.
"""
function _monitored_variables(obj, role_of, owners::SampleOwners)
    haskey(obj.records, :data) || return MonitoredVariable[]
    return MonitoredVariable[_monitored_variable(obj, key, role_of(key), owners) for key in obj.records[:data] if key !== :fire]
end

function _monitored_variable(obj, key::Symbol, declared, owners::SampleOwners)
    dense = get(obj.records[:meta][:mode], key, :legacy) === :dense
    value = get_model_field(obj, key, obj.records[:meta][:var_map], Time())
    role = _sample_role(obj, key, value, declared, owners)
    subset = _recorded_subset(obj, key)
    nparts = length(owners.neurons)

    if role isa Union{Shared,NeuronCount}
        rows = Union{Nothing,SampleRows}[k == 1 ? (1:0) : nothing for k in 1:nparts]       # the rows are not used
        return MonitoredVariable(key, dense, role, 0, rows, fill(something(subset, Int[]), nparts))
    end

    # the list of a monitor counts along the first dimension, which is the neurons unless they are the last one of a matrix
    lists, count = role isa PerSynapse ? (owners.synapses, owners.nsynapses) : (owners.neurons, owners.N)
    sample_role = role isa PerSynapse ? PerNeuron() : role
    if subset === nothing || (role isa PerNeuronColumn && ndims(value) > 1)
        rows = Union{Nothing,SampleRows}[_as_rows(collect(Int, list)) for list in lists]
        any(!isnothing, rows) || _refuse_monitor(obj, key, "the component has no synapse")
        return MonitoredVariable(key, dense, sample_role, count, rows, fill(something(subset, Int[]), nparts))
    end

    _check_subset(obj, key, subset, count, role isa PerSynapse ? "synapse" : "neuron")
    places = [findall(i -> i in list, subset) for list in lists]
    listed = [Int[_local_index(list, i) for i in subset[k]] for (list, k) in zip(lists, places)]
    rows = Union{Nothing,SampleRows}[_as_rows(k) for k in places]
    return MonitoredVariable(key, dense, sample_role, length(subset), rows, listed)
end

# Neurons that the monitor of `key` lists, `nothing` if it records all of them.
function _recorded_subset(p, key::Symbol)
    subset = get(p.records[:indices], key, nothing)
    return subset === nothing || (isempty(subset) && key !== :fire) ? nothing : subset
end

# ---- what can be recorded ------------------------------------------------------------------------------------------------------

_refuse_monitor(p, key, why) = throw(ArgumentError("partition: the monitor of $key of $(_owner_description(p)) is not supported: $why"))
_owner_description(p::AbstractPopulation) = "the population $(p.name)"
_owner_description(c::AbstractConnection) = "the connection $(_owner_name(c))"
_owner_description(s::AbstractStimulus) = "the stimulus $(_owner_name(s))"

_check_subset(p, key, subset, count = p.N, unit = "neuron") = foreach(subset) do i
    1 <= i <= count || _refuse_monitor(p, key, "it lists the $unit $i, which is not in 1:$count")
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
    _sample_role(obj, key, value, role, owners) -> PerNeuron, PerNeuronColumn, PerSynapse, Shared or NeuronCount

Which dimension of the samples of the variable `key`, which now holds `value` and has the role `role` in the layout, is the neurons or the synapses;
`Shared` if the value is common to them, or held whole by every partition.
"""
function _sample_role(p, key::Symbol, value, role, owners::SampleOwners = SampleOwners(0, NeuronList[]))
    role isa Scratch && _refuse_monitor(p, key, "the variable has no value per neuron nor a common one, it is a work array without a meaning between " *
                                                "two steps")
    role isa Union{Rebuilt,FedSpikes} && _refuse_monitor(p, key, "it belongs to the implementation of the update, every partition has its own")
    role isa PerNeuronSlots && _refuse_monitor(p, key, "it holds several values per neuron in one vector")
    role isa PerSynapseQueues && _refuse_monitor(p, key, "it holds the synapses in flight, by their place in the slice of a partition")
    role isa Union{PerNeuronRole,PerSynapse,PerSynapseOrCommon,PerPre,Shared,NeuronCount} && value isa Recordable ||
        _refuse_monitor(p, key, "the recorder does not store a value of type $(typeof(value))")
    role isa NeuronCount && return role

    # one value per synapse, at its place in the storage of the whole synapse
    if role isa Union{PerSynapse,PerSynapseOrCommon}
        value isa AbstractArray && !isempty(value) && !(role isa PerSynapseOrCommon && length(value) == 1) || return Shared()
        owners.moving && _refuse_monitor(p, key, "its synapses are moved by a turnover rule, so that the place of a synapse in the storage of the whole synapse " *
                                                 "changes during the run")
        return PerSynapse()
    end

    # one number for all the neurons, a quantity that is not stored, or an array that every partition holds whole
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
    _mirror_variables!(q, p, variables, k)
    :fire in get(p.records, :data, ()) || return nothing
    subset = _recorded_subset(p, :fire)
    return FireLog(r, subset === nothing ? nothing : RecordedSubset(subset, r))
end

# The monitors of the variables of any component `p` (population, connection or stimulus) on its form `q` in partition `k`.
function _mirror_variables!(q, p, variables, k::Int)
    for variable in variables
        (; key) = variable
        variable.rows[k] === nothing && continue         # a derived quantity (`syn_curr_exc`) is still stored, as in `p`
        # variable of a struct field, e.g. `g` of `synvars_d1`: recorded under a composed name, mapped to (field, variable)
        struct_field, name = get(p.records[:meta][:var_map], key, (:none, key))
        monitor!(_recorder_of(q, key), [(name, variable.listed[k])]; variables = struct_field, sr = p.records[:sr][key])
    end
    return nothing
end

# The object of a partition that holds the record of `key`: the component itself, except for the weights of a rate connection that learns.
_recorder_of(q, key::Symbol) = q

# The recorded variables with their lists of neurons, in a copy that later changes of the monitors do not reach.
_monitor_settings(p) =
    Dict{Symbol,Vector{Int}}(key => copy(get(p.records[:indices], key, Int[])) for key in get(p.records, :data, ()))
