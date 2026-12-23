#=
Objects that two components of a model have in common.

Purpose   in the serial simulation a vector, dictionary or mutable struct held by two components is one object: what one of them writes, the other one
          reads. In a partition each component has its own part or copy. A common object is therefore refused if a run may change it.
Inputs    the components of a model with their completed layouts, and the clock.
Outputs   `_check_shared_objects`, which throws an `ArgumentError` naming both components and their fields.

What a run may change is read from the roles: the state of the populations, connections and stimuli, and the parameters of a user, whose updates are not
known here. The parameters and synaptic models of the library are changed by no run and may be common to any number of components.
Not looked at: the references that wire a network (`Rebuilt` fields: the vectors of the populations in a synapse, the synapses in a normalisation), which
are checked in `targets.jl`; the parameters that several stimuli share, which their copies share too (`_copy_parameters`).
=#

"""
    HeldObject(object, field, changes)

Mutable object at the place `field` of a component; `changes`: whether a run may change it.
"""
struct HeldObject
    object::Any
    field::String
    changes::Bool
end

# ---- objects held by a value ---------------------------------------------------------------------------------------------------

# Collect the mutable objects in `x`, at any depth. The test of `_contains` never holds, so that it visits all of them.
function _hold!(held::Vector{HeldObject}, x, field::String, changes::Bool)
    _contains(x) do object
        ismutable(object) && !(object isa Sizeless) && push!(held, HeldObject(_memory(object), field, changes))
        return false
    end
    return held
end

# Two arrays may be views of one memory (`reshape`, `vec`): an array is known by the address of its memory. All empty arrays have the same one.
_memory(x) = x
_memory(x::Array) = isempty(x) ? x : first(Base.dataids(x))

# ---- objects held by a component, by the roles of its fields ------------------------------------------------------------------

_hold!(held, ::Rebuilt, x, field::String) = held
_hold!(held, role::Constant, x, field::String) = _hold!(held, x, field, false)
_hold!(held, role::FieldRole, x, field::String) = _hold!(held, x, field, !_is_library_parameter(x))
function _hold!(held, layout::PartitionLayout, x, field::String)
    _is_library_parameter(x) && return _hold!(held, x, field, false)
    ismutable(x) && push!(held, HeldObject(x, field, true))
    for (f, role) in pairs(layout.roles)
        _hold!(held, role, getfield(x, f), isempty(field) ? String(f) : "$field.$f")
    end
    return held
end

# A parameter whose type is of the library: no run changes it, whatever its content. That of the delays holds the spikes in flight.
_is_library_parameter(x) = x isa ParameterLike && _is_library_type(x)
_is_library_parameter(::SpikingSynapseDelayParameter) = false

_held_by(p::AbstractPopulation, layout::PartitionLayout, conns) = _hold!(HeldObject[], layout, p, "")

# The weights change with a long-term rule, or with a rule that acts on the synapse.
function _held_by(c::AbstractConnection, layout::PartitionLayout, conns)
    held = _hold!(HeldObject[], layout, c, "")
    _is_transmitting(c) && !_learns(c) && !any(x -> !_is_transmitting(x) && c.id in get(x.targets, :synapses, ()), conns) || return held
    return [x.field == "W" ? HeldObject(x.object, x.field, false) : x for x in held]
end

# Whether `c` has a rule that changes its weights.
_learns(c::SpikingSynapse) = !(c.LTPParam isa NoLTP)
_learns(::RateSynapse) = true
_learns(::Union{SpikeRateSynapse,RateSpikeSynapse}) = false

# State of a stimulus, without the vector that it writes, which belongs to a population.
const _STIMULUS_STATE = (:fire, :spikes, :spiking, :next_spike, :next_index, :last_call, :randcache, :r, :noise, :randcache_β)
function _held_by(s::AbstractStimulus)
    held = HeldObject[]
    ismutable(s) && push!(held, HeldObject(s, "", true))
    foreach(f -> hasfield(typeof(s), f) && _hold!(held, getfield(s, f), String(f), true), _STIMULUS_STATE)
    hasfield(typeof(s), :W) && _hold!(held, s.W, "W", false)
    return held
end

# A rate function may write in the variables of its stimulus.
_changes_in_a_run(param) = !_is_library_type(param) || param isa PoissonVariable

# ---- check ---------------------------------------------------------------------------------------------------------------------

"""
    _check_shared_objects(pops, layouts, conns, conn_layouts, stims, time)

Throw an `ArgumentError` if an object that a run may change is held by two components.
"""
function _check_shared_objects(pops, layouts, conns, conn_layouts, stims, time::Time)
    parameters = HeldObject[]
    foreach(s -> _hold!(parameters, s.param, "the parameter of the stimulus $(s.name)", _changes_in_a_run(s.param)), stims)
    components = Pair{String,Vector{HeldObject}}[
        [_describe(p) => _held_by(p, layout, conns) for (p, layout) in zip(pops, layouts)]...,
        ["connection $(_owner_name(c))" => _held_by(c, layout, conns) for (c, layout) in zip(conns, conn_layouts)]...,
        ["stimulus $(s.name)" => _held_by(s) for s in stims]...,
        "stimuli" => parameters,                             # one entry: they may share their parameters
        "clock" => [HeldObject(x, "", true) for x in (time, _memory(time.t), _memory(time.tt))]]

    # object => component that may change it, and the field
    owners = IdDict{Any,Tuple{Int,String}}()
    for (k, (_, held)) in enumerate(components), x in held
        x.changes || continue
        owner, field = get!(owners, x.object, (k, x.field))
        owner == k || _refuse_shared_object(components, owner, field, k, x.field)
    end
    # the others that hold it, without changing it
    for (k, (_, held)) in enumerate(components), x in held
        owner, field = get(owners, x.object, (k, x.field))
        owner == k || _refuse_shared_object(components, owner, field, k, x.field)
    end
    return nothing
end

function _refuse_shared_object(components, owner::Int, field::String, other::Int, other_field::String)
    function place(k, f)
        component = first(components[k])
        component == "stimuli" && return f                    # the name of the stimulus is in `f`
        return isempty(f) ? "the $component" : "the field `$f` of the $component"
    end
    "stimuli" in (first(components[owner]), first(components[other])) && throw(ArgumentError(
        "partition: a stimulus parameter refers to the state of the network: $(place(other, other_field)) and $(place(owner, field)) hold the same " *
        "object, which a run may change. Every partition holds a different part or a copy of it: not supported, give each its own copy"))
    throw(ArgumentError(
        "partition: $(place(owner, field)) and $(place(other, other_field)) hold the same object, which a run may change: in a partition each has its " *
        "own part or copy, and would no longer see what the other one writes. Give each its own copy (`copy`, `deepcopy`). A population type of yours can " *
        "also declare the field of a parameter that no update changes `SNNModels.Constant()` in its `partition_layout`"))
end
