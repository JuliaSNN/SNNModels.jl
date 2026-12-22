#=
Populations that draw random numbers, in a partition.

The declared draws (`partition_layout`) and the keyword `streams` of `partition` decide how the slice of a population is advanced:

| draws | `streams = :replay` | `streams = :independent` |
|---|---|---|
| `PrivateDraws` | replica | its own update, on a private stream |
| `CommonDraws` | replica | replica |

A replica is a copy of the whole population. Every partition updates its own one with the function of the serial simulation, on the common stream of the
model, at the place of the population in the serial order of the draws: after the stimuli, and after the populations that come before it. It then copies
the state of its neurons into the slice, which is recorded, posted, and gathered as any other. The replicas of all partitions are equal at every step.

Inputs    the original population with its completed layout, the neurons of a partition, and its random streams.
Outputs   `Replica`, `_needs_replica`, `_check_random_population`, `_random_updates` (construction), `_step_random_population!` (a step).
=#

# ---- which populations ----------------------------------------------------------------------------------------------------------

_needs_replica(layout::PartitionLayout, streams::Symbol) =
    layout.draws isa CommonDraws || (layout.draws isa PrivateDraws && streams === :replay)

"""
    _check_random_population(p, layout, inputs, streams)

Throw an `ArgumentError` naming the population `p` if its random numbers cannot be drawn in partitions. `inputs`: names of the synapses and stimuli that
end on it.
"""
function _check_random_population(p::AbstractPopulation, layout::PartitionLayout, inputs, streams::Symbol)
    layout.draws isa Union{PrivateDraws,CommonDraws} || return nothing
    refuse(why) = throw(ArgumentError("partition: $(_describe(p)) ($(nameof(typeof(p)))) draws random numbers $why"))

    if _needs_replica(layout, streams)
        remedy = layout.draws isa PrivateDraws ? "; use streams = :independent" : ""
        isempty(inputs) || refuse(
            "and receives the input of $(join(inputs, ", ")): not supported with streams = :$streams, where every partition updates the whole " *
            "population but has the input of its own neurons only$remedy")
    elseif _holds_generator(p)
        # every partition would start from the same state of the generator
        refuse("from a generator that it holds: neurons of different partitions would receive the same numbers with streams = :independent; use " *
               "streams = :replay, or draw from the default generator")
    end
    return nothing
end

# Names of the synapses and stimuli that end on the population `p`.
_inputs_of(p::AbstractPopulation, conns, stims) =
    String[_owner_name(x) for x in Iterators.flatten((Iterators.filter(_is_transmitting, conns), stims)) if x.targets[:post] == p.id]

# ---- copy of the state of some neurons -----------------------------------------------------------------------------------------
# The fields to copy are known when the replica is built. Their names are type parameters, so that a step compiles to typed copies.

"""
    FieldCopy{f}(role)

Copy of the field `f` of a struct for the neurons of a partition; `role` is its role, or a tuple of `FieldCopy` if the field holds a struct.
"""
struct FieldCopy{f,RT}
    role::RT
end
FieldCopy{f}(role::RT) where {f,RT} = FieldCopy{f,RT}(role)

# Fields of `x` that an update may change, also in a parameter whose type is of the user. The flags `fire` are written with the spike list, where there is one.
function _changing_fields(layout::PartitionLayout, x)
    has_list = any(role -> role isa FedSpikes, values(layout.roles))
    copies = Any[]
    for (f, role) in pairs(layout.roles)
        value = getfield(x, f)
        (f === :name || (has_list && f === :fire) || _cannot_change(x, f, value)) && continue
        if role isa PartitionLayout
            inside = _changing_fields(role, value)
            isempty(inside) || push!(copies, FieldCopy{f}(inside))
        elseif role isa Union{PerNeuronRole,PerNeuronSlots,Shared,FedSpikes}
            push!(copies, FieldCopy{f}(role))
        end
    end
    return Tuple(copies)
end

# A parameter of the library, or a number in an immutable struct.
_cannot_change(owner, field::Symbol, value) = _is_library_parameter(value) ||
    ((!ismutable(owner) || isconst(typeof(owner), field)) && (isbits(value) || value isa AbstractString))

# Copy into `dest`, which holds the neurons `neurons`, their state in `src`, which holds the whole population.
_copy_fields!(::Tuple{}, dest, src, neurons) = nothing
function _copy_fields!(copies::Tuple, dest, src, neurons)
    _copy_field!(first(copies), dest, src, neurons)
    return _copy_fields!(Base.tail(copies), dest, src, neurons)
end

_copy_field!(copy::FieldCopy{f,<:Tuple}, dest, src, neurons) where {f} =
    _copy_fields!(copy.role, getfield(dest, f), getfield(src, f), neurons)
_copy_field!(::FieldCopy{f,FedSpikes}, dest, src, neurons) where {f} =
    _copy_spikes!(dest.fire, getfield(dest, f), src.fire, getfield(src, f), neurons)
_copy_field!(copy::FieldCopy{f,<:FieldRole}, dest, src, neurons) where {f} =
    _copy_value!(copy.role, dest, Val(f), getfield(dest, f), getfield(src, f), neurons)

function _copy_value!(role::PerNeuronRole, owner, ::Val{f}, y::AbstractArray, x::AbstractArray, neurons) where {f}
    # an array that is not stored has no neurons
    isempty(x) && return _copy_value!(Shared(), owner, Val(f), y, x, neurons)
    part = _rows(role, x, neurons)
    values = isbitstype(eltype(x)) ? part : deepcopy(part)
    size(y) == size(part) ? (y .= values) : _replace_array!(owner, Val(f), y, copy(values))
    return nothing
end

_copy_value!(role::PerNeuronRole, owner, ::Val, y::NamedTuple, x::NamedTuple, neurons) =
    foreach((yk, xk) -> _copy_value!(role, nothing, Val(:entry), yk, xk, neurons), values(y), values(x))

function _copy_value!(::PerNeuronSlots, owner, ::Val, y::AbstractVector, x::AbstractVector, neurons)
    n = length(neurons)
    nslots = length(y) ÷ n
    N = length(x) ÷ max(nslots, 1)
    for slot in 1:nslots
        view(y, (1:n) .+ (slot - 1) * n) .= view(view(x, (1:N) .+ (slot - 1) * N), neurons)
    end
    return nothing
end

# A value common to all neurons.
_copy_value!(role, owner, ::Val{f}, y, x, neurons) where {f} = _copy_common!(owner, Val(f), y, x)

_copy_common!(owner, ::Val{f}, y, x) where {f} = _restore_field!(owner, f, x)
_copy_common!(owner, ::Val{f}, y::T, x::T) where {f,T} =
    isbitstype(T) ? (y === x || _set_field!(owner, Val(f), x); nothing) : _restore_field!(owner, f, x)
_copy_common!(owner, ::Val{f}, y::Array{T,n}, x::Array{T,n}) where {f,T<:Number,n} =
    size(y) == size(x) ? (copyto!(y, x); nothing) : _replace_array!(owner, Val(f), y, copy(x))

# The update has given an array another size, or has put another one in its place.
_replace_array!(owner, ::Val, y::Vector, x::Vector) = (copyto!(resize!(y, length(x)), x); nothing)
_replace_array!(owner, ::Val{f}, y, x) where {f} = (_set_field!(owner, Val(f), x); nothing)

# The fields of an immutable struct change only if the update puts another struct in its place: an error. The test is made by the compiler: an immutable owner
# is not copied for a call that never comes.
_set_field!(owner, ::Val{f}, x) where {f} =
    ismutabletype(typeof(owner)) && !isconst(typeof(owner), f) ? (setfield!(owner, f, x); nothing) : _refuse_replaced(typeof(owner), f)

# Flags and list of the spikes of a step. With a list, only the flags of the neurons that fire now or fired before are written.
function _copy_spikes!(fire, spikes::SpikeIndex, whole_fire, whole::SpikeIndex, neurons)
    if !whole.fed
        fire .= view(whole_fire, neurons)
        spikes.fed = spikes.valid = false
        spikes.n = 0
        return nothing
    end
    _pop_sparse_start!(fire, spikes)
    @inbounds for q in 1:whole.n
        i = whole.idx[q]
        i in neurons && _pop_fire!(fire, spikes, _local_index(neurons, i))
    end
    return nothing
end

# ---- construction ---------------------------------------------------------------------------------------------------------------

"""
    Replica

Copy `population` of a whole population in one partition, whose neurons are `neurons`. `param` is its parameter, read once per run
(`_read_parameters!`); `copies` are the fields that a step copies into the slice, a tuple of `FieldCopy`.

The fields have abstract types on purpose: each holds a reference that a step passes on to a function compiled for its content. An immutable population
or list stored in a field of its own type would be copied to the heap at every step.
"""
mutable struct Replica
    const population::AbstractPopulation
    param::Any
    const neurons::Any
    const copies::Any
end

function _replica(p::AbstractPopulation, layout::PartitionLayout, neurons::NeuronList)
    whole = _slice_population(p, 1:Int(p.N), layout)
    return Replica(whole, getfield(whole, :param), neurons, _changing_fields(layout, whole))
end

# How the random numbers of a population are drawn in a partition: not at all, on a private stream, or in a replica.
const RandomUpdate = Union{Nothing,Random.Xoshiro,Replica}

"""
    _random_updates(pops, layouts, neurons, common, streams) -> Vector{RandomUpdate}

One entry per population of `pops`, of which the partition owns the neurons `neurons`; empty if none draws random numbers. The private streams are copies of
`common`, to be seeded.
"""
function _random_updates(pops, layouts, neurons, common::Random.Xoshiro, streams::Symbol)
    updates = RandomUpdate[
        _needs_replica(layout, streams) ? _replica(p, layout, r) : layout.draws isa PrivateDraws ? copy(common) : nothing
        for (p, layout, r) in zip(pops, layouts, neurons)]
    return all(isnothing, updates) ? RandomUpdate[] : updates
end

# ---- a step ---------------------------------------------------------------------------------------------------------------------
# The update of a population draws from the task-local stream: the stream it must use is installed around it, for the populations that draw only.

# `p` keeps its abstract type, as the fields of the replica: see `Replica`.
function _step_random_population!(replica::Replica, @nospecialize(p), param, common::Random.Xoshiro, dtr, T, plastic::Bool)
    copy!(Random.default_rng(), common)
    _step_population!(replica.population, replica.param, dtr, T, plastic)
    copy!(common, Random.default_rng())
    _copy_fields!(replica.copies, p, replica.population, replica.neurons)
    return nothing
end

function _step_random_population!(private::Random.Xoshiro, p, param, common::Random.Xoshiro, dtr, T, plastic::Bool)
    copy!(Random.default_rng(), private)
    _step_population!(p, param, dtr, T, plastic)
    copy!(private, Random.default_rng())
    return nothing
end
