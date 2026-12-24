#=
What the roles of a layout mean: the part of a field that belongs to a partition, and the whole field from its parts.

Inputs    completed layouts (`inference.jl`), the neurons and synapses of a partition (`Cut`) or of all of them (`Pieces`).
Outputs   `_slice_field` (part of a field), `_slice_struct` (part of a struct), `_gather_fields!` (parts written back into the original),
          `_rows` (view of the neurons of a partition in an array, also used by the records).

The neurons of a partition are an ascending list of indices of the whole population; nothing here needs them to be contiguous.
=#

# ---- slice ----------------------------------------------------------------------------------------------------------------------

"""
    Cut(N, neurons; synapses = Int[], nsynapses = 0)

Part of a component in one partition: `neurons` among `N`, and `synapses` among `nsynapses` for the storage of a synapse. `copies` maps
the objects already cut or copied to their result: two fields that hold the same object still share one in the slice.
"""
struct Cut{R<:AbstractVector{Int}}
    N::Int
    neurons::R
    synapses::Vector{Int}
    nsynapses::Int
    copies::IdDict{Any,Any}
end
Cut(N::Integer, neurons::AbstractVector{Int}; synapses = Int[], nsynapses = 0) =
    Cut(Int(N), neurons, synapses, Int(nsynapses), IdDict{Any,Any}())

_once(cut_object::F, x, cut::Cut) where {F} = get!(cut_object, cut.copies, x)

# Copy that no other partition can change.
_own_copy(x, cut::Cut) = Base.deepcopy_internal(x, cut.copies)
_own_copy(x::Module, cut::Cut) = x

const PerNeuronRole = Union{PerNeuron,PerNeuronColumn}

# View of the neurons `neurons` in an array with that role, whatever its number of dimensions.
_rows(::PerNeuron, x::AbstractArray{<:Any,n}, neurons) where {n} = view(x, neurons, ntuple(_ -> Colon(), Val(n - 1))...)
_rows(::PerNeuronColumn, x::AbstractArray{<:Any,n}, neurons) where {n} = view(x, ntuple(_ -> Colon(), Val(n - 1))..., neurons)
_neuron_dim(::PerNeuron, x) = size(x, 1)
_neuron_dim(::PerNeuronColumn, x) = size(x, ndims(x))

"""
    _slice_field(role, x, cut, what)

Part of the value `x` of a field with the role `role` that belongs to the partition of `cut`; `what` names the field in an error.
"""
_slice_field(::Shared, x, cut::Cut, what) = _own_copy(x, cut)
_slice_field(::PerPre, x, cut::Cut, what) = _own_copy(x, cut)
_slice_field(::NeuronCount, x::Integer, cut::Cut, what) = oftype(x, length(cut.neurons))
_slice_field(::Scratch, x::AbstractVector, cut::Cut, what) = similar(x, 0)
_slice_field(layout::PartitionLayout, x, cut::Cut, what) = _slice_struct(layout, x, cut, what)
_slice_field(role::Constant, x, cut::Cut, what) = _slice_struct(role.layout, x, cut, what)
_slice_field(role::FieldRole, x, cut::Cut, what) = _refuse_role(role, x, cut.N, what)

# Spikes of the last step. The regime of the update (`fed`) decides which numbers are drawn at the next step: it is state, as the flags.
function _slice_field(::FedSpikes, x::SpikeIndex, cut::Cut, what)
    part = fed_spike_index(length(cut.neurons))
    part.fed = x.fed
    x.fed || return part
    for i in view(x.idx, 1:x.n)
        i in cut.neurons || continue
        part.idx[part.n+=1] = _position_in(cut.neurons, i)
    end
    return part
end
_position_in(neurons::NeuronList, i) = _local_index(neurons, i)
_position_in(neurons::AbstractVector{Int}, i) = searchsortedfirst(neurons, i)

_slice_field(::PerNeuronRole, x::Union{Number,Nothing}, cut::Cut, what) = x                     # one value for all neurons
_slice_field(role::PerNeuronRole, x::NamedTuple, cut::Cut, what) =
    NamedTuple{keys(x)}(map(k -> _slice_field(role, x[k], cut, "$what.$k"), keys(x)))

function _slice_field(role::PerNeuronRole, x::AbstractArray, cut::Cut, what)
    # a copy of its rows would no longer be a part of the array that it shows
    _is_view(x) && throw(ArgumentError("partition: $what is a view of another array: not supported by the partition runner"))
    _neuron_dim(role, x) == cut.N && return _once(() -> _copy_rows(role, x, cut.neurons), x, cut)
    isempty(x) && return _own_copy(x, cut)                                                      # a quantity that is not stored
    return _refuse_role(role, x, cut.N, what)
end
function _copy_rows(role, x, neurons)
    part = copy(_rows(role, x, neurons))
    return isbitstype(eltype(part)) ? part : deepcopy(part)
end

# A table with a row map: the map is cut, so that the model still reads the coefficients of the table.
function _slice_field(role::PerNeuron, x::Indexed, cut::Cut, what)
    length(x.index) == cut.N || return _refuse_role(role, x, cut.N, what)
    return _indexed_unchecked(_own_copy(x.table, cut), _slice_field(role, x.index, cut, what))
end

# One row of a matrix with a column per neuron (a receptor buffer): the same row of the slice of that matrix.
function _slice_field(role::PerNeuronColumn, x::SubArray{<:Any,1,<:Matrix,<:Tuple{Int,Base.Slice}}, cut::Cut, what)
    length(x) == cut.N || return _refuse_role(role, x, cut.N, what)
    return view(_slice_field(role, parent(x), cut, what), first(parentindices(x)), :)
end

function _slice_field(role::PerNeuronSlots, x::AbstractVector, cut::Cut, what)
    length(x) % cut.N == 0 || return _refuse_role(role, x, cut.N, what)
    return vec(reshape(x, cut.N, :)[cut.neurons, :])
end

function _slice_field(role::Union{PerSynapse,PerSynapseOrCommon}, x::AbstractVector, cut::Cut, what)
    isempty(x) && return copy(x)                                                                # not stored
    role isa PerSynapseOrCommon && length(x) == 1 && return copy(x)
    length(x) == cut.nsynapses || (role isa PerSynapseOrCommon && (length(x), cut.nsynapses) == (2, 1)) || throw(ArgumentError(
        "partition: $what is declared $(_role_name(role)), but it has $(length(x)) entries for $(cut.nsynapses) synapses"))
    part = x[cut.synapses]
    # a single value would be read as the value of all the synapses: it is stored twice, the second entry belongs to no synapse
    role isa PerSynapseOrCommon && _mark_pair_delays!(part)
    return part
end

_role_name(role) = string(nameof(typeof(role)))
_refuse_role(role, x, N, what) = throw(ArgumentError(
    "partition: $what is declared $(_role_name(role)), which does not fit $(x isa AbstractArray ? "an array of size $(size(x))" :
    "a value of type $(typeof(x))") for N = $N neurons"))

"""
    _slice_struct(layout, x, cut, what)

Struct of the type of `x` with the slices of its fields; `x` itself if it is immutable and nothing in it depends on the neurons or can change.
"""
function _slice_struct(layout::PartitionLayout, x, cut::Cut, what::String)
    fields = _field_names(x)
    parts = map(f -> _slice_field(layout.roles[f], getfield(x, f), cut, "$what.$f"), fields)
    !ismutable(x) && all(k -> parts[k] === getfield(x, fields[k]), eachindex(fields)) && return x
    x isa NamedTuple && return NamedTuple{fields}(parts)
    try
        return typeof(x)(parts...)
    catch e
        e isa MethodError || rethrow()
        throw(ArgumentError("partition: $what: the type $(nameof(typeof(x))) cannot be built from its fields in order: it needs a constructor " *
                            "with one argument per field"))
    end
end

# ---- construction of a component -----------------------------------------------------------------------------------------------

# Keyword constructor of the type `T`, with the type parameters of `T` for those that it takes as keywords.
function _construct_with_keywords(T::DataType; kwargs...)
    constructor = Base.typename(T).wrapper
    typevars = [name => value for (name, value) in zip(_typevar_names(T), T.parameters) if hasmethod(constructor, Tuple{}, (name,))]
    return constructor(; typevars..., kwargs...)
end

# Names of the type parameters of a parametric type, in order.
function _typevar_names(T::DataType)
    names = Symbol[]
    U = Base.typename(T).wrapper
    while U isa UnionAll
        push!(names, U.var.name)
        U = U.body
    end
    return names
end

"""
    _slice_component(layout, x, cut, what; replaced...)

Component of the type of `x` with the slices of its fields, except those that its keyword constructor makes (`Rebuilt`, `Scratch`) and those
given in `replaced`.
"""
function _slice_component(layout::PartitionLayout, x, cut::Cut, what::String; replaced...)
    parts = Dict{Symbol,Any}()
    for (f, role) in pairs(layout.roles)
        (role isa Union{Rebuilt,Scratch} || haskey(replaced, f)) && continue
        parts[f] = _slice_field(role, getfield(x, f), cut, "$what.$f")
    end
    part = try
        _construct_with_keywords(typeof(x); parts..., replaced...)
    catch e
        e isa Union{MethodError,UndefKeywordError} || rethrow()
        throw(ArgumentError("partition: $what: the type $(nameof(typeof(x))) cannot be built from its fields: it needs a keyword " *
                            "constructor with a default for the identifier, the records and the spike list, as `@snn_kw` defines it " *
                            "($(first(split(sprint(showerror, e), '\n'))))"))
    end
    _check_slice(layout, x, part, cut, what; skipped = keys(replaced))
    return part
end

# ---- gather ---------------------------------------------------------------------------------------------------------------------

"""
    Pieces(N, neurons, synapses)

All the partitions of a component: `neurons[p]` are the neurons of partition `p` among `N`; `synapses` the slices of a synapse, from which
the order of its storage is known (empty for the other components), and `order` that of `_column_order`.
"""
struct Pieces{V<:AbstractVector,S<:AbstractVector}
    N::Int
    neurons::V
    synapses::S
    order::Union{Nothing,Vector{Int}}
end
Pieces(N::Integer, neurons) = Pieces(Int(N), neurons, SpikingSynapse[], nothing)
Pieces(N::Integer, neurons, synapses) = Pieces(Int(N), neurons, synapses, _column_order(synapses, neurons))

"""
    _gather_fields!(x, slices, layout, pieces)

Write the state held by the slices `slices` of `x` into `x`. Arrays are updated in place, so that other references to them see the new values.
"""
function _gather_fields!(x, slices, layout::PartitionLayout, pieces::Pieces)
    for (f, role) in pairs(layout.roles)
        _gather_field!(role, x, f, [getfield(slice, f) for slice in slices], pieces)
    end
    return nothing
end

_gather_field!(::FieldRole, owner, f, parts, pieces::Pieces) = nothing      # `NeuronCount`, `Rebuilt`, `Scratch`, `Constant`
_gather_field!(layout::PartitionLayout, owner, f, parts, pieces::Pieces) = _gather_fields!(getfield(owner, f), parts, layout, pieces)

# Equal in all partitions. Nothing is written if it has not changed: the value may be shared with another component.
function _gather_field!(::Union{Shared,PerPre}, owner, f, parts, pieces::Pieces)
    _restore_field!(owner, f, first(parts))
    return nothing
end

# Give the field `f` of `owner` the value `y`, which stays independent of it. A field of an immutable struct can only have changed if the update has put
# another struct in its place.
function _restore_field!(owner, f::Symbol, y)
    x = getfield(owner, f)
    _same_value(x, y) && return nothing
    if _is_updated_in_place(x, y)
        _restore_state!(x, y)
    elseif ismutable(owner) && !isconst(typeof(owner), f)
        setfield!(owner, f, deepcopy(y))
    else
        _refuse_replaced(typeof(owner), f)
    end
    return nothing
end

_refuse_replaced(T::Type, field::Symbol) = error(
    "partition: the update replaces a struct of the immutable type $(nameof(T)) by one with another value of `$field`: its state cannot be written into " *
    "the original. Make $(nameof(T)) mutable, or keep the value in an array of the struct")

# If one partition is in the regime without a list, so is the whole population: its flags `fire` are gathered as those of any other.
function _gather_field!(::FedSpikes, owner, f, parts, pieces::Pieces)
    spikes = getfield(owner, f)                          # shared with the connections of the population: changed in place
    spikes.fed = all(part -> part.fed, parts)
    spikes.valid, spikes.n = false, 0
    spikes.fed || return nothing

    fired = sort!(Int32[neurons[k] for (part, neurons) in zip(parts, pieces.neurons) for k in view(part.idx, 1:part.n)])
    copyto!(spikes.idx, fired)
    spikes.n = length(fired)
    return nothing
end

_gather_field!(role::Union{PerNeuronRole,PerNeuronSlots,PerSynapse,PerSynapseOrCommon,PerSynapseQueues}, owner, f, parts, pieces::Pieces) =
    _gather_array!(role, owner, f, getfield(owner, f), parts, pieces)

_gather_array!(role, owner, f, x, parts, pieces) = nothing                  # one value for all neurons
_gather_array!(::PerNeuronRole, owner, f, x::Indexed, parts, pieces) = nothing         # tables of parameters
_gather_array!(role::PerNeuronRole, owner, f, x::NamedTuple, parts, pieces) =
    foreach(k -> _gather_array!(role, x, k, x[k], [part[k] for part in parts], pieces), keys(x))
_gather_array!(role, owner, f, x::AbstractArray, parts, pieces) = _store!(owner, f, x, _merge_parts(role, parts, pieces))

# Rows are written directly into an array that has the size of the whole.
function _gather_array!(role::PerNeuronRole, owner, f, x::AbstractArray, parts, pieces)
    in_place = _is_stored(role, parts, pieces) && size(x) == _whole_size(role, parts, pieces)
    in_place ? _write_rows!(role, x, parts, pieces) : _store!(owner, f, x, _merge_parts(role, parts, pieces))
    return nothing
end

# A quantity that is not stored is an empty array without rows; no partition is empty.
_is_stored(role::PerNeuronRole, parts, pieces::Pieces) = _neuron_dim(role, first(parts)) == length(first(pieces.neurons))

# Size of the whole array.
function _whole_size(role::PerNeuronRole, parts, pieces::Pieces)
    part = first(parts)
    return role isa PerNeuron ? (pieces.N, size(part)[2:end]...) : (size(part)[1:end-1]..., pieces.N)
end

function _write_rows!(role, x, parts, pieces)
    for (part, neurons) in zip(parts, pieces.neurons)
        _rows(role, x, neurons) .= isbitstype(eltype(part)) ? part : deepcopy(part)
    end
    return x
end

"""
    _merge_parts(role, parts, pieces) -> array

Array of the whole component from those of its partitions. Arrays that are not stored are empty in all of them, and stay so.
"""
function _merge_parts(role::PerNeuronRole, parts, pieces::Pieces)
    _is_stored(role, parts, pieces) || return copy(first(parts))
    return _write_rows!(role, similar(first(parts), _whole_size(role, parts, pieces)), parts, pieces)
end

function _merge_parts(::PerNeuronSlots, parts, pieces::Pieces)
    all(isempty, parts) && return copy(first(parts))
    slots = [reshape(part, length(neurons), :) for (part, neurons) in zip(parts, pieces.neurons)]
    return vec(_merge_parts(PerNeuron(), slots, pieces))
end

_merge_parts(::PerSynapse, parts, pieces::Pieces) =
    all(isempty, parts) ? copy(first(parts)) : _merge_columns(pieces.synapses, parts, pieces.order)

# A single entry is the value of all the synapses; that of the only synapse of the whole is stored twice, as in a slice (see `_slice_field`).
function _merge_parts(::PerSynapseOrCommon, parts, pieces::Pieces)
    k = findfirst(part -> length(part) == 1, parts)
    return k === nothing ? _mark_pair_delays!(_merge_parts(PerSynapse(), parts, pieces)) : copy(parts[k])
end

_merge_parts(::Union{Shared,PerPre}, parts, pieces::Pieces) = first(parts)

# Replace the content of the array `x` of the field `f`; an array that cannot be resized is replaced in its owner.
_store!(owner, f, x::Vector, y) = (copyto!(resize!(x, length(y)), y); nothing)
function _store!(owner, f, x::AbstractArray, y)
    size(x) == size(y) ? copyto!(x, y) : setfield!(owner, f, y)
    return nothing
end

# ---- comparison -----------------------------------------------------------------------------------------------------------------

"""
    _same_value(x, y) -> Bool

Whether `x` and `y` have the same type and content, at any depth. `NaN` equals `NaN`.
"""
_same_value(x, y) = _same_value(x, y, IdDict{Any,Any}())

function _same_value(x, y, seen)
    x === y && return true
    typeof(x) === typeof(y) || return false
    x isa Union{Number,AbstractString,Symbol,Type,Module} && return isequal(x, y)
    if ismutable(x)                                  # references may be cyclic
        haskey(seen, x) && return true
        seen[x] = y
    end
    return _same_content(x, y, seen)
end

# The copy of a view may show an array that was cut into partitions: its elements are not read.
_same_content(x::AbstractArray, y::AbstractArray, seen) = size(x) == size(y) && (!_is_view(x) || size(parent(x)) == size(parent(y))) &&
    (isbitstype(eltype(x)) ? isequal(x, y) : all(k -> _same_element(x, y, k, seen), eachindex(x)))
_same_element(x, y, k, seen) = isassigned(x, k) == isassigned(y, k) && (!isassigned(x, k) || _same_value(x[k], y[k], seen))
_same_content(x::AbstractDict, y::AbstractDict, seen) = length(x) == length(y) && all(k -> haskey(y, k) && _same_value(x[k], y[k], seen), keys(x))
_same_content(x, y, seen) = all(1:nfields(x)) do k
    isdefined(x, k) == isdefined(y, k) && (!isdefined(x, k) || _same_value(getfield(x, k), getfield(y, k), seen))
end
