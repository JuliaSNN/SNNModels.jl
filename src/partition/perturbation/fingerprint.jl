#=
Whether a function has changed some components, without a copy of them.

Inputs    populations, connections and stimuli.
Outputs   `Fingerprint`, `_remember!` (before a call), `_has_changed` (after it).

Until the first change this runs twice per step, so that it reads little: of a long array the first entry, the last one, and entries at equal distances,
which start at another place in every call. A change of all the entries, or of `_ENTRY_DISTANCE` neighbours, is seen at once; one of a few entries that is repeated
at every step is seen within `_ENTRY_DISTANCE` steps. The entries are compared by a sum over their bits, each with a factor of its own.

The fields of the mutable structs are compared by identity, so that a number or an object put in the place of another one is seen too. Arrays and structs
are grouped by their type: there is one dynamic call per type, and the loops over the objects of a type are compiled for it.

The records, the identifiers, the tables that derive from the connectivity and the lists of the spikes are not looked at.
=#

const _NOT_FINGERPRINTED = (:records, :targets, :id, :name, :chunkptr, :groups, :colptr, :rowptr, :J, :index, :spikes, :pre_spikes, :post_spikes, :inbox)

# Distance of the entries read of an array longer than `_READ_WHOLE`. A prime number: in a matrix of receptors x neurons the entries fall on all the rows in turn.
const _ENTRY_DISTANCE = 47
const _READ_WHOLE = 128

# Entries read at most of an array of a connection or a stimulus (synapses, presynaptic neurons), besides the first and the last one. Each is another line of
# memory, which the step may not have left in the cache.
const _SAMPLED_ENTRIES = 16

# Arrays of one type, for each the distance of the entries that are read, and the sum over these entries before the call.
mutable struct ArrayGroup{A<:Array}
    const arrays::Vector{A}
    const distances::Vector{Int}
    before::UInt64
end

# Mutable structs of one type, and the values that their fields `names` had before the call.
struct FieldGroup{names,X,V<:NamedTuple{names}}
    owners::Vector{X}
    before::Vector{V}
end

mutable struct Fingerprint
    const components::Vector{Any}
    const sampled::Bool                                  # read a part of the long arrays
    const arrays::Vector{Tuple{Any,Int}}                 # array and distance of the entries that are read
    const dictionaries::Vector{Any}
    const array_groups::Vector{ArrayGroup}
    const field_groups::Vector{FieldGroup}
    dictionaries_before::UInt64
    start::Int                                           # first entry that is read of the long arrays, 1 to `_ENTRY_DISTANCE`
end

function Fingerprint(components; sampled = true)
    print = Fingerprint(collect(Any, components), sampled, Tuple{Any,Int}[], Any[], ArrayGroup[], FieldGroup[], UInt64(0), 1)
    return _find_contents!(print)
end

# ---- what the components hold ---------------------------------------------------------------------------------------------------

function _find_contents!(print::Fingerprint)
    foreach(empty!, (print.arrays, print.dictionaries, print.array_groups, print.field_groups))
    seen = Base.IdSet{Any}()
    for x in print.components
        _find_contents!(print, x, x isa AbstractPopulation, seen)
    end

    for A in unique(typeof(x) for (x, _) in print.arrays)
        members = filter(((x, _),) -> x isa A, print.arrays)
        push!(print.array_groups, ArrayGroup{A}(first.(members), last.(members), UInt64(0)))
    end
    # the mutable structs that were met, by their type and by the fields that they have
    owners = filter(x -> ismutable(x) && !(x isa Union{Array,AbstractDict}), collect(Any, seen))
    for (X, names) in unique((typeof(x), _compared_fields(x)) for x in owners)
        isempty(names) || push!(print.field_groups, _field_group(X, names, filter(x -> x isa X && _compared_fields(x) == names, owners)))
    end
    return print
end

_compared_fields(x) = Tuple(f for f in fieldnames(typeof(x)) if isdefined(x, f) && !(f in _NOT_FINGERPRINTED))

function _field_group(::Type{X}, names, owners) where {X}
    V = NamedTuple{names,Tuple{(fieldtype(X, f) for f in names)...}}
    return FieldGroup{names,X,V}(owners, V[_fields(x, V) for x in owners])
end

_find_contents!(print::Fingerprint, ::Union{Sizeless,Function,Tuple{}}, in_population::Bool, seen) = nothing
function _find_contents!(print::Fingerprint, x, in_population::Bool, seen)
    if ismutable(x)
        x in seen && return nothing
        push!(seen, x)
    end
    for k in 1:nfields(x)
        isdefined(x, k) && !(fieldname(typeof(x), k) in _NOT_FINGERPRINTED) || continue
        _find_contents!(print, getfield(x, k), in_population, seen)
    end
    return nothing
end

function _find_contents!(print::Fingerprint, x::AbstractArray, in_population::Bool, seen)
    _is_view(x) && return _find_contents!(print, parent(x), in_population, seen)
    x isa Array || return _find_fields!(print, x, in_population, seen)
    x in seen && return nothing
    push!(seen, x)

    # an array of arrays is compared by its length; its elements are compared as the other contents
    push!(print.arrays, (x, print.sampled ? _distance(length(x), in_population) : 1))
    isbitstype(eltype(x)) || foreach(k -> isassigned(x, k) && _find_contents!(print, x[k], in_population, seen), eachindex(x))
    return nothing
end

_distance(n::Int, in_population::Bool) = n <= _READ_WHOLE ? 1 : in_population ? _ENTRY_DISTANCE : max(_ENTRY_DISTANCE, n ÷ _SAMPLED_ENTRIES)

# An array type that wraps others, e.g. a table with a row map; a range has no array inside.
_find_fields!(print, x, in_population, seen) = foreach(k -> _find_contents!(print, getfield(x, k), in_population, seen), 1:nfields(x))

function _find_contents!(print::Fingerprint, x::AbstractDict, in_population::Bool, seen)
    x in seen && return nothing
    push!(seen, x)
    push!(print.dictionaries, x)
    return nothing
end

# ---- comparison -----------------------------------------------------------------------------------------------------------------

"""
    _remember!(print::Fingerprint)

Take the state of the components, with which `_has_changed(print)` compares.
"""
function _remember!(print::Fingerprint)
    # the update of a population may have put another array in one of its fields since the last call
    is_same = true
    for group in print.field_groups
        is_same &= _remember_fields!(group)::Bool
    end
    is_same || _find_contents!(print)

    print.start = mod1(print.start + 1, _ENTRY_DISTANCE)
    foreach(group -> _remember_entries!(group, print.start), print.array_groups)
    print.dictionaries_before = _code_of(print.dictionaries)
    return nothing
end

function _has_changed(print::Fingerprint)
    for group in print.field_groups
        _have_fields_changed(group)::Bool && return true
    end
    for group in print.array_groups
        _have_entries_changed(group, print.start)::Bool && return true
    end
    return _code_of(print.dictionaries) != print.dictionaries_before
end

# ---- fields of the mutable structs

# The fields of `x` as a value of the type `V`; written out for every type, since a loop over the names would look the fields up during the run.
@generated _fields(x, ::Type{V}) where {names,V<:NamedTuple{names}} = :(V(($((:(getfield(x, $(QuoteNode(f)))) for f in names)...),)))

# Take the fields again; whether they hold the same objects as before (numbers may differ).
function _remember_fields!(group::FieldGroup{names,X,V}) where {names,X,V}
    is_same = true
    for (k, x) in enumerate(group.owners)
        fields = _fields(x, V)
        is_same &= _holds_same_objects(fields, group.before[k])
        group.before[k] = fields
    end
    return is_same
end

@generated _holds_same_objects(a::V, b::V) where {names,V<:NamedTuple{names}} =
    Expr(:&&, (:(_is_same_object(getfield(a, $(QuoteNode(f))), getfield(b, $(QuoteNode(f))))) for f in names)...)
_is_same_object(x, y) = isbits(x) || x === y

function _have_fields_changed(group::FieldGroup{names,X,V}) where {names,X,V}
    for (k, x) in enumerate(group.owners)
        _fields(x, V) === group.before[k] || return true
    end
    return false
end

# ---- entries of the arrays

_remember_entries!(group::ArrayGroup, start::Int) = (group.before = _code_of(group, start); nothing)
_have_entries_changed(group::ArrayGroup, start::Int) = _code_of(group, start) != group.before

function _code_of(group::ArrayGroup, start::Int)
    code = UInt64(0)
    for (x, distance) in zip(group.arrays, group.distances)
        code = 31 * code + _array_code(x, distance, start)
    end
    return code
end

function _code_of(dictionaries::Vector{Any})
    code = UInt64(0)
    for x in dictionaries
        code = 31 * code + hash(x)::UInt64
    end
    return code
end

# Sum over the entries, modulo 2^64. The factors are odd and different: a change of one entry, an exchange of two, or one change of all entries (a
# sign) does not cancel out. The products of two numbers of 32 bits are computed several at a time by any processor with vectors.
function _array_code(x::Array{T}, distance::Int, start::Int) where {T}
    n = length(x)
    code = UInt64(n)
    isbitstype(T) && n > 0 || return code
    if distance == 1                                     # a loop with a step known to the compiler
        @inbounds @simd for k in 1:n
            code += _entry_code(x[k], k)
        end
    else
        @inbounds code += _entry_code(x[1], 1) + _entry_code(x[n], n)
        @inbounds for k in start:distance:n
            code += _entry_code(x[k], k + 1)             # another factor than that of the first entry, if it is read twice
        end
    end
    return code
end

@inline _factor(k::Int) = UInt64((2 * (k % UInt32)) | 0x00000001)
@inline _entry_code(x::Union{Float32,Int32,UInt32}, k::Int) = UInt64(reinterpret(UInt32, x)) * _factor(k)
@inline _entry_code(x::Union{Bool,UInt8,Int8}, k::Int) = UInt64(reinterpret(UInt8, x)) * _factor(k)
@inline function _entry_code(x::Union{Float64,Int64,UInt64}, k::Int)
    bits = reinterpret(UInt64, x)
    return (bits >> 32) * _factor(k) + 5 * (bits & 0xffffffff) * _factor(k)
end
@inline _entry_code(x, k::Int) = hash(x)::UInt64 * _factor(k)
