#=
Whether a function has changed some components, without a copy of them.

Inputs    populations, connections and stimuli.
Outputs   `Fingerprint`, `_remember!` (before a call), `_has_changed` (after it).

The arrays are compared by a sum over the bits of their entries, each with a factor of its own: of an array with one value per synapse only some entries are
read. The fields of the mutable structs are compared by identity, so that a number or an object put in the place of another one is seen too. The records,
the identifiers, the tables that derive from the connectivity and the lists of the spikes are not looked at.
=#

const _NOT_FINGERPRINTED = (:records, :targets, :id, :name, :chunkptr, :groups, :colptr, :rowptr, :J, :index, :spikes, :pre_spikes, :post_spikes, :inbox)

# Entries read of an array with one value per synapse.
const _SAMPLED_SYNAPSES = 1024

mutable struct Fingerprint
    const components::Vector{Any}
    const sampled::Bool                                  # read a part of the arrays per synapse
    const arrays::Vector{Tuple{Any,Int}}                 # array and distance of the entries that are read
    const dictionaries::Vector{Any}
    const fields::Vector{Tuple{Any,Int}}                 # mutable struct and number of the field
    const values::Vector{Any}                            # of these fields, before the call
    code::UInt64
end

function Fingerprint(components; sampled = true)
    print = Fingerprint(collect(Any, components), sampled, Tuple{Any,Int}[], Any[], Tuple{Any,Int}[], Any[], UInt64(0))
    return _find_contents!(print)
end

# ---- what the components hold ---------------------------------------------------------------------------------------------------

function _find_contents!(print::Fingerprint)
    foreach(empty!, (print.arrays, print.dictionaries, print.fields, print.values))
    seen = Base.IdSet{Any}()
    for x in print.components
        nsynapses = print.sampled && hasfield(typeof(x), :W) ? length(x.W) : 0
        _find_contents!(print, x, nsynapses, seen)
    end
    return print
end

_find_contents!(print::Fingerprint, ::Union{Sizeless,Function,Tuple{}}, nsynapses::Int, seen) = nothing
function _find_contents!(print::Fingerprint, x, nsynapses::Int, seen)
    if ismutable(x)
        x in seen && return nothing
        push!(seen, x)
    end
    for k in 1:nfields(x)
        isdefined(x, k) && !(fieldname(typeof(x), k) in _NOT_FINGERPRINTED) || continue
        value = getfield(x, k)
        ismutable(x) && (push!(print.fields, (x, k)); push!(print.values, value))
        _find_contents!(print, value, nsynapses, seen)
    end
    return nothing
end

function _find_contents!(print::Fingerprint, x::AbstractArray, nsynapses::Int, seen)
    _is_view(x) && return _find_contents!(print, parent(x), nsynapses, seen)
    x isa Array || return _find_fields!(print, x, nsynapses, seen)
    x in seen && return nothing
    push!(seen, x)

    # an array of arrays is compared by its length; its elements are compared as the other contents
    step = length(x) == nsynapses > _SAMPLED_SYNAPSES ? length(x) ÷ _SAMPLED_SYNAPSES : 1
    push!(print.arrays, (x, step))
    isbitstype(eltype(x)) || foreach(k -> isassigned(x, k) && _find_contents!(print, x[k], nsynapses, seen), eachindex(x))
    return nothing
end

# An array type that wraps others, e.g. a table with a row map; a range has no array inside.
_find_fields!(print, x, nsynapses, seen) = foreach(k -> _find_contents!(print, getfield(x, k), nsynapses, seen), 1:nfields(x))

function _find_contents!(print::Fingerprint, x::AbstractDict, nsynapses::Int, seen)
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
    any(k -> _is_replaced(print, k), eachindex(print.fields)) && _find_contents!(print)
    for (k, (owner, field)) in enumerate(print.fields)
        print.values[k] = getfield(owner, field)
    end
    print.code = _code(print)
    return nothing
end

function _is_replaced(print::Fingerprint, k::Int)
    owner, field = print.fields[k]
    value = getfield(owner, field)
    return !isbits(value) && value !== print.values[k]
end

_has_changed(print::Fingerprint) = any(((k, (owner, field)),) -> getfield(owner, field) !== print.values[k], enumerate(print.fields)) ||
                                   _code(print) != print.code

function _code(print::Fingerprint)
    code = UInt64(0)
    for (x, step) in print.arrays
        code = 31 * code + _array_code(x, step)::UInt64
    end
    for x in print.dictionaries
        code = 31 * code + hash(x)::UInt64
    end
    return code
end

# Sum over the entries, modulo 2^64. The factors are odd and different: a change of one entry, an exchange of two, or one change of all entries (a
# sign) does not cancel out. The products of two numbers of 32 bits are computed several at a time by any processor with vectors.
@noinline function _array_code(x::Array{T}, step::Int) where {T}
    code = UInt64(length(x))
    isbitstype(T) || return code
    if step == 1                                         # a loop with a step known to the compiler
        @inbounds @simd for k in eachindex(x)
            code += _entry_code(x[k], k)
        end
    else
        @inbounds for k in 1:step:length(x)
            code += _entry_code(x[k], k)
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
