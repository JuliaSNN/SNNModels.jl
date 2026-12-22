#=
Slices of the populations: bounds of the slices and construction of a smaller population from the rows `r` of a population.

Inputs    a population, the number of partitions and the alignment of the bounds.
Outputs   `_slices` (the bounds), `_slice_population` (a population of the neurons `r` that shares no state with the original).
=#

# ---- bounds ---------------------------------------------------------------------------------------------------------------------

"""
    _slices(N, nparts, align) -> Vector{UnitRange{Int}}

Split `1:N` in `nparts` contiguous, non-empty slices of similar size. With `align > 1` the interior bounds are multiples of `align`:
the SIMD loops of the population update then treat the neurons of a slice as the serial loop does. The alignment is halved when
the population is too small for it.
"""
function _slices(N::Integer, nparts::Integer, align::Integer = 1)
    nparts >= 1 || throw(ArgumentError("partition: the number of partitions must be at least 1, got $nparts"))
    align >= 1 || throw(ArgumentError("partition: align must be at least 1, got $align"))
    N >= nparts || throw(ArgumentError("partition: $N neurons cannot be split in $nparts partitions"))
    while true
        last_of(p) = p == nparts ? N : min(N, round(Int, N * p / nparts / align) * align)
        bounds = [p == 0 ? 0 : last_of(p) for p in 0:nparts]
        all(p -> bounds[p+1] > bounds[p], 1:nparts) && return [(bounds[p]+1):bounds[p+1] for p in 1:nparts]
        align == 1 && return [(div(N * (p - 1), nparts)+1):div(N * p, nparts) for p in 1:nparts]
        align = align ÷ 2
    end
end

# Kernels compiled with `@fastmath` (the synaptic update of `SingleExpSynapse` and `CurrentSynapse`, the filters of `vSTDPParameter`) round
# the vectorised and the scalar part of a loop differently. A slice is treated as in the serial loop when it starts on a multiple of 16
# neurons and has at least 32 of them; otherwise the last bit of a neuron may differ from the serial run.
const _EXACT_ALIGN = 16
const _EXACT_LENGTH = 32

_is_exact_slice(r) = (first(r) - 1) % _EXACT_ALIGN == 0 && length(r) >= _EXACT_LENGTH

function _warn_inexact_slices(pops, slices)
    names = [p.name for (p, s) in zip(pops, slices) if length(s) > 1 && !all(_is_exact_slice, s)]
    isempty(names) || @warn "partition: slices of fewer than $_EXACT_LENGTH neurons, or not aligned on $_EXACT_ALIGN: the results may " *
                            "differ from the serial run by rounding errors" populations = names
    return nothing
end

# ---- slicing rule of a field ----------------------------------------------------------------------------------------------------

"""
    RowSlice(N, r)

The neurons `r` of a population of `N` neurons. `maps` holds the row maps of `Indexed` fields that have been cut (original => slice):
fields that share a map share its slice, which the models require to read their coefficients from the table.
"""
struct RowSlice
    N::Int
    r::UnitRange{Int}
    maps::IdDict{Any,Any}
end
RowSlice(N::Integer, r::UnitRange{Int}) = RowSlice(Int(N), r, IdDict{Any,Any}())

_slice_map(index, s::RowSlice) = get!(() -> index[s.r], s.maps, index)

"""
    _slice_value(x, s::RowSlice, what::String)

Slice of the field value `x`; `what` names the population and the field in an error. A vector of length `N`, or a matrix with `N` rows, has
one entry or row per neuron. A type with values per neuron needs a method. Any other value is shared by the partitions, unless it contains
an array with a dimension `N`: that array may be per neuron, and the value is refused (`ArgumentError`).
"""
_slice_value(x, s::RowSlice, what::String) = _share(x, s, what)

_slice_value(x::AbstractVector, s::RowSlice, what::String) = length(x) == s.N ? x[s.r] : _share(x, s, what)
_slice_value(x::AbstractMatrix, s::RowSlice, what::String) = size(x, 1) == s.N ? x[s.r, :] : _share(x, s, what)
_slice_value(x::NamedTuple, s::RowSlice, what::String) =
    NamedTuple{keys(x)}(map(k -> _slice_value(x[k], s, "$what.$k"), keys(x)))

const IndexedField = Union{Indexed{<:Any,1},Indexed{<:Any,2}}
_slice_value(x::IndexedField, s::RowSlice, what::String) = _indexed_unchecked(x.table, _slice_map(x.index, s))

function _slice_value(x::Dendrite, s::RowSlice, what::String)
    r = s.r
    return Dendrite(; N = length(r), VFT = typeof(x.El), El = x.El[r], l = x.l[r], d = x.d[r], C = x.C[r], gax = x.gax[r], gm = x.gm[r])
end

function _slice_value(x::ReceptorSynapseVars, s::RowSlice, what::String)
    return ReceptorSynapseVars(; N = length(s.r), MFT = typeof(x.g), g = x.g[s.r, :], h = x.h[s.r, :])
end

function _share(x, s::RowSlice, what::String)
    _may_be_per_neuron(x, s.N) && throw(ArgumentError(
        "partition: $what: a value of type $(typeof(x)) contains an array with a dimension of $(s.N), the number of neurons, and has no " *
        "slicing rule: not supported by the partition runner (add a method of `_slice_value`)"))
    return x
end

# Whether `x` contains, at any depth, an array with a dimension `N`. `seen`: containers already visited (references may be cyclic).
_may_be_per_neuron(x, N::Int) = _may_be_per_neuron(x, N, Base.IdSet{Any}())
_may_be_per_neuron(::Union{Number,AbstractString,Symbol,Nothing,Type,Module}, N::Int, seen) = false

function _may_be_per_neuron(x::AbstractArray, N::Int, seen)
    N in size(x) && return true
    isbitstype(eltype(x)) && return false
    return _any_unseen(x, eachindex(x), (y, k) -> isassigned(y, k), (y, k) -> y[k], N, seen)
end

_may_be_per_neuron(x::AbstractDict, N::Int, seen) = _any_unseen(x, keys(x), haskey, getindex, N, seen)
_may_be_per_neuron(x, N::Int, seen) =
    !isbitstype(typeof(x)) && _any_unseen(x, 1:nfields(x), isdefined, getfield, N, seen)

function _any_unseen(x, parts, has::F, read::G, N::Int, seen) where {F,G}
    if ismutable(x)
        x in seen && return false
        push!(seen, x)
    end
    return any(k -> has(x, k) && _may_be_per_neuron(read(x, k), N, seen), parts)
end

# ---- slicing rules of the parameters --------------------------------------------------------------------------------------------
# A parameter struct with fields per neuron is rebuilt with the same type and the fields sliced.

function _slice_value(x::Union{AbstractGeneralizedIFParameter,AbstractSynapseParameter}, s::RowSlice, what::String)
    T = typeof(x)
    fields = ntuple(i -> _slice_parameter(x, Val(fieldname(T, i)), getfield(x, i), s, "$what.$(fieldname(T, i))"), fieldcount(T))
    # a mutable parameter is copied: a later change of the original does not reach the partitions
    !ismutable(x) && all(i -> fields[i] === getfield(x, i), 1:fieldcount(T)) && return x
    return T(fields...)
end

# Morphology and receptors: one entry per dendrite or per receptor, never per neuron.
_slice_value(x::Union{DendNeuronParameter,AbstractReceptorParameter}, s::RowSlice, what::String) = x

"""
    _slice_parameter(param, ::Val{field}, x, s, what)

Slice of the value `x` of a field of `param`. The vector form of some fields has one entry per receptor or after-spike current; it is
shared, also when its length is the number of neurons.
"""
_slice_parameter(param, field, x, s::RowSlice, what) = _slice_value(x, s, what)

_slice_parameter(::GLIFParameter, ::Val{F}, x::AbstractVector, s::RowSlice, what) where {F} =
    F in _GLIF_ASC_FIELDS ? x : _slice_value(x, s, what)
_slice_parameter(::AbstractAlphaSynapse, field, x::AbstractVector, s::RowSlice, what) = x       # `τ`, `amp`, `polarity`

# ---- slicing rules of the step coefficients -------------------------------------------------------------------------------------

_slice_value(x::ConstCoefs, s::RowSlice, what::String) = x

# Stored per neuron (no row map) or per row of the parameter tables. The tables are copied: a population writes them when `dt` changes.
function _slice_value(x::StoredCoefs, s::RowSlice, what::String)
    x.index === nothing || return StoredCoefs(map(copy, x.scalar), map(copy, x.asc), _slice_map(x.index, s), x.dt)
    return StoredCoefs(map(v -> v[s.r], x.scalar), map(m -> m[s.r, :], x.asc), nothing, x.dt)
end

# ---- populations ----------------------------------------------------------------------------------------------------------------

# Populations with a slicing rule: they own a spike list, and `integrate!` of a neuron reads the state of that neuron only and draws no
# random number.
const SliceablePopulation = Union{IF,AdEx,ExtendedIF,GLIF,HH,IZ,MorrisLecar,Tripod,AbstractDendriteIF}

# Fields that the constructor of the slice makes anew.
const _REBUILT_FIELDS = (:N, :spikes, :records, :id, :name, :fire, :ic)

# Type parameters that the keyword constructors do not infer from the fields.
_explicit_typevars(::AbstractPopulation) = (:VFT, :MFT, :VBT, :IT)
_explicit_typevars(::Union{IF,AdEx}) = (:VFT, :IT, :PST, :SYNT, :SYNV, :AdExt, :RECT)

# Populations whose constructor makes the synaptic state and, over it, the receptor views: a slice of the views would be detached from
# the state, so both are constructed and their values copied.
_rebuilds_synapses(p) = !(p isa AbstractDendriteIF) && hasfield(typeof(p), :synvars) && hasfield(typeof(p), :receptors)

"""
    _slice_population(p, r) -> population of `length(r)` neurons

Population with the parameters of `p` and a copy of the state of the neurons `r`.
"""
function _slice_population(p::SliceablePopulation, r::UnitRange{Int})
    T = typeof(p)
    N = Int(p.N)
    rebuild = _rebuilds_synapses(p)

    slice = RowSlice(N, r)
    kw = Dict{Symbol,Any}()
    for f in fieldnames(T)
        f in _REBUILT_FIELDS && continue
        rebuild && f in (:synvars, :receptors) && continue
        kw[f] = _slice_value(getfield(p, f), slice, "population $(p.name), field $f")
    end
    for (name, value) in zip(_typevar_names(T), T.parameters)
        name in _explicit_typevars(p) && (kw[name] = value)
    end

    q = Base.typename(T).wrapper(; name = p.name, N = length(r), kw...)
    q.fire .= p.fire[r]
    rebuild && _copy_synaptic_state!(q, p, slice)
    return q
end

_slice_population(p::HetRec, r) = throw(ArgumentError(
    "partition: population type HetRec is not supported: its somas read the dendrites of other neurons and its spikes are drawn at random"))

_slice_population(p, r) = throw(ArgumentError(
    "partition: population type $(nameof(typeof(p))) ($(typeof(p))) is not supported by the partition runner " *
    "(supported: IF, AdEx, ExtendedIF, GLIF, HH, IZ, MorrisLecar and the multicompartment populations)"))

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

# Copy the synaptic state and the receptor buffers of the neurons of `s` from `p` into the slice `q`.
function _copy_synaptic_state!(q, p, s::RowSlice)
    for f in fieldnames(typeof(p.synvars))
        _copy_rows!(getfield(q.synvars, f), getfield(p.synvars, f), s, "population $(p.name), field synvars.$f")
    end
    for k in keys(p.receptors)
        _copy_buffer!(getfield(q.receptors, k), getfield(p.receptors, k), s, "population $(p.name), field receptors.$k")
    end
    return q
end

_copy_rows!(dest, src, s::RowSlice, what::String) = (_share(src, s, what); dest)
_copy_rows!(dest::AlphaCoefficients, src::AlphaCoefficients, s::RowSlice, what::String) = dest      # computed from the sliced `τ`

function _copy_rows!(dest::AbstractVector, src::AbstractVector, s::RowSlice, what::String)
    length(src) == s.N || return invoke(_copy_rows!, Tuple{Any,Any,RowSlice,String}, dest, src, s, what)
    # a quantity stored only while it is recorded is empty in a new population
    isempty(dest) && resize!(dest, length(s.r))
    return dest .= view(src, s.r)
end

function _copy_rows!(dest::AbstractMatrix, src::AbstractMatrix, s::RowSlice, what::String)
    size(src, 1) == s.N || return invoke(_copy_rows!, Tuple{Any,Any,RowSlice,String}, dest, src, s, what)
    return dest .= view(src, s.r, :)
end

# Input buffers: one vector per receptor, or a matrix with one column per neuron.
_copy_buffer!(dest, src, s::RowSlice, what::String) = _copy_rows!(dest, src, s, what)
_copy_buffer!(dest::AbstractMatrix, src::AbstractMatrix, s::RowSlice, what::String) = dest .= view(src, :, s.r)
