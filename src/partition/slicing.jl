#=
Slices of the populations: bounds of the slices and construction of a smaller population from the rows `r` of a population.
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

# A vector of length N, or a matrix with N rows, is per-neuron state and is sliced by rows. Dendrites, synaptic state, receptor buffers and
# the parameter structs with per-neuron fields are rebuilt with sliced fields. Everything else (scalars, shared tables) is shared.
_slice_value(x, N::Int, r::UnitRange{Int}) = x
_slice_value(x::AbstractVector, N::Int, r::UnitRange{Int}) = length(x) == N ? x[r] : x
_slice_value(x::AbstractMatrix, N::Int, r::UnitRange{Int}) = size(x, 1) == N ? x[r, :] : x
_slice_value(x::Indexed, N::Int, r::UnitRange{Int}) = length(x.index) == N ? Indexed(x.table, x.index[r]) : x
_slice_value(x::NamedTuple, N::Int, r::UnitRange{Int}) = map(y -> _slice_value(y, N, r), x)

function _slice_value(x::Dendrite, N::Int, r::UnitRange{Int})
    return Dendrite(; N = length(r), VFT = typeof(x.El), El = x.El[r], l = x.l[r], d = x.d[r], C = x.C[r], gax = x.gax[r], gm = x.gm[r])
end

function _slice_value(x::ReceptorSynapseVars, N::Int, r::UnitRange{Int})
    return ReceptorSynapseVars(; N = length(r), MFT = typeof(x.g), g = x.g[r, :], h = x.h[r, :])
end

# heterogeneous parameters: same concrete type, per-neuron fields sliced
function _slice_value(x::Union{AbstractGeneralizedIFParameter,AbstractSynapseParameter}, N::Int, r::UnitRange{Int})
    T = typeof(x)
    fields = ntuple(i -> _slice_value(getfield(x, i), N, r), fieldcount(T))
    all(i -> fields[i] === getfield(x, i), 1:fieldcount(T)) && return x
    return T(fields...)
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

    kw = Dict{Symbol,Any}()
    for f in fieldnames(T)
        f in _REBUILT_FIELDS && continue
        rebuild && f in (:synvars, :receptors) && continue
        kw[f] = _slice_value(getfield(p, f), N, r)
    end
    for (name, value) in zip(_typevar_names(T), T.parameters)
        name in _explicit_typevars(p) && (kw[name] = value)
    end

    q = Base.typename(T).wrapper(; name = p.name, N = length(r), kw...)
    q.fire .= p.fire[r]
    rebuild && _copy_synaptic_state!(q, p, N, r)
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

# Copy the rows `r` of the synaptic state and of the receptor buffers of `p` into the slice `q`.
function _copy_synaptic_state!(q, p, N::Int, r::UnitRange{Int})
    for f in fieldnames(typeof(p.synvars))
        _copy_rows!(getfield(q.synvars, f), getfield(p.synvars, f), N, r)
    end
    for k in keys(p.receptors)
        _copy_rows!(getfield(q.receptors, k), getfield(p.receptors, k), N, r)
    end
    return q
end

_copy_rows!(dest, src, N::Int, r) = dest
_copy_rows!(dest::AbstractVector, src::AbstractVector, N::Int, r) = length(src) == N ? (dest .= view(src, r)) : dest
_copy_rows!(dest::AbstractMatrix, src::AbstractMatrix, N::Int, r) = size(src, 1) == N ? (dest .= view(src, r, :)) : dest
