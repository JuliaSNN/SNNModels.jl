#=
GLIF step coefficients: the quantities of one step `dt` (exponentials of the rates times `dt`) that the kernel of `GLIF` reads.

Inputs: the `GLIFParameter` (scalar, per-neuron or `Indexed` fields), `dt` and the precision `FT` of the population.
Outputs: the coefficient views read by `update_neuron!` as `c.X[i]` (neuron `i`), whatever the form of the parameters.

The cost of the exponentials depends on how many distinct parameter values there are, so the stage has three kinds, fixed at the
construction of the population by the types of the parameter fields:
- `ConstCoefs`: every field is a scalar (or a per-current vector, the same for all neurons). The coefficients are computed in
  Float64 at every step, outside the neuron loop, and the kernel reads them as `Cst`. Nothing is stored.
- `StoredCoefs` with a row map (table kind): every non-scalar field is an `Indexed` table and all share the same map. The
  coefficients are computed once per table row and kept; the kernel reads `coefficient[index[i]]`.
- `StoredCoefs` without a row map (neuron kind): any other combination (vector fields, or `Indexed` fields with different maps).
  The coefficients are computed once per neuron and kept.
Stored coefficients are refreshed when `dt` differs from the one they were computed for (`_glif_prepare!`, called once per step
before the threaded region) and by `refresh_coefficients!`, which a user calls after editing parameter arrays in place.
=#

## Coefficients of one neuron (or table row) from its parameter values

# The 15 per-neuron quantities of one step. The mechanisms that are off get the identity (no decay, no increment), so that one
# loop serves all levels. `nabs` is the number of refractory steps.
@inline function _glif_coeffs_values(C, gl, El, Vt, Vr, t_ref, a_s, b_s, f_v, δv, a_v, b_v, R::Bool, A::Bool, dt, ::Type{FT}) where {FT}
    h = Float64(dt)
    C, gl, El = Float64(C), Float64(gl), Float64(El)
    rate_m = gl / C

    # membrane: U' = P33 U + P30 I_tot
    P33 = exp(-h * rate_m)
    P30 = -expm1(-h * rate_m) / gl

    # reset and spike component (R)
    f_v_ = R ? Float64(f_v) : 0.0
    δv_ = R ? Float64(δv) : Float64(Vr) - El
    a_s_ = R ? Float64(a_s) : 0.0
    ds = R ? exp(-Float64(b_s) * h) : 1.0
    ds_ref = R ? exp(-Float64(b_s) * Float64(t_ref)) : 1.0

    # voltage component (A): θv' = Ev θv + Q1 β + Q2 (U0 - β); the difference of exponentials via expm1
    if A
        a_v_, b_v_ = Float64(a_v), Float64(b_v)
        Ev = exp(-b_v_ * h)
        Q1 = -a_v_ * expm1(-b_v_ * h) / b_v_
        δ = b_v_ - rate_m
        Q2 = δ == 0.0 ? a_v_ * h * Ev : a_v_ * Ev * expm1(δ * h) / δ
    else
        Ev, Q1, Q2 = 1.0, 0.0, 0.0
    end

    return (El = FT(El), Vt = FT(Vt), P33 = FT(P33), P30 = FT(P30), inv_gl = FT(1 / gl), f_v = FT(f_v_), δv = FT(δv_),
            a_s = FT(a_s_), ds = FT(ds), ds_ref = FT(ds_ref), Ev = FT(Ev), Q1 = FT(Q1), Q2 = FT(Q2),
            θinf = FT(Float64(Vt) - El), nabs = round(Int, Float64(t_ref) / h))
end

# after-spike current of decay rate k and kept fraction r: decay over the step, mean over the step, kept fraction at a spike (the
# decay over t_ref included)
@inline function _glif_asc_values(k, r, t_ref, dt, ::Type{FT}) where {FT}
    h, k = Float64(dt), Float64(k)
    decay = exp(-k * h)
    mean = -expm1(-k * h) / (k * h)
    kept = Float64(r) * exp(-k * Float64(t_ref))
    return FT(decay), FT(mean), FT(kept)
end

## Reading a parameter field at row `r`

# stage per neuron: row `r` is neuron `r`; a vector or an `Indexed` field is read at the neuron
@inline _neuron_row(x::Real, r) = x
@inline _neuron_row(x::AbstractVector, r) = @inbounds x[r]
# per-current fields: a vector has one entry per current, a matrix (or `Indexed`) one row per neuron
@inline _neuron_row_asc(x::AbstractVector, r, j) = @inbounds x[j]
@inline _neuron_row_asc(x::AbstractMatrix, r, j) = @inbounds x[r, j]

# stage per table row: row `r` is row `r` of the tables of the `Indexed` fields
@inline _table_row(x::Real, r) = x
@inline _table_row(x::Indexed, r) = @inbounds x.table[r]
@inline _table_row_asc(x::AbstractVector, r, j) = @inbounds x[j]
@inline _table_row_asc(x::Indexed, r, j) = @inbounds x.table[r, j]

# the scalars of the Const kind: the coefficients of the population (all fields scalar)
@inline function _glif_coeffs(param::GLIFParameter, dt, ::Type{FT}) where {FT}
    return _glif_coeffs_values(param.C, param.gl, param.El, param.Vt, param.Vr, param.t_ref, param.a_s, param.b_s, param.f_v,
        param.δv, param.a_v, param.b_v, param.spike_dependent_threshold, param.adapting_threshold, dt, FT)
end

# after-spike current j of the Const kind: (decay, mean, kept, amplitude)
@inline function _glif_asc_coeffs(param::GLIFParameter, j::Int, dt, ::Type{FT}) where {FT}
    decay, mean, kept = _glif_asc_values(param.asc_k[j], param.asc_r[j], param.t_ref, dt, FT)
    return decay, mean, kept, FT(param.asc_amp[j])
end

## Stage kinds

abstract type GLIFCoefficients end

# every field is a scalar: nothing is stored
struct ConstCoefs <: GLIFCoefficients end

# coefficients per table row (`index` is the row map) or per neuron (`index === nothing`), valid for the step `dt`
mutable struct StoredCoefs{T<:NamedTuple,A<:NamedTuple,I} <: GLIFCoefficients
    scalar::T       # 15 vectors, one entry per row
    asc::A          # decay, mean, kept, amp: matrices rows x n_asc
    index::I
    dt::Float64     # NaN: not computed yet
end

const _GLIF_COEFF_NAMES = (:El, :Vt, :P33, :P30, :inv_gl, :f_v, :δv, :a_s, :ds, :ds_ref, :Ev, :Q1, :Q2, :θinf, :nabs)

# kind of the stage for the fields of `param`: :const, :table (all non-scalar fields `Indexed` with one shared map) or :neuron
function _glif_kind(param::GLIFParameter)
    neuron_fields = map(k -> getfield(param, k), _GLIF_NEURON_FIELDS)
    asc_fields = map(k -> getfield(param, k), _GLIF_ASC_FIELDS)
    per_neuron = any(x -> x isa AbstractVector && !(x isa Indexed), neuron_fields) || any(x -> x isa AbstractMatrix && !(x isa Indexed), asc_fields)
    tables = Indexed[x for x in (neuron_fields..., asc_fields...) if x isa Indexed]
    isempty(tables) && !per_neuron && return :const
    per_neuron && return :neuron
    shared = all(t -> t.index === first(tables).index, tables) && allequal(size(t.table, 1) for t in tables)
    return shared ? :table : :neuron
end

# population-level number of after-spike currents of the parameters (zero without ASC)
_glif_n_asc(param::GLIFParameter) = param.after_spike_currents ? _glif_ncurrents(param.asc_k) : 0

# stage of a population of `N` neurons; `layout` (:auto, :table, :neuron) is the storage of the coefficients of `Indexed` parameters
function _glif_coefficients(param::GLIFParameter, N::Integer, ::Type{FT}; layout::Symbol = :auto) where {FT}
    kind = _glif_kind(param)
    kind === :const && return ConstCoefs()
    kind === :table && (layout === :neuron || (layout === :auto && N < _TABLE_KIND_MIN_N)) && (kind = :neuron)
    tables = (param.C, param.gl, param.El, param.Vt, param.Vr, param.t_ref, param.a_s, param.b_s, param.f_v, param.δv, param.a_v,
        param.b_v, param.asc_init, param.asc_k, param.asc_amp, param.asc_r)
    index = kind === :table ? first(filter(x -> x isa Indexed, tables)).index : nothing
    rows = kind === :table ? size(first(filter(x -> x isa Indexed, tables)).table, 1) : Int(N)
    n_asc = _glif_n_asc(param)
    scalar = NamedTuple{_GLIF_COEFF_NAMES}(ntuple(k -> _GLIF_COEFF_NAMES[k] === :nabs ? zeros(Int, rows) : zeros(FT, rows),
        length(_GLIF_COEFF_NAMES)))
    asc = (decay = zeros(FT, rows, n_asc), mean = zeros(FT, rows, n_asc), kept = zeros(FT, rows, n_asc), amp = zeros(FT, rows, n_asc))
    return StoredCoefs(scalar, asc, index, NaN)
end

## Refresh

# readers of the stage: (scalar field reader, per-current field reader)
_glif_readers(::StoredCoefs{T,A,Nothing}) where {T<:NamedTuple,A<:NamedTuple} = (_neuron_row, _neuron_row_asc)
_glif_readers(::StoredCoefs{T,A,<:AbstractVector}) where {T<:NamedTuple,A<:NamedTuple} = (_table_row, _table_row_asc)

# computes the stored coefficients for `dt`
function _glif_fill!(c::StoredCoefs, param::GLIFParameter, dt, ::Type{FT}) where {FT}
    R, A = param.spike_dependent_threshold, param.adapting_threshold
    s = c.scalar
    _row, _row_asc = _glif_readers(c)
    @inbounds for r in eachindex(s.P33)
        v = _glif_coeffs_values(_row(param.C, r), _row(param.gl, r), _row(param.El, r), _row(param.Vt, r), _row(param.Vr, r),
            _row(param.t_ref, r), _row(param.a_s, r), _row(param.b_s, r), _row(param.f_v, r), _row(param.δv, r),
            _row(param.a_v, r), _row(param.b_v, r), R, A, dt, FT)
        for name in _GLIF_COEFF_NAMES
            getfield(s, name)[r] = getfield(v, name)
        end
    end
    n_asc = size(c.asc.decay, 2)
    @inbounds for j in 1:n_asc, r in eachindex(s.P33)
        decay, mean, kept = _glif_asc_values(_row_asc(param.asc_k, r, j), _row_asc(param.asc_r, r, j), _row(param.t_ref, r), dt, FT)
        c.asc.decay[r, j], c.asc.mean[r, j], c.asc.kept[r, j] = decay, mean, kept
        c.asc.amp[r, j] = FT(_row_asc(param.asc_amp, r, j))
    end
    c.dt = Float64(dt)
    return nothing
end

# before the neuron loops of a step: nothing to do for the Const kind, recompute when `dt` changed otherwise
_glif_prepare!(::ConstCoefs, param, dt, ::Type) = nothing
function _glif_prepare!(c::StoredCoefs, param, dt, ::Type{FT}) where {FT}
    c.dt == Float64(dt) || _glif_fill!(c, param, dt, FT)
    return nothing
end

## Views read by the kernel

# the coefficients as arrays indexed by neuron: per-neuron vectors, or the row tables seen through the shared map
_glif_view(::ConstCoefs, param, dt, ::Type{FT}) where {FT} = map(Cst, _glif_coeffs(param, dt, FT))
_glif_view(c::StoredCoefs{T,A,Nothing}, param, dt, ::Type) where {T,A} = c.scalar
_glif_view(c::StoredCoefs{T,A,<:AbstractVector}, param, dt, ::Type) where {T,A} = map(t -> _indexed_unchecked(t, c.index), c.scalar)

_glif_asc_view(c::StoredCoefs{T,A,Nothing}) where {T,A} = c.asc
_glif_asc_view(c::StoredCoefs{T,A,<:AbstractVector}) where {T,A} = map(t -> _indexed_unchecked(t, c.index), c.asc)
