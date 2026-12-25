#=
GLIFParameter: parameters of the generalized leaky integrate-and-fire models of Teeter et al. 2018 (Allen Institute,
levels 1 to 5), with the validation rules of NEST `glif_psc`.

Inputs: keyword values in mV, pF, nS, ms, pA and 1/ms (absolute potentials), or a level number 1..5.
Outputs: a `GLIFParameter{FT, ...}` (one type parameter per field) used by the `GLIF` population (`glif.jl`).
=#

@doc raw"""
    GLIFParameter(; FT = Float32, C, gl, El, Vt, Vr, t_ref, a_s, b_s, f_v, δv, a_v, b_v,
                                 asc_init, asc_k, asc_amp, asc_r,
                                 spike_dependent_threshold, after_spike_currents, adapting_threshold)
    GLIFParameter(level::Integer; kwargs...)

Parameters of the generalized leaky integrate-and-fire neuron `GLIF` (Teeter et al. 2018, Nat Commun 9:709; the Allen
Cell Types Database point models). The five models are selected by three mechanism flags:

| level | model | `spike_dependent_threshold` (R) | `after_spike_currents` (ASC) | `adapting_threshold` (A) |
|:--|:--|:--|:--|:--|
| 1 | LIF | false | false | false |
| 2 | LIF-R | true | false | false |
| 3 | LIF-ASC | false | true | false |
| 4 | LIF-R-ASC | true | true | false |
| 5 | LIF-R-ASC-A | true | true | true |

Other combinations are an `ArgumentError`. `GLIFParameter(level; kwargs...)` sets the flags of `level`.

# Equations
Between spikes (``I_{syn}`` from the synapse model, neuron convention ``C\,dV/dt = \ldots - I_{syn}``):
```math
\begin{aligned}
C \frac{dV}{dt} &= -g_l (V - E_l) + I + \sum_j I_j - I_{syn} \\
\frac{d\theta_s}{dt} &= -b_s\,\theta_s, \qquad \frac{dI_j}{dt} = -k_j I_j, \qquad
\frac{d\theta_v}{dt} = a_v (V - E_l) - b_v\,\theta_v
\end{aligned}
```
The neuron spikes when ``V > V_t + \theta_s + \theta_v``. Then, after the refractory period `t_ref`:
```math
V \leftarrow E_l + f_v (V - E_l) + \delta_v, \quad
\theta_s \leftarrow \theta_s e^{-b_s t_{ref}} + a_s, \quad
I_j \leftarrow r_j I_j e^{-k_j t_{ref}} + \delta I_j, \quad \theta_v \text{ unchanged}.
```
Without R the voltage reset is ``V \leftarrow V_r`` (that is ``f_v = 0``, ``\delta_v = V_r - E_l``) and ``\theta_s = 0``;
without ASC there are no ``I_j``; without A, ``\theta_v = 0``. The parameters of a mechanism that is off are not used.

# Fields (units; NEST `glif_psc` name; Teeter symbol)
- `C = 58.72pF`: membrane capacitance (`C_m`).
- `gl = 9.43nS`: membrane conductance (`g`, ``1/R``).
- `El = -78.85mV`: resting potential (`E_L`).
- `Vt = -51.68mV`: instantaneous threshold, absolute (`V_th`; ``E_l + \Theta_\infty``).
- `Vr = -78.85mV`: reset potential, absolute, used without R (`V_reset`).
- `t_ref = 3.75ms`: refractory period (`t_ref`; Allen `spike_cut_length * dt`).
- `a_s = 0.37mV`: threshold increment at a spike (`th_spike_add`; ``\delta\Theta_s``).
- `b_s = 0.009/ms`: decay rate of ``\theta_s`` (`th_spike_decay`).
- `f_v = 0.20`: voltage reset fraction (`voltage_reset_fraction`).
- `δv = 18.51mV`: voltage reset offset (`voltage_reset_add`; ``-\delta V``).
- `a_v = 0.005/ms`: adaptation of ``\theta_v`` to the voltage (`th_voltage_index`).
- `b_v = 0.09/ms`: decay rate of ``\theta_v`` (`th_voltage_decay`).
- `asc_init = [0, 0]pA`: initial after-spike currents (`asc_init`).
- `asc_k = [0.003, 0.1]/ms`: decay rates ``k_j`` (`asc_decay`).
- `asc_amp = [-9.18, -198.94]pA`: increments ``\delta I_j`` at a spike (`asc_amps`).
- `asc_r = [1, 1]`: fraction ``r_j`` of the current kept at a spike (`asc_r`).
- `spike_dependent_threshold::Bool = false`, `after_spike_currents::Bool = false`, `adapting_threshold::Bool = false`.

The defaults are those of NEST `glif_psc` (Allen cell 490626718), with the flags of level 1.

# Validation (as NEST)
`C, gl, t_ref > 0`; the four ASC vectors have the same length; `asc_k > 0` and `0 <= asc_r <= 1` with ASC; `Vr < Vt` without
R; `b_s > 0` and `0 <= f_v <= 1` with R; `b_v > 0` with A. With R, a warning is issued when the reset voltage is not below the
reset threshold (``E_l + f_v (V_t - E_l) + \delta_v \geq V_t + a_s``): the neuron may then fire at every step after the refractory
period.

# Heterogeneous parameters
Every numeric field is a scalar (the same for all neurons), a vector with one value per neuron, or an [`Indexed`](@ref) table of
parameter sets with a row number per neuron; the three forms can be mixed field by field. The after-spike-current fields
(`asc_init, asc_k, asc_amp, asc_r`) hold one entry per current: a vector of length `n_asc` (the same for all neurons), a matrix
`N x n_asc` or an `Indexed` table with `n_asc` columns; `n_asc` and the flags are the same for the whole population.
`GLIFParameter(table, index)` builds the `Indexed` form from a vector of parameter sets (see below).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
param = SNN.GLIFParameter(5)                       # LIF-R-ASC-A with the NEST default values
E = SNN.GLIF(N = 100, param = param)
```
See also [`glif_parameter_from_allen`](@ref), [`glif_parameter_from_nest`](@ref).
"""
GLIFParameter

# One type parameter per field: each field is a scalar, a vector over the neurons, or an `Indexed` table (see `het.jl`), and the
# kernels are compiled for the combination. `FT` (the precision) is a phantom parameter: it is not the type of a field.
struct GLIFParameter{FT<:AbstractFloat,TC,Tgl,TEl,TVt,TVr,Ttref,Tas,Tbs,Tfv,Tdv,Tav,Tbv,Tai,Tak,Tamp,Tar} <: AbstractGeneralizedIFParameter
    C::TC
    gl::Tgl
    El::TEl
    Vt::TVt
    Vr::TVr
    t_ref::Ttref

    # spike-dependent threshold (R) and voltage reset
    a_s::Tas
    b_s::Tbs
    f_v::Tfv
    δv::Tdv

    # voltage-dependent (adapting) threshold (A)
    a_v::Tav
    b_v::Tbv

    # after-spike currents (ASC): one entry per current (vector), or one row per neuron / parameter set (matrix, Indexed)
    asc_init::Tai
    asc_k::Tak
    asc_amp::Tamp
    asc_r::Tar

    # mechanism flags (level)
    spike_dependent_threshold::Bool
    after_spike_currents::Bool
    adapting_threshold::Bool
end

# the fields that hold one number per neuron and those that hold one number per current
const _GLIF_NEURON_FIELDS = (:C, :gl, :El, :Vt, :Vr, :t_ref, :a_s, :b_s, :f_v, :δv, :a_v, :b_v)
const _GLIF_ASC_FIELDS = (:asc_init, :asc_k, :asc_amp, :asc_r)

# a field value in the precision `FT`: numbers are converted, arrays are converted unless they already have the precision (the
# array is then shared, not copied)
_glif_precision(::Type{FT}, x::Real) where {FT} = FT(x)
_glif_precision(::Type{FT}, x::Cst) where {FT} = FT(x.x)
_glif_precision(::Type{FT}, x::AbstractArray{<:Real}) where {FT} = eltype(x) === FT ? x : FT.(x)
_glif_precision(::Type{FT}, x::Indexed) where {FT} = eltype(x) === FT ? x : _indexed_unchecked(FT.(x.table), x.index)

function GLIFParameter(;
    FT::Type{<:AbstractFloat} = Float32,
    C = 58.72, gl = 9.43, El = -78.85, Vt = -51.68, Vr = -78.85, t_ref = 3.75,
    a_s = 0.37, b_s = 0.009, f_v = 0.20, δv = 18.51,
    a_v = 0.005, b_v = 0.09,
    asc_init = [0.0, 0.0], asc_k = [0.003, 0.1], asc_amp = [-9.18, -198.94], asc_r = [1.0, 1.0],
    spike_dependent_threshold::Bool = false, after_spike_currents::Bool = false, adapting_threshold::Bool = false,
)
    f = map(x -> _glif_precision(FT, x),
        (; C, gl, El, Vt, Vr, t_ref, a_s, b_s, f_v, δv, a_v, b_v, asc_init, asc_k, asc_amp, asc_r))
    flags = (spike_dependent_threshold, after_spike_currents, adapting_threshold)
    _glif_validate(f, flags)
    types = map(typeof, values(f))
    return GLIFParameter{FT,types...}(values(f)..., flags...)
end

## Levels

# flags (R, ASC, A) of the five Teeter models
const _GLIF_LEVEL_FLAGS = ((false, false, false), (true, false, false), (false, true, false), (true, true, false), (true, true, true))

function GLIFParameter(level::Integer; kwargs...)
    1 <= level <= 5 || throw(ArgumentError("GLIF level must be 1 to 5, got $level"))
    R, ASC, A = _GLIF_LEVEL_FLAGS[level]
    return GLIFParameter(; spike_dependent_threshold = R, after_spike_currents = ASC, adapting_threshold = A, kwargs...)
end

"""
    glif_level(param::GLIFParameter) -> Int

Level (1 to 5) of the Teeter et al. 2018 model selected by the flags of `param`.
"""
function glif_level(param::GLIFParameter)
    flags = (param.spike_dependent_threshold, param.after_spike_currents, param.adapting_threshold)
    return findfirst(==(flags), _GLIF_LEVEL_FLAGS)
end

## Validation (NEST glif_psc rules)

# values of a field that the checks look at: the table of an `Indexed` field, the field itself otherwise
_glif_values(x::Indexed) = x.table
_glif_values(x) = x

# number of neurons the arrays of the fields describe (`nothing` when every field is a scalar or a per-current vector); fields that
# disagree are an error
function _glif_neurons(f)
    lengths = Int[]
    for k in _GLIF_NEURON_FIELDS
        x = f[k]
        x isa AbstractVector && push!(lengths, length(x))
    end
    for k in _GLIF_ASC_FIELDS
        x = f[k]
        x isa AbstractMatrix && push!(lengths, size(x, 1))
    end
    isempty(lengths) && return nothing
    allequal(lengths) || throw(ArgumentError("GLIFParameter: the per-neuron fields have different lengths $(unique(lengths))"))
    return first(lengths)
end

# number of after-spike currents described by a field: one entry per current (vector) or one column (matrix, Indexed)
_glif_ncurrents(x::AbstractVector) = length(x)
_glif_ncurrents(x::AbstractMatrix) = size(x, 2)

# `cond(a_i, b_i)` for every neuron of the fields `a`, `b` (numbers, vectors or Indexed)
function _glif_all_pairs(cond, a, b, N)
    va, vb = _view(a), _view(b)
    return all(i -> cond(va[i], vb[i]), 1:something(N, 1))
end

function _glif_validate(f, flags)
    R, ASC, A = flags
    _glif_check(flags in _GLIF_LEVEL_FLAGS,
        "invalid mechanism flags (R, ASC, A) = $flags; valid: $(_GLIF_LEVEL_FLAGS) (levels 1-5)")
    for k in _GLIF_NEURON_FIELDS
        f[k] isa Union{Real,AbstractVector} || throw(ArgumentError("GLIFParameter: $k must be a number or a vector over the neurons, got $(typeof(f[k]))"))
    end
    for k in _GLIF_ASC_FIELDS
        (f[k] isa AbstractMatrix || (f[k] isa AbstractVector && !(f[k] isa Indexed))) || throw(ArgumentError(
            "GLIFParameter: $k must be a vector with one entry per current, or a matrix / Indexed table with one column per current"))
    end
    N = _glif_neurons(f)
    pos(name, cond) = _glif_check(all(cond, _glif_values(f[name])), "$name must be positive, got $(f[name])")

    pos(:C, >(0))
    pos(:gl, >(0))
    pos(:t_ref, >(0))

    # the ASC fields describe the same currents
    n = _glif_ncurrents(f.asc_k)
    _glif_check(all(k -> _glif_ncurrents(f[k]) == n, _GLIF_ASC_FIELDS), "asc_init, asc_k, asc_amp and asc_r must have the same length")
    if ASC
        pos(:asc_k, >(0))
        _glif_check(all(r -> 0 <= r <= 1, _glif_values(f.asc_r)), "asc_r must be in [0, 1], got $(f.asc_r)")
    end

    R || _glif_check(_glif_all_pairs(<, f.Vr, f.Vt, N), "Vr ($(f.Vr)) must be below Vt ($(f.Vt))")
    if R
        pos(:b_s, >(0))
        _glif_check(all(x -> 0 <= x <= 1, _glif_values(f.f_v)), "f_v must be in [0, 1], got $(f.f_v)")
        _glif_warn_endless_spiking(f, N)
    end
    A && pos(:b_v, >(0))
    return nothing
end

_glif_check(ok::Bool, msg) = ok ? nothing : throw(ArgumentError("GLIFParameter: " * msg))

# NEST caveat: a reset above the post-spike threshold makes the neuron fire at every step after the refractory period
function _glif_warn_endless_spiking(f, N)
    El, Vt, f_v, δv, a_s = _view(f.El), _view(f.Vt), _view(f.f_v), _view(f.δv), _view(f.a_s)
    for i in 1:something(N, 1)
        v_reset = El[i] + f_v[i] * (Vt[i] - El[i]) + δv[i]
        if v_reset >= Vt[i] + a_s[i]
            @warn "GLIFParameter: the voltage reset ($v_reset mV) is not below the threshold after a " *
                  "spike ($(Vt[i] + a_s[i]) mV); the neuron may fire at every step after the refractory period"
            return nothing
        end
    end
    return nothing
end

## Heterogeneous parameters

@doc raw"""
    GLIFParameter(table::AbstractVector{<:GLIFParameter}, index)

One `GLIFParameter` for a population whose neurons use the parameter sets in `table`: neuron `i` has the set `table[index[i]]`
(`index`: one row number per neuron, e.g. `sample_rows(rng, length(table), N)`). A field with the same value in every set stays a
scalar (or a per-current vector), the other fields become `Indexed` tables that share the map `index`, so that the kernel reads one
row number per neuron and then small tables (see [`Indexed`](@ref)). The sets must have the same flags, precision and number of
after-spike currents, and scalar fields (no set may itself be heterogeneous).

# Example
```jldoctest
julia> using SNNModels

julia> table = [GLIFParameter(3; C = 50.0), GLIFParameter(3; C = 80.0)];

julia> p = GLIFParameter(table, [1, 2, 2, 1]);

julia> p.C isa Indexed, p.gl, collect(p.C)
(true, 9.43f0, Float32[50.0, 80.0, 80.0, 50.0])
```
"""
function GLIFParameter(table::AbstractVector{<:GLIFParameter}, index::AbstractVector{<:Integer})
    isempty(table) && throw(ArgumentError("GLIFParameter: the table of parameter sets is empty"))
    first_set = first(table)
    FT = float_type(first_set)
    flags(p) = (p.spike_dependent_threshold, p.after_spike_currents, p.adapting_threshold)
    all(p -> float_type(p) === FT, table) || throw(ArgumentError("GLIFParameter: the parameter sets have different precisions"))
    all(p -> flags(p) == flags(first_set), table) || throw(ArgumentError("GLIFParameter: the parameter sets have different level flags"))
    for p in table, k in (_GLIF_NEURON_FIELDS..., _GLIF_ASC_FIELDS...)
        x = getfield(p, k)
        ok = k in _GLIF_NEURON_FIELDS ? x isa Real : x isa AbstractVector && !(x isa Indexed)
        ok || throw(ArgumentError("GLIFParameter: the field $k of a parameter set must be a scalar (per-current vector for ASC fields)"))
    end
    rows = compact_index(index, length(table))
    fields = map(k -> table_field([getfield(p, k) for p in table], rows), (; (k => k for k in (_GLIF_NEURON_FIELDS..., _GLIF_ASC_FIELDS...))...))
    return GLIFParameter(; FT, fields..., spike_dependent_threshold = first_set.spike_dependent_threshold,
        after_spike_currents = first_set.after_spike_currents, adapting_threshold = first_set.adapting_threshold)
end

"""
    make_heterogeneous(param::GLIFParameter, N::Int; kwargs...)

Copy of `param` in which every neuron field (`C, gl, El, Vt, Vr, t_ref, a_s, b_s, f_v, δv, a_v, b_v`) is a vector of length `N`:
for each field passed as keyword the values are drawn with `rand(kwargs[field], N)` (a distribution or any collection accepted by
`rand`), the others repeat the value of `param`. The after-spike-current fields are kept (one entry per current, the same for all
neurons). Validation applies to the drawn values.
"""
function make_heterogeneous(param::GLIFParameter, N::Int; kwargs...)
    FT = float_type(param)
    drawn(k) = haskey(kwargs, k) ? FT.(rand(kwargs[k], N)) : fill(FT(getfield(param, k)), N)
    unknown = setdiff(keys(kwargs), _GLIF_NEURON_FIELDS)
    isempty(unknown) || throw(ArgumentError("make_heterogeneous: GLIFParameter has no per-neuron field $(join(unknown, ", "))"))
    fields = (; (k => drawn(k) for k in _GLIF_NEURON_FIELDS)...)
    return GLIFParameter(; FT, fields..., asc_init = param.asc_init, asc_k = param.asc_k, asc_amp = param.asc_amp,
        asc_r = param.asc_r, spike_dependent_threshold = param.spike_dependent_threshold,
        after_spike_currents = param.after_spike_currents, adapting_threshold = param.adapting_threshold)
end

# `rebuild_parameter`: the constructor takes the fields and the precision `FT`
_type_keywords(p::GLIFParameter, stale = ()) = (; FT = float_type(p)), (;)
_match_field(::GLIFParameter, ::Symbol, value::Real) = value      # a number is a valid form of every neuron field

# the same parameters in another precision
convert_precision(x::GLIFParameter, ::Type{T}) where {T<:AbstractFloat} = float_type(x) === T ? x :
    GLIFParameter(; FT = T, (k => getfield(x, k) for k in fieldnames(typeof(x)))...)

export GLIFParameter, glif_level
