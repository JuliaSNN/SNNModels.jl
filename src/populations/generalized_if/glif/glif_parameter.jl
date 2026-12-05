#=
GLIFParameter: parameters of the generalized leaky integrate-and-fire models of Teeter et al. 2018 (Allen Institute,
levels 1 to 5), with the validation rules of NEST `glif_psc`.

Inputs: keyword values in mV, pF, nS, ms, pA and 1/ms (absolute potentials), or a level number 1..5.
Outputs: a `GLIFParameter{FT, VFT}` used by the `GLIF` population (`glif.jl`).
=#

@doc raw"""
    GLIFParameter{FT = Float32}(; C, gl, El, Vt, Vr, t_ref, a_s, b_s, f_v, δv, a_v, b_v,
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
- `C::FT = 58.72pF`: membrane capacitance (`C_m`).
- `gl::FT = 9.43nS`: membrane conductance (`g`, ``1/R``).
- `El::FT = -78.85mV`: resting potential (`E_L`).
- `Vt::FT = -51.68mV`: instantaneous threshold, absolute (`V_th`; ``E_l + \Theta_\infty``).
- `Vr::FT = -78.85mV`: reset potential, absolute, used without R (`V_reset`).
- `t_ref::FT = 3.75ms`: refractory period (`t_ref`; Allen `spike_cut_length * dt`).
- `a_s::FT = 0.37mV`: threshold increment at a spike (`th_spike_add`; ``\delta\Theta_s``).
- `b_s::FT = 0.009/ms`: decay rate of ``\theta_s`` (`th_spike_decay`).
- `f_v::FT = 0.20`: voltage reset fraction (`voltage_reset_fraction`).
- `δv::FT = 18.51mV`: voltage reset offset (`voltage_reset_add`; ``-\delta V``).
- `a_v::FT = 0.005/ms`: adaptation of ``\theta_v`` to the voltage (`th_voltage_index`).
- `b_v::FT = 0.09/ms`: decay rate of ``\theta_v`` (`th_voltage_decay`).
- `asc_init::VFT = [0, 0]pA`: initial after-spike currents (`asc_init`).
- `asc_k::VFT = [0.003, 0.1]/ms`: decay rates ``k_j`` (`asc_decay`).
- `asc_amp::VFT = [-9.18, -198.94]pA`: increments ``\delta I_j`` at a spike (`asc_amps`).
- `asc_r::VFT = [1, 1]`: fraction ``r_j`` of the current kept at a spike (`asc_r`).
- `spike_dependent_threshold::Bool = false`, `after_spike_currents::Bool = false`, `adapting_threshold::Bool = false`.

The defaults are those of NEST `glif_psc` (Allen cell 490626718), with the flags of level 1.

# Validation (as NEST)
`C, gl, t_ref > 0`; the four ASC vectors have the same length; `asc_k > 0` and `0 <= asc_r <= 1` with ASC; `Vr < Vt` without
R; `b_s > 0` and `0 <= f_v <= 1` with R; `b_v > 0` with A. With R, a warning is issued when the reset voltage is not below the
reset threshold (``E_l + f_v (V_t - E_l) + \delta_v \geq V_t + a_s``): the neuron may then fire at every step after the refractory
period.

Per-neuron (heterogeneous) parameters are not supported: use one population per cell model.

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

@snn_kw struct GLIFParameter{FT = Float32, VFT = Vector{FT}} <: AbstractGeneralizedIFParameter
    C::FT = 58.72      # membrane capacitance (pF)
    gl::FT = 9.43      # membrane conductance (nS)
    El::FT = -78.85    # resting potential (mV)
    Vt::FT = -51.68    # instantaneous threshold, absolute (mV)
    Vr::FT = -78.85    # reset potential without R (mV)
    t_ref::FT = 3.75   # refractory period (ms)

    # spike-dependent threshold (R) and voltage reset
    a_s::FT = 0.37     # threshold increment at a spike (mV)
    b_s::FT = 0.009    # decay rate of θs (1/ms)
    f_v::FT = 0.20     # voltage reset fraction
    δv::FT = 18.51     # voltage reset offset (mV)

    # voltage-dependent (adapting) threshold (A)
    a_v::FT = 0.005    # coupling of θv to V - El (1/ms)
    b_v::FT = 0.09     # decay rate of θv (1/ms)

    # after-spike currents (ASC), one entry per current
    asc_init::VFT = [0.0, 0.0]          # initial currents (pA)
    asc_k::VFT = [0.003, 0.1]           # decay rates (1/ms)
    asc_amp::VFT = [-9.18, -198.94]     # increments at a spike (pA)
    asc_r::VFT = [1.0, 1.0]             # fraction kept at a spike

    # mechanism flags (level)
    spike_dependent_threshold::Bool = false
    after_spike_currents::Bool = false
    adapting_threshold::Bool = false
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

function snn_kw_finalize(::Type{T}, f::NamedTuple) where {T<:GLIFParameter}
    R, ASC, A = f.spike_dependent_threshold, f.after_spike_currents, f.adapting_threshold
    _glif_check((R, ASC, A) in _GLIF_LEVEL_FLAGS,
        "invalid mechanism flags (R, ASC, A) = $((R, ASC, A)); valid: $(_GLIF_LEVEL_FLAGS) (levels 1-5)")

    _glif_check(f.C > 0, "C must be positive, got $(f.C)")
    _glif_check(f.gl > 0, "gl must be positive, got $(f.gl)")
    _glif_check(f.t_ref > 0, "t_ref must be positive, got $(f.t_ref)")

    # the ASC vectors describe the same currents
    n = length(f.asc_k)
    _glif_check(length(f.asc_init) == n && length(f.asc_amp) == n && length(f.asc_r) == n,
        "asc_init, asc_k, asc_amp and asc_r must have the same length")
    if ASC
        _glif_check(all(>(0), f.asc_k), "asc_k must be positive, got $(f.asc_k)")
        _glif_check(all(r -> 0 <= r <= 1, f.asc_r), "asc_r must be in [0, 1], got $(f.asc_r)")
    end

    R || _glif_check(f.Vr < f.Vt, "Vr ($(f.Vr)) must be below Vt ($(f.Vt))")
    if R
        _glif_check(f.b_s > 0, "b_s must be positive with a spike-dependent threshold, got $(f.b_s)")
        _glif_check(0 <= f.f_v <= 1, "f_v must be in [0, 1], got $(f.f_v)")
        _glif_warn_endless_spiking(f)
    end
    A && _glif_check(f.b_v > 0, "b_v must be positive with an adapting threshold, got $(f.b_v)")
    return f
end

_glif_check(ok::Bool, msg) = ok ? nothing : throw(ArgumentError("GLIFParameter: " * msg))

# NEST caveat: a reset above the post-spike threshold makes the neuron fire at every step after the refractory period
function _glif_warn_endless_spiking(f)
    v_reset = f.El + f.f_v * (f.Vt - f.El) + f.δv
    v_reset >= f.Vt + f.a_s && @warn "GLIFParameter: the voltage reset ($v_reset mV) is not below the threshold after a " *
                                    "spike ($(f.Vt + f.a_s) mV); the neuron may fire at every step after the refractory period"
    return nothing
end

## Heterogeneous parameters are not supported

function make_heterogeneous(param::GLIFParameter, N::Int; kwargs...)
    throw(ArgumentError("GLIF does not support per-neuron parameters; build one population per cell model"))
end

export GLIFParameter, glif_level
