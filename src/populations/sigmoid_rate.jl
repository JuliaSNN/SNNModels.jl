# sigmoid_rate.jl — `SigmoidRate`: rate units with a time constant and a sigmoid output in firing-rate units.
#
# Purpose: a population of rate units whose output `r` is a firing rate in library units (kHz), so that it can be
# coupled to spiking populations (`SpikeRateSynapse` in, `RateSpikeSynapse` out) and to other rate units
# (`RateSynapse`); an excitatory-inhibitory Wilson-Cowan model is two `SigmoidRate` populations.
# Inputs: parameters `τ`, `rmax`, `β`, `θ` (`SigmoidRateParameter`); per step the connection input `g` and the
# external input `I`.
# Outputs: the state `x` and the rate `r = F(x)`, updated in place by `integrate!`.

# ── Parameter ─────────────────────────────────────────────────────────────────

"""
    SigmoidRateParameter{FT = Float32}(; τ = 10ms, rmax = 100Hz, β = 1.0, θ = 4.0)

Parameters of `SigmoidRate` (`FT = Float64` for a `Float64` population; `SigmoidRate(VFT = Vector{Float64})` builds it).

# Fields
- `τ::FT = 10ms`: time constant of the input variable `x` (ms).
- `rmax::FT = 100Hz`: maximal rate (kHz, library units).
- `β::FT = 1.0`: slope of the sigmoid (units of 1/[x]).
- `θ::FT = 4.0`: half-activation input (units of [x]), `F(θ) = rmax/2`.

`τ`, `rmax` and `β` must be positive and all four finite (`ArgumentError`).
"""
SigmoidRateParameter

@snn_kw struct SigmoidRateParameter{FT = Float32} <: AbstractPopulationParameter
    τ::FT = 10ms
    rmax::FT = 0.1   # 100Hz; the decimal literal is the same Float32 value and exact in Float64
    β::FT = 1.0
    θ::FT = 4.0
end

# parameter ranges: checked before the struct is built, so that no kernel runs with τ ≤ 0 or a NaN
function snn_kw_finalize(::Type{<:SigmoidRateParameter}, f::NamedTuple)
    for (name, value) in pairs(f)
        isfinite(value) || throw(ArgumentError("SigmoidRateParameter: `$name` must be finite, got $value"))
    end
    f.τ > 0 || throw(ArgumentError("SigmoidRateParameter: the time constant `τ` must be positive, got $(f.τ)"))
    f.rmax > 0 || throw(ArgumentError("SigmoidRateParameter: the maximal rate `rmax` must be positive, got $(f.rmax)"))
    f.β > 0 || throw(ArgumentError("SigmoidRateParameter: the slope `β` must be positive, got $(f.β)"))
    return f
end

# ── Transfer function ─────────────────────────────────────────────────────────

# the logistic rmax / (1 + e^{-β(x - θ)}) written as (rmax/2)(1 + tanh(β/2 (x - θ))): the two are equal, and `_tanh_inl`
# lets the Float32 loop vectorise. `half = rmax/2` and `h = β/2` are hoisted by the callers, so `integrate!` and
# `sigmoid_rate` give the same bits. At x = θ the result is exactly rmax/2; far below θ the tanh is exactly -1 and the
# result exactly 0 (no subnormal).
@inline _sigmoid_kernel(x, half, h, θ) = half * (1 + _tanh_inl(h * (x - θ)))

"""
    sigmoid_rate(x, param::SigmoidRateParameter)

Output rate of a `SigmoidRate` unit with input `x`: ``F(x) = r_{max} / (1 + e^{-\\beta (x - \\theta)})`` (kHz), computed
as ``(r_{max}/2)(1 + \\tanh(\\beta (x - \\theta)/2))``. Exactly `rmax/2` at `x = θ`, exactly `0` for very negative
arguments; the absolute error is a few ulp of `rmax`. Not exported (`SNNModels.sigmoid_rate`).
"""
sigmoid_rate(x, param::SigmoidRateParameter) = _sigmoid_kernel(x, param.rmax / 2, param.β / 2, param.θ)

# ── Population ────────────────────────────────────────────────────────────────

@doc raw"""
    SigmoidRate(; N = 100, param = SigmoidRateParameter(), name = "SigmoidRate", kwargs...)

Population of rate units with a time constant and a sigmoid transfer function whose output is a firing rate in
library units (kHz).

# Equations
```math
\tau \frac{dx}{dt} = -x + g + I, \qquad r = F(x) = \frac{r_{max}}{1 + e^{-\beta (x - \theta)}}
```
Time in ms, `r` in kHz (`20Hz == 0.02f0`). The input `x` carries the units of whatever drives it (e.g. mV for a mean
membrane input); `β` is in units of 1/[x], `θ` in units of [x]. `g` is the input written by the connections in the
previous step, `I` an external input.

# Integration
Forward Euler, `x += dt/τ * (-x + g + I)`, then `r = F(x)`, then `g = 0`: `g` is the input of one step, written by the
connections after the population update (`RateSynapse`, `SpikeRateSynapse`). Use `I` for a constant input. The scheme
is stable for `dt < 2τ` and accurate for `dt ≪ τ` (not checked). The population has no `fire` field: `:x`, `:r`, `:g`
can be recorded; populations are recorded right after their update, so a recorded `:g` is zero.

# Inputs and their weights (mean-field reading)
One weight means the same input on every path into a unit:
- `RateSynapse` from rates ``r_j``: input ``\sum_j W_{ij} r_j``;
- `SpikeRateSynapse` from spike trains ``S_j(t) = \sum_k \delta(t - t_k)``: input ``\sum_j W_{ij} S_j(t)``, whose time
  average is ``\sum_j W_{ij} \nu_j``. A spike of weight ``W`` makes ``x`` jump by ``W/\tau`` (independent of `dt`).
So a rate model with weights ``W`` is the mean field of the same weights on spikes. Weights onto a `SigmoidRate` unit
have units of ``[x]\cdot``ms.

# Fixed points and relation to the Wilson-Cowan equations
The fixed points ``x^* = \sum_j W r^*_j + I`` are those of the activity form ``r^* = F(W r^* + I)``. The model is the
voltage (Amari, Pinto-Ermentrout) form of the Wilson-Cowan equations, without the refractory factor
``(1 - r_{ref}\, r)``. The voltage form is used because spikes (`SpikeRateSynapse`) enter `g` as pulses `W/dt`, which
must enter linearly: in the activity form ``\tau\, dr/dt = -r + F(W r + I)`` the sigmoid would act on the pulse and the
result would depend on `dt`.

An excitatory-inhibitory Wilson-Cowan model is two `SigmoidRate` populations coupled by four `RateSynapse` (see the
example).

# Fields
- `id::String = randstring(12)`, `name::String = "SigmoidRate"`.
- `param::SigmoidRateParameter = SigmoidRateParameter(FT = eltype(VFT))`.
- `N::Int32 = 100`.
- `VFT = Vector{Float32}`: type of the state vectors; `Vector{Float64}` gives a `Float64` population (see `float_type`).
- `x::VFT = zeros(N)`: input variable ([x]); the initial state is deterministic.
- `r::VFT = sigmoid_rate.(x, Ref(param))`: output rate (kHz), in ``[0, r_{max}]``.
- `g::VFT`: input of the step, zeros; the target of the rate connections (any target symbol is mapped to `:g`).
- `I::VFT`: external input ([x]), zeros.
- `records::Dict`.

# References
- Wilson H. R., Cowan J. D. (1972). Excitatory and inhibitory interactions in localized populations of model neurons.
  Biophys. J. 12:1-24, doi:10.1016/S0006-3495(72)86068-5.
- Amari S. (1977). Dynamics of pattern formation in lateral-inhibition type neural fields. Biol. Cybern. 27:77-87,
  doi:10.1007/BF00337259.
- Pinto D. J., Ermentrout G. B. (2001). Spatially structured activity in synaptically coupled neuronal networks: I. Traveling
  fronts and pulses. SIAM J. Appl. Math. 62:206-225, doi:10.1137/S0036139900346453.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
# excitatory-inhibitory Wilson-Cowan pair: weights in mV·ms (inputs in mV, rates in kHz)
param = SNN.SigmoidRateParameter(τ = 20ms, rmax = 100Hz, β = 0.5, θ = 10.0)
E = SNN.SigmoidRate(N = 1, param = param, name = "E")
I = SNN.SigmoidRate(N = 1, param = param, name = "I")
EE = SNN.RateSynapse(E, E; conn = fill(150.0, 1, 1))
EI = SNN.RateSynapse(E, I; conn = fill(200.0, 1, 1))
IE = SNN.RateSynapse(I, E; conn = fill(-250.0, 1, 1))
II = SNN.RateSynapse(I, I; conn = fill(-100.0, 1, 1))
E.I .= 10.0   # steady state: r_E ≈ 59 Hz, r_I ≈ 32 Hz
SNN.monitor!([E, I], [:r])
SNN.sim!([E, I], [EE, EI, IE, II]; duration = 500ms)
```
"""
SigmoidRate

@snn_kw mutable struct SigmoidRate{VFT = Vector{Float32}} <: AbstractPopulation
    id::String = randstring(12)
    name::String = "SigmoidRate"
    param::SigmoidRateParameter = SigmoidRateParameter(FT = eltype(VFT))
    N::Int32 = 100
    x::VFT = zeros(N)
    r::VFT = sigmoid_rate.(x, Ref(param))
    g::VFT = zeros(N)
    I::VFT = zeros(N)
    records::Dict = Dict()
end

# one precision per population (see `IF`)
function snn_kw_finalize(::Type{T}, f::NamedTuple) where {T<:SigmoidRate}
    _check_precision("SigmoidRate", _state_float(T, :x), "param" => f.param)
    return f
end

# ── Connection target ─────────────────────────────────────────────────────────

# every connection writes into `g` whatever symbol it asks for; the second value is the rate (the "membrane" read by
# the connections)
function synaptic_target(
    targets::Dict,
    post::T,
    sym = nothing,
    target = nothing,
) where {T<:SigmoidRate}
    push!(targets, :sym => :g)
    return post.g, post.r
end

# ── Step ──────────────────────────────────────────────────────────────────────

"""
    integrate!(p::SigmoidRate, param::SigmoidRateParameter, dt)

One forward-Euler step: `x += dt/τ * (-x + g + I)`, `r = F(x)`, then `g = 0` (see `SigmoidRate`).
"""
function integrate!(p::SigmoidRate, param::SigmoidRateParameter, dt_::AbstractFloat)
    dt = _step_dt(p, dt_)   # in the precision of the population
    @unpack N, x, r, g, I = p
    _check_state_lengths(N, x, r, g, I)

    # constants of the loop, hoisted (the same arithmetic as `sigmoid_rate`)
    k = dt / param.τ
    h = param.β / 2
    half = param.rmax / 2
    θ = param.θ

    @inbounds @simd for i = 1:N
        xi = x[i] + k * (-x[i] + g[i] + I[i])
        x[i] = xi
        r[i] = _sigmoid_kernel(xi, half, h, θ)
        g[i] = zero(eltype(g)) # g is the input of this step (connections add to it)
    end
    return nothing
end

export SigmoidRate, SigmoidRateParameter
