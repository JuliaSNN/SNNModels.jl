#=
GLIF: population of generalized leaky integrate-and-fire neurons (Teeter et al. 2018, Allen Institute levels 1 to 5).

Inputs: the parameters `GLIFParameter`, a synapse model (default `AlphaCurrentSynapse`), the external current `I` and the
spikes delivered by the connections into the receptor buffers.
Outputs: the state (`v`, the threshold components `θs`, `θv`, the total threshold `θ`, the after-spike currents `asc`) and
the spikes (`fire`, `spikes`) of every step.
The generic step `integrate!` of `AbstractGeneralizedIF` (gif.jl) calls the synapse update, the synaptic current and
`update_neuron!` defined here.
=#

@doc raw"""
    GLIF(; N = 100, param = GLIFParameter(), synapse = AlphaCurrentSynapse(), name = "GLIF", kwargs...)

Population of generalized leaky integrate-and-fire neurons of Teeter et al. 2018 (Nat Commun 9:709), the point models of
the Allen Cell Types Database: LIF, LIF-R, LIF-ASC, LIF-R-ASC and LIF-R-ASC-A (levels 1 to 5, chosen by the flags of
`GLIFParameter`, which also gives the equations).

# Integration
The model is linear between spikes and is integrated exactly for an input held constant over the step. One step ``h``:
1. the synapse is updated and gives the mean synaptic current of the step, ``\bar I_{syn}``
   (exact for `AlphaCurrentSynapse`);
2. for a neuron that is not refractory, with ``U = V - E_l`` and the total input
   ``I_{tot} = I + \sum_j \bar I_j - \bar I_{syn}`` (``\bar I_j`` the exact step mean of the after-spike current ``I_j``):
   ```math
   \begin{aligned}
   U &\leftarrow U e^{-h g_l/C} + \frac{I_{tot}}{g_l}\left(1 - e^{-h g_l/C}\right) \\
   \theta_v &\leftarrow e^{-b_v h}\,\theta_v + \frac{a_v}{b_v}\left(1 - e^{-b_v h}\right)\beta
             + a_v\,\frac{e^{-h g_l/C} - e^{-b_v h}}{b_v - g_l/C}\,(U_0 - \beta), \qquad \beta = I_{tot}/g_l \\
   \theta_s &\leftarrow e^{-b_s h}\,\theta_s, \qquad I_j \leftarrow e^{-k_j h} I_j
   \end{aligned}
   ```
   (``U_0`` the value at the start of the step). The voltage threshold follows ``V`` whatever drives it, the synaptic
   current included.
3. the neuron spikes if ``V > V_t + \theta_s + \theta_v`` with the new values. It is then reset with the voltage that
   crossed the threshold, ``V \leftarrow E_l + f_v (V - E_l) + \delta_v`` (``V_r`` without R),
   ``\theta_s \leftarrow \theta_s e^{-b_s t_{ref}} + a_s``, ``I_j \leftarrow r_j I_j e^{-k_j t_{ref}} + \delta I_j``, and
   stays refractory for `round(t_ref / h)` steps, during which ``V``, ``\theta_s``, ``\theta_v`` and ``I_j`` are frozen
   (their decay over ``t_{ref}`` is the one applied at the reset). The synapses keep evolving.
   With R the reset depends on how far the voltage overshot the threshold in the step: a large one-step input (an
   overshoot of tens of mV) gives a reset that can lie above the threshold, and the neuron fires again right after the
   refractory period (the "bad reset" of the Allen SDK). Physiological inputs at ``h \le 0.1`` ms stay far from this.

The step is second order in ``h`` for smooth input and exact for constant input. The coefficients are computed in Float64
from `dt` at every step (outside the neuron loop) and rounded to the precision of the population.

## Relation to the Allen SDK and to NEST `glif_psc`
- Allen SDK (the simulator of the fits): forward Euler for ``V`` with the after-spike currents taken at the start of the step;
  the same reset with the voltage that crossed the threshold and the same refractory rule (`spike_cut_length` steps). The
  two schemes agree as ``h \to 0``.
- NEST `glif_psc`: exact propagators for ``V`` under the alpha currents (here: the exact step mean, a difference of order
  ``h^2``); the reset uses the voltage of the previous step (here: the crossing voltage, as in the SDK); the voltage threshold
  ignores the synaptic current (here: included); a spike acts on ``V`` from the step after its arrival and the external
  current is delayed by one step (here: both act in the step in which they arrive, as for every population of the library).

# Fields
- `param::GLIFParameter`: neuron parameters (with the level flags).
- `synapse = AlphaCurrentSynapse()`: synapse model; any current- or conductance-based model of the library works.
- `id::String`, `name::String = "GLIF"`, `N::Int32 = 100`.
- `v::VFT`: membrane potential (mV), initialised to `El`.
- `θs::VFT`, `θv::VFT`: spike and voltage components of the threshold (mV), zeros.
- `θ::VFT`: total threshold ``V_t + \theta_s + \theta_v`` (mV), for recording.
- `asc::MFT`: after-spike currents (pA), `N x n_asc` (`n_asc = 0` without ASC), initialised to `asc_init`.
- `asc_sum::VFT`: mean of the summed after-spike currents over the last step (pA).
- `fire::Vector{Bool}`, `spikes::SpikeIndex`, `tabs::Vector{Int}` (refractory steps left, zeros).
- `I::VFT`: external current (pA); `syn_curr::VFT`: synaptic current (pA).
- `synvars`, `receptors`: synaptic state and input buffers (`:r1 .. :rn` for `AlphaCurrentSynapse`).
- `records::Dict`.

`GLIF(N = 10, VFT = Vector{Float64})` is a Float64 population (parameters and synapse follow).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(5))
E.I .= 150pA
SNN.monitor!(E, [:v, :θ, :fire])
SNN.sim!([E]; duration = 500ms)
```
"""
GLIF

@snn_kw struct GLIF{
    IT = Int32,
    VFT = Vector{Float32},
    MFT = Matrix{eltype(VFT)},
    PT<:GLIFParameter,
    SYNT<:AbstractSynapseParameter,
    SYNV<:AbstractSynapseVariable,
    RECT<:NamedTuple,
} <: AbstractGeneralizedIF

    param::PT = GLIFParameter(FT = eltype(VFT))
    synapse::SYNT = AlphaCurrentSynapse(VFT = VFT)

    id::String = randstring(12)
    name::String = "GLIF"
    N::IT = 100

    # membrane and threshold components
    v::VFT = fill(eltype(VFT)(param.El), N)
    θs::VFT = zeros(eltype(VFT), N)
    θv::VFT = zeros(eltype(VFT), N)
    θ::VFT = fill(eltype(VFT)(param.Vt), N)

    # after-spike currents, one column per current (inner loops run over the neurons)
    asc::MFT = _glif_initial_asc(param, N, eltype(VFT))
    asc_sum::VFT = zeros(eltype(VFT), N)

    # spikes and refractoriness
    fire::VBT = zeros(Bool, N)
    spikes::SpikeIndex = owned_spike_index(N)
    tabs::VIT = zeros(Int, N)

    # inputs
    I::VFT = zeros(eltype(VFT), N)
    syn_curr::VFT = zeros(eltype(VFT), N)
    synvars::SYNV = synaptic_variables(synapse, N, eltype(VFT))
    receptors::RECT = synaptic_receptors(synapse, N, eltype(VFT))

    records::Dict = Dict()
end

## Construction helpers

# number of after-spike currents integrated by the population (none when the level has no ASC)
_glif_n_asc(param::GLIFParameter) = param.after_spike_currents ? length(param.asc_k) : 0

function _glif_initial_asc(param::GLIFParameter, N::Integer, ::Type{FT}) where {FT}
    n = _glif_n_asc(param)
    asc = zeros(FT, Int(N), n)
    for j in 1:n
        asc[:, j] .= param.asc_init[j]
    end
    return asc
end

function Population(param::GLIFParameter; synapse::AbstractSynapseParameter = AlphaCurrentSynapse(VFT = Vector{float_type(param)}),
                    N, kwargs...)
    return GLIF(; N, param, synapse, VFT = Vector{float_type(param)}, kwargs...)
end

function synaptic_target(targets::Dict, post::T, sym::Symbol, target = nothing) where {T<:GLIF}
    sym = Symbol(get_synapse_symbol(post.synapse, sym))
    g = getfield(post.receptors, sym)
    push!(targets, :sym => sym)
    return g, getfield(post, :v)
end

# one precision per population; the ASC state matches the parameters
function snn_kw_finalize(::Type{T}, f::NamedTuple) where {T<:GLIF}
    _check_precision("GLIF", _state_float(T, :v), "param" => f.param, "synapse" => f.synapse)
    size(f.asc, 2) == _glif_n_asc(f.param) || throw(ArgumentError(
        "GLIF: `asc` has $(size(f.asc, 2)) columns, the parameters have $(_glif_n_asc(f.param)) after-spike currents"))
    return f
end

_chunk_population(::GLIF) = true

## Step coefficients

# Coefficients of one step `h` that do not depend on the neuron, in Float64 rounded to `FT`. The mechanisms that are off get
# the identity (no decay, no increment), so that one loop serves all levels.
@inline function _glif_coeffs(param::GLIFParameter, dt, ::Type{FT}) where {FT}
    h = Float64(dt)
    C, gl, El = Float64(param.C), Float64(param.gl), Float64(param.El)
    rate_m = gl / C

    # membrane: U' = P33 U + P30 I_tot
    P33 = exp(-h * rate_m)
    P30 = -expm1(-h * rate_m) / gl

    # reset and spike component (R)
    R = param.spike_dependent_threshold
    f_v = R ? Float64(param.f_v) : 0.0
    δv = R ? Float64(param.δv) : Float64(param.Vr) - El
    a_s = R ? Float64(param.a_s) : 0.0
    ds = R ? exp(-Float64(param.b_s) * h) : 1.0
    ds_ref = R ? exp(-Float64(param.b_s) * Float64(param.t_ref)) : 1.0

    # voltage component (A): θv' = Ev θv + Q1 β + Q2 (U0 - β); the difference of exponentials via expm1
    if param.adapting_threshold
        a_v, b_v = Float64(param.a_v), Float64(param.b_v)
        Ev = exp(-b_v * h)
        Q1 = -a_v * expm1(-b_v * h) / b_v
        δ = b_v - rate_m
        Q2 = δ == 0.0 ? a_v * h * Ev : a_v * Ev * expm1(δ * h) / δ
    else
        Ev, Q1, Q2 = 1.0, 0.0, 0.0
    end

    return (P33 = FT(P33), P30 = FT(P30), inv_gl = FT(1 / gl), f_v = FT(f_v), δv = FT(δv), a_s = FT(a_s), ds = FT(ds),
            ds_ref = FT(ds_ref), Ev = FT(Ev), Q1 = FT(Q1), Q2 = FT(Q2), θinf = FT(Float64(param.Vt) - El),
            nabs = round(Int, Float64(param.t_ref) / h))
end

# after-spike current j: decay over the step, mean over the step, kept fraction at a spike (decay over t_ref included)
@inline function _glif_asc_coeffs(param::GLIFParameter, j::Int, dt, ::Type{FT}) where {FT}
    h, k = Float64(dt), Float64(param.asc_k[j])
    decay = exp(-k * h)
    mean = -expm1(-k * h) / (k * h)
    kept = Float64(param.asc_r[j]) * exp(-k * Float64(param.t_ref))
    return FT(decay), FT(mean), FT(kept), FT(param.asc_amp[j])
end

## Update

"""
    update_neuron!(p::GLIF, param::GLIFParameter, dt[, rng])

Neuron stage of the `GLIF` step (see `GLIF` for the scheme): after-spike current means and decay, membrane and threshold
update, spike detection, reset and refractoriness, after-spike current reset. Allocation-free.
"""
function update_neuron!(p::GLIF, param::GLIFParameter, dt::AbstractFloat)
    update_neuron!(p, param, dt, 1:Int(p.N))
end

function update_neuron!(p::GLIF, param::GLIFParameter, dt::AbstractFloat, rng::UnitRange{Int})
    @unpack N, v, θs, θv, θ, asc, asc_sum, I, tabs, fire, syn_curr = p
    _check_state_lengths(N, v, θs, θv, θ, asc_sum, I, tabs, fire, syn_curr)
    FT = eltype(v)
    c = _glif_coeffs(param, dt, FT)

    _glif_asc_step!(asc, asc_sum, tabs, param, dt, rng)
    _glif_membrane_step!(v, θs, θv, θ, fire, tabs, I, asc_sum, syn_curr, FT(param.El), FT(param.Vt), c, rng)
    _glif_asc_reset!(asc, fire, param, dt, rng)
    return nothing
end

# pass 1: step mean of the summed after-spike currents (input of the membrane), then their decay; frozen when refractory
@inline function _glif_asc_step!(asc, asc_sum, tabs, param, dt, rng)
    FT = eltype(asc_sum)
    @inbounds @simd for i in rng
        asc_sum[i] = zero(FT)
    end
    @inbounds for j in axes(asc, 2)
        decay, mean, _, _ = _glif_asc_coeffs(param, j, dt, FT)
        @simd for i in rng
            a = asc[i, j]
            asc_sum[i] += mean * a
            asc[i, j] = ifelse(tabs[i] > 0, a, decay * a)
        end
    end
end

# pass 2: membrane, threshold components, spike and reset; branchless so that the loop vectorises
@inline function _glif_membrane_step!(v, θs, θv, θ, fire, tabs, I, asc_sum, syn_curr, El, Vt, c, rng)
    @inbounds @simd for i in rng
        ti = tabs[i]
        refr = ti > 0

        # exponential integrator with the input held at its step mean
        U0 = v[i] - El
        I_tot = I[i] + asc_sum[i] - syn_curr[i]
        β = I_tot * c.inv_gl
        U = c.P33 * U0 + c.P30 * I_tot
        θv_new = c.Ev * θv[i] + c.Q1 * β + c.Q2 * (U0 - β)
        θs_new = c.ds * θs[i]

        # spike when the new voltage crosses the new threshold; reset from the crossing voltage
        spk = !refr & (U > θs_new + θv_new + c.θinf)
        U_reset = c.f_v * U + c.δv
        θs_reset = c.ds_ref * θs_new + c.a_s

        # refractory neurons keep their state
        U_out = ifelse(refr, U0, ifelse(spk, U_reset, U))
        θs_out = ifelse(refr, θs[i], ifelse(spk, θs_reset, θs_new))
        θv_out = ifelse(refr, θv[i], θv_new)

        v[i] = El + U_out
        θs[i] = θs_out
        θv[i] = θv_out
        θ[i] = Vt + θs_out + θv_out
        fire[i] = spk
        tabs[i] = ifelse(refr, ti - 1, ifelse(spk, c.nabs, ti))
    end
end

# pass 3: after-spike current reset of the neurons that fired
@inline function _glif_asc_reset!(asc, fire, param, dt, rng)
    FT = eltype(asc)
    @inbounds for j in axes(asc, 2)
        _, _, kept, amp = _glif_asc_coeffs(param, j, dt, FT)
        @simd for i in rng
            a = asc[i, j]
            asc[i, j] = ifelse(fire[i], amp + kept * a, a)
        end
    end
end

export GLIF
