@doc raw"""
    ExtendedIFParameter{FT = Float32}(; Cm = 250pF, Vt = -40mV, Vr = -65mV, El = -70mV,
                                       gl = 10nS, τe = 6ms, τi = 20ms, E_i = -75mV,
                                       E_e = 0mV, τabs = 5ms, α = 0)

Parameters of `ExtendedIF`, a conductance-based integrate-and-fire neuron with three synaptic
conductances (excitatory, PV-like and SST-like inhibition) and a multiplicative
excitation-SST interaction term.

# Fields
- `Cm::FT = 250pF`: membrane capacitance (pF).
- `Vt::FT = -40mV`: spike threshold (mV).
- `Vr::FT = -65mV`: reset potential (mV).
- `El::FT = -70mV`: leak reversal potential (mV).
- `gl::FT = 10nS`: leak conductance (nS); the code marks this value as arbitrary.
- `τe::FT = 6ms`: decay time constant of `g_Exc` (ms).
- `τi::FT = 20ms`: decay time constant of `g_PV` and `g_SST` (ms).
- `E_i::FT = -75mV`: inhibitory reversal potential (mV), used by both PV and SST conductances.
- `E_e::FT = 0mV`: excitatory reversal potential (mV).
- `τabs::FT = 5ms`: absolute refractory period (ms).
- `α::FT = 0.0`: strength of the interaction term ``-α\, g_E\, g_{SST} (E_e - v)``
  (1/nS, i.e. GΩ: 70 MΩ is `0.07`); `0` disables it.

# References
Del Rosario J., Coletta S., Kim S. H. et al. (2025), see `ExtendedIF`. The defaults of `Cm`, `Vt`, `Vr`, `El`, `τe`, `τi`,
`E_i`, `E_e` and `τabs` are the values of its Table 2. The paper uses `α` = 40 to 80 MΩ, for excitatory neurons only.
"""
ExtendedIFParameter

@snn_kw struct ExtendedIFParameter{FT = Float32} <: AbstractGeneralizedIFParameter
    Cm::FT = 250pF
    Vt::FT = -40mV
    Vr::FT = -65mV
    El::FT = -70mV
    gl::FT = 10.0nS # ! THIS PARAMETER IS ARBITRARY
    τe::FT = 6ms # Decay time for excitatory synapses
    τi::FT = 20ms # Decay time for inhibitory synapses
    E_i::FT = -75mV # Reversal potential
    E_e::FT = 0mV # Reversal potential
    τabs::FT = 5ms # Absolute refractory period
    α::FT = 0.0 # Dendritic interaction term
end

snn_kw_finalize(::Type{<:ExtendedIFParameter}, f::NamedTuple) =
    _require_nonnegative("ExtendedIFParameter", _require_positive("ExtendedIFParameter", f, :Cm, :τe, :τi), :τabs)

@doc raw"""
    ExtendedIF(; N = 100, param = ExtendedIFParameter(), name = "ExtendedIF", kwargs...)

Conductance-based integrate-and-fire population with excitatory (`g_Exc`), PV (`g_PV`) and SST
(`g_SST`) conductances and an optional multiplicative interaction between excitation and SST
inhibition. Unlike `IF` and `AdEx`, it has no `synapse` field: the conductances are fields of the
population and decay exponentially. Connections
target one of the conductances: `SpikingSynapse(pre, post, sym; conn)` with `sym` in `:g_Exc`,
`:g_PV`, `:g_SST`; `:ge`/`:glu` are mapped to `:g_Exc` and `:gi`/`:gaba` to `:g_PV`. A spike of
weight ``w`` (nS) increments the conductance by ``w``.

# Equations
```math
\begin{aligned}
C_m \frac{dv}{dt} &= g_l (E_l - v) + g_E (E_e - v) + g_{PV} (E_i - v) + g_{SST} (E_i - v)
                    - \alpha\, g_E\, g_{SST} (E_e - v) + I \\
\frac{dg_E}{dt} &= -\frac{g_E}{\tau_e}, \qquad
\frac{dg_{PV}}{dt} = -\frac{g_{PV}}{\tau_i}, \qquad
\frac{dg_{SST}}{dt} = -\frac{g_{SST}}{\tau_i}
\end{aligned}
```
Spike when ``v > V_t``, then ``v \leftarrow V_r`` and refractoriness for `τabs`.

# Integration
`integrate!` first updates each neuron with the present conductances, then decays the conductances (forward Euler), so that the time
integral of a conductance after a spike of weight ``w`` is exactly ``w\,\tau``. Each neuron:
if `tabs > 0` the neuron is refractory (`fire = false`, `tabs -= 1`, ``v`` unchanged); otherwise
one forward-Euler step of ``v``, threshold test, reset to `Vr` and `tabs = refractory_steps(τabs, dt)`.

# Fields
- `id::String = randstring(12)`, `name::String = "ExtendedIF"`.
- `param::ExtendedIFParameter = ExtendedIFParameter()`.
- `N::Int32 = 100`.
- `v::VFT`: membrane potential (mV), uniform in `[Vr, Vt]`. `VFT = Vector{Float64}` gives a `Float64` population (see `float_type`).
- `g_Exc`, `g_PV`, `g_SST`: conductances (nS), zeros.
- `tabs`: refractory counters (steps, stored in the float type of the state), zeros.
- `w`: unused by the dynamics, zeros.
- `fire::Vector{Bool}`; `I`: external current (pA); `records::Dict`.
- `spikes::SpikeIndex`: neurons that fired in the step (see `spike_index`).
- `Δv`, `Δv_temp`: unused buffers.

# References
Del Rosario J., Coletta S., Kim S. H., Mobille Z., Peelman K., Williams B., Otsuki A. J., Del Castillo Valerio A., Worden K.,
Blanpain L. T., Lovell L., Choi H., Haider B. (2025). Lateral inhibition in V1 controls neural and perceptual contrast
sensitivity. Nat. Neurosci. 28:836-847, doi:10.1038/s41593-025-01888-4 (Eqs. 6 and 7). Two conventions differ: the paper prints
the interaction term with a plus sign, here it is subtracted, so that `α > 0` weakens excitation; the paper divides the
synaptic weights by the time constants, here a spike adds ``w`` to the conductance.
The interaction term follows Li S., Liu N., Zhang X., McLaughlin D. W., Zhou D., Cai D. (2019). Dendritic computations captured
by an effective point neuron model. PNAS 116:15244-15252, doi:10.1073/pnas.1904463116.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.ExtendedIF(N = 10, param = SNN.ExtendedIFParameter(α = 0.01))
E.I .= 400pA
SNN.monitor!(E, [:v, :fire])
SNN.sim!([E]; duration = 100ms)
```
"""
ExtendedIF

@snn_kw mutable struct ExtendedIF{
    VFT = Vector{Float32},
    VBT = Vector{Bool},
    IFT<:AbstractGeneralizedIFParameter,
} <: AbstractGeneralizedIF
    id::String = randstring(12)
    name::String = "ExtendedIF"
    param::IFT = ExtendedIFParameter(FT = eltype(VFT))
    N::Int32 = 100
    v::VFT = param.Vr .+ rand(N) .* (param.Vt - param.Vr)
    g_Exc::VFT = zeros(N)
    g_PV::VFT = zeros(N)
    g_SST::VFT = zeros(N)
    tabs::VFT = zeros(N)
    w::VFT = zeros(N)
    fire::VBT = zeros(Bool, N)
    spikes::SpikeIndex = owned_spike_index(N)
    I::VFT = zeros(N)
    records::Dict = Dict()
    Δv::VFT = zeros(eltype(VFT), N)
    Δv_temp::VFT = zeros(eltype(VFT), N)
end

function integrate!(p::ExtendedIF, param::ExtendedIFParameter, dt_::AbstractFloat)
    dt = _step_dt(p, dt_)   # in the precision of the population
    update_neuron!(p, param, dt)       # reads the spikes the connections added since the last step, before they decay
    update_synapses!(p, param, dt)
end

# Branchless: the membrane update is evaluated for every neuron and discarded with `ifelse` for the refractory ones.
function update_neuron!(p::ExtendedIF, param::ExtendedIFParameter, dt::AbstractFloat)
    @unpack N, v, g_Exc, g_PV, g_SST, w, I, tabs, fire = p
    @unpack El, E_i, E_e, gl, α, Vt, Vr, τabs, Cm = param
    _check_state_lengths(N, v, g_Exc, g_PV, g_SST, I, tabs, fire)
    nabs = convert(eltype(tabs), refractory_steps(τabs, dt))    # refractory steps, loop invariant
    one_ = one(eltype(tabs))
    @inbounds @simd for i = 1:N
        ti = tabs[i]
        vi = v[i]
        refr = ti > 0
        # Membrane potential
        dv =
            (
                gl * (El - vi) +
                g_Exc[i] * (E_e - vi) +
                g_PV[i] * (E_i - vi) +
                g_SST[i] * (E_i - vi) +
                -α * g_Exc[i] * g_SST[i] * (E_e - vi) +
                + I[i] # synaptic term
                # 0
            ) / Cm
        vn = vi + dt * dv
        spk = !refr & (vn > Vt)
        fire[i] = spk
        v[i] = ifelse(refr, vi, ifelse(spk, Vr, vn))
        # Absolute refractory period
        tabs[i] = ifelse(refr, ti - one_, ifelse(spk, nabs, ti))
    end
end

function update_synapses!(p::ExtendedIF, param::ExtendedIFParameter, dt::AbstractFloat)
    @unpack N, g_Exc, g_PV, g_SST = p
    @unpack τe, τi = param
    _check_state_lengths(N, g_Exc, g_PV, g_SST)
    @inbounds @simd for i = 1:N
        g_Exc[i] += dt * (-g_Exc[i] / τe)
        g_PV[i] += dt * (-g_PV[i] / τi)
        g_SST[i] += dt * (-g_SST[i] / τi)
    end
end

function synaptic_target(
    targets::Dict,
    post::T,
    sym::Symbol,
    target = nothing,
) where {T<:ExtendedIF}
    sym = sym in (:ge, :glu) ? :g_Exc : sym in (:gi, :gaba) ? :g_PV : sym
    sym in (:g_Exc, :g_PV, :g_SST) ||
        throw(ArgumentError("ExtendedIF connections target :g_Exc, :g_PV or :g_SST, got :$sym"))
    g = getfield(post, sym)
    v_post = getfield(post, :v)
    push!(targets, :sym => sym)
    return g, v_post
end

# one precision per population (see `IF`)
function snn_kw_finalize(::Type{T}, f::NamedTuple) where {T<:ExtendedIF}
    _check_precision("ExtendedIF", _state_float(T, :v), "param" => f.param)
    return f
end

export ExtendedIF, ExtendedIFParameter, update_neuron!, update_synapses!
