abstract type AbstractCurrentParameter <: AbstractSynapseParameter end

@doc raw"""
    CurrentSynapse(; τe = 6ms, τi = 2ms)

Current-based synapse with single-exponential kinetics for the excitatory (`glu`) and the
inhibitory (`gaba`) inputs.

The weights of the presynaptic spikes are added instantaneously to the synaptic variables
``g_e`` and ``g_i``, which then decay exponentially. They are currents (pA), not conductances:
the synaptic current does not depend on the membrane potential.

# Equations
```math
\frac{dg_e}{dt} = -\frac{g_e}{\tau_e} + \sum_k w_k\,\delta(t - t_k), \qquad
\frac{dg_i}{dt} = -\frac{g_i}{\tau_i} + \sum_k w_k\,\delta(t - t_k)
```
```math
I_{syn} = -(g_e - g_i)
```
so that with the neuron convention ``C\,dV/dt = \ldots - I_{syn}`` excitation depolarises and
inhibition hyperpolarises (inhibitory weights are positive).

# Integration
Exact for a decay from one input to the next, at any `dt`. The input ``w`` received in a step enters as the mean over the step of the
exponential it starts, so that the current used in a step is its exact mean over that step and the time integral of the current is exactly
``w\,\tau``:
```math
g \leftarrow g\, e^{-dt/\tau} + c\, w, \qquad c = \frac{\tau}{dt}\left(1 - e^{-dt/\tau}\right)
```
A unit input therefore appears in `ge` as `c` in the step in which it arrives (0.99 for `τ = 6` ms and 0.88 for `τ = 0.5` ms at
`dt = 0.125` ms). The receptor buffers are then zeroed.

# Fields
- `τe::FT = 6ms`: decay time constant of the excitatory current (ms).
- `τi::FT = 2ms`: decay time constant of the inhibitory current (ms).

`FT` defaults to `Float32`. State variables: `CurrentSynapseVars`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.CurrentSynapse(τe = 5ms, τi = 10ms))
```
"""
CurrentSynapse

@snn_kw struct CurrentSynapse{FT = Float32} <: AbstractCurrentParameter
    τe::FT = 6ms # Decay time for excitatory synapses
    τi::FT = 2ms # Decay time for inhibitory synapses
end

snn_kw_finalize(::Type{<:CurrentSynapse}, f::NamedTuple) = _require_positive("CurrentSynapse", f, :τe, :τi)

"""
    CurrentSynapseVars{VFT} <: AbstractSynapseVariable

State variables of `CurrentSynapse`, created by `synaptic_variables(::CurrentSynapse, N)`.

# Fields
- `N::Int = 100`: number of neurons.
- `ge::VFT`: excitatory synaptic current (pA), one entry per neuron.
- `gi::VFT`: inhibitory synaptic current (pA), one entry per neuron.
"""
CurrentSynapseVars
@snn_kw struct CurrentSynapseVars{VFT = Vector{Float32}} <: AbstractSynapseVariable
    N::Int = 100
    ge::VFT = zeros(eltype(VFT), N)
    gi::VFT = zeros(eltype(VFT), N)
end

function synaptic_variables(synapse::CurrentSynapse, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    return CurrentSynapseVars(; N = N, VFT = Vector{FT})
end

@inline function update_synapses!(
    p::P,
    param::T,
    receptors::RECT,
    synvars::CurrentSynapseVars,
    dt::AbstractFloat,
) where {P<:AbstractGeneralizedIF,T<:AbstractCurrentParameter,RECT<:NamedTuple}
    update_synapses!(p, param, receptors, synvars, dt, 1:Int(input_N(p)))
end

# Decay `exp(-dt/τ)` over one step and mean over the step `τ (1 - exp(-dt/τ)) / dt` of an exponential that starts at 1, computed in
# Float64 and rounded to `FT`
@inline function _exp_step_mean(::Type{FT}, τ, dt) where {FT<:AbstractFloat}
    x = Float64(dt) / Float64(τ)
    return FT(exp(-x)), FT(-expm1(-x) / x)
end

# Chunk method: the neurons `rng` only; clears the spike buffers of the same neurons.
function update_synapses!(
    p::P,
    param::T,
    receptors::RECT,
    synvars::CurrentSynapseVars,
    dt::AbstractFloat,
    rng::UnitRange{Int},
) where {P<:AbstractGeneralizedIF,T<:AbstractCurrentParameter,RECT<:NamedTuple}
    @unpack glu, gaba = receptors
    @unpack N, ge, gi = synvars
    @unpack τe, τi = param
    # decay over the step and mean over the step of a unit input, the same for all neurons
    (Ee, ce), (Ei, ci) = _exp_step_mean(eltype(ge), τe, dt), _exp_step_mean(eltype(gi), τi, dt)
    @inbounds @simd for i ∈ rng
        ge[i] = Ee * ge[i] + ce * glu[i]
        gi[i] = Ei * gi[i] + ci * gaba[i]
    end
    z = zero(eltype(glu))
    @inbounds @simd for i ∈ rng
        glu[i] = z
        gaba[i] = z
    end
end

@inline function synaptic_current!(
    p::P,
    param::T,
    synvars::CurrentSynapseVars,
) where {P<:AbstractGeneralizedIF,T<:AbstractCurrentParameter}
    @unpack N, v, syn_curr = p
    @unpack ge, gi = synvars
    @inbounds @simd for i ∈ 1:input_N(p)
        syn_curr[i] = -(ge[i] - gi[i])
    end
end

@inline function synaptic_current!(
    p::P,
    synapse::T,
    synvars::AbstractSynapseVariable,
    v::VT1, # membrane potential
    syncurr::VT2, # synaptic current
    rng::UnitRange{Int} = 1:Int(input_N(p)),
) where {
    P<:AbstractGeneralizedIF,
    T<:AbstractCurrentParameter,
    VT1<:AbstractVector,
    VT2<:AbstractVector,
}
    @unpack ge, gi = synvars
    @inbounds @simd for i ∈ rng
        syncurr[i] = -(ge[i] - gi[i])
    end
end

_chunk_synapse(::AbstractCurrentParameter) = true

export CurrentSynapse
