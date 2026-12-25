abstract type AbstractSinExpParameter <: AbstractSynapseParameter end

@doc raw"""
    SingleExpSynapse(; τe = 6ms, τi = 0.5ms, E_i = -75mV, E_e = 0mV, gsyn_e = 1, gsyn_i = 1)

Conductance-based synapse with single-exponential kinetics, one excitatory and one inhibitory
conductance per neuron.

# Equations
```math
\frac{dg_e}{dt} = -\frac{g_e}{\tau_e} + \sum_k w_k\,\delta(t - t_k), \qquad
\frac{dg_i}{dt} = -\frac{g_i}{\tau_i} + \sum_k w_k\,\delta(t - t_k)
```
```math
I_{syn} = g_{syn,e}\, g_e\,(V - E_e) + g_{syn,i}\, g_i\,(V - E_i)
```

# Integration
Exact for a decay from one input to the next, at any `dt`. The input ``w`` received in a step enters as the mean over the step of the
exponential it starts, so that the conductance used in a step is its exact mean over that step and the time integral of the conductance is exactly
``w\,\tau``:
```math
g \leftarrow g\, e^{-dt/\tau} + c\, w, \qquad c = \frac{\tau}{dt}\left(1 - e^{-dt/\tau}\right)
```
A unit input therefore appears in `ge` as `c` in the step in which it arrives (0.99 for `τ = 6` ms and 0.88 for `τ = 0.5` ms at
`dt = 0.125` ms). The receptor buffers are then zeroed.

# Fields
- `τe::FT = 6ms`: decay time constant of the excitatory conductance (ms).
- `τi::FT = 0.5ms`: decay time constant of the inhibitory conductance (ms).
- `E_i::FT = -75mV`: inhibitory reversal potential (mV).
- `E_e::FT = 0mV`: excitatory reversal potential (mV).
- `gsyn_e::FT = 1.0`: scaling of the excitatory conductance (dimensionless; weights are in nS).
- `gsyn_i::FT = 1.0`: scaling of the inhibitory conductance (dimensionless).

`FT` defaults to `Float32`. State variables: `SingleExpSynapseVars`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.SingleExpSynapse(τe = 5ms, τi = 10ms))
```
"""
SingleExpSynapse

@snn_kw struct SingleExpSynapse{FT = Float32} <: AbstractSinExpParameter
    ## Synapses
    τe::FT = 6ms # Decay time for excitatory synapses
    τi::FT = 0.5ms # Decay time for inhibitory synapses
    E_i::FT = -75mV # Reversal potential excitatory synapses
    E_e::FT = 0mV # Reversal potential excitatory synapses
    gsyn_e::FT = 1.0 #norm_synapse(τre, τde) # Synaptic conductance for excitatory synapses
    gsyn_i::FT = 1.0 #norm_synapse(τri, τdi) # Synaptic conductance for inhibitory synapses
end

snn_kw_finalize(::Type{<:SingleExpSynapse}, f::NamedTuple) = _require_positive("SingleExpSynapse", f, :τe, :τi)

"""
    SingleExpSynapseVars{VFT} <: AbstractSynapseVariable

State variables of `SingleExpSynapse`, created by `synaptic_variables(::SingleExpSynapse, N)`.

# Fields
- `N::Int = 100`: number of neurons.
- `ge::VFT`: excitatory conductance (nS).
- `gi::VFT`: inhibitory conductance (nS).
"""
SingleExpSynapseVars

@snn_kw struct SingleExpSynapseVars{VFT = Vector{Float32}} <: AbstractSynapseVariable
    N::Int = 100
    ge::VFT = zeros(eltype(VFT), N)
    gi::VFT = zeros(eltype(VFT), N)
end

function synaptic_variables(synapse::SingleExpSynapse, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    return SingleExpSynapseVars(; N = N, VFT = Vector{FT})
end

function update_synapses!(
    p::P,
    synapse::T,
    receptors::RECT,
    synvars::SingleExpSynapseVars,
    dt::AbstractFloat,
) where {P<:AbstractGeneralizedIF,T<:AbstractSinExpParameter,RECT<:NamedTuple}
    update_synapses!(p, synapse, receptors, synvars, dt, 1:Int(synvars.N))
end

# Chunk method: the neurons `rng` only; clears the spike buffers of the same neurons.
function update_synapses!(
    p::P,
    synapse::T,
    receptors::RECT,
    synvars::SingleExpSynapseVars,
    dt::AbstractFloat,
    rng::UnitRange{Int},
) where {P<:AbstractGeneralizedIF,T<:AbstractSinExpParameter,RECT<:NamedTuple}
    @unpack ge, gi = synvars
    @unpack τe, τi = synapse
    @unpack glu, gaba = receptors
    # decay over the step and mean over the step of a unit input, the same for all neurons
    (Ee, ce), (Ei, ci) = _exp_step_mean(eltype(ge), τe, dt), _exp_step_mean(eltype(gi), τi, dt)
    @inbounds @simd for i ∈ rng
        ge[i] = Ee * ge[i] + ce * glu[i]
        gi[i] = Ei * gi[i] + ci * gaba[i]
    end
    z = zero(eltype(glu))
    @inbounds for i ∈ rng
        glu[i] = z
        gaba[i] = z
    end
end

@inline function synaptic_current!(
    p::P,
    synapse::T,
    synvars::SingleExpSynapseVars,
    v::VT1, # membrane potential
    syncurr::VT2, # synaptic current
    rng::UnitRange{Int} = 1:Int(p.N),
) where {
    P<:AbstractGeneralizedIF,
    T<:AbstractSinExpParameter,
    VT1<:AbstractVector,
    VT2<:AbstractVector,
}
    @unpack gsyn_e, gsyn_i, E_e, E_i = synapse
    @unpack ge, gi = synvars
    @inbounds @simd for i ∈ rng
        syncurr[i] = ge[i] * (v[i] - E_e) * gsyn_e + gi[i] * (v[i] - E_i) * gsyn_i
    end
end

_chunk_synapse(::AbstractSinExpParameter) = true

export SingleExpSynapse
