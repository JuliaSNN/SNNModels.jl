abstract type AbstractConfavreux2025 <: AbstractSynapseParameter end

@doc raw"""
    Confavreux2025Synapse(; τAMPA = 5ms, τNMDA = 100ms, τGABA = 10ms,
                            E_i = -80mV, E_e = 0mV, α = 0.23)

Conductance-based synapse with an AMPA, a slow NMDA-like and a GABA conductance, in which the
NMDA conductance is a low-pass filtered copy of the AMPA conductance and excitation is a
fixed mixture of the two. There is no magnesium block.

# Equations
```math
\frac{dg_{AMPA}}{dt} = -\frac{g_{AMPA}}{\tau_{AMPA}} + \sum_k w_k\,\delta(t - t_k), \qquad
\frac{dg_{GABA}}{dt} = -\frac{g_{GABA}}{\tau_{GABA}} + \sum_k w_k\,\delta(t - t_k), \qquad
\tau_{NMDA}\frac{dg_{NMDA}}{dt} = g_{AMPA} - g_{NMDA}
```
```math
I_{syn} = \left(\alpha\, g_{AMPA} + (1-\alpha)\, g_{NMDA}\right)(V - E_e) + g_{GABA}\,(V - E_i)
```
where the sums run over the excitatory (resp. inhibitory) spikes received, with weights
``w_k`` (nS): a spike of weight ``w`` increments the conductance by ``w``, as in the other
synapse models.

# Integration
Forward Euler, in this order: `gAMPA += -dt gAMPA/τAMPA + glu`,
`gGABA += -dt gGABA/τGABA + gaba` (`glu`, `gaba`: sum of the weights received in the step),
`gNMDA += dt (gAMPA - gNMDA)/τNMDA` (with the updated `gAMPA`). The time integral of the conductances after a unit input is exactly
`τAMPA` (AMPA and NMDA) and `τGABA`; `dt` must be below every time constant (see `DoubleExpSynapse`).

# Fields
- `τAMPA::FT = 5ms`: decay time constant of the AMPA conductance (ms).
- `τNMDA::FT = 100ms`: time constant of the NMDA low-pass filter (ms).
- `τGABA::FT = 10ms`: decay time constant of the GABA conductance (ms).
- `E_i::FT = -80mV`: inhibitory reversal potential (mV).
- `E_e::FT = 0mV`: excitatory reversal potential (mV).
- `α::FT = 0.23`: fraction of the excitatory conductance carried by AMPA (the NMDA share is
  ``1 - \alpha``).

`FT` defaults to `Float32`. State variables: `Confavreux2025SynapseVars`.

# References
Confavreux B, Harrington Z, Kania M, Ramesh P, Krouglova AN, Bozelos P, Macke JH, Saxe AM, Goncalves PJH, Vogels TP (2025).
Memory by a thousand rules: Automated discovery of multi-type plasticity rules reveals variety and degeneracy at the heart of
learning. bioRxiv, doi:10.1101/2025.05.28.656584. The time constants, the reversal potentials and `α` are the values of the paper.
Its plasticity rule is `STDPConfavreux2025`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS),
           synapse = SNN.Confavreux2025Synapse())
```
"""
Confavreux2025Synapse

@snn_kw struct Confavreux2025Synapse{FT = Float32} <: AbstractConfavreux2025
    τAMPA::FT = 5ms # Decay time of the AMPA conductance
    τNMDA::FT = 100ms # Time constant of the NMDA low-pass filter
    τGABA::FT = 10ms # Decay time of the GABA conductance
    E_i::FT = -80mV # Reversal potential inhibitory synapses
    E_e::FT = 0mV #Reversal potential excitatory synapses
    α::FT = 0.23 # AMPA fraction of the excitatory conductance
end

snn_kw_finalize(::Type{<:Confavreux2025Synapse}, f::NamedTuple) = _require_positive("Confavreux2025Synapse", f, :τAMPA, :τNMDA, :τGABA)

"""
    Confavreux2025SynapseVars{VFT} <: AbstractSynapseVariable

State variables of `Confavreux2025Synapse`.

# Fields
- `N::Int = 100`: number of neurons.
- `gAMPA::VFT`: AMPA conductance (nS).
- `gNMDA::VFT`: NMDA conductance (nS).
- `gGABA::VFT`: GABA conductance (nS).
"""
Confavreux2025SynapseVars

@snn_kw struct Confavreux2025SynapseVars{VFT = Vector{Float32}} <: AbstractSynapseVariable
    N::Int = 100
    gAMPA::VFT = zeros(eltype(VFT), N)
    gNMDA::VFT = zeros(eltype(VFT), N)
    gGABA::VFT = zeros(eltype(VFT), N)
end

function synaptic_variables(synapse::Confavreux2025Synapse, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    return Confavreux2025SynapseVars(; N = N, VFT = Vector{FT})
end

function update_synapses!(
    p::P,
    synapse::T,
    receptors::RECT,
    synvars::Confavreux2025SynapseVars,
    dt::AbstractFloat,
) where {P<:AbstractGeneralizedIF,T<:AbstractConfavreux2025,RECT<:NamedTuple}
    @unpack N, gAMPA, gNMDA, gGABA = synvars
    @unpack τAMPA, τNMDA, τGABA = synapse
    @unpack gaba, glu = receptors
    @inbounds @simd for i ∈ 1:N
        gAMPA[i] += -dt * gAMPA[i] / τAMPA + glu[i]
        gGABA[i] += -dt * gGABA[i] / τGABA + gaba[i]
        gNMDA[i] += dt * (gAMPA[i] - gNMDA[i])/ τNMDA
    end
    fill!(glu, zero(eltype(glu)))
    fill!(gaba, zero(eltype(gaba)))
end


@inline function synaptic_current!(
    p::T,
    synapse::Confavreux2025Synapse,
    synvars::Confavreux2025SynapseVars,
    v::VT1, # membrane potential
    syncurr::VT2, # synaptic current
) where {T<:AbstractPopulation,VT1<:AbstractVector,VT2<:AbstractVector}
    @unpack gAMPA, gNMDA, gGABA = synvars
    @unpack E_e, E_i, α = synapse
    @unpack N = p
    @inbounds @simd for i ∈ 1:N
        syncurr[i] = (α * gAMPA[i] + (1 - α)*gNMDA[i]) * (v[i] - E_e) + gGABA[i] * (v[i] - E_i)
    end
end

export Confavreux2025Synapse