#=
AlphaCurrentSynapse: current-based synapse with any number of alpha-function receptors.

Purpose: the synapse of the BMTK/NEST `glif_psc` and `iaf_psc_alpha` point networks, where each connection selects one
receptor port by index (`receptor_type`) and carries a signed current weight (pA). Usable by every generalized IF
population (`IF`, `AdEx`, `GLIF`).

Inputs: spike weights (pA) written by the connections into the receptor buffers `r1 .. rn` (or the names given).
Outputs: `syn_curr = -I_mean`, where `I_mean` is the exact mean over the step of the summed alpha currents.
=#

@doc raw"""
    AlphaCurrentSynapse(; τ = [2ms], names = (:r1, ..., :rn))

Current-based synapse with `n = length(τ)` receptors, each with alpha-function kinetics of time constant `τ[k]` (ms).
Connections select a receptor by its name (`:r1`, `:r2`, ... by default, or the symbols given in `names`). Weights are
signed currents in pA: a positive weight depolarises, a negative weight hyperpolarises, on any receptor.

# Equations
For receptor ``k`` with time constant ``\tau_k`` and input spikes of weight ``w`` at times ``t_s``:
```math
\frac{dx_k}{dt} = -\frac{x_k}{\tau_k} + \frac{e}{\tau_k} \sum_s w_s\,\delta(t - t_s), \qquad
\frac{dI_k}{dt} = x_k - \frac{I_k}{\tau_k}
```
so that one spike of weight ``w`` gives ``I_k(t) = w \frac{e\,t}{\tau_k} e^{-t/\tau_k}``, with peak ``w`` at ``t = \tau_k``
(the normalisation of NEST `iaf_psc_alpha` and `glif_psc`). The synaptic current is ``I_{syn} = -\sum_k I_k``
(neuron convention ``C\,dV/dt = \ldots - I_{syn}``).

# Integration
Exact. At each step of length ``h``, the input accumulated in the receptor buffers is added to ``x_k`` (as ``w e/\tau_k``);
then the exact mean of ``\sum_k I_k`` over the step is stored in `I_mean` (used by the neuron as the synaptic current of the
step), and ``(x_k, I_k)`` are advanced exactly:
```math
I_k \leftarrow (I_k + h\,x_k)\,e^{-h/\tau_k}, \qquad x_k \leftarrow x_k\,e^{-h/\tau_k}.
```
The mean over the step is ``\bar I_k = I_k\,\tau_k (1 - E_k)/h + x_k\,\tau_k\,[\tau_k (1 - E_k)/h - E_k]``,
``E_k = e^{-h/\tau_k}``. The coefficients are computed in Float64 from `dt` at every step and rounded to the precision of
the population. The receptor buffers are then zeroed.

# Fields
- `τ::VFT = [2ms]`: time constants of the receptors (ms), one per receptor.
- `names::NT`: names of the receptor buffers, default `(:r1, ..., :rn)`.

The precision follows `VFT` (default `Vector{Float32}`; `AlphaCurrentSynapse(VFT = Vector{Float64}, ...)` for Float64).
State variables: `AlphaCurrentSynapseVars`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
syn = SNN.AlphaCurrentSynapse(τ = [5.5ms, 8.5ms, 2.8ms, 5.8ms])     # the BMTK GLIF receptors 1..4
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(3), synapse = syn)
```
"""
AlphaCurrentSynapse

@snn_kw struct AlphaCurrentSynapse{VFT = Vector{Float32}, NT<:Tuple} <: AbstractSynapseParameter
    τ::VFT = [2.0]
    names::NT = _alpha_default_names(length(τ))
end

# `(:r1, :r2, ..., :rn)`
_alpha_default_names(n::Integer) = ntuple(k -> Symbol(:r, k), n)

# one name per receptor, distinct, and positive time constants
function snn_kw_finalize(::Type{T}, f::NamedTuple) where {T<:AlphaCurrentSynapse}
    n = length(f.τ)
    n >= 1 || throw(ArgumentError("AlphaCurrentSynapse needs at least one receptor (τ is empty)"))
    all(>(0), f.τ) || throw(ArgumentError("AlphaCurrentSynapse: every τ must be positive, got $(f.τ)"))
    length(f.names) == n || throw(ArgumentError(
        "AlphaCurrentSynapse: $(length(f.names)) names for $n receptors"))
    allunique(f.names) || throw(ArgumentError("AlphaCurrentSynapse: receptor names must be distinct, got $(f.names)"))
    return f
end

"""
    AlphaCurrentSynapseVars{MFT, VFT} <: AbstractSynapseVariable

State variables of `AlphaCurrentSynapse`.

# Fields
- `N::Int = 100`: number of neurons.
- `x::MFT`: rise variables (pA/ms), `N x n_receptors`.
- `I::MFT`: receptor currents (pA), `N x n_receptors`.
- `I_mean::VFT`: mean over the last step of the summed receptor currents (pA), one entry per neuron.
"""
AlphaCurrentSynapseVars

@snn_kw struct AlphaCurrentSynapseVars{MFT = Matrix{Float32}, VFT = Vector{Float32}} <: AbstractSynapseVariable
    N::Int = 100
    x::MFT = zeros(eltype(MFT), N, 1)
    I::MFT = zeros(eltype(MFT), N, 1)
    I_mean::VFT = zeros(eltype(VFT), N)
end

function synaptic_variables(synapse::AlphaCurrentSynapse, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    n = length(synapse.τ)
    return AlphaCurrentSynapseVars(; N = N, MFT = Matrix{FT}, VFT = Vector{FT},
        x = zeros(FT, N, n), I = zeros(FT, N, n), I_mean = zeros(FT, N))
end

# the receptors are the rows of one `n x N` matrix (see `receptor_matrix`); the named buffers are views of its rows
function synaptic_receptors(synapse::AlphaCurrentSynapse, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    M = zeros(FT, length(synapse.names), N)
    return NamedTuple{synapse.names}(ntuple(k -> view(M, k, :), length(synapse.names)))
end
receptor_matrix(::AlphaCurrentSynapse, receptors::NamedTuple) = parent(first(receptors))

# connections name the receptor buffer directly; the E/I aliases (`:ge`, `:glu`, ...) have no meaning here
function get_synapse_symbol(synapse::AlphaCurrentSynapse, sym::Symbol)
    sym in synapse.names && return sym
    throw(ArgumentError("AlphaCurrentSynapse has the receptors $(synapse.names); got the target :$sym"))
end

## Exact one-step coefficients of one receptor

# Returns (E, c_I, c_x, s): decay `E = exp(-h/τ)`, mean coefficients `I_mean = c_I I + c_x x`, and the spike scale `s = e/τ`.
# Float64, rounded to `FT`. `1 - E` is written with `expm1` to keep its digits at small `h/τ`.
@inline function _alpha_coeffs(::Type{FT}, dt, τ) where {FT<:AbstractFloat}
    h, t = Float64(dt), Float64(τ)
    E = exp(-h / t)
    one_minus_E = -expm1(-h / t)
    c_I = t * one_minus_E / h
    c_x = t * (c_I - E)
    return FT(E), FT(c_I), FT(c_x), FT(ℯ / t)
end

## Update

@inline function update_synapses!(
    p::P,
    synapse::AlphaCurrentSynapse,
    receptors::RECT,
    synvars::AlphaCurrentSynapseVars,
    dt::AbstractFloat,
) where {P<:AbstractPopulation,RECT<:NamedTuple}
    update_synapses!(p, synapse, receptors, synvars, dt, 1:Int(synvars.N))
end

# Chunk method: the neurons `rng` only; clears the input buffers of the same neurons.
@noinline function update_synapses!(
    p::P,
    synapse::AlphaCurrentSynapse,
    receptors::RECT,
    synvars::AlphaCurrentSynapseVars,
    dt::AbstractFloat,
    rng::UnitRange{Int},
) where {P<:AbstractPopulation,RECT<:NamedTuple}
    @unpack x, I, I_mean = synvars
    FT = eltype(I_mean)
    z = zero(FT)

    # the mean current of the step is summed over the receptors
    @inbounds @simd for i in rng
        I_mean[i] = z
    end

    M = receptor_matrix(synapse, receptors)   # the input buffers: row k is receptor k
    @inbounds for k in eachindex(synapse.τ)
        E, c_I, c_x, s = _alpha_coeffs(FT, dt, synapse.τ[k])
        h = FT(dt)
        @simd for i in rng
            # spikes of this step enter the rise variable at the start of the step
            xk = x[i, k] + s * M[k, i]
            Ik = I[i, k]
            I_mean[i] += c_I * Ik + c_x * xk
            I[i, k] = (Ik + h * xk) * E
            x[i, k] = xk * E
            M[k, i] = z
        end
    end
    return nothing
end

## Synaptic current

@inline function synaptic_current!(
    p::P,
    synapse::AlphaCurrentSynapse,
    synvars::AlphaCurrentSynapseVars,
    v::VT1,
    syncurr::VT2,
    rng::UnitRange{Int} = 1:Int(synvars.N),
) where {P<:AbstractPopulation,VT1<:AbstractVector,VT2<:AbstractVector}
    I_mean = synvars.I_mean
    # current-based: independent of `v`; the minus sign follows the neuron convention C dV/dt = ... - I_syn
    @inbounds @simd for i in rng
        syncurr[i] = -I_mean[i]
    end
    return nothing
end

_chunk_synapse(::AlphaCurrentSynapse) = true

export AlphaCurrentSynapse, AlphaCurrentSynapseVars
