# spike_rate_synapse.jl — `SpikeRateSynapse`: spiking population → rate population.
#
# Purpose: deliver every presynaptic spike as a delta input to the input `g` of a rate population, so that a spike
# train enters a rate unit with the same weight as a rate does through `RateSynapse`.
# Inputs: `pre` (a population with `fire`), `post` (a rate population, target `post.g`), weights as a matrix (`conn`)
# or random (`μ`, `p`).
# Outputs: the connection object; `forward!` writes into `post.g` (aliased, never copied).

@snn_kw mutable struct SpikeRateSynapse{
    VIT = Vector{Int32},
    VFT = Vector{Float32},
    VBT = VBT,
} <: AbstractConnection
    name::String = "SpikeRateSynapse"
    id::String = randstring(12)
    param::RateSynapseParameter = RateSynapseParameter()
    colptr::VIT # column pointer of sparse W
    I::VIT      # postsynaptic index of W
    W::VFT  # synaptic weight
    rI::VFT # postsynaptic rate
    fireJ::VBT # presynaptic firing
    g::VFT  # postsynaptic input
    targets::Dict = Dict()
    records::Dict = Dict()
end

@doc raw"""
    SpikeRateSynapse(pre, post; μ = 0.0, p = 0.0, conn = nothing, kwargs...)

Sparse connection from a spiking population (field `fire`) to a rate population (target `post.g`, see the
`synaptic_target` of `Rate`, `WilsonCowan`, `SigmoidRate`).

# Weights
As `RateSynapse`: an explicit matrix `conn` (size `N_post x N_pre`, `DimensionMismatch` otherwise; `μ` and `p` must then
be 0) or ``W = \mu X/\sqrt{p N_{pre}}`` with ``X`` = `sprandn(N_post, N_pre, p)` and `p` in `(0, 1]`.

# Transmission (`forward!(c, param, dt, T)`)
For every presynaptic neuron ``j`` that fired in this step, ``g_i \leftarrow g_i + W_{ij}/dt``: each spike is a delta
input of integral ``W_{ij}``. The spike train ``S_j(t) = \sum_k \delta(t - t_k)`` enters as ``W_{ij} S_j(t)``, whose time
average is ``W_{ij} \nu_j``: the same weight means the same input as a `RateSynapse` from a rate ``r_j = \nu_j``, so a
rate model with weights ``W`` is the mean field of the same weights on spikes. The jump of the state per spike,
independent of `dt`:
- `SigmoidRate` (``\tau\, dx/dt = -x + g + I``): ``x_i`` jumps by ``W_{ij}/\tau``;
- `Rate`, `WilsonCowan` (unit time constant): ``x_i`` jumps by ``W_{ij}``.
The postsynaptic population resets `g` after each step.

# Precision
The connection has the floating-point type of `post.g`; `post.r` must have the same (`ArgumentError` naming both types).
`dt` is converted to it.

The connection has no learning rule: `plasticity!` is a no-op (the `RateSynapse` rule needs a presynaptic rate, which
a spiking population does not have). The aliased vectors must not be resized after construction.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
P = SNN.Poisson(N = 200, param = SNN.PoissonParameter(20Hz))
X = SNN.SigmoidRate(N = 1, param = SNN.SigmoidRateParameter(τ = 20ms))
PX = SNN.SpikeRateSynapse(P, X; conn = fill(0.05, 1, 200))
SNN.sim!([P, X], [PX]; duration = 100ms)
```
"""
SpikeRateSynapse

function SpikeRateSynapse(pre, post; μ = 0.0, p = 0.0, conn::Union{Nothing,AbstractMatrix} = nothing,
                          param::Union{Nothing,RateSynapseParameter} = nothing, kwargs...)
    targets = Dict{Symbol,Any}(:fire => pre.id, :post => post.id, :pre => pre.id, :type => :SpikeRateSynapse)
    g, v_post = synaptic_target(targets, post)

    # precision of the connection = that of the vector it writes into (the presynaptic side has only `fire`)
    FT = _rate_connection_float_type("SpikeRateSynapse", g)
    _check_rate_precision("SpikeRateSynapse", FT, "postsynaptic rate `post.r`" => post.r)

    # weights: explicit matrix or the random law; the random path makes a single `sprandn` call, so seeded weights are reproducible
    w = _rate_connection_weights("SpikeRateSynapse", pre.N, post.N, μ, p, conn, FT)
    rowptr, colptr, I, J, index, W = dsparse(w)
    rI, fireJ = post.r, pre.fire

    param = _rate_connection_param(param, FT)
    SpikeRateSynapse(; VFT = Vector{FT}, @symdict(colptr, I, W, rI, fireJ, g)..., param, kwargs..., targets = targets)
end

"""
    forward!(c::SpikeRateSynapse, param::RateSynapseParameter, dt, T::Time)

For each presynaptic spike add ``W_{ij}/dt`` to `c.g[i]` (a delta input of integral ``W_{ij}``).
"""
function forward!(c::SpikeRateSynapse, param::RateSynapseParameter, dt::AbstractFloat, T::Time)
    @unpack colptr, I, W, fireJ, g = c
    # the step in the precision of the weights (the loop then stays in one type)
    dtc = convert(eltype(W), dt)
    @inbounds for j = 1:(length(colptr)-1)
        if fireJ[j]
            for s = colptr[j]:(colptr[j+1]-1)
                g[I[s]] += W[s] / dtc
            end
        end
    end
end

plasticity!(c::SpikeRateSynapse, param::RateSynapseParameter, dt::AbstractFloat, T::Time) = nothing

export SpikeRateSynapse
