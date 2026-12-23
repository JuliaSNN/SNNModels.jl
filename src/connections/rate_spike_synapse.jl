# rate_spike_synapse.jl — `RateSpikeSynapse`: rate population → synaptic target of a spiking population.
#
# Purpose: drive a spiking population (any synaptic target, dendrites included) with the expected input of Poisson
# spike trains whose rates are the outputs of a `SigmoidRate` population; with `SpikeRateSynapse` (spikes → rate) it
# closes the loop between rate and spiking areas.
# Inputs: `pre::SigmoidRate` (rates in kHz), `post` and its target (`sym`, `comp`, as `SpikingSynapse`), weights
# `conn` (matrix or the `SpikingSynapse` connectivity NamedTuple).
# Outputs: the connection object; `forward!` adds `dt Σ_j W_ij r_j` to the target buffer (aliased, never copied).

# ── Parameter and struct ──────────────────────────────────────────────────────

"""
    RateSpikeSynapseParameter <: AbstractConnectionParameter

Parameter type of `RateSpikeSynapse`; it has no fields (the connection has no learning rule). Not exported.
"""
struct RateSpikeSynapseParameter <: AbstractConnectionParameter end

@snn_kw mutable struct RateSpikeSynapse{VIT = Vector{Int32},VFT = Vector{Float32},GT = VFT} <: AbstractConnection
    name::String = "RateSpikeSynapse"
    id::String = randstring(12)
    param::RateSpikeSynapseParameter = RateSpikeSynapseParameter()
    colptr::VIT     # column pointers (one column per presynaptic rate unit)
    I::VIT          # postsynaptic indices
    W::VFT          # weights: per-spike increment of the target (e.g. nS)
    rJ::VFT         # presynaptic rate (kHz), aliases pre.r
    g::GT           # target buffer: the memory of `post` (a Vector, or a row view of its receptor matrix), never a copy
    targets::Dict = Dict()
    records::Dict = Dict()
end

@doc raw"""
    RateSpikeSynapse(pre::SigmoidRate, post, sym::Symbol, comp = nothing; conn, name = "RateSpikeSynapse")

Connection from a rate population to a synaptic target of a spiking population: the expected input of independent
Poisson spike trains of rates ``r_j`` (the outputs of `pre`, in kHz) with per-spike weights ``W_{ij}``.

# Transmission (`forward!`, every step of `sim!` and `train!`)
```math
g_i \leftarrow g_i + dt \sum_j W_{ij}\, r_j
```
``W_{ij}`` has the meaning of the weight of a `SpikingSynapse` (the increment of the target per spike, e.g. nS for a
conductance); `dt` ``W_{ij} r_j`` is the expected increment of the step. The input is deterministic: the target receives
the mean of the Poisson input, not its fluctuations (add a `PoissonStimulus` for those). Written in step ``n``, it is
used by the target in step ``n + 1`` (one-step delay, as for every connection).

Mean conductance of an `IF` target with constant rate ``r`` (sum over presynaptic units for several): ``W r \tau_e`` in
continuous time; with the forward-Euler synapse updates, ``W r (\tau_e - dt)`` for `SingleExpSynapse` and
``W r\, \tau_{re} \tau_{de}`` for `DoubleExpSynapse` (its kernel is not normalised).

# Arguments
- `pre::SigmoidRate`: the rate population (its `r` is a firing rate in kHz). Any other population is an `ArgumentError`:
  the output of `Rate`/`WilsonCowan` is ``\tanh(x) \in (-1, 1)``, not a rate.
- `post`, `sym`, `comp`: the target, as for `SpikingSynapse` (e.g. `:ge`/`:gi` of `IF`, `:glu` on dendrite `:d1` of a
  `Tripod`). Onto an `Identity` the connection is a writer of `g`, which switches the `Identity` to its dense update.
- `conn`: a matrix (size `N_post x N_pre`, `DimensionMismatch` otherwise) or the `SpikingSynapse` connectivity
  `NamedTuple` (e.g. `(p = 1.0, μ = 24nS)`, see `sparse_matrix`). Negative weights are accepted, as for `SpikingSynapse`
  (inhibition onto conductance targets goes through `:gi`).

# Precision
The floating-point type of the target variable (`Float32` or `Float64`); `pre.r` must have the same (`ArgumentError`).

`plasticity!` is a no-op. The aliased vectors must not be resized after construction.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
R = SNN.SigmoidRate(N = 1)
R.I .= 6.0
E = SNN.IF(N = 100)
RE = SNN.RateSpikeSynapse(R, E, :ge; conn = fill(1.0, 100, 1))
ER = SNN.SpikeRateSynapse(E, R; conn = fill(0.01, 1, 100))
SNN.sim!([R, E], [RE, ER]; duration = 100ms)
```
"""
RateSpikeSynapse

# ── Constructors ──────────────────────────────────────────────────────────────

function RateSpikeSynapse(
    pre::SigmoidRate,
    post::AbstractPopulation,
    sym::Symbol,
    comp::Union{Symbol,Nothing} = nothing;
    conn::Connectivity,
    name::String = "RateSpikeSynapse",
)
    # `graph` reads :fire (source), :post and :type
    targets = Dict{Symbol,Any}(:fire => pre.id, :pre => pre.id, :post => post.id, :type => :RateSpikeSynapse)
    g, v_post = synaptic_target(targets, post, sym, comp)

    # precision of the target variable; the presynaptic rate is aliased, so it must have the same
    FT = _synapse_float_type(post, g, v_post)
    _check_rate_precision("RateSpikeSynapse", FT, "presynaptic rate `pre.r`" => pre.r)

    # weights: checked before `sparse_matrix`, which only asserts the size
    if conn isa AbstractMatrix && size(conn) != (post.N, pre.N)
        throw(DimensionMismatch("RateSpikeSynapse: `conn` has size $(size(conn)), expected (N_post, N_pre) = ($(post.N), $(pre.N))"))
    end
    w = sparse_matrix(pre.N, post.N, conn, FT)
    colptr, I, W = _csc_int32(w)   # CSC by presynaptic unit: the loop of `forward!` needs no transpose

    return RateSpikeSynapse(; VFT = Vector{FT}, GT = typeof(g), name, colptr, I, W, rJ = pre.r, g, targets)
end

function RateSpikeSynapse(pre::AbstractPopulation, post, sym, comp = nothing; kwargs...)
    throw(ArgumentError("RateSpikeSynapse needs a SigmoidRate presynaptic population (its `r` is a firing rate in kHz); got $(typeof(pre))"))
end

# ── Step ──────────────────────────────────────────────────────────────────────

"""
    forward!(c::RateSpikeSynapse, param::RateSpikeSynapseParameter, dt, T::Time)

Add ``dt \\sum_j W_{ij} r_j`` to the target buffer `c.g[i]` (see `RateSpikeSynapse`).
"""
function forward!(c::RateSpikeSynapse, param::RateSpikeSynapseParameter, dt::AbstractFloat, T::Time)
    @unpack colptr, I, W, rJ, g = c
    dtc = convert(eltype(W), dt)   # the step in the precision of the weights

    @inbounds for j in 1:(length(colptr)-1)
        a = dtc * rJ[j]             # expected spike count of unit j in this step, per unit weight
        for s in colptr[j]:(colptr[j+1]-1)
            g[I[s]] += W[s] * a
        end
    end
    return nothing
end

plasticity!(c::RateSpikeSynapse, param::RateSpikeSynapseParameter, dt::AbstractFloat, T::Time) = nothing

export RateSpikeSynapse
