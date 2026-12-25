# rate_synapse.jl — `RateSynapse`: sparse connection between rate populations.
#
# Purpose: add `Σ_j W_ij r_j` of a presynaptic rate population to the input `g` of a postsynaptic rate population every
# step, with an optional weight update under `train!`.
# Inputs: `pre`, `post` (populations with a rate field `r`; the target is `post.g`), weights as a matrix (`conn`) or
# random (`μ`, `p`).
# Outputs: the connection object; `forward!` writes into `post.g` (aliased, never copied).
# Also defines the helpers shared with `SpikeRateSynapse` (weights and precision check of the rate connections).

"""
    RateSynapseParameter(; lr = 1e-3, FT = Float32)

Parameter of `RateSynapse` and `SpikeRateSynapse`. The connections convert it to the precision of their target
(`convert_precision`).

# Fields
- `lr::FT = 1e-3`: learning rate of the weight update applied by `plasticity!`
  (dimensionless; the update is applied once per `train!` step, independent of `dt`).
"""
RateSynapseParameter

@snn_kw struct RateSynapseParameter{FT = Float32} <: AbstractConnectionParameter
    lr::FT = 1e-3
end

@snn_kw mutable struct RateSynapse{VIT = Vector{Int32},VFT = Vector{Float32}} <:
                       AbstractConnection
    name::String="RateSynapse"
    id::String = randstring(12)
    param::RateSynapseParameter = RateSynapseParameter()
    colptr::VIT # column pointer of sparse W
    I::VIT      # postsynaptic index of W
    W::VFT  # synaptic weight
    rI::VFT # postsynaptic rate
    rJ::VFT # presynaptic rate
    g::VFT  # postsynaptic conductance
    targets::Dict = Dict()
    records::Dict = Dict()
end

@doc raw"""
    RateSynapse(pre, post; μ = 0.0, p = 0.0, conn = nothing, kwargs...)

Sparse connection between rate populations (`pre` and `post` need a rate field `r`; the
target is the field `g` of `post`, e.g. `Rate`, `SigmoidRate`).

# Weights
Either an explicit matrix or random weights:
- `conn::AbstractMatrix`: the weights, size `N_post x N_pre` (`DimensionMismatch` otherwise); explicit zeros are not
  stored. `μ` and `p` must then be left at 0 (`ArgumentError`).
- otherwise ``W = \frac{\mu}{\sqrt{p N_{pre}}} X`` with ``X`` a sparse `N_post x N_pre` matrix with density `p` and
  standard normal non-zeros (`sprandn`); `p` must be in `(0, 1]` (`ArgumentError`).

# Precision
The connection has the floating-point type of its target `post.g` (`Float32` or `Float64`): the weights, the
parameter (`convert_precision`) and the aliased vectors `g`, `rI = post.r`, `rJ = pre.r` all have it. `pre` and
`post` must have the same precision (`ArgumentError` naming both types), so that the connection writes into `post.g`
itself, not into a converted copy.

# Transmission (`forward!`, every step of `sim!` and `train!`)
```math
g_i \leftarrow g_i + \sum_j W_{ij}\, r_j
```
`g` is not reset by the synapse; the postsynaptic population resets it after using it, so `g` is the input of the
current step. Onto a `SigmoidRate` unit (``\tau\, dx/dt = -x + g + I``) the input is ``\sum_j W_{ij} r_j``: with `r` in
kHz, a weight has units of ``[x]\cdot``ms, and it means the same as the weight of a `SpikeRateSynapse` from spike
trains of rates ``r_j`` (the mean of that input is ``\sum_j W_{ij} r_j``).

# Plasticity (`plasticity!`, only under `train!`)
For every presynaptic neuron ``j``, with learning rate ``\eta`` = `param.lr`:
```math
\Delta_j = \eta \left(r_j - \sum_i r_i W_{ij}\right), \qquad
W_{ij} \leftarrow W_{ij} + r_i\, \Delta_j
```
(``r_i`` postsynaptic, ``r_j`` presynaptic rate).

# Keyword arguments
- `μ = 0.0`, `p = 0.0`: scale and density of the random weights (see Weights).
- `conn = nothing`: explicit weight matrix (see Weights).
- `kwargs...`: forwarded to the struct (e.g. `param = SNNModels.RateSynapseParameter(lr = 1e-4)`, `name`).

`RateSynapse` stores only `colptr`, `I`, `W` (no `rowptr`, `J`, `index`): `matrix` and `update_weights!` with a single synapse apply, the connectivity
helpers that need the others (`presynaptic`, ...) do not, and `connect!` and `update_sparse_matrix!` are an `ArgumentError`.
The aliased vectors must not be resized after construction.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
R = SNN.Rate(N = 100)
RR = SNN.RateSynapse(R, R; μ = 1.0, p = 0.2)
A, B = SNN.Rate(N = 2), SNN.Rate(N = 2)
AB = SNN.RateSynapse(A, B; conn = [0.5 -1.0; 0.0 2.0])
SNN.sim!([R, A, B], [RR, AB]; duration = 10ms)
```
"""
RateSynapse

function RateSynapse(pre, post; μ = 0.0, p = 0.0, conn::Union{Nothing,AbstractMatrix} = nothing,
                     param::Union{Nothing,RateSynapseParameter} = nothing, kwargs...)
    targets = Dict{Symbol,Any}(
        :fire => pre.id,
        :post => post.id,
        :pre => pre.id,
        :type=>:RateSynapse,
    )
    g, v_post = synaptic_target(targets, post)

    # precision of the connection = that of the vector it writes into; both rates must share it (else a copy is made)
    FT = _rate_connection_float_type("RateSynapse", g)
    _check_rate_precision("RateSynapse", FT, "presynaptic rate `pre.r`" => pre.r, "postsynaptic rate `post.r`" => post.r)

    # weights: explicit matrix or the random law; the random path makes a single `sprandn` call, so seeded weights are reproducible
    w = _rate_connection_weights("RateSynapse", pre.N, post.N, μ, p, conn, FT)
    rowptr, colptr, I, J, index, W = dsparse(w)
    rI, rJ = post.r, pre.r

    param = _rate_connection_param(param, FT)
    RateSynapse(; VFT = Vector{FT}, @symdict(colptr, I, W, rI, rJ, g)..., param, kwargs..., targets = targets)
end

@doc raw"""
    forward!(c::RateSynapse, param::RateSynapseParameter)

Add ``\sum_j W_{ij} r_j`` to the postsynaptic input `c.g[i]`.
"""
function forward!(c::RateSynapse, param::RateSynapseParameter)
    @unpack colptr, I, W, rI, rJ, g = c
    @inbounds for j = 1:(length(colptr)-1)
        rJj = rJ[j]
        for s = colptr[j]:(colptr[j+1]-1)
            g[I[s]] += W[s] * rJj
        end
    end
end

"""
    plasticity!(c::RateSynapse, param::RateSynapseParameter, dt, T)

Weight update of `RateSynapse` (see its docstring); called only by `train!`.
"""
function plasticity!(c::RateSynapse, param::RateSynapseParameter, dt::AbstractFloat, T::Time)
    @unpack colptr, I, W, rI, rJ, g = c
    @unpack lr = param
    @inbounds for j = 1:(length(colptr)-1)
        s_row = colptr[j]:(colptr[j+1]-1)
        # accumulator in the precision of the weights (Float32: the same bits as before)
        rIW = zero(eltype(W))
        for s in s_row
            rIW += rI[I[s]] * W[s]
        end
        Δ = lr * (rJ[j] - rIW)
        for s in s_row
            W[s] += rI[I[s]] * Δ
        end
    end
end

export RateSynapse

# ── Helpers shared by the rate connections (RateSynapse, SpikeRateSynapse) ────

# floating-point type of the vector a rate connection writes into
function _rate_connection_float_type(name, g)
    FT = eltype(g)
    FT <: AbstractFloat || throw(ArgumentError("$name: the target variable has element type $FT, not a floating-point type"))
    return FT
end

# every vector the connection aliases (`what => vector`) must have the precision `FT` of the target: a different element
# type would make the struct keep a converted copy, and the connection would read or write the copy
function _check_rate_precision(name, FT, vectors::Pair...)
    for (what, v) in vectors
        eltype(v) === FT || throw(ArgumentError(
            "$name mixes precisions: the target `g` is $FT but the $what is $(eltype(v)). " *
            "Build both populations with the same floating-point type (e.g. `VFT = Vector{$FT}`, see `float_type`)."))
    end
    return nothing
end

# weight matrix (N_post × N_pre, `SparseMatrixCSC{FT,Int}`) of a rate connection: the explicit matrix `conn`, or the
# random law μ X / √(p N_pre) with X = sprandn(N_post, N_pre, p)
function _rate_connection_weights(name, Npre, Npost, μ, p, conn, ::Type{FT}) where {FT}
    if conn !== nothing
        (p == 0 && μ == 0) || throw(ArgumentError("$name: give either `conn` or (`μ`, `p`), not both (got μ = $μ, p = $p)"))
        size(conn) == (Npost, Npre) || throw(DimensionMismatch(
            "$name: `conn` has size $(size(conn)), expected (N_post, N_pre) = ($Npost, $Npre)"))
        return sparse_matrix(Npre, Npost, conn, FT)
    end
    0 < p <= 1 || throw(ArgumentError("$name needs a connection probability 0 < p <= 1, got p = $p"))
    return SparseMatrixCSC{FT,Int}(_check_weights(μ / √(p * Npre) * sprandn(Npost, Npre, p)))
end

# parameter in the precision of the connection: the default, or the user's converted
_rate_connection_param(::Nothing, ::Type{FT}) where {FT} = RateSynapseParameter(FT = FT)
_rate_connection_param(param::RateSynapseParameter, ::Type{FT}) where {FT} = convert_precision(param, FT)
