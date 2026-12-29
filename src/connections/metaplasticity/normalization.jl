"""
    NormParam <: MetaPlasticityParameter

Abstract type of the normalization parameters: `MultiplicativeNorm`, `AdditiveNorm`
(used by `SynapseNormalization`) and `AggregateScalingParameter` (used by
`AggregateScaling`).
"""
abstract type NormParam <: MetaPlasticityParameter end

"""
    MultiplicativeNorm(; τ, operator = *)

Multiplicative synaptic normalization, to be passed to `SynapseNormalization` (or
`MetaPlasticity`). Every `τ`, the incoming weights of each postsynaptic neuron are scaled by a
common positive factor so that the sum of their absolute values returns to its value at construction time (see
`SynapseNormalization`).

# Fields
- `τ::Float32`: interval between two normalizations (ms). Required, no default.
- `operator::Function = *`: kept for compatibility, not used (the update is selected by the
  type).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
norm = SNN.MultiplicativeNorm(τ = 20ms)
```

See also: [Plasticity: conventions and implementation notes](https://juliasnn.github.io/SpikingNeuralNetworks.jl/dev/catalogue/plasticity_conventions/).
"""
MultiplicativeNorm

@snn_kw struct MultiplicativeNorm{FT = Float32} <: NormParam
    τ::FT
    operator::Function = *
end

"""
    AdditiveNorm(; τ, operator = +)

Additive synaptic normalization, to be passed to `SynapseNormalization` (or
`MetaPlasticity`). Every `τ`, a common offset is added to the absolute values of the incoming weights of each
postsynaptic neuron so that their sum returns to its value at construction time (see
`SynapseNormalization`).

# Fields
- `τ::Float32`: interval between two normalizations (ms). Required, no default.
- `operator::Function = +`: kept for compatibility, not used (the update is selected by the
  type).

See also: [Plasticity: conventions and implementation notes](https://juliasnn.github.io/SpikingNeuralNetworks.jl/dev/catalogue/plasticity_conventions/).
"""
AdditiveNorm

@snn_kw struct AdditiveNorm{FT = Float32} <: NormParam
    τ::FT
    operator::Function = +
end

@doc raw"""
    SynapseNormalization{VFT, VIT, VST} <: AbstractNormalization

Metaplasticity object that keeps the total input weight of each postsynaptic neuron, the sum of the
absolute values of its weights, close to its initial value. It acts on one or more sparse synapses (`synapses`) that
share the same postsynaptic population, and is added to the model as a connection (it
transmits nothing: its `forward!` is a no-op).

# Update
At construction ``W^0_i = \sum_{s \in \text{in}(i)} |W_s|`` (sum over all synapses of all
`synapses` onto neuron ``i``). Under `train!` only, when the step counter is a multiple of
`round(Int, τ / dt)`, with ``W^1_i`` the current sum:
- `MultiplicativeNorm`: ``\mu_i = W^0_i / W^1_i`` and ``W_s \leftarrow W_s\,\mu_i``, which
  restores ``\sum_s |W_s| = W^0_i`` exactly.
- `AdditiveNorm`: ``\mu_i = (W^0_i - W^1_i)/n_i`` (``n_i`` inputs of neuron ``i``) and
  ``|W_s| \leftarrow \max(|W_s| + \mu_i, 0)``. This restores ``\sum_s |W_s| = W^0_i`` exactly if no weight reaches 0;
  otherwise the sum is above ``W^0_i`` and approaches it over the next normalizations.

A weight never changes its sign: negative weights (inhibitory inputs) are normalized as positive ones, and with mixed signs the
excitatory and the inhibitory inputs are scaled together. A stored weight of 0 counts as positive.

Neurons without inputs (``n_i = 0``), and for `MultiplicativeNorm` neurons with ``W^1_i = 0``,
are left unchanged. The period is `max(1, round(Int, τ / dt))` steps.

The keyword `param` of the constructor is required (`MultiplicativeNorm()` has no default `τ`).

The normalization runs at its position in the connection list, after the `forward!` and
`plasticity!` of the connections listed before it.

# Threading
With `neurons_per_thread > 0` (see `set_neurons_per_thread!`) and more than one thread, the sums
``W^1_i`` are partitioned by postsynaptic range (the chunks of the postsynaptic population) and the
weight update by contiguous blocks of synapses. Every sum receives its terms in the serial order, so
results are bit-identical for any number of threads. Synapses with fewer than
`SNNModels.SYN_MIN_OPS[]` entries run serially.

# Fields
- `param::NormParam`: `MultiplicativeNorm` or `AdditiveNorm`.
- `synapses::Vector{<:AbstractSparseSynapse}`: normalized connections.
- `W0::Vector{Float32}`: initial summed input weight (absolute values) per postsynaptic neuron.
- `W1::Vector{Float32}`: summed input weight (absolute values) at the last normalization.
- `μ::Vector{Float32}`: last normalization factor/offset per neuron.
- `t::Vector{Int32} = [0, 1]`: unused.
- `id`, `name = "SynapseNormalization"`, `targets` (`:post` id and `:synapses` ids),
  `records`.

# References
Synaptic scaling is the biological phenomenon this normalization is related to; the equations above are those implemented here, not a formula taken from these papers.
Turrigiano, G. G., Leslie, K. R., Desai, N. S., Rutherford, L. C., & Nelson, S. B. (1998). Activity-dependent scaling of
quantal amplitude in neocortical neurons. Nature 391:892-896. doi:10.1038/36103.
Turrigiano, G. G. (1999). Homeostatic plasticity in neuronal networks: the more things change, the more they stay the same.
Trends Neurosci. 22:221-227. doi:10.1016/S0166-2236(98)01341-1.
Turrigiano, G. G. (2008). The self-tuning neuron: synaptic scaling of excitatory synapses. Cell 135:422-435.
doi:10.1016/j.cell.2008.10.008.

See also: [Plasticity: conventions and implementation notes](https://juliasnn.github.io/SpikingNeuralNetworks.jl/dev/catalogue/plasticity_conventions/).
"""
SynapseNormalization

@snn_kw struct SynapseNormalization{
    VFT = Vector{Float32},
    VIT = Vector{Int32},
    VST = Vector{<:AbstractSparseSynapse},
} <: AbstractNormalization
    id::String = randstring(12)
    param::NormParam
    name::String = "SynapseNormalization"
    synapses::VST
    t::VIT = [0, 1]
    W0::VFT = [0.0f0]
    W1::VFT = [0.0f0]
    μ::VFT = [0.0f0]
    targets::Dict = Dict()
    records::Dict = Dict()
end

"""
    SynapseNormalization(synapses; param::NormParam, kwargs...)

Build a `SynapseNormalization` acting on the vector `synapses` (all `AbstractSparseSynapse`
with the same postsynaptic population; asserted). Computes `W0` from the current weights.
`kwargs...` are forwarded to the struct (e.g. `name`).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 2.0), LTPParam = SNN.STDPGerstner())
norm = SNN.SynapseNormalization([EE]; param = SNN.MultiplicativeNorm(τ = 20ms))
model = SNN.compose(; E, EE, norm)
SNN.train!(model; duration = 100ms)
```
"""
function SynapseNormalization(synapses; param::NormParam, kwargs...)
    @assert length(synapses) > 0
    EE = synapses[1]
    for syn in synapses
        @assert isa(syn, AbstractSparseSynapse)
        @assert syn.fireI === EE.fireI "Synapses must have the same postsynaptic population"
    end
    N = length(synapses[1].fireI)

    FT = eltype(EE.W)                # the precision of the synapses (see `float_type`)
    param = convert_precision(param, FT)
    W0 = zeros(FT, N)
    W1 = zeros(FT, N)
    μ = zeros(FT, N)

    # Test that all synapses have the same postsynaptic neurons

    targets = Dict()
    posts = [syn.targets[:post] for syn in synapses]
    @assert length(unique(posts)) == 1
    targets[:post] = unique(posts)[1]
    targets[:synapses] = [syn.id for syn in synapses]
    for syn in synapses
        @assert isa(syn, AbstractSparseSynapse)
        sync_weights!(syn)   # event-driven rules (vSTDPParameter) keep `W` stale between syncs
        expect_weight_changes!(syn)
        ensure_transpose!(syn)   # the inputs of every neuron are read through `index`
        @unpack rowptr, W, index = syn
        Is = 1:(length(rowptr)-1)
        @assert length(Is) == N
        for i in eachindex(Is)
            @simd for j ∈ rowptr[i]:(rowptr[i+1]-1) # all presynaptic neurons connected to neuron 
                W0[i] += abs(W[index[j]])
            end
        end
    end
    SynapseNormalization(; VFT = Vector{FT}, @symdict(param, W0, W1, μ, synapses)..., targets, kwargs...)
end

"""
    MetaPlasticity(param::NormParam, synapses; kwargs...)

Same as `SynapseNormalization(synapses; param, kwargs...)`.
"""
function MetaPlasticity(param::NormParam, synapses; kwargs...)
    SynapseNormalization(synapses; param, kwargs...)
end



function forward!(c::SynapseNormalization, param::NormParam) end

"""
    plasticity!(c::SynapseNormalization, param::NormParam, dt::AbstractFloat, T::Time)

Apply the normalization (see `SynapseNormalization`) when `get_step(T)` is a multiple of
`max(1, round(Int, param.τ / dt))`; otherwise do nothing. Called only by `train!`.
"""
function plasticity!(c::SynapseNormalization, param::NormParam, dt::AbstractFloat, T::Time)
    tt = get_step(T)
    @unpack τ = param
    if tt % max(1, round(Int, τ / dt)) == 0
        plasticity!(c, param)
    end
end

"""
    plasticity!(c::SynapseNormalization, param::NormParam)

Apply one normalization step immediately: recompute `W1`, the factors/offsets `μ`, and
update the weights of all `c.synapses`.
"""
function plasticity!(c::SynapseNormalization, param::NormParam)
    @unpack W1, W0, μ, synapses = c
    additive = param isa AdditiveNorm
    foreach(sync_weights!, synapses)   # the rescaling acts on the current weights (deferred updates are materialised)
    foreach(expect_weight_changes!, synapses)   # for an object that was not made by the constructor, e.g. read from a file
    fill!(W1, zero(eltype(W1)))
    # `c.synapses` has an abstract element type: every loop runs in a kernel called through a
    # function barrier, so that it is compiled for the concrete synapse type.
    if additive
        fill!(μ, zero(eltype(μ)))          # holds the number of inputs of every neuron until the offsets are computed
        for syn in synapses
            _count_inputs!(μ, syn.rowptr)
        end
    end
    # the last argument is the sub-row pointer table of the threaded passes, or `nothing` (serial)
    for syn in synapses
        _sum_inputs!(W1, syn.W, syn.I, _norm_chunk_ptr(syn, length(W1)))
    end
    # normalize. `W0` is a sum of absolute values; `abs`: in files of SNNModels 2.6.4 and earlier it is a signed sum
    @inbounds for i in eachindex(μ)
        if additive
            μ[i] = μ[i] > 0 ? (abs(W0[i]) - W1[i]) / μ[i] : zero(eltype(μ))
        else
            μ[i] = W1[i] > 0 ? abs(W0[i]) / W1[i] : one(eltype(μ))
        end
    end
    # apply
    for syn in synapses
        _apply_norm!(syn.W, syn.I, μ, additive, _norm_chunk_ptr(syn, length(W1)))
    end
end

function _count_inputs!(nsyn, rowptr)
    @inbounds for i = 1:(length(rowptr)-1)
        nsyn[i] += rowptr[i+1] - rowptr[i]
    end
    return nsyn
end

# Sums of the absolute weights of every row, in CSC order: a sequential pass over the weights instead of a gather through the transposed
# index. The inputs of a row are visited in increasing CSC position (the order of `index`, see
# `_transpose_index!`), so every `W1[i]` receives the same additions in the same order: same bits.
function _sum_inputs!(W1, W, I, ::Nothing)
    @inbounds for s in eachindex(W)
        W1[I[s]] += abs(W[s])
    end
    return W1
end

# Threaded row sums, partitioned by postsynaptic range (the chunks of the postsynaptic population): chunk `c` visits,
# column by column, the entries `ptr[c, j] : ptr[c+1, j] - 1` whose target lies in its range. Every `W1[i]` has one
# writer and receives its additions in the serial order: same bits for any thread count and chunking.
function _sum_inputs!(W1, W, I, ptr::Matrix{Int32})
    foreach_chunk_c(length(W1)) do c, _
        @inbounds for j in axes(ptr, 2)
            for s in ptr[c, j]:(ptr[c+1, j]-1)
                W1[I[s]] += abs(W[s])
            end
        end
    end
    return W1
end

# weight whose absolute value is that of `w` plus `offset`, at least 0, and whose sign is that of `w` (kept by -0.0)
@inline function _change_magnitude(w, offset)
    magnitude = max(abs(w) + offset, zero(w))
    return signbit(w) ? -magnitude : magnitude
end

# Per-synapse update, independent of the order: threaded over contiguous blocks of synapses when the sums were.
function _apply_norm!(W, I, μ, additive::Bool, ::Nothing)
    _apply_norm!(W, I, μ, additive, eachindex(W))
    return W
end
function _apply_norm!(W, I, μ, additive::Bool, ::Matrix{Int32})
    foreach_chunk(rng -> _apply_norm!(W, I, μ, additive, rng), length(W))
    return W
end
function _apply_norm!(W, I, μ, additive::Bool, rng::AbstractUnitRange)
    if additive
        @inbounds for s in rng
            W[s] = _change_magnitude(W[s], μ[I[s]])
        end
    else
        @inbounds for s in rng
            W[s] *= μ[I[s]]
        end
    end
    return nothing
end

# `nothing` (serial passes) or the sub-row pointer table of `syn` (`SpikingSynapse.chunkptr`, shared with the threaded
# `forward!`): threading on, more than one chunk of the postsynaptic population, at least `SYN_MIN_OPS[]` synapses.
function _norm_chunk_ptr(syn, Npost::Int)
    cp = _chunkptr(syn)
    cp === nothing && return nothing
    return _syn_chunk_ptr(cp, Npost, syn.colptr, syn.I, (), length(syn.W))
end

export MultiplicativeNorm, AdditiveNorm, SynapseNormalization, NormParam
