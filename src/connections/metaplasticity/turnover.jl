"""
    TurnoverParam <: MetaPlasticityParameter

Abstract type of the structural-turnover rules used by `Turnover`: `RandomTurnover` and
`ActivityDependentTurnover`.
"""
abstract type TurnoverParam <: MetaPlasticityParameter end

@doc raw"""
    RandomTurnover(; rate = -1.0f0, τ = 1 / rate, threshold = 0.1f0, μ = 3.0f0)

Parameters of random structural turnover: every `τ`, each synapse is moved with probability
`threshold` to a new, uniformly chosen postsynaptic target.

# Fields
- `rate::Float32 = -1`: turnover rate (1/ms); only used to compute the default `τ`.
- `τ::Float32 = 1 / rate`: interval between turnover events (ms).
- `threshold::Float32 = 0.1`: probability that a synapse is rewired at a turnover event.
- `μ::Float32 = 3.0`: mean of the new weights, drawn from ``\mathcal{N}(\mu, \sqrt{\mu})``
  truncated to positive values.
"""
RandomTurnover

@snn_kw struct RandomTurnover{FT<:AbstractFloat} <: TurnoverParam
    rate::FT = -1.0f0
    τ::FT = 1/rate
    threshold::FT = 0.1f0
    μ::FT = 3.0f0
end

@doc raw"""
    ActivityDependentTurnover(; rate = -1, τ = 1 / rate, fraction = 0.1f0,
                              τpre = 250ms, τpost = 250ms, μ = 3.0f0)

Parameters of activity-dependent structural turnover: every `τ`, the `fraction` of
synapses with the lowest pre/post co-activity are moved to new postsynaptic targets.

# Fields
- `rate::Float32 = -1`: turnover rate (1/ms); only used for the default `τ`. Pass `rate` or `τ`.
- `τ::Float32 = 1 / rate`: interval between turnover events (ms).
- `fraction::Float32 = 0.1`: quantile of co-activity below which synapses are rewired.
- `τpre::Float32 = 250ms`, `τpost::Float32 = 250ms`: time constants of the pre- and
  postsynaptic activity traces (ms).
- `μ::Float32 = 3.0`: mean of the new weights, ``\mathcal{N}(\mu, \sqrt{\mu})`` truncated to
  positive values.

All fields have the element type `FT = Float32`: the keyword constructor converts every
argument to `Float32` (arguments of other types, e.g. the `Int` default of `rate`, give no
`{Any}` parameter). `ActivityDependentTurnover{Float64}(rate, τ, fraction, τpre, τpost, μ)`
builds the `Float64` form.
"""
ActivityDependentTurnover

@snn_kw struct ActivityDependentTurnover{FT = Float32} <: TurnoverParam
    rate::FT = -1
    τ::FT = 1/rate
    fraction::FT = 0.1f0
    τpre::FT = 250.0f0ms
    τpost::FT = 250.0f0ms
    μ::FT = 3.0f0
end


@doc raw"""
    Turnover{VFT, MFT, ST} <: AbstractMetaPlasticity

Structural turnover acting on one `SpikingSynapse` (`synapse`). Built with
`MetaPlasticity(param::TurnoverParam, synapse)` and added to the model as a connection; it
transmits nothing (`forward!` is a no-op), its `plasticity!` runs only under `train!`.

# Update (`ActivityDependentTurnover`)
At every `train!` step the presynaptic and postsynaptic traces are updated as
```math
a^{pre}_j \leftarrow a^{pre}_j + \frac{-a^{pre}_j\,dt + \delta_j}{\tau_{pre}}, \qquad
a^{post}_i \leftarrow a^{post}_i + \frac{-a^{post}_i\,dt + \delta_i}{\tau_{post}}
```
(``\delta = 1`` for a spike in this step). Every `round(Int, τ / dt)` steps:
1. ``p_s = a^{pre}_{j(s)}\, a^{post}_{i(s)}`` for every synapse ``s``;
2. `p_rewire` = the `fraction`-quantile of ``p``;
3. `synaptic_turnover!` moves every synapse with ``p_s \le`` `p_rewire` to a new
   postsynaptic neuron, chosen without replacement among the neurons not yet targeted by the
   same presynaptic neuron (uniform weights `p[post, pre] = 1`), and draws its weight from
   ``\mathcal{N}(\mu, \sqrt{\mu})``; the sparse structure is then rebuilt.

# Fields
- `param::TurnoverParam`; `synapse`: the rewired connection.
- `pre`, `post::Vector{Float32}`: activity traces of the neurons, from the spikes that they emit (a transmission delay does not count).
- `p::Matrix{Float32}`: `N_post x N_pre` sampling weights of new targets (all ones).
- `p_rewire::Vector{Float32}`: current rewiring threshold (1 element).
- `p_values::Vector{Float32}`: co-activity of every synapse.
- `id`, `name = "Turnover"`, `targets`, `records`.

# References
Reference not given in the code.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 2.0))
TO = SNN.MetaPlasticity(SNN.ActivityDependentTurnover(τ = 50.0f0ms), EE)
model = SNN.compose(; E, EE, TO)
SNN.train!(model; duration = 100ms)
```
"""
Turnover

@snn_kw struct Turnover{
    VFT = Vector{Float32},
    MFT = Matrix{Float32},
    ST<:AbstractConnection,
} <: AbstractMetaPlasticity
    id::String = randstring(12)
    name::String = "Turnover"
    param::TurnoverParam
    synapse::ST
    pre::VFT = zeros(Float32, length(synapse.fireJ))
    post::VFT = zeros(Float32, length(synapse.fireI))
    p::MFT = ones(Float32, length(synapse.fireI), length(synapse.fireJ))
    p_rewire::VFT = zeros(Float32, 1)
    p_values::VFT = zeros(Float32, length(synapse.W))
    targets::Dict = Dict()
    records::Dict = Dict()
end


"""
    MetaPlasticity(param::TurnoverParam, synapse; kwargs...)

Build a `Turnover` acting on `synapse`.
"""
function MetaPlasticity(param::T, synapse; kwargs...) where {T<:TurnoverParam}
    _require_float32("Turnover", synapse.W)
    targets = Dict(:synapses => [synapse.id], :post => synapse.targets[:post])
    expect_weight_changes!(synapse)
    Turnover(; param, kwargs..., synapse, targets, ST = typeof(synapse))
end

function forward!(c::Turnover, param::T) where {T<:TurnoverParam} end

# number of steps between two turnover events
_turnover_period(param::TurnoverParam, dt::AbstractFloat) = max(1, round(Int, param.τ / dt))

"""
    plasticity!(c::Turnover, param::RandomTurnover, dt::AbstractFloat, T::Time)

Every `max(1, round(Int, τ / dt))` steps, rewire each synapse with probability
`param.threshold` (see `RandomTurnover`). Called only by `train!`.
"""
function plasticity!(c::Turnover, param::RandomTurnover, dt::AbstractFloat, T::Time)
    if get_step(T) % _turnover_period(param, dt) == 0
        resize!(c.p_values, length(c.synapse.W))
        rand!(c.p_values)
        c.p_rewire[1] = param.threshold
        plasticity!(c, param)
    end
end

"""
    plasticity!(c::Turnover, param::ActivityDependentTurnover, dt::AbstractFloat, T::Time)

Update the activity traces and, every `max(1, round(Int, τ / dt))` steps, rewire the least
co-active synapses (see `Turnover`). Called only by `train!`.
"""
function plasticity!(c::Turnover, param::ActivityDependentTurnover, dt::AbstractFloat, T::Time)
    @unpack synapse, p, pre, post, p_values = c
    @unpack fraction, μ, τpre, τpost = param
    @turbo for i in eachindex(synapse.fireJ)
        pre[i] += (-pre[i]*dt + synapse.fireJ[i])/τpre
    end
    @turbo for i in eachindex(synapse.fireI)
        post[i] += (-post[i]*dt + synapse.fireI[i])/τpost
    end

    if get_step(T) % _turnover_period(param, dt) == 0
        resize!(p_values, length(synapse.W))
        @simd for j in eachindex(synapse.fireJ)
            for s in postsynaptic_idxs(synapse, j)
                p_values[s] = pre[j] * post[synapse.I[s]]
            end
        end
        c.p_rewire[1] = quantile(p_values, fraction)
        # @show mean(p_values)
        # @show c.p_rewire[1]
        # @show quantile(p_values, fraction)
        # @show minimum(p_values)
        # @show maximum(p_values)
        plasticity!(c, param)
    end
end

"""
    plasticity!(c::Turnover, param::TurnoverParam)

Run `synaptic_turnover!` on `c.synapse` with the current `c.p_rewire[1]`, `c.p_values` and
`param.μ`.
"""
function plasticity!(c::Turnover, param::TT) where {TT<:TurnoverParam}
    @unpack synapse, p = c
    @unpack μ = param

    synaptic_turnover!(
        c.synapse,
        p_rewire = c.p_rewire[1],
        p_new = (post, pre)->p[post, pre],
        p_values = c.p_values,
        μ = μ,
    )
end

export TurnoverParam, RandomTurnover, ActivityDependentTurnover, Turnover, MetaPlasticity


@doc raw"""
    synaptic_turnover!(C; p_rewire = 0.05, p_new = (post, pre) -> 1.0, μ = 3.0, p_values = nothing)

Rewire, in place, the synapses of a sparse connection `C` (e.g. `SpikingSynapse`).

# Keyword arguments
- `p_rewire = 0.05`: threshold; synapse ``s`` is rewired if `p_values[s] <= p_rewire`.
- `p_values = nothing`: one value per synapse (CSC order of `C.W`); if `nothing`, drawn
  uniformly in [0, 1], so that a fraction `p_rewire` of synapses is rewired on average.
- `p_new = (post, pre) -> 1.0`: function giving the sampling weight of each candidate new
  postsynaptic neuron (default: uniform). It is called for the presynaptic neurons with a synapse to rewire, and must
  return the same value for the same neurons (no random draw).
- `μ = 3.0`: new weights are drawn from ``\mathcal{N}(\mu, \sqrt{\mu})`` truncated to positive
  values.

# Procedure
1. The synapses to rewire are selected with `p_values[s] <= p_rewire`.
2. For every presynaptic neuron with a selected synapse, the candidate targets are the postsynaptic neurons it does
   not contact yet, weighted by `p_new(post, pre)`.
3. For each of them, as many new targets as rewired synapses are sampled without
   replacement (if there are fewer free targets than selected synapses, only as many
   synapses as free targets are rewired); the
   postsynaptic index `C.I[s]` and the weight `C.W[s]` are replaced, and the short-term
   efficacy `ρ[s]` of a rewired synapse is reset to 1.
4. `update_sparse_matrix!(C)` rebuilds `colptr`, `rowptr`, `J` and `index` and reorders the
   per-synapse arrays (`ρ`, delays, presynaptic traces) consistently. A rewired synapse keeps its delay and
   its trace; the spikes in flight reach its new target.
"""
function synaptic_turnover!(
    C::S;
    p_rewire = 0.05,
    p_new = (post, pre) -> 1.0,
    μ = 3.0,
    p_values = nothing,
) where {S<:AbstractConnection}
    _check_traces_can_move(C)
    sync_weights!(C)   # deferred weight updates (vSTDPParameter) are materialised before the synapses move
    expect_weight_changes!(C)
    p_values = isnothing(p_values) ? rand(Uniform(0, 1), length(C.W)) : p_values
    synapses, targets = _draw_new_targets(C.I, C.colptr, length(C.fireI), p_values, p_rewire, p_new)
    _move_synapses!(C, synapses, targets, truncated(Normal(μ, sqrt(μ)), 0, Inf))
    update_sparse_matrix!(C)
end

"""
    _draw_new_targets(I, colptr, Npost, p_values, p_rewire, p_new) -> (synapses, targets)

Synapses to move (positions in CSC order) and their new postsynaptic neurons; `p_rewire` and `p_new` as in `synaptic_turnover!`. The arrays of
the candidates are reused: the memory is proportional to `Npost` and to the synapses that move.
"""
function _draw_new_targets(I, colptr, Npost::Int, p_values, p_rewire, p_new::F) where {F}
    n_max = count(p -> !(p > p_rewire), p_values)
    synapses, targets = sizehint!(Int[], n_max), sizehint!(Int[], n_max)
    candidates = sizehint!(Int[], Npost)
    contacted = zeros(Bool, Npost)
    # The order of the candidates decides which neuron a random number selects: it is that of the set of all neurons, common to all columns.
    order = collect(setdiff(Set(1:Npost), ()))
    # weights of the candidates, in the type returned by `p_new`: the arithmetic of the sampling follows it
    T = Base.promote_op(p_new, Int, Int)
    weights = sizehint!((isconcretetype(T) ? T : Real)[], Npost)

    for pre in 1:(length(colptr)-1)
        column = Int(colptr[pre]):(Int(colptr[pre+1])-1)
        first_new = length(synapses) + 1
        for s in column
            p_values[s] > p_rewire || push!(synapses, s)
        end
        n_selected = length(synapses) - first_new + 1
        n_selected == 0 && continue

        _free_targets!(candidates, order, contacted, I, column)
        resize!(weights, length(candidates))
        for (k, post) in enumerate(candidates)
            weights[k] = p_new(post, pre)
        end

        # not enough free targets: the last synapses stay
        n_new = min(n_selected, count(>(0), weights))
        resize!(synapses, first_new - 1 + n_new)
        n_new == 0 && continue
        resize!(targets, length(synapses))
        sample!(candidates, Weights(weights), view(targets, first_new:length(synapses)); replace = false)
    end
    return synapses, targets
end

# Neurons of `order` that receive no synapse of the CSC column `column`. `contacted` is all `false` before and after.
function _free_targets!(candidates::Vector{Int}, order, contacted::Vector{Bool}, I, column)
    empty!(candidates)
    for s in column
        contacted[I[s]] = true
    end
    for post in order
        contacted[post] || push!(candidates, post)
    end
    for s in column
        contacted[I[s]] = false
    end
    return candidates
end

# Give the synapses their new targets, a new weight from `weight_distribution` and the efficacy 1.
function _move_synapses!(C, synapses, targets, weight_distribution)
    stores_efficacy = hasfield(typeof(C), :ρ) && length(C.ρ) == length(C.W)      # only with a short-term rule
    for (s, post) in zip(synapses, targets)
        C.I[s] = post
        C.W[s] = rand(weight_distribution)
        stores_efficacy && (C.ρ[s] = 1.0f0)
    end
    return nothing
end
