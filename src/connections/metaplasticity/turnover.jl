"""
    TurnoverParam <: MetaPlasticityParameter

Abstract type of the structural-turnover rules used by `Turnover`: `RandomTurnover` and
`ActivityDependentTurnover`.
"""
abstract type TurnoverParam <: MetaPlasticityParameter end

@doc raw"""
    RandomTurnover(; rate = -1.0f0, τ = 1 / rate, threshold = 0.1f0, μ = 3.0f0)

Parameters of random structural turnover: every `τ`, each synapse is moved with probability
`threshold` to a new, uniformly chosen postsynaptic target. A recurrent `SpikingSynapse` gets no autapses.

# Fields
- `rate::Float32`: rate of the turnover events (1/ms); only used to compute the default `τ`. Pass `rate` or `τ`, both positive (`ArgumentError`
  otherwise); `-1` stands for a rate that was not given.
- `τ::Float32 = 1 / rate`: interval between turnover events (ms).
- `threshold::Float32 = 0.1`: probability that a synapse is rewired at a turnover event.
- `μ::Float32 = 3.0`: parameter of the new weights, drawn from ``\mathcal{N}(\mu, \sqrt{\mu})`` truncated to positive values. Their mean is
  larger than `μ`, see [`synaptic_turnover!`](@ref).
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

Parameters of activity-dependent structural turnover: every `τ`, `round(fraction * n)` of the `n` synapses, those with the lowest pre/post
co-activity, are moved to new postsynaptic targets.

# Fields
- `rate::Float32`: rate of the turnover events (1/ms); only used to compute the default `τ`. Pass `rate` or `τ`, both positive (`ArgumentError`
  otherwise); `-1` stands for a rate that was not given.
- `τ::Float32 = 1 / rate`: interval between turnover events (ms).
- `fraction::Float32 = 0.1`: fraction of the synapses moved at every event.
- `τpre::Float32 = 250ms`, `τpost::Float32 = 250ms`: time constants of the pre- and
  postsynaptic activity traces (ms).
- `μ::Float32 = 3.0`: parameter of the new weights, drawn from ``\mathcal{N}(\mu, \sqrt{\mu})`` truncated to positive values. Their mean is
  larger than `μ`, see [`synaptic_turnover!`](@ref).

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

snn_kw_finalize(::Type{<:RandomTurnover}, f::NamedTuple) = _check_turnover("RandomTurnover", f, :threshold)
snn_kw_finalize(::Type{<:ActivityDependentTurnover}, f::NamedTuple) = _check_turnover("ActivityDependentTurnover", f, :fraction)

# `share`: the field with the share of synapses that moves at an event
function _check_turnover(rule, f::NamedTuple, share::Symbol)
    f.rate > 0 || f.rate == -1 || throw(ArgumentError("$rule: the rate must be positive, got $(f.rate)"))
    if !(f.τ > 0 && isfinite(f.τ))
        given = f.rate == -1 && f.τ == -1 ? "" : " It must be a positive finite number, got τ = $(f.τ) ms."
        throw(ArgumentError("$rule: the interval between events is missing or wrong, pass `rate` or `τ`.$given"))
    end
    0 <= f[share] <= 1 || throw(ArgumentError("$rule: `$share` must be between 0 and 1, got $(f[share])"))
    return f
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
2. the `round(Int, fraction * n)` synapses with the lowest ``p_s`` are selected among the ``n``. Synapses with the same ``p_s`` (e.g. 0, when one of
   their neurons has never fired) are chosen at random, with the random stream of the simulation;
3. every selected synapse moves to a new postsynaptic neuron, chosen without replacement among the neurons not yet targeted by the
   same presynaptic neuron (uniform weights `p[post, pre] = 1`), and its weight is drawn from ``\mathcal{N}(\mu, \sqrt{\mu})`` truncated to positive
   values (its mean is larger than ``\mu``, see [`synaptic_turnover!`](@ref)); the sparse structure is then rebuilt.

The new target is never the presynaptic neuron itself in a recurrent `SpikingSynapse`, which is built without autapses. Fewer synapses move
only if a presynaptic neuron has fewer free targets than selected synapses; its least active ones then move.

# Fields
- `param::TurnoverParam`; `synapse`: the rewired connection.
- `pre`, `post::Vector{Float32}`: activity traces of the neurons, from the spikes that they emit (a transmission delay does not count).
- `p::Matrix{Float32}`: `N_post x N_pre` sampling weights of new targets (all ones).
- `p_rewire::Vector{Float32}` (1 element): largest co-activity among the synapses selected at the last event (`threshold` for
  `RandomTurnover`).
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

Build a `Turnover` acting on `synapse`. An `ArgumentError` is thrown for a synapse that cannot be rewired (a multi-receptor `SpikingSynapse`), or whose
long-term rule allows no positive weight.
"""
function MetaPlasticity(param::T, synapse; kwargs...) where {T<:TurnoverParam}
    _check_rewirable(synapse)
    _weight_bounds(synapse)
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
    @unpack τpre, τpost = param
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


"""
    plasticity!(c::Turnover, param::ActivityDependentTurnover)

Move the `round(Int, param.fraction * n)` least co-active of the `n` synapses, given their co-activity `c.p_values`.
"""
function plasticity!(c::Turnover, param::ActivityDependentTurnover)
    @unpack synapse, p, p_values, p_rewire = c
    n_moved = clamp(round(Int, Float64(param.fraction) * length(p_values)), 0, length(p_values))
    selected = Int[]
    if n_moved > 0
        p_rewire[1] = partialsort(p_values, n_moved)
        selected = _lowest_values(p_values, n_moved, p_rewire[1])
    end
    _rewire!(synapse, selected, p_values; p_new = (post, pre) -> p[post, pre], μ = param.μ)
    return nothing
end

# Positions of the `n` lowest `values`, of which `largest` is the n-th in increasing order; those equal to `largest` are drawn at random.
function _lowest_values(values, n::Int, largest)
    below, ties = findall(<(largest), values), findall(==(largest), values)
    n_ties = n - length(below)
    n_ties < length(ties) && (ties = sample(ties, n_ties; replace = false))
    return append!(below, ties)
end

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
- `μ = 3.0`: new weights are drawn from ``\mathcal{N}(\mu, \sqrt{\mu})`` (mean ``\mu``, standard deviation ``\sqrt{\mu}``) truncated to positive
  values. The truncation makes their mean larger than ``\mu``:
```math
\langle W \rangle = \mu + \sqrt{\mu}\,\frac{\varphi(\sqrt{\mu})}{\Phi(\sqrt{\mu})},
```
  with ``\varphi`` and ``\Phi`` the density and the cumulative distribution of the standard normal: 3.16 for ``\mu = 3``, 1.29 for ``\mu = 1``, 0.29 for
  ``\mu = 0.1`` and 0.084 for ``\mu = 0.01``. If the synapse has a long-term rule with weight bounds, the distribution is truncated to
  `[max(Wmin, 0), Wmax]` instead.

# Procedure
1. The synapses to rewire are selected with `p_values[s] <= p_rewire`.
2. For every presynaptic neuron with a selected synapse, the candidate targets are the postsynaptic neurons it does
   not contact yet, weighted by `p_new(post, pre)`. A neuron is no candidate for itself in a `SpikingSynapse` of a population onto itself,
   which is built without autapses.
3. For each of them, as many new targets as rewired synapses are sampled without
   replacement (if there are fewer free targets than selected synapses, only as many
   synapses as free targets are rewired, those with the lowest `p_values`); the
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
    p_values = isnothing(p_values) ? rand(Uniform(0, 1), length(C.W)) : p_values
    return _rewire!(C, findall(<=(p_rewire), p_values), p_values; p_new, μ)
end

# Move the synapses `selected` (positions in `C.W`) to new targets, with new weights. An event brings the deferred weight updates (`vSTDPParameter`) up to date also
# if no synapse moves: the partitions do it before they know what the event selects, and the rounding of the later updates depends on it.
function _rewire!(C::AbstractConnection, selected::Vector{Int}, p_values; p_new, μ)
    _check_rewirable(C)
    lowest, highest = _weight_bounds(C)
    _check_traces_can_move(C)
    sync_weights!(C)
    isempty(selected) && return nothing
    expect_weight_changes!(C)
    synapses, targets = _draw_new_targets(C.I, C.colptr, length(C.fireI), selected, p_values, p_new; autapses = !_built_without_autapses(C))
    _move_synapses!(C, synapses, targets, truncated(Normal(μ, sqrt(μ)), lowest, highest))
    update_sparse_matrix!(C)
end

"""
    _draw_new_targets(I, colptr, Npost, selected, p_values, p_new; autapses) -> (synapses, targets)

Synapses to move (positions in CSC order) and their new postsynaptic neurons, for the synapses `selected`. If a presynaptic neuron has fewer free
targets than selected synapses, those with the lowest `p_values` move. `p_new` as in `synaptic_turnover!`; with `autapses = false` a neuron is no
target of its own. The arrays of the candidates are reused: the memory is proportional to `Npost` and to the synapses that move.
"""
function _draw_new_targets(I, colptr, Npost::Int, selected, p_values, p_new::F; autapses::Bool) where {F}
    synapses, targets = sizehint!(Int[], length(selected)), sizehint!(Int[], length(selected))
    is_selected = falses(length(I))
    is_selected[selected] .= true
    own = Int[]                                  # selected synapses of one presynaptic neuron
    candidates = sizehint!(Int[], Npost)
    contacted = zeros(Bool, Npost)
    # The order of the candidates decides which neuron a random number selects: it is that of the set of all neurons, common to all columns.
    order = collect(setdiff(Set(1:Npost), ()))
    # weights of the candidates, in the type returned by `p_new`: the arithmetic of the sampling follows it
    T = Base.promote_op(p_new, Int, Int)
    weights = sizehint!((isconcretetype(T) ? T : Real)[], Npost)

    for pre in 1:(length(colptr)-1)
        column = Int(colptr[pre]):(Int(colptr[pre+1])-1)
        empty!(own)
        for s in column
            is_selected[s] && push!(own, s)
        end
        isempty(own) && continue

        _free_targets!(candidates, order, contacted, I, column)
        autapses || filter!(!=(pre), candidates)
        resize!(weights, length(candidates))
        for (k, post) in enumerate(candidates)
            weights[k] = p_new(post, pre)
        end

        n_moved = min(length(own), count(>(0), weights))
        n_moved == 0 && continue
        n_moved < length(own) && resize!(sort!(own; by = s -> p_values[s]), n_moved)
        append!(synapses, own)
        resize!(targets, length(synapses))
        sample!(candidates, Weights(weights), view(targets, (length(synapses)-n_moved+1):length(synapses)); replace = false)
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

# Interval of the new weights: positive, and between the bounds of the long-term rule if it has any.
_weight_bounds(C) = (0.0, Inf)
function _weight_bounds(C::SpikingSynapse)
    rule = C.LTPParam
    lowest = hasproperty(rule, :Wmin) ? max(Float64(rule.Wmin), 0.0) : 0.0
    highest = hasproperty(rule, :Wmax) ? Float64(rule.Wmax) : Inf
    lowest < highest || throw(ArgumentError(
        "turnover of $(C.name): the new weights are positive, but the rule $(nameof(typeof(rule))) allows weights from $(rule.Wmin) to $(rule.Wmax) only"))
    return lowest, highest
end

# Whether the constructor of `C` has removed the autapses: a `SpikingSynapse` of a population onto itself.
_built_without_autapses(C) = false
_built_without_autapses(C::SpikingSynapse) = haskey(C.targets, :pre) && C.targets[:pre] == get(C.targets, :post, nothing)
