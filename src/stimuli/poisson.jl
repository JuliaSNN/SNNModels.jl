"""
    PoissonStimulusParameter <: AbstractStimulusParameter

Supertype of the rate parameters of a [`PoissonStimulus`](@ref): `PoissonFixed`,
`PoissonInterval` and `PoissonVariable`. Each subtype defines `get_poisson_rate(param, time)`
and has the fields `μ` (increment per input spike) and `active` (on/off switch).
"""
abstract type PoissonStimulusParameter <: AbstractStimulusParameter end

"""
    PoissonVariable(; variables::Dict{Symbol,Any}, rate::Function, μ = 1.0f0, active = [true])

Rate parameter of a [`PoissonStimulus`](@ref) whose rate is a function of time.

At every step the rate is `rate(get_time(time), variables)`: `rate` must accept the current
time (ms, a `Float64`; compare it with `Float64` times, a threshold such as `k * 0.1f0` can act one step later) and the `variables` dictionary and return a rate in library units (use `Hz`).
`variables` can be changed at runtime with `set_variable!(stim, key, value)`.

# Fields
- `variables::Dict{Symbol,Any}` (required): arguments passed to `rate`.
- `rate::Function` (required): `(t::Float64, variables) -> rate`. No input is given while the rate is 0 or negative; a `NaN` or infinite rate
  stops the run with an `ArgumentError`.
- `μ::Float32 = 1.0`: increment of the target variable per input spike (units of the target
  variable, e.g. nS for a conductance).
- `active::Vector{Bool} = [true]`: the stimulus is applied only if `active[1]`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
osc(t, v) = v[:r0] * (1 + sin(2π * t / v[:period]))
param = SNN.PoissonVariable(variables = Dict{Symbol,Any}(:r0 => 10Hz, :period => 100ms), rate = osc)
stim = SNN.Stimulus(param, E, :ge)
```
"""
PoissonVariable

@snn_kw struct PoissonVariable{FT = Float32,VDT = Dict{Symbol,Any}} <: PoissonStimulusParameter
    variables::VDT
    rate::Function
    μ::FT = 1.0f0
    active::VBT = [true]
end

"""
    PoissonFixed(; rate = 0, μ = 1.0f0, active = [true])

Rate parameter of a [`PoissonStimulus`](@ref) with a constant rate. Every targeted neuron
receives an independent Poisson spike train of rate `rate`.

# Fields
- `rate::Float32 = 0`: rate of the Poisson input per target neuron (library units, use
  `Hz`; e.g. `rate = 10Hz`), finite and not negative.
- `μ::Float32 = 1.0`: increment of the target variable per input spike.
- `active::Vector{Bool} = [true]`: the stimulus is applied only if `active[1]`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
stim = SNN.Stimulus(SNN.PoissonFixed(rate = 100Hz, μ = 0.5), E, :ge)
```
"""
PoissonFixed

@snn_kw mutable struct PoissonFixed{R = Float32} <: PoissonStimulusParameter
    rate::R = 0
    μ::R = 1.0f0
    active::VBT = [true]
end

snn_kw_finalize(::Type{<:PoissonFixed}, f::NamedTuple) = (_check_rate("PoissonFixed", f.rate); f)


"""
    PoissonInterval(; rate, intervals = Vector{Vector{Float64}}([]), μ = 1.0f0, active = [true])

Rate parameter of a [`PoissonStimulus`](@ref) that is on only inside given time intervals.
The rate is `rate` when the current time `t` satisfies `int[1] < t < int[end]` for at least
one interval `int` in `intervals`, and `0` otherwise. A bound that differs from `t` only by its rounding (e.g. a `Float32` bound) counts
as equal to it.

# Fields
- `rate::Float32` (required): rate per target neuron while active (use `Hz`), finite and not negative.
- `intervals::Vector{Vector{Float64}} = []`: list of `[start, end]` intervals in ms; can be
  replaced at runtime with `set_intervals!`. Stored in `Float64` whatever the precision of the model; bounds given in `Float32` are
  0.125 ms apart above 1048576 ms (17 min), use `Float64` there.
- `μ::Float32 = 1.0`: increment of the target variable per input spike.
- `active::Vector{Bool} = [true]`: the stimulus is applied only if `active[1]`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
param = SNN.PoissonInterval(rate = 50Hz, intervals = [[100ms, 200ms], [400ms, 500ms]])
stim = SNN.Stimulus(param, E, :ge)
```
"""
PoissonInterval

@snn_kw mutable struct PoissonInterval{R = Float32,VVFT = Vector{Vector{Float64}}} <: PoissonStimulusParameter
    rate::R
    intervals::VVFT= Vector{Vector{Float64}}([])
    μ::R = 1.0f0
    active::VBT = [true]
end

# Bounds given in Float32 are read as their decimal value (`20.3f0` as 20.3 ms), like the spike lists. A `Float64` list is stored as it is and
# stays shared with the user.
function snn_kw_finalize(::Type{T}, f::NamedTuple) where {T<:PoissonInterval}
    _check_rate("PoissonInterval", f.rate)
    T <: PoissonInterval{<:Any,Vector{Vector{Float64}}} || return f
    f.intervals isa Vector{Vector{Float64}} && return f
    return merge(f, (; intervals = _float64_intervals(f.intervals)))
end
_float64_intervals(intervals) = Vector{Float64}[Float64[_ms64(bound) for bound in interval] for interval in intervals]

# the bounds are times: they keep their type and are shared with the parameter given by the user
function convert_precision(param::PoissonInterval{R,VVFT}, ::Type{T}) where {R,VVFT,T<:AbstractFloat}
    R === T && return param
    return PoissonInterval{T,VVFT}(T(param.rate), param.intervals, T(param.μ), param.active)
end


@doc raw"""
    PoissonStimulus(post::AbstractPopulation, sym::Symbol; param::PoissonStimulusParameter,
                    neurons = :ALL, comp = nothing, p_post = -1, name = "Poisson")
    Stimulus(param::PoissonStimulusParameter, post, sym; kwargs...)

Independent Poisson spike trains delivered directly to a target variable of `post`.

Each targeted neuron `n` receives its own Poisson process of rate ``\nu(t)`` given by
`get_poisson_rate(param, time)`. There is no presynaptic population and no weight matrix:
every input spike adds `param.μ` to the target variable `g` (the receptor or conductance
selected by `sym`, and `comp` for multicompartment neurons).

# Equations
At each step, for every targeted neuron ``n``:
```math
g_n \leftarrow g_n + \mu\, k_n, \qquad k_n \sim \mathrm{Poisson}(\nu(t)\,\Delta t)
```
Nothing is added when ``\nu(t)\,\Delta t \le 0`` or when `param.active[1] == false`.

The counts are sampled sparsely, at a cost proportional to the number of input spikes (see
[`stimulate!`](@ref)). Neurons written are logged in `inbox` (see `attach_driver!`).

# Integration
At every step the rate is read at the current time and the counts are drawn exactly from the Poisson distribution of mean
``\nu(t)\,dt`` (no Bernoulli approximation), independently for each neuron.

# Constructor arguments
- `post`: target population.
- `sym::Symbol`: target variable, resolved by `synaptic_target` of the population type
  (e.g. `:ge`/`:glu` and `:gi`/`:gaba` for generalized IF neurons).
- `param` (required): `PoissonFixed`, `PoissonInterval` or `PoissonVariable`.
- `neurons = :ALL`: all neurons of `post`; a vector of indices; a Boolean mask with one entry per neuron of `post` (`true`: the
  neuron is targeted); or `:p_post` to sample
  `round(Int, p_post * post.N)` neurons without replacement (if `p_post` is outside
  `[0, 1]` a warning is emitted and all neurons are used). An index outside the population or a mask of another length is an
  `ArgumentError`. A neuron listed `k` times receives `k` independent spike trains.
- `comp = nothing`: compartment (multicompartment models, e.g. `:d1`).
- `p_post = -1`: fraction of targeted neurons, used only with `neurons = :p_post`.
- remaining keywords (e.g. `name = "Poisson"`, `id`) are forwarded to the struct.

# Fields
- `id::String`, `name::String = "Poisson"`
- `param::PoissonStimulusParameter`
- `neurons::Vector{Int}`: targeted neuron indices.
- `g::VFT`: the target variable of `post` (shared, not copied); `VFT` and `param` follow the precision of `post`.
- `targets::Dict`, `records::Dict`
- `inbox`: log of the neurons of `post` written (see `attach_driver!`), or `nothing`.

The stimulus has no spike vector of its own (it is not a presynaptic population).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
stim = SNN.PoissonStimulus(E, :ge; param = SNN.PoissonFixed(rate = 20Hz), neurons = :p_post, p_post = 0.5)
model = SNN.compose(; E, stim)
SNN.monitor!(E, :fire)
SNN.sim!(; model, duration = 100ms)
```
"""
PoissonStimulus

# whether `stimulate!` with this parameter logs the neurons it writes in `inbox` (only the built-in parameters do)
_logs_writes(::PoissonStimulusParameter) = false
_logs_writes(::Union{PoissonFixed,PoissonVariable,PoissonInterval}) = true

@snn_kw struct PoissonStimulus{VFT = Vector{Float32},PT <: PoissonStimulusParameter,TLT = Nothing} <: AbstractStimulus
    id::String = randstring(12)
    name::String = "Poisson"
    param::PT
    ##
    neurons::VIT
    g::VFT # target conductance for soma
    targets::Dict = Dict()
    records::Dict = Dict()
    inbox::TLT = nothing  # log of the neurons of `post` written (TouchList), if post has a sparse update
end

# `stimulate!` does not check the indices: they are checked here, against the target variable, for every constructor
snn_kw_finalize(::Type{<:PoissonStimulus}, f::NamedTuple) =
    merge(f, (; neurons = _neuron_ids(f.neurons, length(f.g), "PoissonStimulus $(f.name)")))

function PoissonStimulus(
    post::T,
    sym::Symbol;
    param::PoissonStimulusParameter,
    neurons = :ALL,
    comp = nothing,
    p_post = -1,
    kwargs...,
) where {T<:AbstractPopulation}
    targets = Dict(:pre => :PoissonStim, :post => post.id)
    g, _ = synaptic_target(targets, post, sym, comp)
    param = convert_precision(param, eltype(g))   # the stimulus has the precision of its target (`float_type`)
    if neurons === :ALL
        neurons = 1:post.N
    elseif neurons === :p_post
        if p_post < 0 || p_post > 1
            @warn "p_post should be between 0 and 1. Setting neurons to :ALL."
            neurons = 1:post.N
        else
            neurons = sample(1:post.N, round(Int, p_post * post.N); replace = false)
        end
    end

    # a user-defined parameter with its own `stimulate!` does not log its writes: the target keeps its dense update
    inbox = _logs_writes(param) ? attach_driver!(post) : nothing
    return PoissonStimulus(;
        VFT = typeof(g),   # `g` may be a row view of a receptor matrix (see `receptor_matrix`)
        param = param,
        PT = typeof(param),
        inbox = inbox,
        TLT = typeof(inbox),
        targets = targets,
        neurons = neurons,
        g = g,
        kwargs...,
    )
end


"""
    Stimulus(param::PoissonStimulusParameter, post::AbstractPopulation, sym::Symbol; kwargs...)
    Stimulus(param::PoissonStimulusParameter, post::AbstractPopulation, sym::Symbol, comp; kwargs...)

Build a [`PoissonStimulus`](@ref) on `post`; equivalent to
`PoissonStimulus(post, sym; param, kwargs...)` (with `comp` the compartment, as for the other
stimulus types).
"""
function Stimulus(
    param::PoissonStimulusParameter,
    post::T,
    sym::Symbol;
    kwargs...,
) where {T<:AbstractPopulation}
    return PoissonStimulus(post, sym; param, kwargs...)
end

Stimulus(param::PoissonStimulusParameter, post::T, sym::Symbol, comp; kwargs...) where {T<:AbstractPopulation} =
    PoissonStimulus(post, sym; param, comp, kwargs...)


"""
    get_poisson_rate(param::PoissonStimulusParameter, time::Time)

Rate of a Poisson stimulus at the current time: `param.rate(get_time(time), param.variables)`
for `PoissonVariable`, `param.rate` for `PoissonFixed`, and for `PoissonInterval` `param.rate`
inside one of `param.intervals` (strict inequalities; a bound equal to the time up to its rounding is outside) and `0` outside.
"""
function get_poisson_rate(param::PoissonVariable, time::Time)
    return param.rate(get_time(time), param.variables)
end

function get_poisson_rate(param::PoissonFixed, time::Time)
    return param.rate
end

function get_poisson_rate(param::PoissonInterval, time::Time)
    t, dt = get_time(time), get_dt(time)
    for int in param.intervals
        start, stop = int[1], int[end]
        inside = start < t < stop && !_same_time(start, t, dt) && !_same_time(stop, t, dt)
        inside && return param.rate
    end
    return 0
end

"""
    _zt_poisson(λ, rng = Random.default_rng())

Draw `k ~ Poisson(λ)` conditioned on `k >= 1` from the stream `rng`: by inversion of the truncated cdf for `λ < 1`, by
rejection of `Poisson(λ)` draws otherwise.
"""
@inline function _zt_poisson(λ::Float64, rng::Random.AbstractRNG = Random.default_rng())
    if λ < 1.0
        pk = λ / expm1(λ)
        u = rand(rng)
        u < pk && return 1
        k = 1
        cdf = pk
        while k < 64
            k += 1
            pk *= λ / k
            cdf += pk
            u < cdf && break
        end
        return k
    else
        d = Distributions.Poisson(λ)
        while true
            k = rand(rng, d)
            k > 0 && return k
        end
    end
end

# A step without input: the rate is 0 or negative. A rate given as a function of time is known only here: `NaN` or infinite is an error.
@inline _no_input(p, λ) = isfinite(λ) ? nothing : _rate_error(p.name, λ)

"""
    stimulate!(p::PoissonStimulus, param::PoissonStimulusParameter, time::Time, dt)

If `param.active[1]`, add `param.μ` times a Poisson count of mean `λ = get_poisson_rate(param, time) * dt`
to `p.g[n]` for every neuron `n` in `p.neurons`, drawn independently per neuron.

Sampling: a neuron receives at least one spike with probability `1 - exp(-λ)`, independently, so the
next such neuron of `p.neurons` is found by a geometric gap `floor(-log(1 - U) / λ)`, and its count is
drawn from the zero-truncated Poisson distribution (`_zt_poisson`). Every count is exactly `Poisson(λ)`
and independent; the cost per step is `O(1 + λ n)` for `n` targeted neurons. The rate is read at every
step. Neurons written are logged in `p.inbox` (see `attach_driver!`). Uses the global RNG.
"""
function stimulate!(
    p::PoissonStimulus,
    param::PoissonStimulusParameter,
    time::Time,
    dt::AbstractFloat,
)
    λ = _poisson_mean(param, time, dt)
    0 < λ < Inf || return _no_input(p, λ)
    μ = param.μ
    @unpack neurons, g, inbox = p
    _draw_poisson_counts!(length(neurons), λ) do k, count
        @inbounds i = neurons[k]
        @inbounds g[i] += μ * eltype(g)(count)
        _touch!(inbox, i)
    end
    return nothing
end

# Mean number of input spikes per neuron in this step (0 when the stimulus is switched off).
_poisson_mean(param::PoissonStimulusParameter, time::Time, dt) =
    param.active[1] ? Float64(get_poisson_rate(param, time) * dt) : 0.0

# One step of `n` independent Poisson counts of mean `λ > 0`: calls `deliver!(k, count)` for every `k` in `1:n` with a non-zero count, in
# ascending order. The numbers are drawn from `rng` and do not depend on `deliver!`.
@inline function _draw_poisson_counts!(deliver!::F, n::Int, λ::Float64, rng::Random.AbstractRNG = Random.default_rng()) where {F}
    k = 0
    while true
        gap = -log1p(-rand(rng)) / λ        # neurons skipped before the next one with a spike
        k + 1.0 + gap >= n + 1.0 && return nothing
        k += 1 + floor(Int, gap)
        deliver!(k, _zt_poisson(λ, rng))
    end
end


export PoissonStimulus,
    stimulate!,
    PoissonStimulusParameter,
    PoissonVariable,
    PoissonFixed,
    PoissonInterval,
    get_poisson_rate
