"""
    CurrentParameter <: AbstractStimulusParameter

Supertype of the parameters of a [`CurrentStimulus`](@ref). The only subtype is
[`CurrentNoise`](@ref).
"""
abstract type CurrentParameter <: AbstractStimulusParameter end


@doc raw"""
    CurrentNoise(N::Union{Number,AbstractPopulation}; I_base = 0, I_dist = Normal(0.0, 0.0), α = 0.0)
    CurrentNoise(; I_base = zeros(Float32, 0), I_dist = Normal(0.0, 0.0), α = ones(Float32, 0))

Parameter of a [`CurrentStimulus`](@ref): a constant current plus noise, optionally
low-pass filtered.

# Equations
At every step, for each stimulated neuron ``i`` (with one independent draw
``\xi_i \sim`` `I_dist` per stimulated neuron):
```math
I_i \leftarrow (1 - \alpha_i)\,(I^{base}_i + \xi_i) + \alpha_i\, I_i
```
With ``\alpha_i = 0`` the current is redrawn independently every step (white noise around
`I_base`); with ``0 < \alpha_i < 1`` it is an AR(1) (exponentially filtered) process with
correlation time ``-\Delta t / \ln \alpha_i``, about ``\Delta t / (1 - \alpha_i)`` for ``\alpha_i`` close to 1. The noise amplitude is not scaled with
`dt`: the standard deviation of `I_dist` is the per-step standard deviation.

# Integration
The equation is applied once per step, as a recursion that does not contain `dt`: with the same `α` the correlation time is
proportional to `dt`. The current is constant during the step.

# Fields
- `I_base::Vector{Float32}`: baseline current per neuron (pA), indexed by neuron id.
- `I_dist::Distribution{Univariate,Continuous} = Normal(0.0, 0.0)`: noise distribution (pA).
- `α::Vector{Float32}`: filter coefficient per neuron (dimensionless, in ``[0, 1]``),
  indexed by neuron id.

`I_base` and `α` have one entry per neuron of the target population (also for a stimulus of some of its neurons): another length is an
`ArgumentError` when the stimulus is built.

The convenience constructor `CurrentNoise(N; I_base, I_dist, α)` takes the population (or
its size) and fills `I_base` and `α` with the given scalars (default `α = 0.0`). The keyword
struct defaults are empty vectors: give both `I_base` and `α`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
param = SNN.CurrentNoise(E; I_base = 100pA, I_dist = SNN.SNNModels.Normal(0.0, 20.0), α = 0.9)
stim = SNN.Stimulus(param, E)
```
"""
CurrentNoise

@snn_kw struct CurrentNoise{
    VFT = Vector{Float32},
    DT = Distribution{Univariate,Continuous},
} <: CurrentParameter
    I_base::VFT = zeros(Float32, 0)
    I_dist::DT = Normal(0.0, 0.0)
    α::VFT = ones(Float32, 0)
end

function CurrentNoise(
    N::Union{Number,AbstractPopulation};
    I_base::Number = 0,
    I_dist::Distribution = Normal(0.0, 0.0),
    α::Number = 0.0,
)
    if isa(N, AbstractPopulation)
        N = N.N
    end
    return CurrentNoise(
        I_base = fill(Float32(I_base), N),
        I_dist = I_dist,
        α = fill(Float32(α), N),
    )
end

"""
    CurrentStimulus(post::AbstractPopulation, sym::Symbol = :I; neurons = :ALL, param::CurrentParameter, kwargs...)
    Stimulus(param::CurrentParameter, post::AbstractPopulation, sym::Symbol = :I; kwargs...)

A stimulus that writes an external current into the field `sym` (default `:I`) of the
population `post`, for the neurons in `neurons`. The update rule is defined by the
parameter type (see [`CurrentNoise`](@ref)).

The stimulus writes (does not add to) the target vector, so two current stimuli on the
same field and neurons overwrite each other. Neurons that are not in `neurons` are never
modified. The current keeps its last value after the stimulus stops being called. On the input `:g` of an [`Identity`](@ref) population,
which is set to 0 at every step, it replaces what the stimuli before it have written to the same neuron in this step.

A subset of neurons is handled: the per-step random
numbers are indexed by position in `neurons`, while `I`, `I_base` and `α` are indexed by
neuron id.

# Constructor arguments
- `post`: target population; `sym = :I`: field of `post` that receives the current.
- `neurons = :ALL`: all neurons of `post`; a vector of neuron indices; or a Boolean mask with one entry per neuron of `post`. An index outside
  the population, an index given twice or a mask of another length is an `ArgumentError`.
- `param` (required): a `CurrentParameter`.
- remaining keywords (`name = "Current"`, `id`) are forwarded to the struct.

# Fields
- `param::CurrentParameter`; `name::String = "Current"`; `id::String`
- `neurons::Vector{Int}`: stimulated neurons.
- `randcache::Vector{Float32}`: one random number per stimulated neuron.
- `I::Vector{Float32}`: the target field of `post` (shared, not copied).
- `records::Dict`, `targets::Dict`

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10, param = SNN.IFParameter(C = 281pF, gl = 40nS))
stim = SNN.CurrentStimulus(E; neurons = [1, 2, 3], param = SNN.CurrentNoise(E; I_base = 500pA))
model = SNN.compose(; E, stim)
SNN.monitor!(E, [:v, :fire])
SNN.sim!(; model, duration = 100ms)
```
"""
CurrentStimulus
@snn_kw struct CurrentStimulus{VFT = Vector{Float32}} <: AbstractStimulus
    param::CurrentParameter
    name::String = "Current"
    id::String = randstring(12)
    neurons::VIT
    ##

    randcache::VFT = rand(length(neurons)) # random cache
    I::VFT # target input current
    records::Dict = Dict()
    targets::Dict = Dict()
end

# `stimulate!` does not check the indices: everything it reads is checked here, for every constructor
function snn_kw_finalize(::Type{<:CurrentStimulus}, f::NamedTuple)
    N = length(f.I)
    owner = "CurrentStimulus $(f.name)"
    neurons = _neuron_ids(f.neurons, N, owner; repeated = false)
    _check_current_length(owner, f.param, N)
    length(f.randcache) >= length(neurons) || throw(ArgumentError("$owner: `randcache` is shorter than `neurons`"))
    return merge(f, (; neurons))
end

_check_current_length(owner, param::CurrentParameter, N) = nothing
function _check_current_length(owner, param::CurrentNoise, N)
    for (field, vector) in ((:I_base, param.I_base), (:α, param.α))
        length(vector) == N || throw(ArgumentError(
            "$owner: `$field` of the CurrentNoise has $(length(vector)) entries, the population has $N neurons. " *
            "`CurrentNoise(post; I_base, I_dist, α)` builds the vectors from numbers."))
    end
    return nothing
end

# The current is written without a log of the neurons: the input of an `Identity` must then be read for all neurons (see `Identity`).
_count_writer!(post::AbstractPopulation, sym::Symbol) = nothing
_count_writer!(post::Identity, sym::Symbol) = (sym === :g && (post.nwriters += 1); nothing)

#### Constructors

function CurrentStimulus(
    post::T,
    sym::Symbol = :I;
    neurons = :ALL,
    param,
    kwargs...,
) where {T<:AbstractPopulation}
    neurons = _neuron_ids(neurons, length(getfield(post, sym)), "CurrentStimulus"; repeated = false)
    targets =
        Dict(:pre => :Current, :post => post.id, :sym => :soma, :type=>:CurrentStimulus)
    _require_float32("CurrentStimulus", getfield(post, sym))
    _count_writer!(post, sym)
    return CurrentStimulus(
        neurons = neurons,
        I = getfield(post, sym),
        targets = targets;
        param = param,
        kwargs...,
    )
end

"""
    Stimulus(param::CurrentParameter, post::AbstractPopulation, sym::Symbol = :I; kwargs...)

Build a [`CurrentStimulus`](@ref); equivalent to `CurrentStimulus(post, sym; param, kwargs...)`.
"""
function Stimulus(
    param::CurrentParameter,
    post::T,
    sym::Symbol = :I;
    kwargs...,
) where {T<:AbstractPopulation}
    return CurrentStimulus(post, sym; param, kwargs...)
end

#### Methods

"""
    stimulate!(p::CurrentStimulus, param::CurrentNoise, time::Time, dt::Float32)

Draw one noise sample per stimulated neuron from `param.I_dist` and set, for each
`i = p.neurons[k]`, `p.I[i] = (I_base[i] + ξ[k]) * (1 - α[i]) + p.I[i] * α[i]`.
"""
function stimulate!(p, param::CurrentNoise, time::Time, dt::Float32)
    rand!(param.I_dist, p.randcache)
    _apply_current_noise!(p.I, p.neurons, eachindex(p.neurons), p.randcache, param.I_base, param.α)
    return nothing
end

# Set the current of `neurons`; `positions[k]` is the place in `randcache` of the number drawn for `neurons[k]` (`randcache` has one
# entry per stimulated neuron, in the order of the stimulus, not of the neuron ids).
function _apply_current_noise!(I, neurons, positions, randcache, I_base, α)
    @inbounds @simd for k in eachindex(neurons)
        i = neurons[k]
        I[i] = (I_base[i] + randcache[positions[k]])*(1-α[i]) + I[i] * (α[i])
    end
    return nothing
end

export CurrentStimulus, CurrentParameter, stimulate!, CurrentNoise
