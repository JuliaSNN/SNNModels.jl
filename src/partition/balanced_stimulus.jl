#=
`BalancedStimulus` in a partition: Poisson input whose excitatory rate follows a random process, one per neuron or one for all of them
(`same_input = true`).

Inputs    a `BalancedStimulus`, the slice of its target population, and the stream of the private numbers (see `private_stimuli.jl`).
Outputs   the form of the stimulus in a partition, with its `stimulate!`, and `_gather_stimulus!` (state written back):
          - `ReplayedBalancedStimulus` (`streams = :replay`): the serial stimulus on all the neurons, of which the local ones are used;
          - `PrivateBalancedStimulus` (`:independent`, one rate per neuron): the serial stimulus on the local neurons, on the private stream;
          - `CommonRateStimulus` (`:independent`, one rate): the rate is drawn on the common stream, the spikes on the private one.
=#

# The serial stimulus drives the first `N` neurons only, in the order of the population: which neurons a slice drives would depend on the slice.
function _check_driven_neurons(s::BalancedStimulus, pop)
    Int(s.N) < Int(pop.N) && throw(ArgumentError(
        "partition: the stimulus $(_owner_name(s)) has N = $(Int(s.N)), fewer than the $(Int(pop.N)) neurons of the population $(pop.name): the serial run " *
        "drives only the first N neurons, which the partitions do not reproduce. Build the stimulus with N equal to the size of the population"))
    return nothing
end

# Targets of `s` in the slice `post` of its population `pop`. The stimulus holds the arrays that it writes (vectors, or row views of the receptor matrix),
# and the name of the second one only.
function _balanced_targets(s::BalancedStimulus, pop, post)
    places = (_counterpart(pop, post, s.ge), _counterpart(pop, post, s.gi))
    any(isnothing, places) && throw(ArgumentError(
        "partition: a target of the stimulus $(_owner_name(s)) is not a vector of the population $(pop.name): it was replaced after the construction, or " *
        "belongs to a copy of the population. Build the stimulus again"))

    # a population that counts its writers (`Identity`) must count both targets, as for `s`
    foreach(_ -> synaptic_target(Dict{Symbol,Any}(), post, _target_symbols(post, s.targets[:sym])...), places)
    return map(place -> place.value, places)
end

# Whether two targets are the very same memory. Two row views of one receptor matrix that were made apart are `===` when their types agree; the address
# decides otherwise. A target must be a whole array of the population (`_counterpart`): a part of one is refused, so no two targets overlap in part.
_same_memory(a, b) = a === b || (a isa StridedVector && b isa StridedVector && length(a) == length(b) && pointer(a) == pointer(b) && stride(a, 1) == stride(b, 1))

# Copy of `s` for `N` neurons with other targets and state; the target fields have the type of the targets, which may be views.
_balanced_copy(s::BalancedStimulus, N::Integer, ge, gi, r, noise) =
    BalancedStimulus(; GT = typeof(ge), GIT = typeof(gi), s.param, s.name, N, ge, gi, r, noise, randcache_β = zeros(Float32, N), targets = copy(s.targets))

# ---- the draws of all the neurons -----------------------------------------------------------------------------------------------

"""
    ReplayedBalancedStimulus

Form of a [`BalancedStimulus`](@ref) in a partition that makes all the draws of the serial run. `whole` is a copy of the stimulus for the whole population,
which writes in vectors of its own; `ge`, `gi` are the targets in the slice (vectors or views of its receptors), whose neurons are `neurons`.
"""
struct ReplayedBalancedStimulus{ST<:BalancedStimulus,GT<:AbstractVector,GIT<:AbstractVector,NT<:NeuronList} <: AbstractStimulus
    id::String
    name::String
    param::BalancedParameter
    whole::ST
    neurons::NT
    ge::GT
    gi::GIT
    targets::Dict
    records::Dict
end

function _slice_stimulus(s::BalancedStimulus, param, pop, post, r::NeuronList, ::Random.TaskLocalRNG)
    ge, gi = _balanced_targets(s, pop, post)
    N = Int(s.N)
    whole_e = zeros(Float32, N)
    whole_i = _same_memory(ge, gi) ? whole_e : zeros(Float32, N)    # both kinds of spikes may go to one vector
    whole = _balanced_copy(s, N, whole_e, whole_i, copy(s.r), copy(s.noise))
    return ReplayedBalancedStimulus(randstring(12), s.name, param, whole, r, ge, gi, Dict(s.targets..., :post => post.id), Dict())
end

# The additions start from the values that the targets hold, so that they are rounded as in the serial run; the input of the other neurons is discarded.
function stimulate!(p::ReplayedBalancedStimulus, param::BalancedParameter, time::Time, dt::Float32)
    (; whole, neurons, ge, gi) = p
    foreach(x -> fill!(x, 0), (whole.ge, whole.gi))
    view(whole.ge, neurons) .= ge
    view(whole.gi, neurons) .= gi

    stimulate!(whole, param, time, dt)
    ge .= view(whole.ge, neurons)
    gi .= view(whole.gi, neurons)
    return nothing
end

# ---- the draws of the local neurons --------------------------------------------------------------------------------------------

"""
    PrivateBalancedStimulus

Form of a [`BalancedStimulus`](@ref) in a partition that draws the numbers of its own neurons from the private stream `rng`. `part` is the stimulus of the
slice; `common` keeps the common stream while the private one is in its place.
"""
struct PrivateBalancedStimulus{ST<:BalancedStimulus} <: AbstractStimulus
    id::String
    name::String
    param::BalancedParameter
    part::ST
    ge::AbstractVector                   # the targets of `part`, for the monitors; the loop does not read them
    gi::AbstractVector
    rng::Random.Xoshiro
    common::Random.Xoshiro
    targets::Dict
    records::Dict
end

function stimulate!(p::PrivateBalancedStimulus, param::BalancedParameter, time::Time, dt::Float32)
    stream = Random.default_rng()
    copy!(p.common, stream)
    copy!(stream, p.rng)
    stimulate!(p.part, param, time, dt)
    copy!(p.rng, stream)
    copy!(stream, p.common)
    return nothing
end

"""
    CommonRateStimulus

Form of a [`BalancedStimulus`](@ref) with `same_input = true` in a partition that draws the spikes of its own neurons from the private stream `rng`. The rate
process (`r`, `noise`, one entry each) is common to all neurons: it is drawn from the common stream and is equal in all partitions.
"""
struct CommonRateStimulus{GT<:AbstractVector,GIT<:AbstractVector} <: AbstractStimulus
    id::String
    name::String
    param::BalancedParameter
    r::Vector{Float32}
    noise::Vector{Float32}
    ge::GT
    gi::GIT
    rng::Random.Xoshiro
    targets::Dict
    records::Dict
end

function _slice_stimulus(s::BalancedStimulus, param, pop, post, r::NeuronList, rng::Random.Xoshiro)
    ge, gi = _balanced_targets(s, pop, post)
    targets = Dict(s.targets..., :post => post.id)
    param.same_input && return CommonRateStimulus(randstring(12), s.name, param, s.r[1:1], s.noise[1:1], ge, gi, rng, targets, Dict())
    part = _balanced_copy(s, length(r), ge, gi, s.r[r], s.noise[r])
    return PrivateBalancedStimulus(randstring(12), s.name, param, part, ge, gi, rng, copy(rng), targets, Dict())
end

function stimulate!(p::CommonRateStimulus, param::BalancedParameter, time::Time, dt::Float32)
    (; r, noise, ge, gi, rng) = p
    (; r0, kIE, w, wIE) = param
    rate = _common_rate!(r, noise, param, rand(Float32), dt)
    _add_poisson_input!(gi, w * wIE, Float64(r0 * kIE * dt), rng)
    _add_poisson_input!(ge, w, Float64(rate * dt), rng)
    return nothing
end

# One step of the rate process of `BalancedParameter`, driven by the uniform number `u`; returns the excitatory rate.
function _common_rate!(r, noise, param::BalancedParameter, u::Float32, dt::Float32)
    (; r0, β, τ) = param
    kick = u - 0.5f0
    noise[1] = (noise[1] - kick) * (1.0f0 - dt / τ) + kick
    fluctuation = noise[1] * β
    rate = max(r0 / 2 * (fluctuation > 0 ? fluctuation : 1.0f0) + r[1], 0.0f0)
    r[1] += (r0 - rate) / 400ms * dt
    return rate
end

function _add_poisson_input!(g, weight::Float32, λ::Float64, rng::Random.Xoshiro)
    isfinite(λ) || _rate_error("BalancedStimulus", λ)
    λ > 0 || return nothing
    _draw_poisson_counts!(length(g), λ, rng) do i, count
        @inbounds g[i] += weight * Float32(count)
    end
    return nothing
end

# ---- state written back ---------------------------------------------------------------------------------------------------------

# `parts`: the stimulus in all the partitions, whose neurons are `neurons`. The numbers in `randcache_β` have no meaning between two steps.
function _gather_stimulus!(s::BalancedStimulus, parts, neurons)
    _gather_rates!(s, first(parts), parts, neurons)
    return nothing
end

_gather_rates!(s, q::ReplayedBalancedStimulus, parts, neurons) = (copyto!(s.r, q.whole.r); copyto!(s.noise, q.whole.noise))
_gather_rates!(s, q::CommonRateStimulus, parts, neurons) = (s.r[1] = q.r[1]; s.noise[1] = q.noise[1])
_gather_rates!(s, ::PrivateBalancedStimulus, parts, neurons) = foreach(parts, neurons) do q, list
    view(s.r, list) .= q.part.r
    view(s.noise, list) .= q.part.noise
end
