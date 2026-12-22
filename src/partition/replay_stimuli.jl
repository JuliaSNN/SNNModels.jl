#=
Stimuli with private noise per neuron, in a partition.

The serial stimulus draws, at every step, the numbers of all its target neurons from the stream of the model. Its replayed form makes the
same draws, with the same function, and applies only those of the local neurons: every partition consumes the stream as the serial run
does, so the input of a neuron does not depend on the number of partitions and the stimuli that follow see the same stream.
=#

"""
    ReplayedPoissonStimulus

Form of a [`PoissonStimulus`](@ref) in a partition. `local_index[k]` is the index, in the slice, of the `k`-th target neuron of the
original stimulus, or 0 if that neuron is in another partition; `g` is the target variable of the slice.
"""
struct ReplayedPoissonStimulus{VFT<:AbstractVector} <: AbstractStimulus
    id::String
    name::String
    param::PoissonStimulusParameter      # abstract: the loop passes it to `stimulate!` as it is, without a copy per step
    local_index::Vector{Int}
    g::VFT
    targets::Dict
    records::Dict
end

function _slice_stimulus(s::PoissonStimulus, param, pop, post, r::UnitRange{Int})
    targets = Dict{Symbol,Any}(:pre => :PoissonStim, :post => post.id)
    g, _ = synaptic_target(targets, post, _target_symbols(post, s.targets[:sym])...)
    local_index = Int[i in r ? i - first(r) + 1 : 0 for i in s.neurons]
    return ReplayedPoissonStimulus(randstring(12), s.name, param, local_index, g, targets, Dict())
end

function stimulate!(p::ReplayedPoissonStimulus, param::PoissonStimulusParameter, time::Time, dt::AbstractFloat)
    λ = _poisson_mean(param, time, dt)
    λ > 0 || return nothing
    (; local_index, g) = p
    μ = param.μ
    _draw_poisson_counts!(length(local_index), λ) do k, count
        @inbounds i = local_index[k]
        i > 0 && @inbounds g[i] += μ * eltype(g)(count)
    end
    return nothing
end

"""
    ReplayedCurrentStimulus

Form of a [`CurrentStimulus`](@ref) in a partition. `randcache` has one number per target neuron of the original stimulus; the local
target `neurons[k]` uses `randcache[positions[k]]`. `param` holds the values of the neurons of the slice.
"""
struct ReplayedCurrentStimulus{VFT<:AbstractVector} <: AbstractStimulus
    id::String
    name::String
    param::CurrentParameter              # abstract, as in `CurrentStimulus`
    neurons::Vector{Int}
    positions::Vector{Int}
    randcache::VFT
    I::VFT
    targets::Dict
    records::Dict
end

function _slice_stimulus(s::CurrentStimulus, param, pop, post, r::UnitRange{Int})
    # the stimulus stores the vector it writes, not its name
    field = findfirst(f -> getfield(pop, f) === s.I, fieldnames(typeof(pop)))
    field === nothing && throw(ArgumentError(
        "partition: the target of the current stimulus $(s.name) is not a field of the population $(pop.name)"))

    positions = findall(in(r), s.neurons)
    neurons = Int[s.neurons[k] - first(r) + 1 for k in positions]
    local_param = CurrentNoise(; I_base = param.I_base[r], I_dist = param.I_dist, α = param.α[r])
    targets = Dict{Symbol,Any}(s.targets..., :post => post.id)
    return ReplayedCurrentStimulus(randstring(12), s.name, local_param, neurons, positions, similar(s.randcache),
                                   getfield(post, field), targets, Dict())
end

function stimulate!(p::ReplayedCurrentStimulus, param::CurrentNoise, time::Time, dt::Float32)
    rand!(param.I_dist, p.randcache)
    _apply_current_noise!(p.I, p.neurons, p.positions, p.randcache, param.I_base, param.α)
    return nothing
end
