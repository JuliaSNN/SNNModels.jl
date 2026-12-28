#=
Stimuli with private noise per neuron, in a partition.

The serial stimulus draws, at every step, the numbers of all its target neurons from the stream of the model. Its form in a partition has
the field `rng`, the stream of the private numbers, and is built in one of two ways (keyword `streams` of `partition`):
- `rng` is the task-local stream, on which the loop has installed the common stream of the model (`:replay`). The stimulus makes the
  draws of all the target neurons, with the function of the serial stimulus, and applies those of the local ones: the input of a neuron
  does not depend on the number of partitions, and the stimuli that follow see the same stream.
- `rng` is a stream of the partition and the stimulus (`:independent`). The stimulus draws for the local neurons only.

Inputs    a `PoissonStimulus` or a `CurrentStimulus`, the slice of its target population, and `rng`.
Outputs   `LocalPoissonStimulus`, `LocalCurrentStimulus` with their `stimulate!`.
=#

# Positions, in the list `neurons` of a stimulus, of the numbers that a partition with the neurons `r` draws.
_drawn_positions(neurons, r::NeuronList, ::Random.TaskLocalRNG) = eachindex(neurons)
_drawn_positions(neurons, r::NeuronList, ::Random.Xoshiro) = findall(i -> i in r, neurons)

# ---- Poisson input --------------------------------------------------------------------------------------------------------------

"""
    LocalPoissonStimulus

Form of a [`PoissonStimulus`](@ref) in a partition. One count is drawn from `rng` per entry of `local_index`: the index, in the slice, of
a target neuron, or 0 if that neuron is in another partition. `g` is the target variable of the slice, `inbox` the log of the neurons written
(`attach_driver!`), or `nothing`.
"""
struct LocalPoissonStimulus{VFT<:AbstractVector,RT<:Random.AbstractRNG,TLT<:Union{Nothing,TouchList}} <: AbstractStimulus
    id::String
    name::String
    param::PoissonStimulusParameter      # abstract: the loop passes it to `stimulate!` as it is, without a copy per step
    local_index::Vector{Int}
    g::VFT
    rng::RT
    inbox::TLT
    targets::Dict
    records::Dict
end

function _slice_stimulus(s::PoissonStimulus, param, pop, post, r::NeuronList, rng)
    targets = Dict{Symbol,Any}(:pre => :PoissonStim, :post => post.id)
    g, _ = synaptic_target(targets, post, _target_symbols(post, s.targets[:sym])...)
    local_index = Int[i in r ? _local_index(r, i) : 0 for i in s.neurons[_drawn_positions(s.neurons, r, rng)]]
    inbox = _logs_writes(param) ? attach_driver!(post) : nothing
    return LocalPoissonStimulus(randstring(12), s.name, param, local_index, g, rng, inbox, targets, Dict())
end

function stimulate!(p::LocalPoissonStimulus, param::PoissonStimulusParameter, time::Time, dt::AbstractFloat)
    # The rate is common to all neurons. It is computed in every partition, also in one without target neurons, and a rate function that
    # draws does so on the common stream, not on `rng`: it takes the same values everywhere.
    λ = _poisson_mean(param, time, dt)
    0 < λ < Inf || return _no_input(p, λ)                # as the serial stimulus: a rate that is not finite is an error

    (; local_index, g, rng, inbox) = p
    μ = param.μ
    _draw_poisson_counts!(length(local_index), λ, rng) do k, count
        @inbounds i = local_index[k]
        i > 0 || return nothing                          # a neuron of another partition
        @inbounds g[i] += μ * eltype(g)(count)
        _touch!(inbox, i)
    end
    return nothing
end

# ---- current noise --------------------------------------------------------------------------------------------------------------

"""
    LocalCurrentStimulus

Form of a [`CurrentStimulus`](@ref) in a partition. `randcache` holds the numbers drawn from `rng` at a step; the local target
`neurons[k]` uses `randcache[positions[k]]`. `param` holds the values of the neurons of the slice.
"""
struct LocalCurrentStimulus{VFT<:AbstractVector,RT<:Random.AbstractRNG} <: AbstractStimulus
    id::String
    name::String
    param::CurrentParameter              # abstract, as in `CurrentStimulus`
    neurons::Vector{Int}
    positions::Vector{Int}
    randcache::VFT
    I::VFT
    rng::RT
    targets::Dict
    records::Dict
end

function _slice_stimulus(s::CurrentStimulus, param, pop, post, r::NeuronList, rng)
    # the stimulus stores the vector it writes, not its name
    field = findfirst(f -> getfield(pop, f) === s.I, fieldnames(typeof(pop)))
    field === nothing && throw(ArgumentError(
        "partition: the target of the current stimulus $(s.name) is not a field of the population $(pop.name)"))

    # `positions` count along the numbers that are drawn, not along the list of the original stimulus
    drawn = s.neurons[_drawn_positions(s.neurons, r, rng)]
    positions = findall(i -> i in r, drawn)
    neurons = Int[_local_index(r, drawn[k]) for k in positions]

    local_param = CurrentNoise(; I_base = param.I_base[r], I_dist = param.I_dist, α = param.α[r])
    targets = Dict{Symbol,Any}(s.targets..., :post => post.id)
    return LocalCurrentStimulus(randstring(12), s.name, local_param, neurons, positions, similar(s.randcache, length(drawn)),
                                getfield(post, field), rng, targets, Dict())
end

function stimulate!(p::LocalCurrentStimulus, param::CurrentNoise, time::Time, dt::Float32)
    rand!(p.rng, param.I_dist, p.randcache)
    _apply_current_noise!(p.I, p.neurons, p.positions, p.randcache, param.I_base, param.α)
    return nothing
end
