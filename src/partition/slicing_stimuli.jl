#=
Slices of the stimuli: the input of the neurons `r` of the target population.

A layer (`PoissonStimulusLayer`, `SpikeTimeStimulus`) is run whole in every partition, with the weights onto the local neurons only: its
spikes are common to all partitions, and it draws from the common stream (`streams.jl`). A stimulus with private noise per neuron is
replaced by its form for a partition (`private_stimuli.jl`).
The parameters are copied: a stimulus may change them during a run (e.g. `PoissonVariable.variables`).

Inputs    a stimulus of the model, the slice of its target population and the stream of its private noise.
Outputs   `_check_stimulus`, `_copy_parameters`, `_slice_stimulus` (the stimulus of a partition).
=#

# ---- supported stimuli ----------------------------------------------------------------------------------------------------------

# Throw an `ArgumentError` naming the stimulus if the partition runner cannot run it.
function _check_stimulus(s)
    s isa EmptyStimulus && return nothing
    _stimulus_draws(s, getfield(s, :param)) === nothing && throw(ArgumentError(
        "partition: stimulus $(nameof(typeof(s))) with the parameter $(nameof(typeof(s.param))) is not supported by the partition runner " *
        "(supported: PoissonStimulus, CurrentStimulus, PoissonStimulusLayer and SpikeTimeStimulus with the parameter types of the library)"))
    isempty(get(s.records, :data, ())) || throw(ArgumentError(
        "partition: monitors on the stimulus $(s.name) ($(nameof(typeof(s)))) are not supported"))
    return nothing
end

# ---- private copies of the parameters -------------------------------------------------------------------------------------------

"""
    _copy_parameters(stims, state) -> Vector

Copies of the parameters of the stimuli `stims`. An object shared by several stimuli is shared by their copies too. `state` holds the
arrays and components of the network: a parameter that refers to one of them is an `ArgumentError`, its copy would never change.
"""
function _copy_parameters(stims, state::Base.IdSet)
    copied = IdDict()                      # original object => copy
    params = Base.deepcopy_internal(Any[s.param for s in stims], copied)
    any(in(state), keys(copied)) && throw(ArgumentError(
        "partition: a stimulus parameter refers to the state of the network (a population, a connection, the clock or one of their arrays): " *
        "not supported, every partition holds a different part of it"))
    return params
end

# Objects of the network that change during a run.
function _network_state(pops, conns, time::Time)
    state = Base.IdSet{Any}()
    foreach(x -> _collect_state!(state, x), pops)
    foreach(x -> _collect_state!(state, x), conns)
    push!(state, time, time.t, time.tt)
    return state
end

_collect_state!(state, x) = nothing
_collect_state!(state, x::AbstractArray) = (ismutable(x) && push!(state, x); nothing)
function _collect_state!(state, x::Union{NamedTuple,AbstractComponent,PlasticityVariables})
    ismutable(x) && push!(state, x)
    for f in fieldnames(typeof(x))
        f in (:param, :targets, :records) || _collect_state!(state, getfield(x, f))
    end
    return nothing
end

# ---- slices ---------------------------------------------------------------------------------------------------------------------

"""
    _slice_stimulus(s, param, pop, post, r, rng) -> AbstractStimulus

Stimulus of the slice `post` = rows `r` of the target population `pop` of `s`, with the parameters `param` (a copy of `s.param`).
Private noise is drawn from `rng`: a stream of the partition, or the task-local one, which holds the common stream during a step. The draws
of a layer are common: it accepts the task-local stream only.
"""
function _slice_stimulus(s::PoissonStimulusLayer, param, pop, post, r::UnitRange{Int}, ::Random.TaskLocalRNG)
    weights, _ = _restrict_csc(s.colptr, s.I, s.W, r)
    sym, comp = _target_symbols(post, s.targets[:sym])
    q = PoissonStimulusLayer(post, sym, comp; conn = weights, param, name = s.name)
    _copy_layer_state!(q, s)
    return q
end

function _slice_stimulus(s::SpikeTimeStimulus, param, pop, post, r::UnitRange{Int}, ::Random.TaskLocalRNG)
    weights, _ = _restrict_csc(s.colptr, s.I, s.W, r)
    sym, comp = _target_symbols(post, s.targets[:sym])
    q = SpikeTimeStimulus(post, sym, comp; conn = weights, N = s.N, param, name = s.name)
    _copy_layer_state!(q, s)
    return q
end

_slice_stimulus(s, param, pop, post, r::UnitRange{Int}, rng) = throw(ArgumentError(
    "partition: the draws of the stimulus $(_owner_name(s)) are declared `PrivateDraws`, but they reach more than one neuron: declare them " *
    "`CommonDraws` (see `_stimulus_draws`)"))

# Spikes of the last step and, for given spike times, the position of the next spike: the same in every partition.
function _copy_layer_state!(dest::PoissonStimulusLayer, src::PoissonStimulusLayer)
    copyto!(dest.fire, src.fire)
    copyto!(dest.spikes.idx, src.spikes.idx)
    dest.spikes.n = src.spikes.n
    return nothing
end

function _copy_layer_state!(dest::SpikeTimeStimulus, src::SpikeTimeStimulus)
    copyto!(dest.fire, src.fire)
    copyto!(dest.next_spike, src.next_spike)
    copyto!(dest.next_index, src.next_index)
    copyto!(resize!(dest.spiking.idx, length(src.spiking.idx)), src.spiking.idx)
    dest.spiking.n = src.spiking.n
    return nothing
end
