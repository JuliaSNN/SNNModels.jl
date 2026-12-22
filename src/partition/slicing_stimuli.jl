#=
Slices of the stimuli: the input of the neurons `r` of the target population. A layer (`PoissonStimulusLayer`, `SpikeTimeStimulus`) is
run whole in every partition, with the weights onto the local neurons only.
=#

# Throw an `ArgumentError` naming the stimulus if the partition runner cannot run it.
function _check_stimulus(s)
    s isa Union{EmptyStimulus,PoissonStimulus,CurrentStimulus,PoissonStimulusLayer,SpikeTimeStimulus} || throw(ArgumentError(
        "partition: stimulus type $(nameof(typeof(s))) ($(typeof(s))) is not supported by the partition runner " *
        "(supported: PoissonStimulus, CurrentStimulus, PoissonStimulusLayer, SpikeTimeStimulus)"))
    isempty(get(s.records, :data, ())) || throw(ArgumentError(
        "partition: monitors on the stimulus $(s.name) ($(nameof(typeof(s)))) are not supported"))
    return nothing
end

function _slice_stimulus(s::PoissonStimulus, post, r::UnitRange{Int})
    neurons = Int[i - first(r) + 1 for i in s.neurons if i in r]
    sym, comp = _target_symbols(post, s.targets[:sym])
    return PoissonStimulus(post, sym; param = s.param, neurons, comp, name = s.name)
end

function _slice_stimulus(s::CurrentStimulus, post, r::UnitRange{Int})
    neurons = Int[i - first(r) + 1 for i in s.neurons if i in r]
    p = s.param
    param = CurrentNoise(; I_base = p.I_base[r], I_dist = p.I_dist, α = p.α[r])
    return CurrentStimulus(post, :I; neurons, param, name = s.name)
end

function _slice_stimulus(s::PoissonStimulusLayer, post, r::UnitRange{Int})
    weights, _ = _restrict_csc(s.colptr, s.I, s.W, r)
    sym, comp = _target_symbols(post, s.targets[:sym])
    return PoissonStimulusLayer(post, sym, comp; conn = weights, param = s.param, name = s.name)
end

function _slice_stimulus(s::SpikeTimeStimulus, post, r::UnitRange{Int})
    weights, _ = _restrict_csc(s.colptr, s.I, s.W, r)
    sym, comp = _target_symbols(post, s.targets[:sym])
    return SpikeTimeStimulus(post, sym, comp; conn = weights, N = s.N, param = s.param, name = s.name)
end
