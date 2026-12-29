#=
Spikes emitted by a slice during a run, kept in memory of its own until they are merged into the `:fire` record of the population.

Inputs    the spike list of the slice, at every step.
Outputs   `FireLog`, `RecordedSubset`, `_log_spikes!`, `_clear_log!`.
=#

"""
    RecordedSubset(neurons, slice)

Monitor of the spikes of the neurons `neurons`, in any order and possibly repeated, seen from the slice `slice`. The places in `neurons` of the `k`-th
neuron of the slice are `places[last[k]+1:last[k+1]]`. `is_ascending`: the list is in strictly ascending order.
"""
struct RecordedSubset
    neurons::Vector{Int}
    last::Vector{Int32}
    places::Vector{Int32}
    is_ascending::Bool
end

function RecordedSubset(neurons::Vector{Int}, slice::NeuronList)
    places_of = [Int32[] for _ in slice]
    for (place, i) in enumerate(neurons)
        i in slice && push!(places_of[_local_index(slice, i)], place)
    end
    last = Int32[0; cumsum(length.(places_of))]
    return RecordedSubset(copy(neurons), last, reduce(vcat, places_of), issorted(neurons; lt = <=))
end

"""
    FireLog(slice, subset = nothing)

Spikes of the neurons `slice` of a population. `neurons` holds the neurons that fired, as numbers of the whole population, step after step and
ascending within a step; `steps`, `times` and `last` have one entry per step with spikes: the step counter, the time (ms) and the position in
`neurons` of its last spike. `start_time` and `end_time` are the times of the first and last step logged (`NaN`: none); before a run, `end_time` is that of
the last step in the record of the population.

With a `subset`, `neurons` holds the places of the neurons that fired in the recorded list instead: the serial recorder writes the spikes of a step in
the order of this list, and a neuron as often as it is listed.
"""
mutable struct FireLog
    const slice::NeuronList
    const subset::Union{Nothing,RecordedSubset}
    const neurons::Vector{Int32}
    const steps::Vector{Int64}
    const times::Vector{Float64}
    const last::Vector{Int}
    start_time::Float64
    end_time::Float64
end
FireLog(slice::NeuronList, subset = nothing) = FireLog(slice, subset, Int32[], Int64[], Float64[], Int[], NaN, NaN)

function _clear_log!(log::FireLog)
    foreach(empty!, (log.neurons, log.steps, log.times, log.last))
    log.start_time = log.end_time = NaN
    return log
end

# The clock went back by `shift` ms.
function _shift_log!(log::FireLog, shift::Float64)
    log.times .-= shift
    log.start_time -= shift
    log.end_time -= shift
    return nothing
end

# Append the spikes of the population `p`, the slice of the log, at the time `T`. `first_sample`: the sample before the first step, which starts the
# record and holds no spikes; it is not taken twice after a reset (see `_record_keys!`).
function _log_spikes!(log::FireLog, p::AbstractPopulation, T::Time, first_sample::Bool)
    time = get_time(T)
    first_sample && abs(log.end_time - time) <= _TIME_TOLERANCE && return nothing
    isnan(log.start_time) && (log.start_time = time)
    log.end_time = time

    # the flags `fire` are those of the last step of an earlier run, whose spikes belong to that step
    first_sample && return nothing
    n = length(log.neurons)
    _append_fired!(log.neurons, spike_list!(p.spikes, p.fire), log.slice, log.subset)
    length(log.neurons) == n && return nothing
    push!(log.steps, T.tt[1])
    push!(log.times, time)
    push!(log.last, length(log.neurons))
    return nothing
end

# `spikes`: positions in the slice of the neurons that fired.
function _append_fired!(logged::Vector{Int32}, spikes, slice::NeuronList, ::Nothing)
    n = length(logged)
    resize!(logged, n + length(spikes))
    _write_neurons!(logged, n, spikes, length(spikes), slice)
    return nothing
end

function _append_fired!(logged::Vector{Int32}, spikes, slice::NeuronList, subset::RecordedSubset)
    for k in spikes, entry in (subset.last[k]+1):subset.last[k+1]
        push!(logged, subset.places[entry])
    end
    return nothing
end
