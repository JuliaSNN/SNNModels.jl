#=
Spikes emitted by a slice during a run, kept in memory of its own until they are merged into the `:fire` record of the population.

Inputs    the spike list of the slice, at every step.
Outputs   `FireLog`, `_log_spikes!`, `_clear_log!`.
=#

"""
    FireLog(slice)

Spikes of the neurons `slice` of a population. `neurons` holds the neurons that fired, as numbers of the whole population, step after step and
ascending within a step; `steps`, `times` and `last` have one entry per step with spikes: the step counter, the time (ms) and the position in
`neurons` of its last spike. `start_time` and `end_time` are the times of the first and last step logged (`NaN`: none).
"""
mutable struct FireLog
    const slice::NeuronList
    const neurons::Vector{Int32}
    const steps::Vector{Int32}
    const times::Vector{Float32}
    const last::Vector{Int}
    start_time::Float32
    end_time::Float32
end
FireLog(slice::NeuronList) = FireLog(slice, Int32[], Int32[], Float32[], Int[], NaN32, NaN32)

function _clear_log!(log::FireLog)
    foreach(empty!, (log.neurons, log.steps, log.times, log.last))
    log.start_time = log.end_time = NaN32
    return log
end

# Append the spikes of the population `p`, the slice of the log, at the time `T`.
function _log_spikes!(log::FireLog, p::AbstractPopulation, T::Time)
    time = Float32(get_time(T))
    isnan(log.start_time) && (log.start_time = time)
    log.end_time = time

    spikes = spike_list!(p.spikes, p.fire)
    isempty(spikes) && return nothing
    n = length(log.neurons)
    resize!(log.neurons, n + length(spikes))
    _write_neurons!(log.neurons, n, spikes, length(spikes), log.slice)
    push!(log.steps, T.tt[1])
    push!(log.times, time)
    push!(log.last, length(log.neurons))
    return nothing
end
