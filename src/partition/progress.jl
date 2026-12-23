#=
Progress bar of a partitioned run (`pbar = true`), with the quantities and the text of the serial bar.

Purpose   one worker shows the bar; the others only count the spikes of their slices. The serial bar shows, before step `n`, the running firing rate of the
          populations that record `:fire` (computed from the spikes of step `n - 1`) and the time of the model.
Inputs    a `PartitionedModel` and the number of steps of the run.
Outputs   `RunProgress`, `_start_progress`, `_count_fires!`, `_report_step!`.

The spikes of a step are counted by every partition at the end of its phase A, into a buffer that alternates with the step (as the outboxes): the worker
that shows the bar reads the buffer of the step that has just been closed by the barrier, while the other workers may already write the other one. A run
without the bar pays one test per step and partition.
=#

"""
    RunProgress

State of the bar of a run. `populations` are the positions of the populations that record `:fire`, `counts[b][p][k]` the number of spikes of the `k`-th of them in
partition `p`, in the step whose buffer is `b`. `state` is the state of the iteration of `bar` (the step of the serial loop that the bar has reached).
"""
mutable struct RunProgress{FT<:AbstractFloat,B}
    const bar::B
    state::Any
    const rates::Dict{String,Float32}
    const populations::Vector{Int}
    const counts::Vector{Vector{Vector{Int}}}
    const dt::FT
end

# The bar at its first step, as the serial loop shows it before the first step: the spikes are those of the last step before the run.
function _start_progress(pm::PartitionedModel, nsteps::Int)
    populations = [i for (i, p) in enumerate(pm.pops) if haskey(p.records, :fire)]
    counts = [[zeros(Int, length(populations)) for _ in pm.parts] for _ in 1:2]
    bar = ProgressBar(0:(nsteps-1), printing_delay = 0.1)
    progress = RunProgress(bar, nothing, _pbar_rates(pm.pops), populations, counts, pm.dt)
    progress.state = iterate(bar)
    fired = [sum(part -> sum(part.P[i].fire), pm.parts) for i in populations]
    _show_rates!(progress, pm, fired)
    return progress
end

# Update the running rates with the spikes `fired` of the last step, and set the text of the bar.
function _show_rates!(progress::RunProgress, pm::PartitionedModel, fired)
    for (i, spikes) in zip(progress.populations, fired)
        p = pm.pops[i]
        _pbar_update!(progress.rates, p.name, p.N, spikes / p.N)       # `spikes / N` is the `mean(p.fire)` of the serial bar
    end
    _pbar_postfix!(progress.bar, progress.rates, progress.dt, first(pm.parts).time)
    return nothing
end

# Spikes of the slices of `part` in the step just integrated, into the buffer `b`.
function _count_fires!(progress::RunProgress, part::Partition, b::Int)
    counts = progress.counts[b][part.id]
    for (k, i) in enumerate(progress.populations)
        counts[k] = sum(part.P[i].fire)
    end
    return nothing
end

# After the barrier of a step, whose spikes are in buffer `b`: the bar goes to the next step of the serial loop, which shows the rates of this one. After the
# last step the iteration ends and the bar is closed.
function _report_step!(progress::RunProgress, pm::PartitionedModel, b::Int)
    progress.state = iterate(progress.bar, last(progress.state))
    progress.state === nothing && return nothing
    fired = [sum(counts -> counts[k], progress.counts[b]) for k in eachindex(progress.populations)]
    _show_rates!(progress, pm, fired)
    return nothing
end
