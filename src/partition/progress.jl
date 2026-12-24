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
partition `p`, in the step whose buffer is `b`; `rates` their running rates (Hz) after `steps` steps. `subnormals`: whether the caller
flushes subnormal numbers. `state` is the state of the iteration of `bar` (the step of the serial loop that the bar has reached).
"""
mutable struct RunProgress{FT<:AbstractFloat,B}
    const bar::B
    state::Any
    const rates::Vector{Float64}
    steps::Int
    const populations::Vector{Int}
    const counts::Vector{Vector{Vector{Int}}}
    const dt::FT
    const subnormals::Bool
end

# The bar at its first step.
function _start_progress(pm::PartitionedModel, nsteps::Int)
    populations = [i for (i, p) in enumerate(pm.pops) if haskey(p.records, :fire)]
    counts = [[zeros(Int, length(populations)) for _ in pm.parts] for _ in 1:2]
    bar = ProgressBar(0:(nsteps-1), printing_delay = 0.1)
    return RunProgress(bar, iterate(bar), zeros(length(populations)), 0, populations, counts, pm.dt, get_zero_subnormals())
end

# Spikes of the slices of `part` in the step just integrated, into the buffer `b`.
function _count_fires!(progress::RunProgress, part::Partition, b::Int)
    counts = progress.counts[b][part.id]
    for (k, i) in enumerate(progress.populations)
        counts[k] = sum(part.P[i].fire)
    end
    return nothing
end

# After the barrier of a step, whose spikes are in buffer `b`: the bar shows the rates and goes to the next step. After the last step the iteration ends and
# the bar is closed.
function _report_step!(progress::RunProgress, pm::PartitionedModel, b::Int)
    progress.state === nothing && return nothing
    progress.steps += 1
    shown = [pm.pops[i] for i in progress.populations]
    for (k, p) in enumerate(shown)
        fired = sum(counts -> counts[k], progress.counts[b])
        progress.rates[k] = _pbar_rate(progress.rates[k], fired / p.N, progress.dt, progress.steps)
    end
    _pbar_postfix!(progress.bar, shown, progress.rates, first(pm.parts).time)
    progress.state = iterate(progress.bar, last(progress.state))
    return nothing
end
