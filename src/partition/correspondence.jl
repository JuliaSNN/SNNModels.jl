#=
Do the partitions still belong to the state of the model?

Purpose   the partitions are copies of the model. They can go on, or be written back, only if nothing else has run on the model since they were made or were last
          used; and the model can go on by itself only if no newer state is in its partitions.
Method    one number: every run that changes the state, serial or partitioned, increases `nruns` in the clock of the model (src/time/clock.jl), and a
          `PartitionedModel` keeps the number that it has seen. Equal numbers mean the same history, whatever the time of the clock: a reset (`reset_time!`)
          changes the time only. While the last state is in the partitions, `is_in_partitions` is set in the clock: `sim!`, `train!`, `partition`,
          `modelcopy` and `save_model` of the model are then errors until `gather!`.
Inputs    a `PartitionedModel` and the function that was called on it.
Outputs   `_check_is_current` (errors), `_start_run!`, `_end_run!` and `_fail_run!` (what a run does to the numbers and to the status of the partitions).

The clock is what the model and its partitions have in common: with vectors of components instead of a model, give the same clock (`time`) to `partition` and to the
serial runs. A run of the components on another clock is not seen here, nor is a change by hand of the state of the model.
=#

# Two tasks may start a run of one model at the same time.
const _START_OF_RUNS = ReentrantLock()

"""
    _check_is_current(pm, what)

Throw an `ArgumentError` if the partitions cannot be used by the function `what`: their last run failed or has not ended, the model has run without them, or its clock
was moved by hand.
"""
function _check_is_current(pm::PartitionedModel, what::String)
    pm.status === :failed && throw(ArgumentError(
        "$what: the last run was stopped by an error or an interrupt: the partitions are at different points of a step, and their state and the records of this " *
        "run are not valid. Discard the partitioned model"))
    pm.status === :running && throw(ArgumentError("$what: a run of these partitions has not ended yet (in another task)"))
    pm.nruns == pm.time.nruns || throw(ArgumentError(
        "$what: the partitions are out of date: since they were made or last used, the model has run without them (a serial run, or other partitions of the same " *
        "model). Call `partition` again"))
    pm.nparts == 1 || _check_clock(pm, what)               # one partition uses the clock of the model itself
    return nothing
end

"""
    _start_run!(pm) -> Bool

Mark the start of a run that will change the partitions, after the last check that may refuse it. From here on other partitions of the model are out of date, and
the model itself is behind its partitions, if there are several. Returns whether it was before.
"""
function _start_run!(pm::PartitionedModel)
    lock(_START_OF_RUNS) do
        _check_is_current(pm, "run_partitioned!")          # again: another task may have been faster
        was_behind = pm.time.is_in_partitions
        _count_run!(pm.time)
        pm.nruns, pm.status, pm.has_run = pm.time.nruns, :running, true
        pm.time.is_in_partitions = pm.nparts > 1
        return was_behind
    end
end

_end_run!(pm::PartitionedModel) = (pm.status = :ready; nothing)

# A run that did not end: the partitions are lost. The model is as before the run: `was_behind` as `_start_run!` returned it.
function _fail_run!(pm::PartitionedModel, was_behind::Bool)
    pm.status = :failed
    pm.time.is_in_partitions = was_behind
    return nothing
end
