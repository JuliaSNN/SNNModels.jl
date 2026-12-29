#=
The clock of a partitioned model.

Purpose   every partition has a clock of its own, which goes on from its last run; that of the model follows at the end of a run. The periodic rules, the
          samples and the stored spike times of a partition read its clock, as those of the serial simulation read the clock of the model.
Inputs    a `PartitionedModel` between two runs, and the clock of the model, which the user may have changed.
Outputs   `_check_clock` (which times are accepted), `_take_reset!` (a reset of the model reaches the partitions), `_start_clock!` (start of a run).

A reset keeps the age of past events, as in the serial simulation (src/time/set_back.jl): the components of the partitions are shifted as
`reset_time!(model)` shifts those of a model. This is done between the runs, by one thread. During a run the step functions of the serial simulation follow
the clock of the partition (`follow_clock!`): the components of a partition belong to one worker.
=#

_has_same_clock(pm::PartitionedModel) = pm.time.t == pm.parts[1].time.t && pm.time.tt == pm.parts[1].time.tt

# The clock of the model was set to 0 since the last run. One partition uses the clock of the model itself.
_is_reset(pm::PartitionedModel) = pm.time.t[1] == 0 && !_has_same_clock(pm)

# Any other time was written by the user: the partitions do not know which steps lie between. `what`: the function that was called.
function _check_clock(pm::PartitionedModel, what::String)
    _has_same_clock(pm) || _is_reset(pm) || throw(ArgumentError(
        "$what: the clock of the model is at $(get_time(pm.time)) ms (step $(get_step(pm.time))), but the partitions are at " *
        "$(get_time(pm.parts[1].time)) ms (step $(get_step(pm.parts[1].time))): it was moved by hand since the call of `partition` or the last run. Between two " *
        "runs the clock can only be reset to 0 (`reset_time!`). To go on at another time, call `gather!`, then set the clock, then call `partition` again"))
    return nothing
end

"""
    _take_reset!(pm)

If the clock of the model was reset, reset the partitions: their components, the spikes that wait for a merge, and the records of the original components,
if `reset_time!(model)` has not shifted them already.
"""
function _take_reset!(pm::PartitionedModel)
    _is_reset(pm) || return nothing
    before, after = ClockReading(pm.parts[1].time), ClockReading(pm.time)
    _holds_model(pm) && foreach(component -> _follow_records!(component, after, after.time), Iterators.flatten((pm.pops, pm.conns, pm.stims)))

    # the steps are counted from 0 again: the spikes logged before go into the records first
    foreach(part -> foreach(((_, log),) -> _shift_log!(log, before.time), part.firelogs), pm.parts)
    _merge_logs!(pm)

    for part in pm.parts
        for x in _components_with_times(part)
            follow_clock!(x, before, before.time)
            shift_times!(x, before.time, after)
            _set_last_recording!(x, after.time)
        end
        update_time!(part.time, pm.time)
    end
    return nothing
end

# The records of a slice hold no time between two runs, except that of its last recorded step.
function _set_last_recording!(x, now::Float64)
    last_call = get(get(getfield(x, :records), :meta, (;)), :last_call, nothing)
    last_call === nothing || (last_call[1] = now)
    return nothing
end
_set_last_recording!(c::LocalRateSynapse, now::Float64) = foreach(x -> _set_last_recording!(x, now), (c.rows, c.columns))

# Populations, their replicas, connections and stimuli of a partition.
_components_with_times(part::Partition) =
    Iterators.flatten((part.P, (r.population for r in part.random if r isa Replica), part.C, part.S))

# The clock takes the step of the run as the first `update_time!` of the serial loop does: the grid of the steps is taken again from the current time only if
# the step has changed (or the time was written by hand). A clock that is off the grid of its step (a start at 0.03 ms at dt = 0.1 ms) keeps the base of its
# grid, so that the times of the next steps are rounded as in the serial run. Writing `T.dt = dt` every time would move the base to the current step.
function _follow_step!(T::Time{FT}, dt) where {FT}
    (FT(dt) == T.dt && T.t[1] == _grid_time(T)) || (T.dt = dt)
    return nothing
end

# The first step of a run at time 0 follows the clock before the sample at time 0, as in the serial simulation: the original model may have run before on
# another clock.
function _start_clock!(pm::PartitionedModel)
    _take_reset!(pm)
    foreach(part -> _follow_step!(part.time, pm.dt), pm.parts)      # the step of the run: that of the model may be another one, e.g. before its first run
    get_time(pm.time) > 0 && return nothing
    for part in pm.parts, x in _components_with_times(part)
        follow_clock!(x, ClockReading(part.time), 0.0)
    end
    return nothing
end
