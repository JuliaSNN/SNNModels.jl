#=
A clock that goes back
======================

Purpose: a reset of the clock, or a direct write of an earlier time, never changes the age of a past event. When the clock goes back by
`shift` ms, an event stored at time `s` is stored at `s - shift` from then on, so it lies at a time <= 0 after a reset to 0, and every
interval between events stays the same.

Inputs: the clock, and the time `last_call` that each component with stored times keeps: the time of the clock at its last step.
Outputs: shifted times in the components.

Two ways lead to the same shift:
- `reset_time!(model)` knows the clock and the components, and shifts all of them at once (`shift_times!`).
- `reset_time!(T)`, a write to `T.t[1]`, or a new clock given to `sim!`/`train!` cannot reach the components. The step functions of
  main.jl therefore call `follow_clock!` for every component once per step: a step that starts before the time of the last step means that
  the clock went back, by the difference of the two.

Methods: the spike times of the plasticity rules in connections/sparse_plasticity/event_times.jl, the spike list of `SpikeTimeStimulus` in
stimuli/timed.jl, the records of every component in records_set_back.jl.
=#

## Reading of the clock at the start of a step

# time (ms), step counter and time step (ms)
struct ClockReading
    time::Float64
    step::Int
    dt::Float64
end
ClockReading(T::Time) = ClockReading(T.t[1], T.tt[1], T.dt64)

# the clock before the step in progress: `update_time!` has already advanced it
@inline _step_start(T::Time) = ClockReading(T.t[1] - T.dt64, T.tt[1] - 1, T.dt64)

# Time (ms) by which the clock went back since the time `last_call`, 0 if it did not. The tolerance (1e-3 step) is far above the rounding
# of the clock; `last_call = -Inf` (never called) gives 0.
@inline function _time_back(last_call::Float64, start::ClockReading)
    back = last_call - start.time
    return back > 1e-3 * start.dt ? back : 0.0
end

## Generic functions

"""
    shift_times!(obj, shift, start::ClockReading)

The clock went back by `shift` ms and is now at `start`: subtract `shift` from every simulation time stored in `obj`. The default does
nothing. Methods: the variables of the plasticity rules (spike times), `SpikeTimeStimulus` (position in the spike list) and the
records of every component. A component type that stores times of its own needs a method, and one of [`follow_clock!`](@ref).
"""
shift_times!(obj, shift::Float64, start::ClockReading) = nothing

"""
    follow_clock!(obj, start::ClockReading, now)

Shift the stored times of `obj` if the clock went back since its last step, and keep `now` as the time of the last step. `start` is the
clock at the start of the step. Called once per step for every component by `sim!` and `train!` (the records follow in the recorder);
a manual loop over `stimulate!`, `integrate!`, `forward!`, ... has to call it if it sets the clock back. The default does nothing.
"""
@inline follow_clock!(obj, start::ClockReading, now::Float64) = nothing

## Reset

"""
    reset_time!(model::NamedTuple)
    reset_time!(T::Time)

Set the time and the step counter to 0. What happened before the reset keeps its age: an event at time `s` before a reset at time `r` is
at time `s - r <= 0` afterwards.

- Short-term plasticity (event-driven rules): the times of the last spikes are shifted, so the recovery between the last spike before
  the reset and the first one after it is that of a run without a reset. Same for the informational spike times of the STDP rules.
- Records: spike times, first and last sample times and perturbation windows are shifted and the recording goes on; the data from
  before the reset lie at negative times. The sample at time 0 is not taken twice. A reset between two samples of a variable leaves one
  irregular interval in its samples. The time axis given to them is even, so it is off by up to one sampling period for each such reset, and
  the errors of several resets add up. A warning, once per variable, says so. Reset at multiples of the sampling period, or use
  `clear_records!` to start a new recording.
- `SpikeTimeStimulus`: its spike times are model times, so the list applies again, from its start. To skip spikes set `next_index` after
  `reset_time!(model)`; see [`SpikeTimeStimulus`](@ref) for `reset_time!(T)`. The intervals of `PoissonInterval` and the time given to a
  `PoissonVariable` are model times too and have no stored state.
- Periodic rules (normalisation, `AggregateScaling`, turnover, sampling of records) follow the step counter, which restarts at 0: the
  next event comes one full period after the reset.

`reset_time!(T)` changes the clock only. The components notice it at their next step in `sim!`/`train!` and shift their times in the
same way, as they do when `T.t[1]` is set to an earlier time (then a spike list goes on with the first spike after that time) or when
`sim!`/`train!` is called with another clock at an earlier time. The shift is the time of the last step of the component minus the new
time: a component that was left out of the last runs before the reset misses the time of those runs. `reset_time!(model)` has no such limit.
"""
function reset_time!(model::NamedTuple)
    T = model.time
    components = _model_components(model)

    # a change of the clock that a component has not seen yet comes first
    before = ClockReading(T)
    _follow_all!(components, before)

    reset_time!(T)
    before.time == 0 && return nothing
    after = ClockReading(T)
    for c in components
        shift_times!(c, before.time, after)
        _shift_records!(c, before.time, after)
    end
    return nothing
end

# bring the components in step with the clock `now`
function _follow_all!(components, now::ClockReading)
    for c in components
        follow_clock!(c, now, now.time)
        _follow_records!(c, now, now.time)
    end
    return nothing
end

# Populations, connections and stimuli of a model, each object once even if it is registered under several names (its times must not be
# shifted twice). Groups are replaced by their elements; placeholders of a file that could not be rebuilt are left out.
function _model_components(model::NamedTuple)
    components = AbstractComponent[]
    add!(c) = c isa AbstractComponent && !any(known -> known === c, components) && push!(components, c)
    for field in (:pop, :syn, :stim)
        haskey(model, field) || continue
        for c in getfield(model, field)
            c isa AbstractGroup ? foreach(add!, c.elements) : add!(c)
        end
    end
    return components
end
