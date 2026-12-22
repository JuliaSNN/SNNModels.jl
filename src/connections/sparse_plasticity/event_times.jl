#=
Spike times stored by the plasticity rules
==========================================

Purpose: `last_spike` of the short-term plasticity and `last_pre`, `last_post` of the STDP rules keep their age when the clock goes back
(the principle is in src/time/set_back.jl).

Inputs: the variables of a rule, the clock at the start of the step.
Outputs: shifted times in the variables. A rule takes part with a method of `_event_times` and a field `last_call` in its variables.
=#

## Variables of the plasticity rules

# vectors of spike times of a rule; a type with a method also has the field `last_call`
_event_times(vars) = ()

const _TimedVariables = Union{STPVariables,LTPVariables}

function shift_times!(vars::_TimedVariables, shift::Float64, start::ClockReading)
    times = _event_times(vars)
    isempty(times) && return nothing
    foreach(t -> t .-= shift, times)          # -Inf (no spike yet) stays -Inf
    vars.last_call .-= shift
    return nothing
end

@inline function follow_clock!(vars::_TimedVariables, start::ClockReading, now::Float64)
    isempty(_event_times(vars)) && return nothing
    last_call = vars.last_call[1]
    if last_call == -Inf
        _adopt_event_times!(vars, start)
    else
        back = _time_back(last_call, start)
        back > 0 && shift_times!(vars, back, start)
    end
    vars.last_call[1] = now
    return nothing
end

# First step of a rule. Variables read from a file without `last_call` can hold spikes later than the clock, if it was reset before or
# after saving. The latest one is then the best estimate of the time of the reset. The spikes that are not later than the clock are
# taken as spikes after the reset.
@noinline function _adopt_event_times!(vars::_TimedVariables, start::ClockReading)
    later(s) = _time_back(s, start) > 0
    for times in _event_times(vars)
        any(later, times) || continue
        reset = maximum(times)
        for k in eachindex(times)
            later(times[k]) && (times[k] -= reset)
        end
    end
    return nothing
end

## Synapses

@inline function follow_clock!(c::AbstractSparseSynapse, start::ClockReading, now::Float64)
    hasfield(typeof(c), :STPVars) && follow_clock!(c.STPVars, start, now)
    hasfield(typeof(c), :LTPVars) && follow_clock!(c.LTPVars, start, now)
    return nothing
end

function shift_times!(c::AbstractSparseSynapse, shift::Float64, start::ClockReading)
    hasfield(typeof(c), :STPVars) && shift_times!(c.STPVars, shift, start)
    hasfield(typeof(c), :LTPVars) && shift_times!(c.LTPVars, shift, start)
    return nothing
end
