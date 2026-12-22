#=
Float32 times given to a stimulus
=================================

Purpose: above 2^20 ms (17 min) neighbouring Float32 numbers are 0.125 ms or more apart, so a spike or an interval bound given in Float32
may lie in another step than the one intended. The value can still be right: the run is not stopped, a warning is given once.

Inputs: the stimuli of a run and its time step.
Outputs: at the start of `sim!`/`train!`, one warning per stimulus name, with the Float64 form to use.
=#

"""
    _check_float32_times(stimuli, dt)

Warn, once per stimulus name, if a time given in Float32 may have lost its step of `dt` ms (see `_float32_rounds`).
"""
function _check_float32_times(stimuli, dt::Float64)
    foreach(s -> _check_float32_times(s, getfield(s, :param), dt), stimuli)
    return nothing
end

_check_float32_times(stimulus, param, dt::Float64) = nothing

# The list is read from its end, where the times are largest: a list below the limit costs one comparison. Lists stored in Float64
# are not read here; `SpikeTimeParameter` checks its Float32 input when it converts it.
function _check_float32_times(stimulus, param::SpikeTimeStimulusParameter{Vector{Float32}}, dt::Float64)
    spiketimes = param.spiketimes
    (isempty(spiketimes) || eps(last(spiketimes)) <= dt / 2) && return nothing
    any(t -> _float32_rounds(t, dt / 2), Iterators.reverse(spiketimes)) || return nothing
    _warn_stimulus_times(stimulus, "spike times", "`SpikeTimeParameter(Float64[...], neurons)`")
    return nothing
end

# The bounds are stored in Float64 whatever was given. They are taken as Float32 input if all of them are Float32 values.
function _check_float32_times(stimulus, param::PoissonInterval, dt::Float64)
    rounds, from_float32 = false, true
    for interval in param.intervals, bound in interval
        from_float32 &= _is_float32_value(bound)
        rounds |= _float32_rounds(bound, dt / 2)
    end
    rounds && from_float32 &&
        _warn_stimulus_times(stimulus, "interval bounds", "`PoissonInterval(; rate, intervals = [Float64[start, stop], ...])`")
    return nothing
end

@noinline _warn_stimulus_times(stimulus, what::String, float64_form::String) =
    @warn "$what of the stimulus $(stimulus.name) are Float32 numbers above the time where Float32 separates the time steps: they may be " *
        "rounded to another step. Give them in Float64: $float64_form." maxlog = 1 _id = Symbol(what, " of ", stimulus.name)
