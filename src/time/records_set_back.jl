#=
Records when the clock goes back
================================

Purpose: the recorded data keep their age when the clock goes back (the principle is in set_back.jl): spike times, first and last sample
times, and the windows and spikes of the perturbation stores are shifted. The spike buffer stays sorted, and the samples of a variable
stay evenly spaced if the clock went back at a sampling step (else see `_check_sampling_phase`).

Inputs: the records of a component, and the clock at the start of the step.
Outputs: shifted times in the records. The time of the last recorded step is kept in `records[:meta][:last_call]`.
=#

## Following the clock, once per step

"""
    _follow_records!(obj, start::ClockReading, now)

[`follow_clock!`](@ref) for the records of `obj`; nothing to do for a component without the set-up of `monitor!`.
"""
@inline function _follow_records!(obj, start::ClockReading, now::Float64)
    records = getfield(obj, :records)
    isempty(records) && return nothing
    meta = get(records, :meta, nothing)
    meta isa Dict{Symbol,Any} && _follow_records!(obj, meta, start, now)
    return nothing
end

function _follow_records!(obj, meta::Dict{Symbol,Any}, start::ClockReading, now::Float64)
    last_call = get(meta, :last_call, nothing)
    if last_call isa Vector{Float64}
        back = _time_back(last_call[1], start)
        back > 0 && _shift_records!(obj, back, start)
        last_call[1] = now
    else
        _adopt_records!(obj, start)
        meta[:last_call] = [now]
    end
    return nothing
end

# First step of a record, or record read from a file without `:last_call`. Data later than the clock mean that it was reset; the time of the reset is
# then taken from the last recorded step (`:fire`, written at every step) or from the last sample of the other variables.
function _adopt_records!(obj, start::ClockReading)
    end_time = get(obj.records, :end_time, nothing)
    (end_time isa AbstractDict && !isempty(end_time)) || return nothing
    last_sample = maximum(Float64, values(end_time))
    back = _time_back(last_sample, start)
    back > 0 || return nothing
    haskey(end_time, :fire) || @warn "The clock went back to $(start.time) ms under the records of $(_owner_name(obj)). The time of the reset " *
        "is known to within one sampling period only: the recorded times before it can be off by that much. Use `reset_time!(model)`, which shifts " *
        "them exactly, or `clear_records!`." maxlog = 1 _id = Symbol("reset time of the records of ", _owner_name(obj))
    _shift_records!(obj, back, start)
    return nothing
end

## Shift

"""
    _shift_records!(obj, shift, start::ClockReading)

[`shift_times!`](@ref) for the records of `obj`: subtract `shift` ms from every recorded time.
"""
function _shift_records!(obj, shift::Float64, start::ClockReading)
    records = obj.records
    meta = get(records, :meta, nothing)
    last_call = meta isa AbstractDict ? get(meta, :last_call, nothing) : nothing
    last_call === nothing || (last_call .-= shift)

    _shift_spikes!(records, meta, shift)
    for key in (:start_time, :end_time)
        haskey(records, key) || continue
        times = _sample_times!(records, key)
        map!(t -> t - shift, values(times))
    end
    haskey(records, :perturbation) && _shift_perturbations!(records[:perturbation], shift)

    _check_sampling_phase(obj, meta, start)
    return nothing
end

# spikes of both layouts; the slots of the buffer that are not written yet are left alone
function _shift_spikes!(records, meta, shift::Float64)
    fire = get(records, :fire, nothing)
    fire isa AbstractDict || return nothing
    if haskey(fire, :times_buf)
        unwritten = meta isa AbstractDict && haskey(meta, :allocated) ? get(meta[:allocated], :fire, 0) : 0
        times = _fire_times!(fire, :times_buf, unwritten)
        view(times, 1:(length(times)-unwritten)) .-= shift
    end
    haskey(fire, :time) && (_fire_times!(fire, :time) .-= shift)
    return nothing
end

function _shift_perturbations!(perturbation, shift::Float64)
    for conditions in values(perturbation), store in values(conditions)
        _shift_store!(store, shift)
    end
    return nothing
end

_shift_store!(store, shift) = nothing
function _shift_store!(store::AbstractPerturbationStore, shift::Float64)
    _check_version(store)
    store.tstart .-= shift
    store.tend .-= shift
    store isa PerturbationSpikeStore && (store.times .-= shift)
    return nothing
end

# one dictionary per window (layout before 1.9.2, see `compact_perturbation_records!`): the element types stay, times in Float32
function _shift_store!(windows::AbstractDict, shift::Float64)
    for window in values(windows)
        window isa AbstractDict && haskey(window, "interval") && haskey(window, "data") || continue
        window["interval"] = map(t -> oftype(t, t - shift), window["interval"])
        trains = window["data"]
        trains isa AbstractVector{<:AbstractVector{<:AbstractFloat}} || continue
        foreach(train -> train .-= shift, trains)
    end
    return nothing
end

## Sampling phase

# Steps between two samples of `key`, for a run with time step `dt`
_sampling_period(records, meta, key::Symbol, dt::Float64) =
    get(meta[:mode], key, :legacy) === :dense ? meta[:period][key] : max(1, round(Int, 1.0f0 / records[:sr][key] / Float32(dt)))

# The samples of a variable are taken when the step counter is a multiple of its period, and its time axis is even. Both hold after the
# clock went back if the age of the last sample is the phase of the counter. If not, one interval between samples differs from the others,
# once per reset, while the axis stays even from the first to the last sample: the errors add up.
function _check_sampling_phase(obj, meta, start::ClockReading)
    meta isa AbstractDict && haskey(meta, :mode) || return nothing
    records = obj.records
    for key in get(records, :data, Symbol[])
        key === :fire && continue
        last_sample = get(records[:end_time], key, NaN)
        isnan(last_sample) && continue
        phase = mod(start.step, _sampling_period(records, meta, key, start.dt)) * start.dt
        abs(start.time - last_sample - phase) <= 1e-3 * start.dt && continue
        @warn "The clock went back between two samples of :$key in $(_owner_name(obj)): the samples are not evenly spaced there, and the " *
            "times given to them are off by up to one sampling period. The errors of repeated resets add up (this warning is shown once). " *
            "Reset the clock at a multiple of the sampling period, or use " *
            "`clear_records!` to start a new recording." maxlog = 1 _id = Symbol("sampling phase of ", key, " in ", _owner_name(obj))
    end
    return nothing
end
