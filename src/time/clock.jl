#=
The simulation clock
====================

Purpose: the time of a model, exact for any run length. The integer step counter `tt` is the reference; the time `t` is computed
from it at every step and is never accumulated, so it carries no error that grows with the run.

Inputs: the time step `dt` of every call of `update_time!`.
Outputs: `Time` and its readers (`get_time`, `get_step`, `get_dt`, `get_interval`), its writers (`update_time!`, `reset_time!`), the
count of the runs of a model (`_count_run!`, `_check_state_is_whole`), and the time grid and step count of a run (`_time_grid`, `_elapsed`, `_step_count`, `_check_run`) used by the loop of `sim!` and `train!`.
Every limit (`dt`, duration, Int64 counter, resolution of the Float64 time) is an `ArgumentError` raised before it is crossed.

The time grid. A base `(t0, tt0)` and the step `dt` define the time of every later step, with `n = tt - tt0`:

    t = t0 + n / steps_per_ms     if 1 ms is a whole number of steps (0.1, 0.125, 0.05 ms, ...)
    t = t0 + n * dt64             otherwise

`dt64` is the decimal value of `dt` (0.1 for `0.1f0`, whose Float32 value is 0.10000000149). The division is correctly rounded: step 3
at 0.1 ms is the number 0.3, whereas `3 * 0.1` is 0.30000000000000004. The base changes only when `dt` changes or when the time or the
counter was written directly.
=#

## Time grid

"""
    _time_grid(dt) -> (dt64, steps_per_ms)

Decimal value of the time step `dt`, and the number of steps in 1 ms (`0.0` if it is not an integer). Computed once per run and when the
clock meets a new `dt`, not at every step. Throws an `ArgumentError` for a `dt` that is not a positive finite number.
"""
function _time_grid(dt::Real)
    (isfinite(dt) && dt > 0) || throw(ArgumentError("the time step dt = $dt ms is not a positive finite number"))
    dt64 = _is_float32_value(dt) ? _shortest_decimal(Float32(dt)) : Float64(dt)
    steps_per_ms = 1 / dt64
    return dt64, isinteger(steps_per_ms) ? steps_per_ms : 0.0
end

# duration of `n` steps (ms), see the header
@inline _elapsed(n::Integer, dt64::Float64, steps_per_ms::Float64) = steps_per_ms > 0 ? n / steps_per_ms : n * dt64

"""
    _step_count(duration, dt64, what = "duration") -> Int

Number of steps of `dt64` ms in a run of `duration` ms, the same for `sim!` and `train!`: the nearest integer to `duration / dt64` when
they agree within one Float32 spacing of `duration` (a Float64 duration often comes from a product with a Float32 number, as the unit
constants), else the last whole step; 0 for a negative duration. Throws an
`ArgumentError` that names the quantity (`what`) if it is not finite or if the number of steps does not fit an `Int`.
"""
function _step_count(duration::Real, dt64::Float64, what::String = "duration")
    isfinite(duration) || throw(ArgumentError("$what = $duration ms is not finite"))
    steps = Float64(duration) / dt64
    # 2^63 is the first Float64 above typemax(Int64)
    abs(steps) < 2.0^63 || throw(ArgumentError(
        "$what = $duration ms is $steps steps of $dt64 ms: more than an Int64 step count holds ($(typemax(Int64)))"))
    nearest = round(steps)
    # `1000.0 * 0.7f0` is 699.999988: the error of a Float32 factor is one Float32 spacing of the result
    tolerance = 1e-6 + eps(Float32(duration)) / dt64
    count = abs(steps - nearest) <= tolerance ? nearest : floor(steps)
    return max(0, Int(count))
end

## Limits of the clock

# Whether `Float64` separates the steps at time `t`: neighbouring numbers are at most half a step apart (false for NaN and Inf)
@inline _resolves_steps(t::Float64, dt64::Float64) = eps(t) <= dt64 / 2

@noinline _clock_resolution_error(t, dt64) = throw(ArgumentError(
    "the simulation clock (Float64) cannot represent steps of $dt64 ms at time $t ms: neighbouring numbers are $(eps(t)) ms apart there"))

@noinline _step_counter_error(step, nsteps) = throw(ArgumentError(
    "the step counter of the clock (Int64) is at $step and cannot count $nsteps more steps (limit $(typemax(Int64))); restart it with reset_time!"))

"""
    _check_run(T::Time, nsteps, dt64, steps_per_ms)

Throw an `ArgumentError` if the step counter of `T`, or its `Float64` time, cannot hold `nsteps` more steps. Called before the first
step of a run.
"""
function _check_run(T, nsteps::Int, dt64::Float64, steps_per_ms::Float64)
    _, overflow = Base.Checked.add_with_overflow(T.tt[1], nsteps)
    overflow && _step_counter_error(T.tt[1], nsteps)
    stop = T.t[1] + _elapsed(nsteps, dt64, steps_per_ms)
    _resolves_steps(stop, dt64) || _clock_resolution_error(stop, dt64)
    return nothing
end

## The clock

"""
    Time(; t = [0.0], tt = [0], dt = 0.125f0)
    Time{FT}(; t = [0.0], tt = [0], dt = FT(0.125))
    Time(time::Number; dt = 0.125f0)
    Time{FT}(time::Number; dt = 0.125)

Mutable simulation clock shared by all components of a model. The type parameter `FT` is the precision of the model (that of `dt`):
`Time()` is a `Time{Float32}`; a model whose populations are `Float64` (see [`float_type`](@ref)) gets a `Time{Float64}` from `compose`.

The integer step counter is the reference and the time is computed from it, so the time is exact for any run length: after `n` steps of
0.1 ms from 0 it is the number `n / 10`. The time is `Float64` and the counter `Int64` for every `FT` (at 0.01 ms per step the counter
lasts for about three million years).

The positional form sets the clock at `time` (ms), with the step counter `round(time / dt)`. A `Float32` time means its decimal value
(`10.3f0` is 10.3 ms). The keyword form copies the vectors `t` and `tt` (any float and integer type).

The values are stored in one-element vectors so that the clock can be shared and updated in place by `update_time!`. Use `get_time`,
`get_step`, `get_dt` and `reset_time!` to read or reset it. `T.t[1]` and `T.tt[1]` can be written directly: the clock continues from
the written values; for an earlier time see [`reset_time!`](@ref).

# Fields
- `t::Vector{Float64}`: current time (ms), `t[1]`.
- `tt::Vector{Int64}`: number of integration steps performed, `tt[1]`.
- `dt::FT`: time step (ms) of the last update. Writing it rebuilds the time grid; the next `update_time!` sets it to the step of the run.
- `t0`, `tt0`, `dt64`, `steps_per_ms`: base of the time grid: `t[1] = t0 + (tt[1] - tt0) / steps_per_ms`, or
  `t0 + (tt[1] - tt0) * dt64` if 1 ms is not a whole number of steps (`steps_per_ms = 0`). `dt64` is the decimal value of `dt`.
- `nruns`, `is_in_partitions`: number of runs of the model on this clock, serial or partitioned, and whether the partitions that made the last one
  still hold its result (see [`gather!`](@ref)). A reset of the clock does not change them.

# Example
```julia
using SpikingNeuralNetworks
T = SNN.Time()
SNN.get_time(T)          # 0.0
T = SNN.Time(100.0)      # t = 100 ms, tt = 800
```
"""
mutable struct Time{FT<:AbstractFloat}
    t::Vector{Float64}
    tt::Vector{Int64}
    dt::FT
    t0::Float64
    tt0::Int64
    dt64::Float64
    steps_per_ms::Float64
    nruns::Int
    is_in_partitions::Bool

    # the values of `t` and `tt` are taken as they are (also those of a file written with a Float32 clock)
    function Time{FT}(t::AbstractVector{<:Real}, tt::AbstractVector{<:Integer}, dt::Real) where {FT<:AbstractFloat}
        T = new{FT}(Vector{Float64}(t), Vector{Int64}(tt), FT(dt), 0.0, 0, _time_grid(dt)..., 0, false)
        return _set_base!(T)
    end
end

# positional form with vectors: the precision of the model is that of `dt`
Time(t::AbstractVector{<:Real}, tt::AbstractVector{<:Integer}, dt::FT) where {FT<:AbstractFloat} = Time{FT}(t, tt, dt)

Time{FT}(; t = [0.0], tt = [0], dt = FT(0.125)) where {FT<:AbstractFloat} = Time{FT}(_ms64.(t), tt, dt)
Time(; kwargs...) = Time{Float32}(; kwargs...)

function Time{FT}(time::Number; dt::Real = 0.125) where {FT<:AbstractFloat}
    t = _ms64(time)
    dt64, _ = _time_grid(dt)
    _resolves_steps(t, dt64) || _clock_resolution_error(t, dt64)
    return Time{FT}([t], [round(Int64, t / dt64)], dt)
end
Time(time::Number; dt::Real = 0.125f0) = Time{Float32}(time; dt)

# time of the step `tt[1]` on the current grid
@inline _grid_time(T::Time) = T.t0 + _elapsed(T.tt[1] - T.tt0, T.dt64, T.steps_per_ms)

# Take the current pair (time, step) as the base of the grid. A time so large that a step would not change it is refused here.
function _set_base!(T::Time)
    _resolves_steps(T.t[1], T.dt64) || _clock_resolution_error(T.t[1], T.dt64)
    # a time that lies on the grid of step 0 keeps that base: its later values are rounded once, as in a run from 0
    T.t0, T.tt0 = 0.0, 0
    if _grid_time(T) != T.t[1]
        T.t0, T.tt0 = T.t[1], T.tt[1]
    end
    return T
end

# New `dt`, or time / counter written from outside: continue from the current values. Not inlined: rare.
@noinline function _rebase!(T::Time{FT}, dt::FT) where {FT}
    if dt != T.dt
        T.dt64, T.steps_per_ms = _time_grid(dt)
        setfield!(T, :dt, dt)
    end
    return _set_base!(T)
end

# `T.dt = dt` from outside: the grid always belongs to the stored `dt`
function Base.setproperty!(T::Time{FT}, name::Symbol, value) where {FT}
    name === :dt && return (_rebase!(T, FT(value)); value)
    return setfield!(T, name, convert(fieldtype(Time{FT}, name), value))
end

"""
    update_time!(T::Time, dt)
    update_time!(T::Time, other::Time)

Advance the clock by one step of `dt` ms: the step counter `T.tt[1]` increases by 1 and `T.t[1]` is computed from it. Called at the
beginning of every `sim!`/`train!` step, before the stimuli. When `dt` changes, or when `T.t[1]` or `T.tt[1]` was written directly, the
clock continues from its current time and counter. No allocation while `dt` stays the same. An `ArgumentError`
is thrown instead of passing the limit of the counter.

The second method copies the time, the counter and `dt` of the clock `other` into `T`; the two may have different precisions. The runs of the
model are those of `T`, as before.
"""
function update_time!(T::Time{FT}, dt::AbstractFloat) where {FT}
    (FT(dt) == T.dt && T.t[1] == _grid_time(T)) || _rebase!(T, FT(dt))
    T.tt[1] == typemax(Int64) && _step_counter_error(T.tt[1], 1)
    T.tt[1] += 1
    T.t[1] = _grid_time(T)
    return nothing
end

function update_time!(T::Time{FT}, other::Time) where {FT}
    T.t[1], T.tt[1] = other.t[1], other.tt[1]
    setfield!(T, :dt, FT(other.dt))
    T.dt64, T.steps_per_ms = other.dt64, other.steps_per_ms
    T.t0, T.tt0 = other.t0, other.tt0
    return nothing
end

# The clock alone. The docstring, the method for a model and the reaction of the components are in set_back.jl.
function reset_time!(T::Time)
    T.t[1], T.tt[1] = 0.0, 0
    T.t0, T.tt0 = 0.0, 0
    return nothing
end

## Runs of the model
# Partitions (src/partition/) are copies of a model. The clock, which the model and its partitions have in common, tells whether they still belong
# together: every run that changes the state of the model increases `nruns`, and `partition` and the partitioned runs keep the number that they have seen.
# While the state is in the partitions, the original model holds that of an earlier time.

# A run of the serial loop starts on this clock. Counted at its start: a run that fails has changed the model too.
@inline function _count_run!(T::Time)
    T.nruns += 1
    return nothing
end

# `what` would use the state of the model: refused while this state is in the partitions.
@inline _check_state_is_whole(T::Time, what::String) = T.is_in_partitions ? _state_in_partitions_error(what) : nothing
@noinline _state_in_partitions_error(what) = throw(ArgumentError(
    "$what: the partitions of this model have run since the last `gather!`: the model holds the state before their run. Call `gather!(pm)` first (if the " *
    "partitions are lost, or were stopped by an error, build or load the model again)"))

## Readers

"""
    get_time(T::Time)
    get_time(model::NamedTuple)

Current simulation time in ms, as `Float64` (`T.t[1]`, or `model.time.t[1]` for a model built with `compose`).
"""
get_time(T::Time) = T.t[1]
get_time(model::NamedTuple) = get_time(model.time)

"""
    get_step(T::Time)

Number of integration steps performed (`Int`). Periodic operations compare it with their period in steps
(`get_step(T) % period == 0`), which is exact for any run length.
"""
get_step(T::Time) = Int(T.tt[1])

"""
    get_dt(T::Time)

Time step (ms) of the last update of the clock, in the precision of the model.
"""
get_dt(T::Time) = T.dt

"""
    get_interval(T::Time)

Time points (ms) of the steps simulated so far, `dt, 2dt, ..., get_time(T)`: a `Float64` range with `get_step(T)` points. All steps are
assumed to have the current `dt`.
"""
get_interval(T::Time) = range(; stop = get_time(T), step = T.dt64, length = get_step(T))

export Time, get_time, get_step, get_dt, get_interval, update_time!, reset_time!
