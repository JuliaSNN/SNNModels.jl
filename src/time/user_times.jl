#=
Comparing the clock with times given by the user
================================================

Purpose: the clock is Float64 and exact, the times given by the user are often Float32 (the unit constants `ms`, `s` are Float32):
`10.3f0` is stored as 10.300000190734863, and above 2^20 ms (17 min) neighbouring Float32 numbers are 0.125 ms apart. A plain `<=` would
then act one step late or early. The functions here give a Float32 time the value the user wrote.

Inputs: a time from the user (spike list, interval, bound of a reader) and the time of the clock.
Outputs: its Float64 value (`_ms64`, for constructors and readers), or the comparison itself (`_reached`, `_same_time`, called at every
step). The comparisons never allocate; `_ms64` does for a Float32 below about 1e-3 ms.

At `dt = 0.125` ms and below 2^21 ms the clock is exact in Float32, and all of this reduces to the plain comparisons.
=#

# Type of the fields that store simulation times, Float64 whatever the precision of the model (a name, because `@snn_kw` does not take
# the expression `Vector{Float64}`)
const TimeVector = Vector{Float64}

# a Float64 that is exactly a Float32 value (`Float64(0.1f0)`), and so may come from a Float32 number
_is_float32_value(x::Float32) = true
_is_float32_value(x::Real) = Float64(Float32(x)) == x

# Shortest decimal that rounds to the Float32 `x`: 0.1 for 0.1f0. The first number of decimals that gives `x` back is the shortest; the
# division by a power of ten is correctly rounded, so the result is the literal. Beyond 9 decimals (`x` below about 1e-3) the printed
# form of `x` is parsed, which allocates.
function _shortest_decimal(x::Float32)
    power = 1.0
    for _ in 0:9
        decimal = round(x * power) / power
        Float32(decimal) == x && return decimal
        power *= 10
    end
    return parse(Float64, string(x))
end

"""
    _ms64(x)

Time `x` (ms) in Float64. A `Float32` that is a multiple of 0.125 ms is kept as it is (above 2^20 ms every `Float32` is one); any other one is
read as its shortest decimal (`10.3f0` gives 10.3).
"""
_ms64(x::Float64) = x
_ms64(x::Float32) = isinteger(8 * x) ? Float64(x) : _shortest_decimal(x)
_ms64(x::Real) = Float64(x)

# Tolerance (in steps) of the comparisons of two Float64 times: far below any time step, above the rounding of a time of days.
const _TIME_TOLERANCE = 1e-6

"""
    _reached(a, t, dt)

Whether the user time `a` is reached at the clock time `t` of a simulation with step `dt`: `a <= t`, up to rounding. A Float32 time
that is above `t` only by its own rounding (it is not above `Float32(t)`, and less than half a step away) counts as reached; a `Float64`
time is taken exactly. No allocation.
"""
@inline function _reached(a::Real, t::Float64, dt::Real)
    a <= t + _TIME_TOLERANCE * dt && return true
    return a isa Float32 && a <= Float32(t) && a - t < dt / 2
end

"""
    _same_time(a, t, dt)

Whether the user time `a` and the clock time `t` are the same time up to rounding, with the rule of [`_reached`](@ref). No allocation.
"""
@inline function _same_time(a::Real, t::Float64, dt::Real)
    abs(a - t) <= _TIME_TOLERANCE * dt && return true
    return a isa Float32 && a == Float32(t) && abs(a - t) < dt / 2
end

# Bound `x` given by the user, to compare with stored times of type `FT`: the same rounding for Float32 times, the decimal value for Float64.
_time_bound(::Type{Float32}, x::Real) = Float32(x)
_time_bound(::Type{<:Real}, x::Real) = _ms64(x)

# Time axis given by the user (ms) with its values in Float64: a Float32 range names decimal values, as in `_ms64`.
_ms64_axis(x::AbstractRange{Float32}) =
    isempty(x) ? (0.0:1.0:-1.0) : range(_ms64(first(x)), _ms64(last(x)); length = length(x))
_ms64_axis(x::AbstractVector{Float32}) = Float64[_ms64(t) for t in x]
_ms64_axis(x::AbstractVector) = x

"""
    _warn_float32_times(what, alternatives)

Say, once per session and message, that times were rounded to Float32 by more than 0.05 ms, and how to avoid it.
"""
@noinline _warn_float32_times(what::String, alternatives::String) =
    @warn "$what: the times are rounded, Float32 numbers are 0.06 ms apart from 9 min, " *
        "0.125 ms from 17 min and 0.25 ms from 35 min. $alternatives" maxlog = 1 _id = Symbol(what)

# Whether the time `t` given by the user may have lost the step it was meant for by a conversion to Float32: neighbouring Float32 numbers
# are more than `spacing` (ms) apart. A whole number of ms is taken as intended where Float32 holds all of them (below 2^24 ms).
function _float32_rounds(t::Real, spacing::Real)
    isfinite(t) && _is_float32_value(t) || return false
    gap = eps(Float32(t))
    return gap > spacing && !(isinteger(t) && gap <= 1)
end

# rounding error (ms) above which a conversion to Float32 is reported
const _FLOAT32_TIME_ERROR = 0.05
