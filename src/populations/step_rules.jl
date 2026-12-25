#=
Rules shared by the population models: the refractory period in steps, the exponential term of the soma, the checks of the parameters.
=#

"""
    refractory_steps(τ, dt) -> Int

Number of steps of a period of `τ` ms (refractory period, duration of the action potential): the integer nearest to `τ / dt`, computed
in `Float64`. A quotient halfway between two integers is rounded to the even one; as `dt = 0.1f0` is not exactly 0.1, a quotient within
the `Float32` rounding of a half counts as halfway, so that `Float32` and `Float64` populations have the same number of steps
(`τ = 3.75` ms at `dt = 0.1` ms: 38 steps in both). Every population model with a refractory period uses this rule.
"""
@inline function refractory_steps(τ, dt)
    n = Float64(τ) / Float64(dt)
    halfway = floor(n) + 0.5
    # two Float32 roundings (τ and dt); the bound keeps the window narrow for very long periods
    tolerance = min(2 * Float64(eps(Float32)) * n, 1e-3)
    return round(Int, ifelse(abs(n - halfway) <= tolerance, halfway, n))
end

# --- exponential term of the soma, ΔT exp((v - θ) / ΔT) ---

# Width (mV) that stands for the sharp threshold `ΔT = 0`: the term vanishes below θ and is large enough to fire the neuron above it
const _SHARP_THRESHOLD = 1e-3

"""
    exponential_term(ΔT) -> (amplitude, width)

The two loop constants of the exponential term `amplitude * exp((v - θ) / width)` (mV) for a slope factor `ΔT`:
- `ΔT > 0`: both are `ΔT`;
- `ΔT = 0`: the limit of a sharp threshold, no current below `θ` and a spike as soon as `v` exceeds it (both are $(_SHARP_THRESHOLD) mV);
- `ΔT < 0`: no exponential term, `amplitude = 0`.
"""
@inline function exponential_term(ΔT::FT) where {FT<:AbstractFloat}
    width = ifelse(iszero(ΔT), FT(_SHARP_THRESHOLD), ΔT)
    return ifelse(ΔT < 0, zero(FT), width), ifelse(ΔT < 0, one(FT), width)
end

"""
    somatic_exp(x)

`exp256(x)`, `(1 + x/256)^256`, with `x` limited to 64: the exponential of the soma of `Tripod`, `BallAndStick` and `Multipod`. The limit
(`6.5e24`) makes the neuron fire in the step for any parameters and stays finite in both stages of the Heun step.
"""
@inline somatic_exp(x::T) where {T<:AbstractFloat} = exp256(ifelse(x > T(64), T(64), x))

# --- checks at construction (`snn_kw_finalize`) ---

# An `ArgumentError` unless `rule` holds for the fields `names` of `f` (numbers, or arrays with one value per neuron); `NaN` never passes
function _require(rule::Function, wording::String, type::String, f::NamedTuple, names::Symbol...)
    for k in names
        all(rule, f[k]) || throw(ArgumentError("$type: `$k` must be $wording, got $(_shown(f[k]))"))
    end
    return f
end
_require_positive(type, f, names...) = _require(>(0), "positive", type, f, names...)
_require_nonnegative(type, f, names...) = _require(>=(0), "zero or positive", type, f, names...)
_shown(x) = x
_shown(x::AbstractArray) = "values from $(minimum(x)) to $(maximum(x))"
