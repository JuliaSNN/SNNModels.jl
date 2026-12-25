#=
Checks of the rates of the Poisson sources
==========================================

Purpose: a rate must be a finite number >= 0, and a source that draws at most one spike per step (Bernoulli approximation) cannot fire
faster than once per step.

Inputs: the rates given by the user, at construction; the components of a run and its time step, at the start of `sim!` and `train!` (a rate can be
changed between two runs).
Outputs: an `ArgumentError`, or one warning per component name. Nothing is checked during the run, except rates that are functions of time (`PoissonVariable`).
=#

_valid_rate(rate::Real) = isfinite(rate) && rate >= 0

"""
    _check_rate(owner, rate)

Throw an `ArgumentError` if `rate`, a number or one number per neuron, is negative, infinite or `NaN`.
"""
_check_rate(owner, rate::Real) = _valid_rate(rate) ? nothing : _rate_error(owner, rate)

function _check_rate(owner, rates::AbstractArray)
    wrong = findfirst(!_valid_rate, rates)
    wrong === nothing || _rate_error(owner, rates[wrong], " (entry $wrong)")
    return nothing
end

_check_rate(owner, rate) = nothing      # e.g. the function of a `PoissonVariable`

@noinline _rate_error(owner, rate, where_ = "") =
    throw(ArgumentError("$owner: the rate must be a finite number >= 0, got $rate$where_"))

function _check_rate_length(owner, rates, N::Integer)
    length(rates) == N || throw(ArgumentError("$owner: $(length(rates)) rates for $N neurons, one rate per neuron is needed"))
    return nothing
end

"""
    _check_rates(component, param, dt)

Check the rates of a stimulus or population at the start of a run with time step `dt` (ms).
"""
_check_rates(components, dt::Float64) = foreach(c -> _check_rates(c, getfield(c, :param), dt), components)
_check_rates(component, param, dt::Float64) = nothing

# stimuli
_check_rates(stim, param::Union{PoissonFixed,PoissonInterval}, dt::Float64) = _check_rate(stim.name, param.rate)
_check_rates(stim, param::PoissonLayer, dt::Float64) = _check_bernoulli(stim.name, param.rate, dt)
function _check_rates(stim, param::PoissonLayerHet, dt::Float64)
    _check_rate_length(stim.name, param.rates, stim.N)
    _check_bernoulli(stim.name, param.rates, dt)
end

# populations
_check_rates(pop, param::PoissonHomoParameter, dt::Float64) = _check_bernoulli(pop.name, param.rate, dt)
function _check_rates(pop, param::PoissonHetParameter, dt::Float64)
    _check_rate_length(pop.name, param.rate, pop.N)
    _check_bernoulli(pop.name, param.rate, dt)
end
_check_rates(pop, param::VariablePoissonParameter, dt::Float64) = _check_bernoulli(pop.name, param.r0 / pop.N, dt)     # rate of the whole population
_check_rates(pop, param::InhomogeneousPoissonParam, dt::Float64) = _check_rate(pop.name, param.r0)
_check_rates(pop::HetRec, param::HetRecParameter, dt::Float64) = _check_bernoulli(pop.name, pop.r, dt)

# A source that fires with probability `rate * dt` in each step.
function _check_bernoulli(name, rate, dt::Float64)
    _check_rate(name, rate)
    isempty(rate) && return nothing
    p = Float64(maximum(rate)) * dt
    p > 1 && _warn_saturated(name, p, dt)
    return nothing
end

@noinline _warn_saturated(name, p::Float64, dt::Float64) =
    @warn "The rate of $name times the time step ($dt ms) is $(round(p, sigdigits = 4)). This source fires at most one spike per step, with " *
        "probability `rate * dt`: rates above $(round(1000 / dt, sigdigits = 4)) Hz are cut to this value. Use a smaller time step." maxlog = 1 _id = Symbol("saturated rate of ", name)
