#=
Largest time step of the explicit integration schemes.

`largest_time_step(p)` is the stability limit of a multicompartment population, and `_check_time_step(p, dt)` the check that `sim!` and
`train!` make once at the start of a run: they warn, the run goes on. Nothing is computed in the steps.

Dendrites. The passive equations of a neuron with the dendrites k = 1..D attached to the soma are x' = -A x (+ constants), with

    A = [ (gl + Σ gax_k)/C        -gax_1/C  ...          ]
        [ -gax_k/Cd_k             (gm_k + gax_k)/Cd_k    ]

The Heun step multiplies the component of rate λ by 1 - λdt + (λdt)²/2, of modulus at most 1 for λ dt <= 2. A is similar to a
symmetric matrix, so its rates are real, and the step is stable when all are below μ = 2/dt, i.e. when μ - A has positive pivots. As
only the first row and column couple the compartments, the pivots are μ - (gm_k + gax_k)/Cd_k and

    μ - (gl + Σ gax_k)/C - Σ_k gax_k² / (C Cd_k (μ - (gm_k + gax_k)/Cd_k)).

The adaptation current changes the rates by a few 1e-4 of themselves, the clamped soma of the refractory period gives smaller ones,
and the synaptic conductances larger ones: they are not included. `PaperScheme` keeps the axial currents fixed in the step: its limit is
the one of an Euler step with every row of A multiplied by 1 - g dt/2C (g, C: leak and capacitance of the compartment), again 2.
=#

# The dendrites of a population as a tuple
_dendrites(p::Tripod) = (p.d1, p.d2)
_dendrites(p::BallAndStick) = (p.d,)

_uses_frozen_axial(p) = hasfield(typeof(p), :scheme) && p.scheme isa PaperScheme

# Is a step `dt` stable for neuron `i`? (the pivots of the header)
function _stable_step(adex, dendrites::Tuple, frozen_axial::Bool, i::Int, dt::Float64)
    μ = 2 / dt
    # factor of a row of A: 1, or 1 - g dt/2C with `PaperScheme` (the leak alone is unstable when it is negative)
    row(g, C) = frozen_axial ? 1 - g * dt / 2C : 1.0
    gl, C = Float64(adex.gl), Float64(adex.C)
    s = row(gl, C) / C
    s > 0 || return false
    pivot = μ - s * gl
    for d in dendrites
        gm, gax, Cd = Float64(d.gm[i]), Float64(d.gax[i]), Float64(d.C[i])
        r = row(gm, Cd) / Cd
        r > 0 || return false
        pivot_d = μ - r * (gm + gax)
        pivot_d > 0 || return false
        pivot -= s * gax + s * r * gax^2 / pivot_d
    end
    return pivot > 0
end

"""
    largest_time_step(p) -> Float64

Largest `dt` (ms) for which the integration of the multicompartment population `p` (`Tripod`, `BallAndStick`, `Multipod`) is stable: the
smallest limit of its neurons, for the passive membrane without synaptic conductances. The limit is set by the shortest dendrite and is about
``8 C_d R_i l^2 / d`` (see `Tripod`). `sim!` and `train!` warn when their `dt` is larger.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
T = SNN.Tripod(N = 10, param = SNN.TripodParameter(ds = [60um, 60um]))
SNN.largest_time_step(T)     # 0.070 ms: use e.g. dt = 0.05ms
```
"""
largest_time_step(p::AbstractDendriteIF) = _time_step_limit(p, 1:Int(p.N))

function _time_step_limit(p, neurons)
    isempty(neurons) && return Inf
    adex, dendrites, frozen = p.adex, _dendrites(p), _uses_frozen_axial(p)
    stable(dt) = all(i -> _stable_step(adex, dendrites, frozen, i, dt), neurons)
    lo, hi = 0.0, 1e-4
    while stable(hi)               # first unstable step of a coarse grid, then bisection
        lo, hi = hi, 1.1 * hi
    end
    while hi - lo > 1e-6 * hi
        mid = (lo + hi) / 2
        stable(mid) ? (lo = mid) : (hi = mid)
    end
    return lo
end

# Check of the time step of a run (`dt`: decimal value, ms); nothing to check for most populations
_check_time_step(p, dt::Float64) = nothing

function _check_time_step(p::AbstractDendriteIF, dt::Float64)
    _check_synapse_step(p, dt, p.soma_syn, p.dend_syn)
    adex, dendrites, frozen = p.adex, _dendrites(p), _uses_frozen_axial(p)
    unstable = [i for i in 1:Int(p.N) if !_stable_step(adex, dendrites, frozen, i, dt)]
    isempty(unstable) && return nothing

    limit = _time_step_limit(p, unstable)
    lengths = [d.l[i] for d in dendrites, i in unstable]      # -1: disconnected dendrite
    shortest = round(1e4 * minimum(l for l in lengths if l > 0; init = Inf32), digits = 1)
    @warn "$(nameof(typeof(p))) `$(p.name)`: dt = $dt ms is too large for the axial current of its dendrites in $(length(unstable)) of $(p.N) neurons " *
          "(shortest dendrite $shortest um). The integration is unstable: the neurons can fire without input or become NaN. " *
          "Largest stable dt: $(floor(limit, sigdigits = 3)) ms (without synaptic conductances; use a smaller one, or longer dendrites)."
    return nothing
end

function _check_time_step(p::AbstractGeneralizedIF, dt::Float64)
    hasfield(typeof(p), :synapse) && _check_synapse_step(p, dt, p.synapse)
    return nothing
end

# Synapse models with forward Euler kinetics: a time constant below `dt` makes their variables change sign at every step
_euler_time_constants(synapse) = (;)
_euler_time_constants(s::Union{AbstractDoubleExpParameter,AbstractDoubleExpCurrentParameter}) = (; s.τre, s.τde, s.τri, s.τdi)
_euler_time_constants(s::AbstractConfavreux2025) = (; s.τAMPA, s.τNMDA, s.τGABA)

function _check_synapse_step(p, dt::Float64, synapses...)
    for synapse in unique(synapses)
        for (name, τ) in pairs(_euler_time_constants(synapse))
            dt > τ * (1 + 1e-6) || continue
            @warn "$(nameof(typeof(p))) `$(p.name)`: dt = $dt ms is larger than `$name` = $τ ms of $(nameof(typeof(synapse))), whose " *
                  "conductance then changes sign at every step (and diverges for dt > $(2τ) ms). Use dt <= $τ ms."
        end
    end
    return nothing
end

export largest_time_step
