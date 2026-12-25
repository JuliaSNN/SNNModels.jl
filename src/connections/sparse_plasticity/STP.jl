"""
    AbstractMarkramSTPParameter <: STPParameter

Abstract supertype of the Tsodyks-Markram short-term plasticity rules:
`MarkramSTPParameterEvent` (alias `MarkramSTPParameter`) and `MarkramSTPParameterHet` (both
event-driven, subtypes of `AbstractMarkramSTPParameterEvent`) and the clock-driven
`MarkramSTPParameterTimestep`. All use `MarkramSTPVariables`.
"""
abstract type AbstractMarkramSTPParameter <: STPParameter end
abstract type AbstractMarkramSTPParameterEvent <: AbstractMarkramSTPParameter end

@doc raw"""
    MarkramSTPParameterTimestep(; τD = 200ms, τF = 1500ms, U = 0.2, Wmax = 1pF, Wmin = 0pF)

Tsodyks-Markram short-term plasticity integrated at every time step (clock-driven variant of
[`MarkramSTPParameterEvent`](@ref)).

Each presynaptic neuron ``j`` has a utilisation ``u_j`` and a fraction of available
resources ``x_j``. The efficacy of all its outgoing synapses is ``ρ_s = u_j x_j`` and a spike
adds ``W_s ρ_s`` to the target conductance.

# Equations
```math
\frac{du}{dt} = \frac{U - u}{τ_F}, \qquad \frac{dx}{dt} = \frac{1 - x}{τ_D}
```
and, at a presynaptic spike (Mongillo, Barak & Tsodyks 2008), ``u \leftarrow u + U (1 - u)``,
then ``ρ_s = u\, x`` for every outgoing synapse, then ``x \leftarrow x - u\, x`` (both with
the facilitated ``u``).

# Integration
The spike jumps and the efficacy are computed in `update_traces!`, which `train!` calls before
`forward!`, so the spike of step ``n`` is transmitted with the efficacy ``u^+ x`` of that step.
`plasticity!` (after `forward!`) relaxes ``u`` and ``x`` of all neurons by one forward-Euler
step. `sim!` never calls either.

# Fields
- `τD::FT = 200ms`: recovery (depression) time constant of ``x`` (ms); `Inf`: no recovery.
- `τF::FT = 1500ms`: facilitation time constant of ``u`` (ms); `Inf`: ``u`` does not relax.
- `U::FT = 0.2`: baseline utilisation (dimensionless).
- `Wmax::FT = 1pF`, `Wmin::FT = 0pF`: unused by the update (kept for compatibility).

# References
Tsodyks, M. V. & Markram, H. (1997). PNAS 94, 719-723, doi:10.1073/pnas.94.2.719; Markram, H., Wang, Y. & Tsodyks, M.
(1998). PNAS 95, 5323-5328, doi:10.1073/pnas.95.9.5323; Mongillo, G., Barak, O. & Tsodyks, M. (2008). Science 319,
1543-1546, doi:10.1126/science.1150769 (the formulation named in the code).
"""
MarkramSTPParameterTimestep

@snn_kw struct MarkramSTPParameterTimestep{FT = Float32} <: AbstractMarkramSTPParameter
    τD::FT = 200ms # τx
    τF::FT = 1500ms # τu
    U::FT = 0.2
    Wmax::FT = 1.0pF
    Wmin::FT = 0.0pF
end

@doc raw"""
    MarkramSTPParameter(; τD = 200ms, τF = 1500ms, U = 0.2, Wmax = 1pF, Wmin = 0pF)
    MarkramSTPParameterEvent(; τD = 200ms, τF = 1500ms, U = 0.2, Wmax = 1pF, Wmin = 0pF)

Tsodyks-Markram short-term plasticity (depression and facilitation), event-driven.
`MarkramSTPParameter` is an alias (a non-constant global) of `MarkramSTPParameterEvent`.
Pass it to `SpikingSynapse` with `STPParam = MarkramSTPParameter()`.

The model describes the refractoriness of release: a spike uses the fraction ``u`` of the
available resources ``x``, which recover with time constant ``τ_D`` (depression); each spike
increases ``u``, which relaxes to ``U`` with time constant ``τ_F`` (facilitation). The
efficacy of every outgoing synapse ``s`` of the presynaptic neuron ``j`` is ``ρ_s = u_j x_j``
and the spike adds ``W_s ρ_s`` to the target conductance.

# Equations
Between spikes
```math
\frac{du}{dt} = \frac{U - u}{τ_F}, \qquad \frac{dx}{dt} = \frac{1 - x}{τ_D}.
```
At a presynaptic spike at time ``t_n``, with ``Δ = t_n - t_{n-1}`` the interval from the
previous spike of the same neuron:
```math
\begin{aligned}
u^- &= U - (U - u)\, e^{-Δ/τ_F}, &\qquad x^- &= 1 - (1 - x)\, e^{-Δ/τ_D},\\
u^+ &= u^- + U (1 - u^-), & & \\
ρ &= u^+ x^-, & x &\leftarrow x^- - u^+ x^- ,\qquad u \leftarrow u^+ .
\end{aligned}
```
This is the formulation of Mongillo, Barak & Tsodyks (2008): the utilisation jumps first, and
the same ``u^+`` sets both the transmitted efficacy and the depletion of resources. From rest
(``u = U``, ``x = 1``) the first spike is transmitted with ``ρ = U (2 - U)``.

# Integration
Exact solution between spikes, evaluated only at presynaptic spikes (no per-step work for
silent neurons). The update is done in `update_traces!`, which `train!` calls *before*
`forward!`, so the spike of the current step is transmitted with the new efficacy.
`plasticity!` does nothing for this rule. Under `sim!` neither is called and `ρ` keeps its
value (1 for a new synapse).

# Fields
- `τD::FT = 200ms`: recovery (depression) time constant of ``x`` (ms); `Inf`: no recovery.
- `τF::FT = 1500ms`: facilitation time constant of ``u`` (ms); `Inf`: ``u`` does not relax.
- `U::FT = 0.2`: baseline utilisation (dimensionless).
- `Wmax::FT = 1pF`, `Wmin::FT = 0pF`: unused by the update (kept for compatibility).

# References
Tsodyks, M. V. & Markram, H. (1997). PNAS 94, 719-723, doi:10.1073/pnas.94.2.719; Markram, H., Wang, Y. & Tsodyks, M.
(1998). PNAS 95, 5323-5328, doi:10.1073/pnas.95.9.5323; Mongillo, G., Barak, O. & Tsodyks, M. (2008). Science 319,
1543-1546, doi:10.1126/science.1150769 (the formulation named in the code).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.Poisson(N = 50, param = SNN.PoissonParameter(20Hz))
P = SNN.IF(N = 10)
syn = SNN.SpikingSynapse(E, P, :ge; conn = (p = 0.2, μ = 1.0),
                         STPParam = SNN.MarkramSTPParameter(τD = 200ms, τF = 1500ms, U = 0.2))
SNN.train!(model = SNN.compose(; E, P, syn), duration = 500ms)  # STP needs train!
extrema(syn.ρ)
```
"""
MarkramSTPParameterEvent

@snn_kw struct MarkramSTPParameterEvent{FT = Float32} <: AbstractMarkramSTPParameterEvent
    τD::FT = 200ms # τx
    τF::FT = 1500ms # τu
    U::FT = 0.2
    Wmax::FT = 1.0pF
    Wmin::FT = 0.0pF
end
@doc raw"""
    MarkramSTPParameterHet(; τD::Vector{Float32}, τF::Vector{Float32}, U::Vector{Float32})

Event-driven Tsodyks-Markram short-term plasticity with one parameter set per presynaptic
neuron. The equations and the integration are those of [`MarkramSTPParameterEvent`](@ref), with
``U``, ``τ_F`` and ``τ_D`` replaced by `U[j]`, `τF[j]` and `τD[j]` of the presynaptic neuron
``j``.

# Fields (no defaults, all required; vectors of length `Npre`, checked when the synapse is built)
- `τD::VFT`: recovery (depression) time constants (ms).
- `τF::VFT`: facilitation time constants (ms).
- `U::VFT`: baseline utilisations.

Unlike the homogeneous rules there are no `Wmax`/`Wmin` fields.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.Poisson(N = 50, param = SNN.PoissonParameter(20Hz))
P = SNN.IF(N = 10)
stp = SNN.MarkramSTPParameterHet(τD = fill(200f0, 50), τF = fill(1500f0, 50), U = rand(Float32, 50))
syn = SNN.SpikingSynapse(E, P, :ge; conn = (p = 0.2, μ = 1.0), STPParam = stp)
```
"""
MarkramSTPParameterHet

@snn_kw struct MarkramSTPParameterHet{VFT = Vector{Float32}} <: AbstractMarkramSTPParameterEvent
    τD::VFT
    τF::VFT
    U::VFT
end

MarkramSTPParameter =  MarkramSTPParameterEvent 
needs_transpose(::AbstractMarkramSTPParameter) = false   # the Markram rules walk the outputs of the presynaptic neurons only
"""
    MarkramSTPParameter

Alias of [`MarkramSTPParameterEvent`](@ref) (event-driven Tsodyks-Markram short-term
plasticity); `MarkramSTPParameter(; τD = 200ms, τF = 1500ms, U = 0.2)` builds a
`MarkramSTPParameterEvent`.
"""
MarkramSTPParameter

"""
    MarkramSTPVariables(; Npre, Npost, u = zeros(Npre), x = ones(Npre), _ρ = ones(Npre),
                        last_spike = fill(-Inf, Npre), active = [true], last_call = [-Inf])

State of the Markram STP rules, one entry per presynaptic neuron. Created by
`plasticityvariables(param, Npre, Npost)`, which sets `u .= U`, `x .= 1` and `_ρ .= U`
(for `MarkramSTPParameterHet`, `U` is a vector and is broadcast elementwise).

# Fields
- `Npost`, `Npre`: number of postsynaptic and presynaptic neurons.
- `u`: utilisation of each presynaptic neuron. With a transmission delay `u`, `x` and `_ρ` advance when a spike arrives, with one delay per pair when it is emitted.
- `x`: fraction of available resources of each presynaptic neuron.
- `_ρ`: efficacy ``u x`` that the last spike of each presynaptic neuron transmitted, copied to the synapse vector `c.ρ`.
- `last_spike::Vector{Float64}`: time of the previous spike (ms), used by the event-driven rules. `Float64` for every precision
  of the state, as the clock; the intervals between spikes are computed in `Float64`. When the clock goes back the times are shifted,
  so that the intervals stay the same (see [`reset_time!`](@ref)); they can then be negative.
- `last_call::Vector{Float64}`: time of the clock at the last step of the synapse (`-Inf` before the first one).

!!! warning "Stored `u` and `x` are the values at the last spike"
    With the event-driven rules (`MarkramSTPParameterEvent`, `MarkramSTPParameterHet`) `u` and `x` are
    updated only at a presynaptic spike (to ``u^+`` and the depleted ``x``). Their value at time `t` is
    `U - (U - u) exp(-(t - last_spike)/τF)` and `1 - (1 - x) exp(-(t - last_spike)/τD)`; read it with
    `plasticity_value(syn, :STPVars, :u, t)`. `MarkramSTPParameterTimestep` stores the values.
- `active`: the rule is applied only if `any(active)`; see `set_STP!`.
"""
MarkramSTPVariables

@snn_kw struct MarkramSTPVariables{VFT = Vector{Float32},IT = Int} <: STPVariables
    ## Plasticity variables
    Npost::IT
    Npre::IT
    u::VFT = zeros(Npre) # presynaptic state
    x::VFT = ones(Npre)  # presynaptic state
    _ρ::VFT = ones(Npre) # presynaptic state
    last_spike::TimeVector = fill(-Inf, Npre) # spike times are Float64, as the clock
    active::VBT = [true]
    last_call::TimeVector = [-Inf]            # time of the clock at the last step (follow_clock!)
end

_event_times(v::MarkramSTPVariables) = (v.last_spike,)

# one parameter set per presynaptic neuron
_check_stp_length(param::AbstractMarkramSTPParameter, Npre) = nothing
function _check_stp_length(param::MarkramSTPParameterHet, Npre)
    lengths = (U = length(param.U), τF = length(param.τF), τD = length(param.τD))
    all(==(Npre), lengths) || throw(ArgumentError("MarkramSTPParameterHet needs one value per presynaptic neuron ($Npre) in U, τF and τD; their lengths are $lengths"))
    return nothing
end

function plasticityvariables(param::T, Npre, Npost) where {T<:AbstractMarkramSTPParameter}
    _check_stp_length(param, Npre)
    variables = MarkramSTPVariables(Npre = Npre, Npost = Npost, VFT = _vft(param))
    ## initialize variables
    variables.u .= param.U
    variables.x .= 1.0
    variables._ρ .= param.U
    return variables
end

lazy_variables(::MarkramSTPVariables) = (:u, :x)

# value at time t of the event-updated u, x: relaxation from the last spike (U, τF, τD scalars or per-neuron vectors)
function current_value(v::MarkramSTPVariables, param::AbstractMarkramSTPParameterEvent, key::Symbol, t::Real)
    key === :u && return _relax_event(v.u, v.last_spike, param.U, param.τF, t)
    key === :x && return _relax_event(v.x, v.last_spike, one(eltype(v.x)), param.τD, t)
    return getfield(v, key)
end
# the clock-driven rule relaxes u and x at every step: the stored values are the values
current_value(v::MarkramSTPVariables, param::MarkramSTPParameterTimestep, key::Symbol, t::Real) = getfield(v, key)

_relax_event(y, last_spike, target, τ, t::Real) =
    target .- (target .- y) .* _relaxation.(_time_since.(eltype(y), t, last_spike), τ)

# Fraction of the deviation from rest that is left after the interval `ΔT`. With τ = Inf there is no relaxation, also before the first
# spike (ΔT = Inf), where the quotient of the two would be NaN.
@inline _relaxation(ΔT, τ) = isinf(τ) ? one(ΔT) : exp(-ΔT / τ)

# time from the last spike to `t` (0 if it is later): difference of Float64 times, then rounded to the precision `FT` of the state
@inline _time_since(::Type{FT}, t::Real, last_spike::Float64) where {FT<:AbstractFloat} = FT(max(t - last_spike, 0.0))

# The spikes that advance the state of the presynaptic neurons: those that arrive, or with one delay per pair, when they arrive in different steps, those of this
# step. The intervals are the same, and so are the efficacies.
@inline _short_term_spikes(c) = _efficacy_travels(c) ? presynaptic_spikes(c) : arriving_spikes(c)

# Interval between two spikes (ms, `Float64`). With one delay per pair it is rounded (`_rounded_interval`): the difference of two clock times has another last bit when
# both are shifted by the same delay, and the efficacy of a spike must not depend on that.
@inline _spike_interval(c, tnow, last_spike, dt) = _efficacy_travels(c) ? _rounded_interval(tnow, last_spike, dt) : max(tnow - last_spike, 0.0)

# The interval as a whole number of steps of `dt`, or, if it is not one because the time step has changed since the last spike, as a multiple of 2^-20 ms, which is far below
# every time step. Times with a finite number of decimals never lie half-way between two multiples (k / 5^n is never 1/2), so an error of the last bits does not
# change the result.
const _INTERVALS_PER_MS = 2.0^20
@inline function _rounded_interval(tnow, last_spike, dt)
    interval, step = max(tnow - last_spike, 0.0), _ms64(dt)
    isfinite(interval) || return interval
    whole = round(interval / step) * step
    return abs(interval - whole) < 1 / _INTERVALS_PER_MS ? whole : round(interval * _INTERVALS_PER_MS) / _INTERVALS_PER_MS
end

# `ρ[s] = _ρ[j]` for every outgoing synapse of each `j` whose spike arrives, partitioned by postsynaptic range like `forward!`
# (the per-neuron state is updated serially by the callers). With one delay per pair the efficacies are sent with the spikes instead.
function _set_efficacy!(c, spikes, _ρ)
    _efficacy_travels(c) && return _send_efficacies!(c.param, spikes, _ρ)
    @unpack colptr, I, ρ = c
    Npost = length(c.fireI)
    ptr = _gate_chunk_ptr(_chunkptr(c), Npost, colptr, I)
    if ptr === nothing
        @inbounds for j in spikes
            @simd for s = colptr[j]:(colptr[j+1]-1)
                ρ[s] = _ρ[j]
            end
        end
    else
        foreach_chunk_c(Npost) do ch, rng
            _set_efficacy_chunk!(ρ, _ρ, ptr, ch, spikes)
        end
    end
    return nothing
end
@inline function _set_efficacy_chunk!(ρ, _ρ, ptr, ch, spikes)
    @inbounds for j in spikes
        @simd for s = ptr[ch, j]:(ptr[ch+1, j]-1)
            ρ[s] = _ρ[j]
        end
    end
end

# parameter of the presynaptic neuron `j`: one for all, or one per neuron (`MarkramSTPParameterHet`)
@inline _of_neuron(x::Number, j) = x
@inline _of_neuron(x::AbstractVector, j) = x[j]

"""
    _emit_efficacies!(vars, param, spikes, interval, t)

One spike of each neuron in `spikes`: advance `u`, `x` and write the efficacy in `_ρ`. `interval(last_spike)` is the time since the last spike (ms, `Float64`: the
state takes its rounded value), `t` the time of this one. Order of Mongillo, Barak & Tsodyks 2008: u jumps first; release and depletion both use u+.
"""
@inline function _emit_efficacies!(vars, param::AbstractMarkramSTPParameterEvent, spikes, interval::F, t) where {F}
    (; u, x, _ρ, last_spike) = vars
    for j in spikes
        U, τF, τD = _of_neuron(param.U, j), _of_neuron(param.τF, j), _of_neuron(param.τD, j)
        ΔT = eltype(u)(interval(last_spike[j]))
        last_spike[j] = t
        # relax u and x over the interval since the previous spike (exact solution)
        u[j] = U - (U - u[j]) * _relaxation(ΔT, τF)
        x[j] = 1 - (1 - x[j]) * _relaxation(ΔT, τD)
        u[j] += U * (1 - u[j])
        _ρ[j] = u[j] * x[j]
        x[j] -= u[j] * x[j]
    end
    return nothing
end

# clock-driven rule: `u`, `x` have relaxed in every step (`_relax_short_term!`)
@inline function _emit_efficacies!(vars, param::MarkramSTPParameterTimestep, spikes, interval, t)
    (; u, x, _ρ) = vars
    U = param.U
    @inbounds for j in spikes
        u[j] += U * (1 - u[j])
        _ρ[j] = u[j] * x[j]
        x[j] -= u[j] * x[j]
    end
    return nothing
end

"""
    _relax_short_term!(vars, param, dt)

Relaxation of `u`, `x` in one step: forward Euler for the clock-driven rule. The event-driven rules relax at the next spike.
"""
_relax_short_term!(vars, param::AbstractMarkramSTPParameterEvent, dt) = nothing
function _relax_short_term!(vars, param::MarkramSTPParameterTimestep, dt)
    (; u, x) = vars
    (; U, τF, τD) = param
    @turbo for j in eachindex(u) # j: presynaptic neuron
        @fastmath u[j] += dt * (U - u[j]) / τF # facilitation
        @fastmath x[j] += dt * (1 - x[j]) / τD # depression
    end
    return nothing
end

# rule switched off: `u` and `x` relax, the spikes do not act on them
idle_step!(c, param::MarkramSTPParameterTimestep, variables::MarkramSTPVariables, dt::AbstractFloat) =
    (_waits_for_spikes!(c) || _relax_short_term!(variables, param, dt); nothing)

# before `forward!`: the spikes of the step are transmitted with the efficacy computed here
function update_traces!(
    c::PT,
    param::AbstractMarkramSTPParameter,
    variables::MarkramSTPVariables,
    dt::AbstractFloat,
    T::Time,
) where {PT<:AbstractSparseSynapse}
    tnow, spikes = get_time(T), _short_term_spikes(c)
    _emit_efficacies!(variables, param, spikes, last -> _spike_interval(c, tnow, last, dt), tnow)
    _set_efficacy!(c, spikes, variables._ρ)
end

# after `forward!`: the relaxation until the next step
function plasticity!(
    c::PT,
    param::AbstractMarkramSTPParameter,
    variables::MarkramSTPVariables,
    dt::AbstractFloat,
    T::Time,
) where {PT<:AbstractSparseSynapse}
    _waits_for_spikes!(c) || _relax_short_term!(variables, param, dt)
    return nothing
end


export MarkramSTPParameter, MarkramSTPVariables, plasticityvariables, plasticity! , update_traces! , MarkramSTPParameterEvent, MarkramSTPParameterTimestep, MarkramSTPParameterHet
