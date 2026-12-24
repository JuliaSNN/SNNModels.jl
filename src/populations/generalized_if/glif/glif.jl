#=
GLIF: population of generalized leaky integrate-and-fire neurons (Teeter et al. 2018, Allen Institute levels 1 to 5).

Inputs: the parameters `GLIFParameter`, a synapse model (default `AlphaCurrentSynapse`), the external current `I` and the
spikes delivered by the connections into the receptor buffers.
Outputs: the state (`v`, the threshold components `θs`, `θv`, the total threshold `θ`, the after-spike currents `asc`) and
the spikes (`fire`, `spikes`) of every step.
The generic step `integrate!` of `AbstractGeneralizedIF` (gif.jl) calls the synapse update, the synaptic current and
`update_neuron!` defined here.
=#

@doc raw"""
    GLIF(; N = 100, param = GLIFParameter(), synapse = AlphaCurrentSynapse(), name = "GLIF", kwargs...)

Population of generalized leaky integrate-and-fire neurons of Teeter et al. 2018 (Nat Commun 9:709), the point models of
the Allen Cell Types Database: LIF, LIF-R, LIF-ASC, LIF-R-ASC and LIF-R-ASC-A (levels 1 to 5, chosen by the flags of
`GLIFParameter`, which also gives the equations).

# Integration
The model is linear between spikes and is integrated exactly for an input held constant over the step. One step ``h``:
1. the synapse is updated and gives the mean synaptic current of the step, ``\bar I_{syn}``
   (exact for `AlphaCurrentSynapse`);
2. for a neuron that is not refractory, with ``U = V - E_l`` and the total input
   ``I_{tot} = I + \sum_j \bar I_j - \bar I_{syn}`` (``\bar I_j`` the exact step mean of the after-spike current ``I_j``):
   ```math
   \begin{aligned}
   U &\leftarrow U e^{-h g_l/C} + \frac{I_{tot}}{g_l}\left(1 - e^{-h g_l/C}\right) \\
   \theta_v &\leftarrow e^{-b_v h}\,\theta_v + \frac{a_v}{b_v}\left(1 - e^{-b_v h}\right)\beta
             + a_v\,\frac{e^{-h g_l/C} - e^{-b_v h}}{b_v - g_l/C}\,(U_0 - \beta), \qquad \beta = I_{tot}/g_l \\
   \theta_s &\leftarrow e^{-b_s h}\,\theta_s, \qquad I_j \leftarrow e^{-k_j h} I_j
   \end{aligned}
   ```
   (``U_0`` the value at the start of the step). The voltage threshold follows ``V`` whatever drives it, the synaptic
   current included.
3. the neuron spikes if ``V > V_t + \theta_s + \theta_v`` with the new values. It is then reset with the voltage that
   crossed the threshold, ``V \leftarrow E_l + f_v (V - E_l) + \delta_v`` (``V_r`` without R),
   ``\theta_s \leftarrow \theta_s e^{-b_s t_{ref}} + a_s``, ``I_j \leftarrow r_j I_j e^{-k_j t_{ref}} + \delta I_j``, and
   stays refractory for [`refractory_steps`](@ref)`(t_ref, h)` steps, during which ``V``, ``\theta_s``, ``\theta_v`` and ``I_j`` are frozen
   (their decay over ``t_{ref}`` is the one applied at the reset). The synapses keep evolving.
   With R the reset depends on how far the voltage overshot the threshold in the step: a large one-step input (an
   overshoot of tens of mV) gives a reset that can lie above the threshold, and the neuron fires again right after the
   refractory period (the "bad reset" of the Allen SDK). Physiological inputs at ``h \le 0.1`` ms stay far from this.

The step is second order in ``h`` for smooth input and exact for constant input. The coefficients are computed in Float64
from `dt` outside the neuron loop and rounded to the precision of the population: at every step when all parameters are scalars,
once per `dt` (per parameter-set row, or per neuron) when some are not (see Heterogeneous parameters).

## Relation to the Allen SDK and to NEST `glif_psc`
- Allen SDK (the simulator of the fits): forward Euler for ``V`` with the after-spike currents taken at the start of the step;
  the same reset with the voltage that crossed the threshold and the same refractory rule (`spike_cut_length` steps). The
  two schemes agree as ``h \to 0``.
- NEST `glif_psc`: exact propagators for ``V`` under the alpha currents (here: the exact step mean, a difference of order
  ``h^2``); the reset uses the voltage of the previous step (here: the crossing voltage, as in the SDK); the voltage threshold
  ignores the synaptic current (here: included); a spike acts on ``V`` from the step after its arrival and the external
  current is delayed by one step (here: both act in the step in which they arrive, as for every population of the library).

# Fields
- `param::GLIFParameter`: neuron parameters (with the level flags).
- `synapse = AlphaCurrentSynapse()`: synapse model; any current- or conductance-based model of the library works.
- `id::String`, `name::String = "GLIF"`, `N::Int32 = 100`.
- `v::VFT`: membrane potential (mV), initialised to `El`.
- `θs::VFT`, `θv::VFT`: spike and voltage components of the threshold (mV), zeros.
- `θ::VFT`: total threshold ``V_t + \theta_s + \theta_v`` (mV), for recording.
- `asc::MFT`: after-spike currents (pA), `N x n_asc` (`n_asc = 0` without ASC), initialised to `asc_init`.
- `asc_sum::VFT`: mean of the summed after-spike currents over the last step (pA).
- `fire::Vector{Bool}`, `spikes::SpikeIndex`, `tabs::Vector{Int}` (refractory steps left, zeros).
- `I::VFT`: external current (pA); `syn_curr::VFT`: synaptic current (pA).
- `synvars`, `receptors`: synaptic state and input buffers (`:r1 .. :rn` for `AlphaCurrentSynapse`).
- `records::Dict`.
- `coefs`: the step coefficients of the parameters (see Heterogeneous parameters).

`GLIF(N = 10, VFT = Vector{Float64})` is a Float64 population (parameters and synapse follow).

# Heterogeneous parameters
Every numeric field of `GLIFParameter` (and the time constants of `AlphaCurrentSynapse`) can be a scalar, a vector with one value per
neuron, or an [`Indexed`](@ref) table of parameter sets with a row number per neuron, and one compiled kernel serves all forms:
the kernel reads every parameter as `x[i]`. A population whose neurons draw their parameters from a few sets (cell types) should use
the `Indexed` form: the exponentials of the step are computed once per set and `dt`, the map costs one byte per neuron (two for more
than 255 sets), and one population replaces one population per set. The three forms can be mixed field by field. The number of
neurons `N`, the level flags and the number of after-spike currents are those of the population. The coefficients are stored per
table row (or per neuron for vector fields) and recomputed when `dt` changes; after editing the arrays of `param` in place call
[`refresh_coefficients!`](@ref).

```jldoctest
julia> using SNNModels, Random

julia> table = [GLIFParameter(3; C = 50.0), GLIFParameter(3; C = 80.0, gl = 10.0)];   # two cell types

julia> index = sample_rows(MersenneTwister(1), 2, 100);   # the type of each neuron

julia> E = GLIF(N = 100, param = GLIFParameter(table, index),
                synapse = AlphaCurrentSynapse([2.0 8.0; 3.0 10.0], index));

julia> E.I .= 300; integrate!(E, E.param, 0.1f0); E.param.C isa Indexed
true
```

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(5))
E.I .= 150pA
SNN.monitor!(E, [:v, :θ, :fire])
SNN.sim!([E]; duration = 500ms)
```
"""
GLIF

@snn_kw struct GLIF{
    IT = Int32,
    VFT = Vector{Float32},
    MFT = Matrix{eltype(VFT)},
    PT<:GLIFParameter,
    SYNT<:AbstractSynapseParameter,
    SYNV<:AbstractSynapseVariable,
    RECT<:NamedTuple,
    CT<:GLIFCoefficients,
} <: AbstractGeneralizedIF

    param::PT = GLIFParameter(FT = eltype(VFT))
    synapse::SYNT = AlphaCurrentSynapse(VFT = VFT)

    id::String = randstring(12)
    name::String = "GLIF"
    N::IT = 100

    # membrane and threshold components
    v::VFT = _glif_start(param.El, N, eltype(VFT))
    θs::VFT = zeros(eltype(VFT), N)
    θv::VFT = zeros(eltype(VFT), N)
    θ::VFT = _glif_start(param.Vt, N, eltype(VFT))

    # after-spike currents, one column per current (inner loops run over the neurons)
    asc::MFT = _glif_initial_asc(param, N, eltype(VFT))
    asc_sum::VFT = zeros(eltype(VFT), N)

    # spikes and refractoriness
    fire::VBT = zeros(Bool, N)
    spikes::SpikeIndex = owned_spike_index(N)
    tabs::VIT = zeros(Int, N)

    # inputs
    I::VFT = zeros(eltype(VFT), N)
    syn_curr::VFT = zeros(eltype(VFT), N)
    synvars::SYNV = synaptic_variables(synapse, N, eltype(VFT))
    receptors::RECT = synaptic_receptors(synapse, N, eltype(VFT))

    records::Dict = Dict()

    # step coefficients of the parameters (see glif_coefficients.jl)
    coefs::CT = _glif_coefficients(param, N, eltype(VFT))
end

## Construction helpers

# initial after-spike currents, `N x n_asc`
function _glif_initial_asc(param::GLIFParameter, N::Integer, ::Type{FT}) where {FT}
    n = _glif_n_asc(param)
    asc = zeros(FT, Int(N), n)
    for j in 1:n, i in 1:Int(N)
        asc[i, j] = _glif_init_entry(param.asc_init, i, j)
    end
    return asc
end

# entry (neuron i, current j) of an after-spike-current field: per-current vector, or `N x n_asc` matrix / `Indexed`
_glif_init_entry(x::AbstractVector, i, j) = x[j]
_glif_init_entry(x::AbstractMatrix, i, j) = x[i, j]

# initial value of a state that starts at a parameter (`v` at `El`, `θ` at `Vt`): one value per neuron
_glif_start(x::Real, N, ::Type{FT}) where {FT} = fill(FT(x), Int(N))
function _glif_start(x::AbstractVector, N, ::Type{FT}) where {FT}
    length(x) == N || throw(ArgumentError("GLIF: the parameters describe $(length(x)) neurons, the population has N = $N"))
    return FT[x[i] for i in 1:Int(N)]
end

function Population(param::GLIFParameter; synapse::AbstractSynapseParameter = AlphaCurrentSynapse(VFT = Vector{float_type(param)}),
                    N, kwargs...)
    return GLIF(; N, param, synapse, VFT = Vector{float_type(param)}, kwargs...)
end

function synaptic_target(targets::Dict, post::T, sym::Symbol, target = nothing) where {T<:GLIF}
    sym = Symbol(get_synapse_symbol(post.synapse, sym))
    g = getfield(post.receptors, sym)
    push!(targets, :sym => sym)
    return g, getfield(post, :v)
end

# one precision per population; the ASC state matches the parameters
function snn_kw_finalize(::Type{T}, f::NamedTuple) where {T<:GLIF}
    _check_precision("GLIF", _state_float(T, :v), "param" => f.param, "synapse" => f.synapse)
    size(f.asc, 2) == _glif_n_asc(f.param) || throw(ArgumentError(
        "GLIF: `asc` has $(size(f.asc, 2)) columns, the parameters have $(_glif_n_asc(f.param)) after-spike currents"))
    n = _glif_neurons(NamedTuple{(_GLIF_NEURON_FIELDS..., _GLIF_ASC_FIELDS...)}(map(k -> getfield(f.param, k), (_GLIF_NEURON_FIELDS..., _GLIF_ASC_FIELDS...))))
    n === nothing || n == f.N || throw(ArgumentError("GLIF: the parameters describe $n neurons, the population has N = $(f.N)"))
    return f
end

_chunk_population(::GLIF) = true

## Update

"""
    update_neuron!(p::GLIF, param::GLIFParameter, dt[, rng])

Neuron stage of the `GLIF` step (see `GLIF` for the scheme): after-spike current means and decay, membrane and threshold
update, spike detection, reset and refractoriness, after-spike current reset. Allocation-free. The coefficients of the step are
those of `p.coefs` (see `refresh_coefficients!`).
"""
function update_neuron!(p::GLIF, param::GLIFParameter, dt::AbstractFloat)
    _glif_prepare!(p.coefs, param, dt, eltype(p.v))
    update_neuron!(p, param, dt, 1:Int(p.N))
end

function update_neuron!(p::GLIF, param::GLIFParameter, dt::AbstractFloat, rng::UnitRange{Int})
    @unpack N, v, θs, θv, θ, asc, asc_sum, I, tabs, fire, syn_curr = p
    _check_state_lengths(N, v, θs, θv, θ, asc_sum, I, tabs, fire, syn_curr)
    _glif_update!(p.coefs, p, param, dt, rng)
    return nothing
end

# once per step, before the (possibly threaded) neuron loops: refresh the stored coefficients if `dt` changed
_prepare_step!(p::GLIF, param::GLIFParameter, dt) = _glif_prepare!(p.coefs, param, dt, eltype(p.v))

"""
    refresh_coefficients!(p::GLIF)

Recompute the step coefficients of `p` at the next step. Needed only after editing the arrays of `p.param` (vectors, tables) in
place while the population is kept: the coefficients of populations with vector or `Indexed` parameters are computed once per
`dt`, not at every step.
"""
function refresh_coefficients!(p::GLIF)
    p.coefs isa StoredCoefs && (p.coefs.dt = NaN)
    p.synvars isa AlphaCurrentSynapseVars && refresh_coefficients!(p.synvars, p.synapse)
    return p
end

# the three passes with the coefficient views of the stage kind
function _glif_update!(coefs::GLIFCoefficients, p, param, dt, rng)
    @unpack v, θs, θv, θ, asc, asc_sum, I, tabs, fire, syn_curr = p
    FT = eltype(v)
    _glif_prepare!(coefs, param, dt, FT)   # no-op when the step was prepared before the chunks
    c = _glif_view(coefs, param, dt, FT)
    _glif_asc_step!(coefs, asc, asc_sum, tabs, param, dt, rng)
    _glif_membrane_step!(v, θs, θv, θ, fire, tabs, I, asc_sum, syn_curr, c, rng)
    _glif_asc_reset!(coefs, asc, fire, param, dt, rng)
    return nothing
end

## Pass 1: after-spike currents

# step mean of the summed after-spike currents (input of the membrane), then their decay; frozen when refractory.
# Const kind: the coefficients of current j are scalars of the loop over the neurons.
@inline function _glif_asc_step!(::ConstCoefs, asc, asc_sum, tabs, param, dt, rng)
    FT = eltype(asc_sum)
    @inbounds @simd for i in rng
        asc_sum[i] = zero(FT)
    end
    @inbounds for j in axes(asc, 2)
        decay, mean, _, _ = _glif_asc_coeffs(param, j, dt, FT)
        @simd for i in rng
            a = asc[i, j]
            asc_sum[i] += mean * a
            asc[i, j] = ifelse(tabs[i] > 0, a, decay * a)
        end
    end
end

# stored kinds: the coefficients are read per neuron (vectors) or through the row map (tables)
@inline function _glif_asc_step!(coefs::StoredCoefs, asc, asc_sum, tabs, param, dt, rng)
    FT = eltype(asc_sum)
    ac = _glif_asc_view(coefs)
    @inbounds @simd for i in rng
        asc_sum[i] = zero(FT)
    end
    @inbounds for j in axes(asc, 2)
        @simd ivdep for i in rng
            a = asc[i, j]
            asc_sum[i] += ac.mean[i, j] * a
            asc[i, j] = ifelse(tabs[i] > 0, a, ac.decay[i, j] * a)
        end
    end
end

## Pass 2: membrane

# membrane, threshold components, spike and reset; branchless so that the loop vectorises. `c` holds the 15 coefficients of the
# step as arrays indexed by neuron (`Cst`, vector or `Indexed`). `ivdep`: the loop writes six arrays and reads many; the runtime
# alias checks of the compiler would exceed its limit, and the arrays are distinct state vectors.
@inline function _glif_membrane_step!(v, θs, θv, θ, fire, tabs, I, asc_sum, syn_curr, c, rng)
    @inbounds @simd ivdep for i in rng
        ti = tabs[i]
        refr = ti > 0

        # exponential integrator with the input held at its step mean
        El = c.El[i]
        U0 = v[i] - El
        I_tot = I[i] + asc_sum[i] - syn_curr[i]
        β = I_tot * c.inv_gl[i]
        U = c.P33[i] * U0 + c.P30[i] * I_tot
        θv_new = c.Ev[i] * θv[i] + c.Q1[i] * β + c.Q2[i] * (U0 - β)
        θs_new = c.ds[i] * θs[i]

        # spike when the new voltage crosses the new threshold; reset from the crossing voltage
        spk = !refr & (U > θs_new + θv_new + c.θinf[i])
        U_reset = c.f_v[i] * U + c.δv[i]
        θs_reset = c.ds_ref[i] * θs_new + c.a_s[i]

        # refractory neurons keep their state
        U_out = ifelse(refr, U0, ifelse(spk, U_reset, U))
        θs_out = ifelse(refr, θs[i], ifelse(spk, θs_reset, θs_new))
        θv_out = ifelse(refr, θv[i], θv_new)

        v[i] = El + U_out
        θs[i] = θs_out
        θv[i] = θv_out
        θ[i] = c.Vt[i] + θs_out + θv_out
        fire[i] = spk
        tabs[i] = ifelse(refr, ti - 1, ifelse(spk, c.nabs[i], ti))
    end
end

## Pass 3: after-spike current reset of the neurons that fired

@inline function _glif_asc_reset!(::ConstCoefs, asc, fire, param, dt, rng)
    FT = eltype(asc)
    @inbounds for j in axes(asc, 2)
        _, _, kept, amp = _glif_asc_coeffs(param, j, dt, FT)
        @simd for i in rng
            a = asc[i, j]
            asc[i, j] = ifelse(fire[i], amp + kept * a, a)
        end
    end
end

@inline function _glif_asc_reset!(coefs::StoredCoefs, asc, fire, param, dt, rng)
    ac = _glif_asc_view(coefs)
    @inbounds for j in axes(asc, 2)
        @simd ivdep for i in rng
            a = asc[i, j]
            asc[i, j] = ifelse(fire[i], ac.amp[i, j] + ac.kept[i, j] * a, a)
        end
    end
end

export GLIF, refresh_coefficients!
