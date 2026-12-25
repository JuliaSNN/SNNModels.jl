
@doc raw"""
    InhomogeneousPoissonParam{FT = Float32}(; β = 0, τ = 50ms, r0 = 1kHz, rate_timescale = 400ms)

Parameters of `InhomogeneousPoisson`.
- `β::FT = 0.0`: gain of the filtered noise on the rate. Its effect depends on `dt`, see `InhomogeneousPoisson`.
- `τ::FT = 50ms`: time constant of the noise low-pass filter (ms).
- `r0::FT = 1kHz`: target rate of each neuron.
- `rate_timescale::FT = 400ms`: time constant of the feedback that keeps the mean rate at `r0`.
"""
InhomogeneousPoissonParam

@snn_kw struct InhomogeneousPoissonParam{FT = Float32} <: AbstractPopulationParameter
    β::FT = 0.0
    τ::FT = 50.0ms
    r0::FT = 1kHz
    rate_timescale::FT = 400ms
end

@doc raw"""
    InhomogeneousPoisson(; N = 100, param::InhomogeneousPoissonParam, name = "InhomogeneousPoisson")
    Population(param::InhomogeneousPoissonParam; N, kwargs...)

Population of independent inhomogeneous Poisson generators, each with its own slowly
fluctuating rate. `param` has no default.

# Equations
For neuron ``i`` (``\xi_{i,t}`` uniform in ``[-0.5, 0.5]``):
```math
\begin{aligned}
\eta_i &\leftarrow \eta_i\,(1 - dt/\tau) + \xi_{i,t}\, dt/\tau \\
\nu_i &= \left[\tfrac{r_0}{2}\, F(\beta \eta_i) + \rho_i\right]_+, \qquad
         F(x) = \begin{cases} x & x > 0 \\ 1 & x \le 0 \end{cases} \\
\rho_i &\leftarrow \rho_i + (r_0 - \nu_i)\, dt / \tau_{rate} \\
P(\text{spike}) &= 1 - e^{-\nu_i dt}
\end{aligned}
```
with ``\tau_{rate}`` = `rate_timescale`; ``\rho_i`` (field `r`) is initialised to ``r_0``.
The noise uses `randcache_β` (one uniform number per neuron and step). The spikes are sampled
sparsely, as in `PoissonPopulation`.

# Integration
Per neuron and step: the noise is advanced with `η = (η - ξ)(1 - dt/τ) + ξ`, with ``\xi = u - 1/2``, `u` uniform in
[0, 1]; ``\nu_i`` is evaluated from the new ``\eta_i`` and the current ``\rho_i`` and clipped at 0; ``\rho_i`` takes a forward-Euler
step with the clipped ``\nu_i``; the spike probability is the exact ``1 - e^{-\nu_i dt}`` (not the Bernoulli
approximation ``\nu_i dt``). The spikes are then sampled sparsely: by thinning at the largest probability of the step, or, when
that probability is at least 3 % (`_POP_DENSE_SPIKE_P`), with one uniform draw per neuron.

# Rate statistics
- The noise is a sum of independent draws, one per step, with weight ``dt/\tau``, so its stationary standard deviation depends on the time step:
```math
\mathrm{SD}(\eta) = \sqrt{\frac{1}{12}\,\frac{dt}{2\tau - dt}} \approx \sqrt{\frac{dt}{24\,\tau}}
```
  (0.0102 at ``dt`` = 0.125 ms, ``\tau`` = 50 ms). The rate fluctuations, proportional to ``\beta\,\eta``, grow as ``\sqrt{dt}``: a value of
  `β` belongs to one time step. To keep the statistics at another step, multiply `β` by ``\sqrt{dt_{old}/dt_{new}}``.
- ``F`` jumps from 1 to 0 at ``\eta = 0``: for ``0 < \beta\eta < 1`` the rate is below its value for ``\eta \le 0``.
- The offset ``\rho`` starts at ``r_0`` and the rate relaxes to a mean of ``r_0`` with the time constant `rate_timescale`. With `β = 0`,
  ``\nu(t) = r_0\,(1 + \tfrac12 e^{-t/\tau_{rate}})``: 1.5 ``r_0`` at the first step, and ``r_0\,\tau_{rate}/2`` spikes per neuron more than in the
  steady state in total (18 % more in the first second with the default 400 ms). Discard the first 5 `rate_timescale`, or set the field `r` of
  the population to ``r_0/2``, its stationary value for `β = 0`.

# Fields
- `id`, `param`, `name = "InhomogeneousPoisson"`, `N::Int32 = 100`, `fire::Vector{Bool}`.
- `r::VFT`: rate offsets ``\rho_i``; `noise::VFT`: ``\eta_i``. `VFT = Vector{Float64}` with
  `param = InhomogeneousPoissonParam(FT = Float64)` gives a `Float64` population (see `float_type`).
- `pspike::VFT`: spike probability ``1 - e^{-\nu_i dt}`` of each neuron in the last step.
- `spikes::SpikeIndex`: neurons that fired in the last step, filled by `integrate!` (see `spike_index`).
- `randcache_β`; `records::Dict`; `targets::Dict` (unused).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
P = SNN.Population(SNN.InhomogeneousPoissonParam(r0 = 10Hz, β = 5); N = 100)
SNN.monitor!(P, [:fire])
SNN.sim!([P]; duration = 500ms)
```
"""
InhomogeneousPoisson

@snn_kw struct InhomogeneousPoisson{VFT = Vector{Float32},IT = Int32} <: AbstractPopulation
    id::String = randstring(12)
    param::InhomogeneousPoissonParam
    name::String = "InhomogeneousPoisson"
    ##
    N::IT=100
    fire::VBT = falses(N)
    r::VFT= ones(eltype(VFT), N) * param.r0
    noise::VFT = zeros(eltype(VFT), N)
    pspike::VFT = zeros(eltype(VFT), N)  # spike probability of each neuron in the last step
    spikes::SpikeIndex = fed_spike_index(N)  # ascending list of the neurons with fire[j], fed by `integrate!`
    randcache_β::VFT = rand(N) # random cache
    records::Dict = Dict()
    targets::Dict = Dict()
end

function Population(p::InhomogeneousPoissonParam; kwargs...)
    return InhomogeneousPoisson(param = p; kwargs...)
end

function integrate!(p::InhomogeneousPoisson, param::InhomogeneousPoissonParam, dt_::AbstractFloat)
    dt = _step_dt(p, dt_)   # in the precision of the population
    @unpack N, randcache_β, fire, spikes, pspike = p
    ## Inhomogeneous Poisson process
    @unpack r0, β, τ, rate_timescale = param
    @unpack noise, r = p
    _check_state_lengths(N, randcache_β, fire, pspike, noise, r)

    rand!(randcache_β)
    FT = eltype(pspike)
    cc = one(FT) - dt / τ
    pmax = zero(FT)
    # rate and spike probability of every neuron, vectorised
    @inbounds @simd for i = 1:N
        re = randcache_β[i] - FT(0.5)
        ni = (noise[i] - re) * cc + re
        noise[i] = ni
        x = ni * β
        E = r0 / 2 * ifelse(x > zero(FT), x, one(FT)) + r[i]
        Erate = ifelse(E > zero(FT), E, zero(FT))
        r[i] += (r0 - Erate) / rate_timescale * dt
        pi_ = one(FT) - @inline(exp(-Erate * dt))
        pspike[i] = pi_
        pmax = max(pmax, pi_)
    end
    # sparse sampling of the spikes (see `Poisson`); `randcache_β` is reused as scratch
    if pmax >= _POP_DENSE_SPIKE_P
        _pop_dense!(j -> @inbounds(pspike[j]), fire, spikes, randcache_β, Int(N))
    else
        _pop_sparse_start!(fire, spikes)
        _pop_thinned!(j -> Float64(@inbounds(pspike[j])), fire, spikes, Int(N), Float64(pmax))
    end
    return nothing
end

spike_index(p::InhomogeneousPoisson) = p.spikes

# one precision per population (see `IF`)
function snn_kw_finalize(::Type{T}, f::NamedTuple) where {T<:InhomogeneousPoisson}
    _check_precision("InhomogeneousPoisson", _state_float(T, :r), "param" => f.param)
    return f
end

export InhomogeneousPoisson, InhomogeneousPoissonParam, integrate!
