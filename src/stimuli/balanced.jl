@doc raw"""
    BalancedParameter(; kIE = 1.0, β = 0.0, τ = 50ms, r0 = 1kHz, w = 1.0, wIE = 1.0, same_input = false)

Parameter of a [`BalancedStimulus`](@ref): Poisson excitatory input with a slowly
fluctuating rate and Poisson inhibitory input with a fixed rate, delivered to every neuron of
the target population.

# Equations
Per step (``\Delta t`` = `dt`), for each neuron ``n``:
```math
g^{I}_n \leftarrow g^{I}_n + w\, w_{IE}\, k^{I}_n, \qquad k^{I}_n \sim \mathrm{Poisson}(k_{IE}\, r_0\, \Delta t)
```
The excitatory rate ``r^{E}`` is driven by a noise variable ``\eta`` and an adaptive
offset ``r`` (``u`` uniform on ``[-1/2, 1/2]``, ``[x]_+ = \max(x, 0)``, and ``R(x)`` = ``x``
if ``x > 0``, else 1):
```math
\eta \leftarrow (\eta - u)(1 - \Delta t/\tau) + u, \qquad
r^{E} = \Big[\tfrac{r_0}{2}\, R(\beta\,\eta) + r\Big]_+, \qquad
r \leftarrow r + \frac{r_0 - r^{E}}{400\,\mathrm{ms}}\,\Delta t
```
and the excitatory target of neuron ``n`` receives ``w\,k^{E}_n`` with
``k^{E}_n \sim \mathrm{Poisson}(r^{E}_n\,\Delta t)`` (one draw per neuron and step). With
`same_input = true` a single rate process (``\eta``, ``r``, ``r^E`` shared by all neurons) is used
and every neuron draws its own Poisson count at that rate.

# Integration
Per step, in this order: the inhibitory counts of all neurons are drawn; ``\eta`` is advanced; ``r^E`` is evaluated from the new
``\eta`` and the current ``r`` and clipped at 0; ``r`` takes a forward-Euler step with the clipped ``r^E``; the excitatory count is
drawn. The counts are exact Poisson draws at the rate of the step (no Bernoulli approximation).

# Rate statistics
- The noise is a sum of independent draws, one per step, with weight ``\Delta t/\tau``. Its stationary standard deviation depends on the time
  step:
```math
\mathrm{SD}(\eta) = \sqrt{\frac{1}{12}\,\frac{\Delta t}{2\tau - \Delta t}} \approx \sqrt{\frac{\Delta t}{24\,\tau}}
```
  (0.0102 at ``\Delta t`` = 0.125 ms, ``\tau`` = 50 ms). The rate fluctuations, proportional to ``\beta\,\eta``, grow as
  ``\sqrt{\Delta t}``: a value of `β` belongs to one time step. To keep the statistics at another step, multiply `β` by
  ``\sqrt{\Delta t_{old}/\Delta t_{new}}``.
- ``R`` jumps from 1 to 0 at ``\eta = 0``: for ``0 < \beta\eta < 1`` the rate is below its value for ``\eta \le 0``.
- The offset ``r`` starts at ``r_0`` and the excitatory rate relaxes to a mean of ``r_0`` with a time constant of 400 ms. With `β = 0`,
  ``r^E(t) = r_0\,(1 + \tfrac12 e^{-t/400\,\mathrm{ms}})``: 1.5 ``r_0`` at the first step, 200 ms ``\times r_0`` spikes per neuron more
  than in the steady state in total (18 % more in the first second). The inhibitory rate is ``k_{IE}\,r_0`` from the start. Discard the first 2 s,
  or set the field `r` of the stimulus to ``r_0/2``, its stationary value for `β = 0`.

# Fields
- `kIE::Float32 = 1.0`: ratio of the inhibitory rate to `r0`.
- `β::Float32 = 0.0`: amplitude of the rate fluctuations (dimensionless).
- `τ::Float32 = 50ms`: correlation time of the rate noise.
- `r0::Float32 = 1kHz`: baseline rate (library units: `1kHz` = 1 per ms).
- `w::Float32 = 1.0`: increment per input spike (excitatory and inhibitory).
- `wIE::Float32 = 1.0`: extra factor on the inhibitory increment.
- `same_input::Bool = false`: use a single excitatory rate process shared by all neurons
  instead of one per neuron.

# References
Quaresima, A., Fitz, H., Hagoort, P. & Duarte, R., "Nonlinear Dendritic Integration Supports
Up-Down States in Single Neurons", J. Neurosci. 45(26):e1701242025 (2025),
doi:10.1523/JNEUROSCI.1701-24.2025.
"""
BalancedParameter

@snn_kw struct BalancedParameter{FT = Float32} <: AbstractStimulusParameter
    kIE::FT = 1.0
    β::FT = 0.0
    τ::FT = 50.0ms
    r0::FT = 1kHz
    w::FT = 1.0
    wIE::FT = 1.0
    same_input::Bool = false
end

function snn_kw_finalize(::Type{<:BalancedParameter}, f::NamedTuple)
    _check_rate("BalancedParameter, r0", f.r0)
    _check_rate("BalancedParameter, kIE", f.kIE)
    return f
end

"""
    BalancedStimulus(post::AbstractPopulation, sym_e::Symbol, sym_i::Symbol, target = nothing;
                     param::BalancedParameter, name = "Balanced")
    Stimulus(param::BalancedParameter, post, sym, target = nothing; kwargs...)

Balanced excitatory and inhibitory Poisson drive to all `post.N` neurons of `post`, with
rates defined by [`BalancedParameter`](@ref). `sym_e` and `sym_i` select the excitatory and
inhibitory target variables (`target` is the compartment for multicompartment models).

`param` may also be a number, the baseline rate `r0` (library units, e.g. `2kHz`), used with
the other defaults of `BalancedParameter`.

# Fields
- `id::String`; `param::BalancedParameter`; `name::String = "Balanced"`
- `N::Int32`: number of target neurons (`post.N`).
- `ge::GT`, `gi::GIT`: excitatory and inhibitory targets of `post` (shared, never copied: a `Vector`, or a row view of the
  receptor matrix of `post`, see `receptor_matrix`).
- `fire::Vector{Bool} = zeros(Bool, 0)`: unused.
- `r::Vector{Float32}`: adaptive rate offset per neuron (initialised to `r0`).
- `noise::Vector{Float32}`: rate noise per neuron (initialised to 0).
- `randcache_β::Vector{Float32}`: uniform random numbers for the noise.
- `records::Dict`, `targets::Dict`
"""
BalancedStimulus

@snn_kw struct BalancedStimulus{VFT = Vector{Float32},IT = Int32,GT = VFT,GIT = GT} <: AbstractStimulus
    id::String = randstring(12)
    param::BalancedParameter
    name::String = "Balanced"
    ##
    N::IT
    ge::GT  # target conductance for exc (the memory of `post`)
    gi::GIT # target conductance for inh (the memory of `post`)
    fire::VBT = zeros(Bool, 0)
    r::VFT
    noise::VFT
    # sparse connectivity
    randcache_β::VFT = rand(N) # random cache
    records::Dict = Dict()
    targets::Dict = Dict()
end


function BalancedStimulus(
    post::T,
    sym_e::Symbol,
    sym_i::Symbol,
    target = nothing;
    param::Union{BalancedParameter,R},
    name::String = "Balanced",
) where {T<:AbstractPopulation,R<:Real}

    N = post.N
    targets = Dict(:pre => :BalancedStim, :post => post.id)
    ge, _ = synaptic_target(targets, post, sym_e, target)
    gi, _ = synaptic_target(targets, post, sym_i, target)
    _require_float32("BalancedStimulus", ge, gi)

    if typeof(param) <: Real
        param = BalancedParameter(r0 = Float32(param))
    end

    r = ones(Float32, post.N) * param.r0
    noise = zeros(Float32, post.N)

    return BalancedStimulus(;
        GT = typeof(ge),   # the targets may be row views of a receptor matrix: a `Vector` field would copy them
        GIT = typeof(gi),
        param = param,
        N,
        targets,
        r,
        noise = noise,
        ge = ge,
        gi = gi,
        name = name,
    )
end


const _BALANCED_INH = Dict(:ge => :gi, :glu => :gaba, :he => :hi, :AMPA => :GABAa)

"""
    Stimulus(param::BalancedParameter, post::AbstractPopulation, sym_e::Symbol, sym_i::Symbol, target = nothing; kwargs...)
    Stimulus(param::BalancedParameter, post::AbstractPopulation, sym::Symbol, target = nothing; kwargs...)

Build a [`BalancedStimulus`](@ref). In the second form `sym` is the excitatory target and the
inhibitory one is its counterpart (`:ge` -> `:gi`, `:glu` -> `:gaba`, `:he` -> `:hi`,
`:AMPA` -> `:GABAa`); other symbols raise an `ArgumentError`.
"""
function Stimulus(
    param::BalancedParameter,
    post::T,
    sym_e::Symbol,
    sym_i::Symbol,
    target = nothing;
    kwargs...,
) where {T<:AbstractPopulation}
    return BalancedStimulus(post, sym_e, sym_i, target; param, kwargs...)
end

function Stimulus(
    param::BalancedParameter,
    post::T,
    sym::Symbol,
    target = nothing;
    kwargs...,
) where {T<:AbstractPopulation}
    haskey(_BALANCED_INH, sym) || throw(ArgumentError("no inhibitory counterpart known for :$sym; use Stimulus(param, post, sym_e, sym_i)"))
    return BalancedStimulus(post, sym, _BALANCED_INH[sym], target; param, kwargs...)
end


"""
    stimulate!(p::BalancedStimulus, param::BalancedParameter, time::Time, dt::Float32)

One step of the balanced input (equations in [`BalancedParameter`](@ref)).
"""
function stimulate!(p::BalancedStimulus, param::BalancedParameter, time::Time, dt::Float32)
    @unpack N, randcache_β, ge, gi = p

    ## Inhomogeneous Poisson process
    @unpack r0, β, τ, w, kIE, wIE, same_input = param
    @unpack noise, r = p
    R(x::Float32, v0::Float32 = 0.0f0) = x > 0.0f0 ? x : v0

    # Inhibitory spike
    my_rate = Distributions.Poisson{Float32}(r0 * kIE * dt)
    @fastmath @simd for n = 1:N
        gi[n] += w * rand(my_rate) * wIE
    end

    # Excitatory spikes: one Poisson draw per neuron and step
    cc = 1.0f0 - dt / τ
    rand!(randcache_β)
    if same_input
        # one rate process shared by all neurons (state stored at index 1)
        re = randcache_β[1] - 0.5f0
        noise[1] = (noise[1] - re) * cc + re
        Erate = R(r0 / 2 * R(noise[1] * β, 1.0f0) + r[1], 0.0f0)
        r[1] += (r0 - Erate) / 400ms * dt
        my_rate = Distributions.Poisson{Float32}(Erate * dt)
        @inbounds for i = 1:N
            ge[i] += w * rand(my_rate)
        end
    else
        @inbounds for i = 1:N
            re = randcache_β[i] - 0.5f0
            noise[i] = (noise[i] - re) * cc + re
            Erate = R(r0 / 2 * R(noise[i] * β, 1.0f0) + r[i], 0.0f0)
            r[i] += (r0 - Erate) / 400ms * dt
            ge[i] += w * rand(Distributions.Poisson{Float32}(Erate * dt))
        end
    end
end

export BalancedStimulus, stimulate!, BalancedParameter
