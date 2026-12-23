#=
Slow reference of the plasticity rules with transmission delays, and the protocol that drives a synapse and its reference with the same spikes.

Purpose   Definition of the arrival semantics: with the delay `d` a synapse behaves as the undelayed rule with the presynaptic spike train shifted by
          `d` steps. The reference follows every synapse alone, with its own shifted train, traces and short-term state, in plain `Float64` loops. The
          equations are those of the docstrings of the rules; no kernel of the package is called.

Inputs    a `Protocol` (spikes of both populations, postsynaptic potential, time step), initial weights, a delay in steps for each pair, the rules.
Outputs   `reference_run` (weights, efficacies, input of each step), `drive!` (the same quantities from the package), `largest_errors`,
          `test_protocol`, `make_synapse`, `LONG_TERM_RULES`, `SHORT_TERM_RULES`.
=#
using Test, Random, SNNModels
@load_units
const ASM = SNNModels

# ---- protocol: what the two populations do -------------------------------------------------------------------------------------------

"""
    Protocol(pre, post, V, dt)

Spikes of the presynaptic (`pre[j, n]`) and postsynaptic (`post[i, n]`) neurons and postsynaptic potential `V[i, n]` in step `n` of `dt` ms.
"""
struct Protocol
    pre::BitMatrix
    post::BitMatrix
    V::Matrix{Float64}
    dt::Float64
end

nsteps(p::Protocol) = size(p.pre, 2)

const NPRE, NPOST = 6, 5

"""
    test_protocol(dt; steps, delay, seed, npost)

Trains that contain the difficult cases for a longest delay of `delay` steps: presynaptic bursts with one step between the spikes, a neuron that fires in
every step for longer than twice the delay, a neuron silent for a long time, and a postsynaptic neuron that fires one step before, at, and one step after
the arrival of spikes of the first presynaptic neuron.
"""
function test_protocol(dt; steps = 700, delay = 40, seed = 1, npost = NPOST)
    rng = MersenneTwister(seed)
    pre, post = rand(rng, NPRE, steps) .< 0.03, rand(rng, npost, steps) .< 0.04

    pre[2, 50:(50+2delay+15)] .= true                        # every step, for longer than any spike is in flight
    for first in (120, 300, 420), k in 0:4                   # bursts of five spikes, one step apart
        pre[3, first+k] = true
    end
    pre[4, 1:(steps-delay-60)] .= false                      # silent for most of the run

    post[1, :] .= false
    for (k, n) in enumerate(findall(pre[1, :]))              # -1, 0, +1 steps from the arrival
        arrival = n + delay + mod(k, 3) - 1
        1 <= arrival <= steps && (post[1, arrival] = true)
    end

    # potential that crosses the thresholds of the voltage rules, slowly enough to pass their filters
    V = [-62 + 14 * sin(2π * (n * dt / 30 + i / npost)) + 3 * randn(rng) for i in 1:npost, n in 1:steps]
    return Protocol(pre, post, V, dt)
end

"""
    shifted(p::Protocol, d)

The protocol whose presynaptic spikes occur `d` steps later.
"""
function shifted(p::Protocol, d::Integer)
    pre = falses(size(p.pre))
    pre[:, (d+1):end] .= p.pre[:, 1:(end-d)]
    return Protocol(pre, p.post, p.V, p.dt)
end

# ---- rules ---------------------------------------------------------------------------------------------------------------------------
# Every rule of the library, with amplitudes that change the weights by a good part of their range without holding them at a bound. `rule(FT)`.

const WMIN, WMAX = 0.0, 10.0
const BOUNDS = (; Wmin = WMIN, Wmax = WMAX)
const VOLTAGE_RULE = (; A_LTD = 2e-2, A_LTP = 4e-3, θ_LTD = -70.0, θ_LTP = -55.0, BOUNDS...)

const LONG_TERM_RULES = [
    "STDPGerstner" => FT -> STDPGerstner(; FT, A_pre = 0.2, A_post = -0.15, τpre = 17.0, τpost = 30.0, BOUNDS...),
    "STDPConfavreux2025" => FT -> STDPConfavreux2025(; FT, η = 0.1, α = -0.3, β = 0.2, κ = -1.0, γ = 1.2, τpre = 17.0, τpost = 30.0, BOUNDS...),
    "STDPWeightDependent" => FT -> STDPWeightDependent(; FT, η = 0.02, α = 1.05, μ_plus = 0.4, μ_minus = 0.7, τpre = 17.0, τpost = 30.0, BOUNDS...),
    "STDPAntiSymmetric" => FT -> STDPAntiSymmetric(; FT, A_x = 5.0, A_y = 4.0, τ_x = 20.0, τ_y = 30.0, αpre = 0.02, αpost = -0.03, BOUNDS...),
    "STDPSymmetric" => FT -> STDPSymmetric(; FT, A_x = 8.0, A_y = 9.0, τ_x = 20.0, τ_y = 60.0, αpre = 0.02, αpost = -0.03, BOUNDS...),
    "STDPTriplet" => FT -> STDPTriplet(; FT, A2_plus = 0.05, A3_plus = 0.08, A2_minus = 0.05, A3_minus = 0.03, BOUNDS...),
    "STDPTriplet, nearest" => FT -> STDPTriplet(; FT, A2_plus = 0.1, A3_plus = 0.08, A2_minus = 0.09, A3_minus = 0.05, nearest = true, BOUNDS...),
    "STDPMexicanHat" => FT -> STDPMexicanHat(; FT, A = 0.2, τ = 20.0, BOUNDS...),
    "iSTDPRate" => FT -> iSTDPRate(; FT, η = 0.1, r = 20e-3, τy = 25.0, BOUNDS...),
    "iSTDPPotential" => FT -> iSTDPPotential(; FT, η = 0.02, v0 = -62.0, τy = 25.0, BOUNDS...),
    "vSTDPParameter" => FT -> vSTDPParameter(; FT, VOLTAGE_RULE...),
    "vSTDPDenseParameter" => FT -> vSTDPDenseParameter(; FT, VOLTAGE_RULE...),
]

const SHORT_TERM_RULES = [
    "MarkramSTPParameterEvent" => FT -> MarkramSTPParameterEvent(; FT, τD = 40.0, τF = 90.0, U = 0.3),
    "MarkramSTPParameterTimestep" => FT -> MarkramSTPParameterTimestep(; FT, τD = 40.0, τF = 90.0, U = 0.3),
    "MarkramSTPParameterHet" => FT -> MarkramSTPParameterHet(; VFT = Vector{FT}, τD = collect(range(30.0, 60.0; length = NPRE)),
                                                             τF = collect(range(70.0, 110.0; length = NPRE)), U = collect(range(0.2, 0.6; length = NPRE))),
]

no_rule(FT) = NoLTP()
no_short_term_rule(FT) = NoSTP()

# ---- reference, long-term rules ------------------------------------------------------------------------------------------------------

"""
    SynapseTraces

State of a long-term rule at one synapse: `x`, `x2` traces of the arriving presynaptic spikes; `y`, `y2` traces of the postsynaptic spikes, or filters of the
postsynaptic potential.
"""
mutable struct SynapseTraces
    x::Float64
    x2::Float64
    y::Float64
    y2::Float64
end

initial_traces(rule, V) = SynapseTraces(0, 0, 0, 0)
initial_traces(::iSTDPPotential, V) = SynapseTraces(0, 0, V, 0)                               # the filter starts at the potential
initial_traces(::Union{vSTDPParameter,vSTDPDenseParameter}, V) = SynapseTraces(0, 0, V, V)

field(rule, name) = Float64(getfield(rule, name))
bounded(w, rule) = clamp(w, field(rule, :Wmin), field(rule, :Wmax))
positive(z) = max(z, 0.0)

# Weight after one step. `arrives`, `fires`: a presynaptic spike arrives at, or the postsynaptic neuron fires in, this step.

# pair rules with exact decay: both passes read the traces before the spikes of the step
function pair_step(rule, s, w, arrives, fires, dt, at_arrival, at_firing)
    arrives && (w = bounded(w + at_arrival(w, s.y), rule))
    fires && (w = bounded(w + at_firing(w, s.x), rule))
    s.x = (s.x + arrives) * exp(-dt / field(rule, :τpre))
    s.y = (s.y + fires) * exp(-dt / field(rule, :τpost))
    return w
end

ref_step!(r::STDPGerstner, s, w, arrives, fires, V, dt) =
    pair_step(r, s, w, arrives, fires, dt, (w, y) -> field(r, :A_post) * y, (w, x) -> field(r, :A_pre) * x)

ref_step!(r::STDPConfavreux2025, s, w, arrives, fires, V, dt) =
    pair_step(r, s, w, arrives, fires, dt, (w, y) -> field(r, :η) * (field(r, :κ) * y + field(r, :α)),
              (w, x) -> field(r, :η) * (field(r, :γ) * x + field(r, :β)))

function ref_step!(r::STDPWeightDependent, s, w, arrives, fires, V, dt)
    range = field(r, :Wmax) - field(r, :Wmin)
    depression(w, y) = -field(r, :η) * field(r, :α) * range^(1 - field(r, :μ_minus)) * positive(w - field(r, :Wmin))^field(r, :μ_minus) * y
    potentiation(w, x) = field(r, :η) * range^(1 - field(r, :μ_plus)) * positive(field(r, :Wmax) - w)^field(r, :μ_plus) * x
    return pair_step(r, s, w, arrives, fires, dt, depression, potentiation)
end

function ref_step!(r::STDPTriplet, s, w, arrives, fires, V, dt)
    arrives && (w = bounded(w - s.y * (field(r, :A2_minus) + field(r, :A3_minus) * s.x2), r))
    fires && (w = bounded(w + s.x * (field(r, :A2_plus) + field(r, :A3_plus) * s.y2), r))
    after(trace, spike) = !spike ? trace : r.nearest ? 1.0 : trace + 1
    s.x, s.x2 = after(s.x, arrives) * exp(-dt / field(r, :τ_plus)), after(s.x2, arrives) * exp(-dt / field(r, :τ_x))
    s.y, s.y2 = after(s.y, fires) * exp(-dt / field(r, :τ_minus)), after(s.y2, fires) * exp(-dt / field(r, :τ_y))
    return w
end

# rules of Festa et al.: clamped after both passes; the traces decay first (forward Euler), then the spikes of the step are added
function structured_step(r, s, w, arrives, fires, dt, at_arrival, at_firing)
    arrives && (w += at_arrival)
    fires && (w += at_firing)
    (arrives || fires) && (w = bounded(w, r))
    fx, fy = 1 - dt / field(r, :τ_x), 1 - dt / field(r, :τ_y)
    s.x, s.x2 = s.x * fx + arrives, s.x2 * fy + arrives
    s.y, s.y2 = s.y * fx + fires, s.y2 * fy + fires
    return w
end

function ref_step!(r::STDPAntiSymmetric, s, w, arrives, fires, V, dt)
    at_arrival = field(r, :αpre) - field(r, :A_y) / field(r, :τ_y) * s.y2
    at_firing = field(r, :αpost) + field(r, :A_x) / field(r, :τ_x) * s.x
    return structured_step(r, s, w, arrives, fires, dt, at_arrival, at_firing)
end

function ref_step!(r::STDPSymmetric, s, w, arrives, fires, V, dt)
    kernel(narrow, wide) = field(r, :A_x) / 2field(r, :τ_x) * narrow - field(r, :A_y) / 2field(r, :τ_y) * wide
    return structured_step(r, s, w, arrives, fires, dt, field(r, :αpre) + kernel(s.y, s.y2), field(r, :αpost) + kernel(s.x, s.x2))
end

# the spikes of the step are in the traces that both passes read
function ref_step!(r::STDPMexicanHat, s, w, arrives, fires, V, dt)
    f = 1 - dt / field(r, :τ)
    s.x, s.y = s.x * f + arrives, s.y * f + fires
    change = 0.0
    if s.x * s.y > 0
        z = log(s.x / s.y)^2
        change = field(r, :A) * (1 - z) * exp(-z / sqrt(2))
    end
    arrives && (w += change)
    fires && (w += change)
    return arrives || fires ? bounded(w, r) : w
end

# inhibitory rules: an arrival reads the postsynaptic trace of the last step, a postsynaptic spike the presynaptic trace of this step
function ref_step!(r::iSTDPRate, s, w, arrives, fires, V, dt)
    f = 1 - dt / field(r, :τy)
    arrives && (w = bounded(w + field(r, :η) * (s.y - 2 * field(r, :r) * field(r, :τy)), r))
    s.x, s.y = s.x * f + arrives, s.y * f + fires
    fires && (w = bounded(w + field(r, :η) * s.x, r))
    return w
end

function ref_step!(r::iSTDPPotential, s, w, arrives, fires, V, dt)
    s.x = s.x * (1 - dt / field(r, :τy)) + arrives
    arrives && (w = bounded(w + field(r, :η) * (s.y - field(r, :v0)), r))
    s.y += dt * (V - s.y) / field(r, :τy)
    fires && (w = bounded(w + field(r, :η) * s.x, r))
    return w
end

# voltage rule: depression at an arrival, potentiation in every step
function ref_step!(r::Union{vSTDPParameter,vSTDPDenseParameter}, s, w, arrives, fires, V, dt)
    s.x += (-dt * s.x + arrives) / field(r, :τx)
    s.y += dt * (V - s.y) / field(r, :τu)
    s.y2 += dt * (V - s.y2) / field(r, :τv)
    arrives && (w = max(w - field(r, :A_LTD) * positive(s.y - field(r, :θ_LTD)), field(r, :Wmin)))
    w += dt * field(r, :A_LTP) * s.x * positive(s.y2 - field(r, :θ_LTD)) * positive(V - field(r, :θ_LTP))
    return min(w, field(r, :Wmax))
end

ref_step!(::NoLTP, s, w, arrives, fires, V, dt) = w

# ---- reference, short-term rules -----------------------------------------------------------------------------------------------------

"""
    Terminal

Short-term state of one synapse: utilisation `u`, resources `x`, efficacy `ρ` of the last spike that arrived.
"""
mutable struct Terminal
    u::Float64
    x::Float64
    ρ::Float64
end

at(parameter::Real, j) = Float64(parameter)
at(parameter::AbstractVector, j) = Float64(parameter[j])

initial_terminal(::NoSTP, j) = Terminal(0, 1, 1)
initial_terminal(rule, j) = Terminal(at(rule.U, j), 1, 1)

# jumps at an arrival (Mongillo, Barak & Tsodyks 2008), before the delivery
arrive!(::NoSTP, t, j) = nothing
function arrive!(rule, t, j)
    t.u += at(rule.U, j) * (1 - t.u)
    t.ρ = t.u * t.x
    t.x -= t.ρ
    return nothing
end

# relaxation over one step: exact for the event-driven rules, forward Euler for the clock-driven one
relax!(::NoSTP, t, j, dt) = nothing
function relax!(rule, t, j, dt)
    U, fu, fx = at(rule.U, j), exp(-dt / at(rule.τF, j)), exp(-dt / at(rule.τD, j))
    t.u, t.x = U - (U - t.u) * fu, 1 - (1 - t.x) * fx
    return nothing
end
function relax!(rule::MarkramSTPParameterTimestep, t, j, dt)
    t.u += dt * (rule.U - t.u) / rule.τF
    t.x += dt * (1 - t.x) / rule.τD
    return nothing
end

# ---- reference run -------------------------------------------------------------------------------------------------------------------

"""
    reference_run(p::Protocol, W0, delays, ltp, stp) -> (; W, ρ, g)

Weights and efficacies at the end and input `g[i, n]` of every step, one synapse at a time. `delays[i, j]`: delay of the pair in steps. In a step: the efficacy
of the arriving spike, its delivery with the weight at arrival, the long-term rule.
"""
function reference_run(p::Protocol, W0::Matrix, delays::Matrix{Int}, ltp, stp)
    W, ρ, g = Matrix{Float64}(W0), ones(size(W0)), zeros(size(W0, 1), nsteps(p))
    for j in axes(W, 2), i in axes(W, 1)
        traces, terminal, w = initial_traces(ltp, p.V[i, 1]), initial_terminal(stp, j), W[i, j]
        for n in 1:nsteps(p)
            emission = n - delays[i, j]
            arrives = emission >= 1 && p.pre[j, emission]
            if arrives
                arrive!(stp, terminal, j)
                g[i, n] += w * terminal.ρ
            end
            w = ref_step!(ltp, traces, w, arrives, p.post[i, n], p.V[i, n], p.dt)
            relax!(stp, terminal, j, p.dt)
        end
        W[i, j], ρ[i, j] = w, terminal.ρ
    end
    return (; W, ρ, g)
end

# ---- the package on the same protocol ------------------------------------------------------------------------------------------------

initial_weights(; seed = 3, npost = NPOST) = 2 .+ 6 .* rand(MersenneTwister(seed), npost, NPRE)

"""
    make_synapse(FT, W0, delays, dt; ltp, stp)

All-to-all synapse in the precision `FT`. `delays`: `nothing` (no delay parameter), steps common to all pairs, or a matrix of steps, one per pair.
"""
function make_synapse(FT, W0, delays, dt; ltp = no_rule, stp = no_short_term_rule)
    npost = size(W0, 1)
    pre, post = Identity(N = NPRE), Identity(N = npost, VFT = Vector{FT})
    kw = (; conn = Matrix{FT}(W0), LTPParam = ltp(FT), STPParam = stp(FT))
    if delays isa AbstractMatrix
        c = SpikingSynapse(pre, post, :g; kw..., delay_dist = ASM.Dirac(0.0))
        c.param.delaytime = FT.(vec(delays) .* dt)             # the weights are all non-zero: CSC order is column by column
    else
        delay_dist = delays === nothing ? nothing : ASM.Dirac(delays * dt)
        c = SpikingSynapse(pre, post, :g; kw..., delay_dist)
    end
    c.v_post = zeros(FT, npost)                                 # written by `drive!`
    return c
end

"""
    drive!(c, p::Protocol; steps, plastic = n -> true, clock = Time()) -> g

Run `c` through the steps of the protocol in the order of `train!` (`sim!` in the steps where `plastic(n)` is false). Returns the input of every step.
"""
function drive!(c, p::Protocol; steps = 1:nsteps(p), plastic = n -> true, clock = Time())
    FT = eltype(c.W)
    dt, g = FT(p.dt), zeros(FT, length(c.g), length(steps))
    for (k, n) in enumerate(steps)
        c.fireJ .= view(p.pre, :, n)
        c.fireI .= view(p.post, :, n)
        c.v_post .= view(p.V, :, n)
        update_time!(clock, Float32(p.dt))
        fill!(c.g, 0)
        ASM.prepare_spikes!(c)
        plastic(n) && update_traces!(c, c.param, dt, clock)
        ASM.forward!(c, c.param, dt, clock)
        plastic(n) && plasticity!(c, c.param, dt, clock)
        ASM.release_spikes!(c)
        g[:, k] .= c.g
    end
    return g
end

# Targets of the threaded runs: a chunk has at least 128 neurons, so a smaller population is always serial.
const NPOST_THREADED = 300

"""
    with_threaded_kernels(f)

Call `f()` with the kernels of every step split in chunks of 128 targets, however few the spikes. Check `c.chunkptr.builds > 0` afterwards: only then have
the threaded kernels been used.
"""
function with_threaded_kernels(f)
    minimum_operations = ASM.SYN_MIN_OPS[]
    ASM.SYN_MIN_OPS[] = 0
    set_neurons_per_thread!(128)
    try
        return f()
    finally
        set_neurons_per_thread!(0)
        ASM.SYN_MIN_OPS[] = minimum_operations
    end
end

# values at the end of a run, as matrices (post, pre)
as_matrix(x) = reshape(copy(x), :, NPRE)
final_weights(c) = as_matrix(plasticity_value(c, :W))
final_efficacies(c) = as_matrix(ASM.efficacy(c))

# largest differences from the reference: weights in units of their range, efficacies, inputs in units of the largest one
function largest_errors(c, g, reference)
    largest(a, b) = maximum(abs.(Float64.(a) .- b))
    return (; W = largest(final_weights(c), reference.W) / (WMAX - WMIN), ρ = largest(final_efficacies(c), reference.ρ),
            g = largest(g, reference.g) / maximum(abs, reference.g))
end

# The rules as they are stored by the synapse: in its precision, so that a Float32 parameter is the same number in the reference.
run_reference(c, p, W0, delays::Integer) = run_reference(c, p, W0, fill(Int(delays), NPOST, NPRE))
run_reference(c, p, W0, delays::Matrix{Int}) = reference_run(p, eltype(c.W).(W0), delays, c.LTPParam, c.STPParam)
