# One transmission delay per pair: intervals between spikes after a change of the time step, and rules that are switched off and on again.
using SNNModels
using Test
@load_units

const _PI = SNNModels

# ── Intervals ─────────────────────────────────────────────────────────────────

# efficacy of the last of the spikes at the times `times` (ms), exact solution of the equations of Mongillo, Barak & Tsodyks (2008)
function _exact_efficacy(U, τF, τD, times)
    u, x, last, ρ = U, 1.0, times[1], 0.0
    for t in times
        u = U + (u - U) * exp(-(t - last) / τF)
        x = 1 + (x - 1) * exp(-(t - last) / τD)
        u += U * (1 - u)
        ρ = u * x
        x -= u * x
        last = t
    end
    return ρ
end

# `phases`: (dt, number of steps, steps with a spike); returns the efficacy of the last spike and the times of all spikes
function _efficacy_with_steps(phases, FT; delays = [0.0, 1.0])
    pre, post = Identity(N = 1, VFT = Vector{FT}), Identity(N = 2, VFT = Vector{FT})
    syn = SpikingSynapse(pre, post, :g; conn = ones(2, 1), delay_dist = _PI.Dirac(0.0), STPParam = MarkramSTPParameterEvent(; FT, U = 0.5, τF = 1.0, τD = 3.0))
    set_delays!(syn, delays)
    T, times, input = Time{FT}(), Float64[], 0.0
    for (dt, nsteps, spikes) in phases, n in 1:nsteps
        pre.g[1], post.g[1] = n in spikes, 0
        train!([pre, post], [syn], _PI.AbstractStimulus[], FT(dt), T)
        n in spikes && (push!(times, get_time(T)); input = Float64(post.g[1]))
    end
    return input, times
end

@testset "short-term rule: the interval is the elapsed time, also after a change of dt ($FT)" for FT in (Float32, Float64)
    for phases in (((0.125, 4, 1), (1.0, 1, 1)), ((0.1, 7, 3), (0.25, 5, [2, 4])), ((0.05, 13, 2), (0.3, 4, 3)), ((1.0, 3, 1), (0.01, 77, 77)), ((0.1, 50, [1, 20, 50]),))
        efficacy, times = _efficacy_with_steps(phases, FT)
        @test efficacy ≈ _exact_efficacy(0.5, 1.0, 3.0, times) rtol = (FT == Float32 ? 5e-6 : 5e-6)
    end
    # one time step: exact to the precision of the state
    efficacy, times = _efficacy_with_steps(((0.1, 50, [1, 20, 50]),), Float64)
    @test efficacy ≈ _exact_efficacy(0.5, 1.0, 3.0, times) rtol = 1e-12
end

@testset "equal intervals give equal bits after a shift of both times" begin
    # times k dt1 and k dt1 + m dt2 as the clock gives them, and the same later by a delay and at large times
    for (dt1, dt2) in ((0.1, 0.1), (0.1, 0.25), (0.05, 0.3), (0.125, 0.01), (0.02, 0.005)), m in (1, 3, 7, 1001, 65537)
        interval = m * dt2
        reference = _PI._rounded_interval(interval, 0.0, Float32(dt2))
        @test abs(reference - interval) <= 2.0^-20
        for t0 in (3, 17, 12345, 9_999_999) .* dt1, delay in (0.0, 0.1, 0.7, 3.3, 150.05)
            @test _PI._rounded_interval(t0 + interval + delay, t0 + delay, Float32(dt2)) === reference
        end
        # an interval that is not a whole number of steps of the present dt
        reference = _PI._rounded_interval(interval + dt1, 0.0, Float32(dt2))
        @test abs(reference - (interval + dt1)) <= 2.0^-20
        @test all(t0 -> _PI._rounded_interval((t0 + interval) + dt1, t0, Float32(dt2)) === reference, (3, 17, 12345, 9_999_999) .* dt1)
    end
    @test _PI._rounded_interval(5.0, -Inf, 0.1f0) == Inf && _PI._rounded_interval(1.0, 2.0, 0.1f0) == 0
end

# ── Pause of a rule ───────────────────────────────────────────────────────────

# weights after every step of the synapses from one presynaptic neuron to `length(steps)` targets with the delays `steps` (in time steps)
function _pause_with_delays(rule, steps, common; nsteps = 300, off = 60:200)
    pre, post = Identity(N = 1), Identity(N = length(steps))
    syn = SpikingSynapse(pre, post, :g; conn = ones(length(steps), 1), LTPParam = rule, delay_dist = _PI.Dirac(0.125 * steps[1]))
    common || set_delays!(syn, 0.125 .* steps)
    syn.v_post = zeros(Float32, length(steps))
    T, weights = Time(), zeros(Float32, length(steps), nsteps)
    for n in 1:nsteps
        pre.g[1] = n in (3, 9, 30, 55, 80, 120, 197, 220, 260)
        post.g .= n in (5, 14, 40, 70, 150, 230, 268)
        syn.v_post .= -60 + 20 * sin(n / 9)
        n == first(off) && set_LTP!(syn, false)
        n == last(off) + 1 && set_LTP!(syn, true)
        train!([pre, post], [syn], _PI.AbstractStimulus[], 0.125f0, T)
        weights[:, n] .= plasticity_value(syn, :W)
    end
    return weights
end

@testset "rule switched off, one delay per pair: $(nameof(typeof(rule)))" for rule in (STDPGerstner(A_pre = 0.1, A_post = -0.05), STDPMexicanHat(A = 0.1),
        STDPTriplet(A2_plus = 0.1, A3_plus = 0.2, A2_minus = 0.05, A3_minus = 0.1), STDPSymmetric(A_x = 5.0, A_y = 30.0), iSTDPRate(η = 0.1), iSTDPPotential(η = 0.001),
        vSTDPParameter(A_LTD = 1e-3, A_LTP = 1e-3, θ_LTP = -55.0), vSTDPDenseParameter(A_LTD = 1e-3, A_LTP = 1e-3, θ_LTP = -55.0))
    steps = [2, 11]
    pair = _pause_with_delays(rule, steps, false)
    for (k, d) in enumerate(steps)
        @test pair[k, :] ≈ vec(_pause_with_delays(rule, [d], true)) rtol = 1e-5
    end
    @test all(pair[:, 60] .== pair[:, 200]) && pair[:, 59] != ones(Float32, 2) && all(pair[:, 300] .!= pair[:, 200])
end
