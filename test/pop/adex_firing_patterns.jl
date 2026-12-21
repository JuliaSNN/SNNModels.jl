# adex_firing_patterns.jl
#
# Behavioural test of the AdEx population: firing patterns of Table 6.1 in Gerstner, Kistler,
# Naud, Paninski, "Neuronal Dynamics", Chapter 6.2 (https://neuronaldynamics.epfl.ch/online/Ch6.S2.html),
# under a step current of 65 pA (25 pA for "delayed").
#
# Fixed settings of the book: u_rest = -70 mV, R = 500 MOhm, theta_rh = -50 mV, Delta_T = 2 mV.
# Per pattern: tau_m, a, tau_w, b, V_reset (Table 6.1). Implementation choices (not in the book):
#   - no absolute refractory period (tau_abs = 0), the book model has none;
#   - spike detection at 0 mV (library convention), forward Euler with dt = 0.125 ms, Float32;
#   - the current is switched on at t0 = 20 ms and off at t1 = 520 ms with a `perturbation!`
#     function, the run lasts 600 ms.
#
# Each pattern is tested on a property of the book's description, with the tolerance given in the
# comment of the assertion. Tolerances are about 2x the margin between the value observed with
# SNNModels 2.x and the threshold, so a change of the integrator will flag a regression but not
# float noise. The two patterns that this library does not reproduce with the table values
# ("irregular", "transient") are marked `@test_broken`, see the notes at their testsets.
#
# Also answers SpikingNeuralNetworks.jl issue #26 (behavioural test for AdEx).

using Test
using Statistics
using SNNModels
@load_units

# ── Helpers ──────────────────────────────────────────────────────────────────

const T_ON = 20.0       # ms, current switched on
const T_OFF = 520.0     # ms, current switched off
const T_RUN = 600.0     # ms, duration of the run

# Spike times (ms) of one AdEx neuron driven by a current step `I` (pA) between T_ON and T_OFF.
function adex_step_response(; τm, a, τw, b, Vr, I)
    param = AdExParameter(
        R = 0.5GΩ, Vt = -50mV, ΔT = 2mV, El = -70mV,
        τm = τm * ms, Vr = Vr * mV, a = a * nS, b = b * pA, τw = τw * ms,
    )
    E = AdEx(; N = 1, param, spike = PostSpike(τabs = 0ms))
    E.v .= -70mV                                   # start at rest, the default is random in [Vr, Vt]
    monitor!(E, [:fire], sr = 8kHz)
    model = compose(; E, silent = true)

    # `t` is the time since the start of this run; the run starts at model time 0
    step_current!(; P, C, S, t, dt, start_time) = (E.I .= (T_ON <= start_time + t < T_OFF) ? I * pA : 0pA)
    sim!(; model, duration = T_RUN * ms, perturbation! = step_current!)
    return Float64.(spiketimes(E)[1])
end

# Table 6.1 of the book: (τm ms, a nS, τw ms, b pA, V_reset mV, I pA)
const PATTERNS = (
    tonic = (τm = 20.0, a = 0.0, τw = 30.0, b = 60.0, Vr = -55.0, I = 65.0),
    adapting = (τm = 20.0, a = 0.0, τw = 100.0, b = 5.0, Vr = -55.0, I = 65.0),
    initial_burst = (τm = 5.0, a = 0.5, τw = 100.0, b = 7.0, Vr = -51.0, I = 65.0),
    bursting = (τm = 5.0, a = -0.5, τw = 100.0, b = 7.0, Vr = -46.0, I = 65.0),
    irregular = (τm = 9.9, a = -0.5, τw = 100.0, b = 7.0, Vr = -46.0, I = 65.0),
    transient = (τm = 10.0, a = 1.0, τw = 100.0, b = 10.0, Vr = -60.0, I = 65.0),
    delayed = (τm = 5.0, a = -1.0, τw = 100.0, b = 10.0, Vr = -60.0, I = 25.0),
)

# Run once per pattern (about 0.1 s each) and keep the spike times.
spikes = Dict(name => adex_step_response(; p...) for (name, p) in pairs(PATTERNS))

# Sizes (spike counts) of the bursts: spike trains split at every ISI longer than `gap` ms.
function burst_sizes(times, gap)
    sizes = Int[]
    n = 1
    for isi in diff(times)
        if isi > gap
            push!(sizes, n)
            n = 1
        else
            n += 1
        end
    end
    push!(sizes, n)
    return sizes
end

# ── Tests ────────────────────────────────────────────────────────────────────

@testset "AdEx firing patterns (Neuronal Dynamics, Table 6.1)" begin

    @testset "silent before the current and enough spikes" begin
        for (name, t) in spikes
            @test !isempty(t)
            @test all(>(T_ON), t)                  # no spike before the current is switched on
            @test all(<=(T_OFF + 5), t)            # none long after it is off (5 ms: last spike in flight)
        end
    end

    @testset "tonic: regular spiking, no adaptation" begin
        isi = diff(spikes[:tonic])
        @test length(isi) >= 7                     # observed 8 ISIs (period about 59 ms)
        # last ISI over first ISI: observed 1.10; tolerance 0.9 to 1.25 (nearly constant)
        @test 0.9 < isi[end] / isi[1] < 1.25
        # after the first ISI the train is periodic: spread under 2% (observed 0.4%)
        @test (maximum(isi[2:end]) - minimum(isi[2:end])) / minimum(isi[2:end]) < 0.02
    end

    @testset "adapting: ISIs lengthen" begin
        isi = diff(spikes[:adapting])
        @test length(isi) >= 15                    # observed 18
        # last ISI over first ISI: observed 1.8, tolerance > 1.5
        @test isi[end] / isi[1] > 1.5
        # monotone up to 0.5 ms of numerical slack (observed 28.6 -> 28.8 -> 28.6 at the plateau)
        @test all(diff(isi) .> -0.5)
    end

    @testset "initial burst: fast spikes at onset, then slow steady rate" begin
        isi = diff(spikes[:initial_burst])
        steady = isi[end]
        @test isapprox(isi[end-4], steady; rtol = 0.02)   # steady rate reached (observed spread under 1%)
        @test isi[1] < 0.25 * steady               # observed 0.08, tolerance 0.25
        # at least 3 ISIs shorter than half the steady ISI (observed 4: 3.0, 4.0, 6.1, 15 ms vs 36.9 ms)
        @test count(<(0.5 * steady), isi) >= 3
        @test spikes[:initial_burst][1] < T_ON + 15      # onset latency short (observed 6.8 ms)
    end

    @testset "bursting: alternating short and long ISIs" begin
        t = spikes[:bursting]
        isi = diff(t)
        # bimodal ISI: shortest under 5 ms, longest over 40 ms (observed 1.0 and 63.8 ms)
        @test minimum(isi) < 5.0
        @test maximum(isi) > 40.0
        # regular bursts after the first (first one is the initial burst, 8 spikes, longer):
        # 4 spikes per burst observed, tolerance 3 to 5, and the burst period is regular within 3 ms
        sizes = burst_sizes(t, 20.0)
        @test length(sizes) >= 6                   # observed 9 bursts
        @test all(s -> 3 <= s <= 5, sizes[2:end-1])
        onsets = t[[1; findall(>(20.0), isi) .+ 1]]
        periods = diff(onsets)[2:end]
        @test maximum(periods) - minimum(periods) < 3.0   # observed 0.2 ms
    end

    @testset "delayed: firing starts after a lag" begin
        t = spikes[:delayed]
        latency = t[1] - T_ON
        isi = diff(t)
        @test latency > 100.0                      # no spike in the first 100 ms (observed 148 ms)
        @test latency > 1.1 * median(isi)          # lag longer than the ISI of the steady rate (observed 1.28x)
        @test length(t) >= 3                       # then regular firing (observed 4 spikes, ISI about 116 ms)
    end

    # Not reproduced: with the Table 6.1 values this library gives regular bursts of 5 spikes
    # (ISIs 2.1, 2.5, 3.0, 4.4, 68.9 ms repeated), for dt = 0.125, 0.05 and 0.0125 ms. The book
    # says the irregular pattern exists only in a small region of parameter space; the table
    # values are rounded (tau_m = 9.9 ms) and the trajectory is sensitive to the integrator.
    @testset "irregular: aperiodic ISIs (not reproduced, see comment)" begin
        isi = diff(spikes[:irregular])
        # the last 15 ISIs repeat with period 5 within 2%: observed periodic; the book's pattern is not
        periodic = all(abs(isi[k] - isi[k-5]) < 0.02 * isi[k-5] for k in (length(isi)-9):length(isi))
        @test_broken !periodic
    end

    # Not reproduced: with 65 pA the book (Fig. 6.9A) shows a few spikes and then silence for
    # the strong step. Here the neuron fires at about 12 Hz until the end of the step (3 fast
    # spikes, then ISI 83 ms), and for 40 pA or less it does not fire at all.
    @testset "transient: spikes stop during the step (not reproduced, see comment)" begin
        t = spikes[:transient]
        @test t[1] < T_ON + 30                     # it starts firing at once (observed 13.5 ms)
        @test_broken isempty(filter(>(T_ON + 300), t))
    end
end

true
