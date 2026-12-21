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
# float noise. Two patterns are NOT reproduced with the exact values of Table 6.1 and are tested
# with values that differ from the book, see the notes at their testsets:
#   - "transient": the table row gives the pattern for a step of 52 to 56 pA, not 65 pA;
#   - "irregular": the table row gives periodic bursts; irregular (chaotic) firing is found for
#     u_r = -47.5 mV instead of -46 mV (and for a few other values near it).
# The search that found these values is `docs/src/tutorials/adex_parameter_space.jl` of
# SpikingNeuralNetworks.jl.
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

# Spike times (ms) of one AdEx neuron driven by a current step `I` (pA) between T_ON and `t_off`.
function adex_step_response(; τm, a, τw, b, Vr, I, t_off = T_OFF, duration = T_RUN)
    param = AdExParameter(
        R = 0.5GΩ, Vt = -50mV, ΔT = 2mV, El = -70mV,
        τm = τm * ms, Vr = Vr * mV, a = a * nS, b = b * pA, τw = τw * ms,
    )
    E = AdEx(; N = 1, param, spike = PostSpike(τabs = 0ms))
    E.v .= -70mV                                   # start at rest, the default is random in [Vr, Vt]
    monitor!(E, [:fire], sr = 8kHz)
    model = compose(; E, silent = true)

    # `t` is the time since the start of this run; the run starts at model time 0
    step_current!(; P, C, S, t, dt, start_time) = (E.I .= (T_ON <= start_time + t < t_off) ? I * pA : 0pA)
    sim!(; model, duration = duration * ms, perturbation! = step_current!)
    return Float64.(spiketimes(E)[1])
end

# Table 6.1 of the book: (τm ms, a nS, τw ms, b pA, V_reset mV, I pA)
const PATTERNS = (
    tonic = (τm = 20.0, a = 0.0, τw = 30.0, b = 60.0, Vr = -55.0, I = 65.0),
    adapting = (τm = 20.0, a = 0.0, τw = 100.0, b = 5.0, Vr = -55.0, I = 65.0),
    initial_burst = (τm = 5.0, a = 0.5, τw = 100.0, b = 7.0, Vr = -51.0, I = 65.0),
    bursting = (τm = 5.0, a = -0.5, τw = 100.0, b = 7.0, Vr = -46.0, I = 65.0),
    # the table row (u_r = -46 mV) gives periodic bursts of 5 spikes: kept as a reference for the irregular test
    irregular_table_row = (τm = 9.9, a = -0.5, τw = 100.0, b = 7.0, Vr = -46.0, I = 65.0),
    # Table 6.1 row with 54 pA instead of 65 pA: with 65 pA this row fires at 12 Hz until the end of the step
    transient = (τm = 10.0, a = 1.0, τw = 100.0, b = 10.0, Vr = -60.0, I = 54.0),
    # a = 1.7 nS instead of 1.0 nS, with the 65 pA of the table
    transient_65pA = (τm = 10.0, a = 1.7, τw = 100.0, b = 10.0, Vr = -60.0, I = 65.0),
    delayed = (τm = 5.0, a = -1.0, τw = 100.0, b = 10.0, Vr = -60.0, I = 25.0),
)

const BOOK_TRANSIENT_ROW = (τm = 10.0, a = 1.0, τw = 100.0, b = 10.0, Vr = -60.0, I = 65.0)

# Run once per pattern (about 0.1 s each) and keep the spike times.
spikes = Dict(name => adex_step_response(; p...) for (name, p) in pairs(PATTERNS))

# Irregular firing needs a long step (3 s) to judge the ISI statistics, and u_r = -47.5 mV (the book: -46 mV).
const IRREGULAR_PARAM = (τm = 9.9, a = -0.5, τw = 100.0, b = 7.0, Vr = -47.5, I = 65.0)
irregular_times = adex_step_response(; IRREGULAR_PARAM..., t_off = 3020.0, duration = 3100.0)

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

    # Table 6.1 gives periodic bursts of 5 spikes (ISIs 2.1, 2.5, 3.0, 4.4, 68.9 ms repeated, for dt = 0.125,
    # 0.05 and 0.0125 ms). The book says that the irregular pattern occupies a small patchy region
    # inside the bursting region: with the other values of the row (tau_m = 9.9 ms, 65 pA) it is found
    # for u_r = -47.5 mV and -47.0 mV, and not for -46 mV (the table) or -47.25 mV, -46.75 mV (periodic).
    # u_r = -47.5 mV is irregular for Float32 and Float64, dt = 0.125 to 0.005 ms, over 20 s; -47.0 mV
    # only for some of the integrators, so the first is used. Irregular here = more than 40 spikes,
    # CV > 0.3 and no cycle of the ISI sequence (largest autocorrelation at lags 1 to 30 below 0.8).
    @testset "irregular: aperiodic ISIs (u_r = -47.5 mV instead of -46 mV)" begin
        function isi_measures(times)
            isi = diff(filter(>(T_ON + 500), times))       # skip the first 500 ms of the step
            centred = isi .- mean(isi)
            acf(l) = sum(centred[1:(end-l)] .* centred[(1+l):end]) / sum(abs2, centred)
            return (n = length(isi) + 1, cv = std(isi) / mean(isi), acmax = maximum(acf.(1:30)),
                    ndistinct = length(unique(round.(isi, digits = 3))))
        end

        m = isi_measures(irregular_times)
        @test m.n >= 100                           # observed 155 spikes after 500 ms
        @test m.cv > 0.45                          # observed 0.57 (the threshold of "irregular" is 0.3)
        @test m.acmax < 0.6                        # observed 0.22: no cycle (a periodic train gives above 0.95)
        @test m.ndistinct > 50                     # observed 93 different ISIs (the table row has 6)

        # the table row (u_r = -46 mV, 500 ms step) for comparison: the last 10 ISIs repeat with period 5 within 2%
        isi = diff(spikes[:irregular_table_row])
        @test all(abs(isi[k] - isi[k-5]) < 0.02 * isi[k-5] for k in (length(isi)-9):length(isi))
    end

    # Table 6.1 gives 65 pA for Fig. 6.9A, but with this library the row (a = 1.0 nS) fires at 12 Hz until
    # the end of a 65 pA step. It is transient (2 spikes, then silence) for steps of 52 to 56 pA, for
    # Float32 and Float64 and dt = 0.125 to 0.005 ms; for 40 pA or less it does not fire, for 57 pA or more
    # it fires until the end of the step. With a = 1.7 nS (other values of the row unchanged) the 65 pA
    # step gives 3 spikes and then silence (the window is 56.5 to 70 pA).
    @testset "transient: spikes stop during the step (54 pA, or a = 1.7 nS with 65 pA)" begin
        for name in (:transient, :transient_65pA)
            t = spikes[name]
            @test count(<=(T_ON + 100), t) >= 2                 # at least 2 spikes in the first 100 ms (observed 2 and 3)
            @test isempty(filter(>(T_ON + 200), t))             # none in the last 300 ms of the 500 ms step
            @test length(t) <= 5                                # a few resets only
        end
        # with the table current and a = 1.0 nS the neuron keeps firing: the deviation from the book is the current
        @test_broken isempty(filter(>(T_ON + 200), adex_step_response(; BOOK_TRANSIENT_ROW...)))
    end
end
