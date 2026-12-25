using SNNModels
using Test
using SparseArrays
using Random
@load_units

# Build a small driven IF network and run it once for all tests.
function _spike_model()
    pop   = IF(N = 20, param = IFParameter(El = -49mV))
    model = compose(pop = pop, silent = true)
    monitor!(pop, [:fire])
    sim!(model, 500ms)
    return model, pop
end

const _SPIKE_MODEL, _SPIKE_POP = _spike_model()

@testset "Spike analysis" begin

    @testset "spiketimes — returns Spiketimes of length N" begin
        st = spiketimes(_SPIKE_POP)
        @test st isa Spiketimes
        @test length(st) == _SPIKE_POP.N
        # with constant drive some neurons must have spiked
        @test any(!isempty, st)
    end

    @testset "spiketimes — interval kwarg" begin
        st_full = spiketimes(_SPIKE_POP)
        st_half = spiketimes(_SPIKE_POP; interval = (0, 250))
        # all spikes in the half interval must be ≤ 250ms
        for n in eachindex(st_half)
            @test all(st_half[n] .<= 250)
        end
        # full interval has at least as many spikes
        n_full = sum(length, st_full)
        n_half = sum(length, st_half)
        @test n_full >= n_half
    end

    @testset "spikes_in_interval — filters by window" begin
        st = spiketimes(_SPIKE_POP)
        win = [100.0f0, 300.0f0]
        si  = spikes_in_interval(st, win)
        for n in eachindex(si)
            @test all(100 .< si[n] .<= 300)
        end
    end

    @testset "firing_rate — returns interpolant + range" begin
        st = spiketimes(_SPIKE_POP)
        fr, r = firing_rate(st; interval = 0:1ms:500ms)
        @test r ≈ 0:1ms:500ms
        @test all(isfinite, fr(1:_SPIKE_POP.N, r))
    end

    @testset "firing_rate — time_average" begin
        st = spiketimes(_SPIKE_POP)
        fr_avg, r = firing_rate(st; interval = 0:1ms:500ms, time_average = true)
        @test length(fr_avg) == _SPIKE_POP.N
        @test all(fr_avg .>= 0)
    end

    @testset "firing_rate — pop_average" begin
        st = spiketimes(_SPIKE_POP)
        fr, r = firing_rate(st; interval = 0:1ms:500ms, pop_average = true)
        # pop_average=true: mean(rates, dims=1)[1,:] → returns a plain Vector, not callable
        @test fr isa Vector
        @test length(fr) == length(r)
        @test all(isfinite, fr)
    end

    @testset "bin_spiketimes — returns sparse + range" begin
        st = spiketimes(_SPIKE_POP)
        n1 = findfirst(!isempty, st)
        if !isnothing(n1)
            sp, r = bin_spiketimes(st[n1]; interval = 0:10ms:500ms)
            @test sp isa SparseVector
            @test length(sp) == length(0:10ms:500ms)
        end
    end

    @testset "bin_spiketimes — do_sparse=false" begin
        st = spiketimes(_SPIKE_POP)
        n1 = findfirst(!isempty, st)
        if !isnothing(n1)
            sp, r = bin_spiketimes(st[n1]; interval = 0:10ms:500ms, do_sparse = false)
            @test sp isa Vector
        end
    end

    @testset "gaussian_smooth — same length, finite values" begin
        xs = collect(0.0:1.0:100.0)
        x  = randn(Float32, length(xs))
        σ  = 3.0
        y  = gaussian_smooth(xs, x, σ)
        @test length(y) == length(x)
        @test all(isfinite, y)
    end

    @testset "Bug 3 — gaussian_smooth kernel units: offsets must be converted to xs' physical units before use" begin
        # step_x != 1 is required to catch this: with step_x == 1, sample-index
        # offsets and physical-distance offsets are numerically identical, so
        # the bug (comparing raw sample-index offsets directly against sigma,
        # a value in xs' units) is invisible — exactly why the test above,
        # written with step_x=1, never caught it.
        xs   = collect(0.0:20.0:2000.0)   # step_x = 20, e.g. ms bins at 50 Hz
        x    = zeros(length(xs))
        x[51] = 1.0                        # isolated impulse
        σ    = 30.0                        # 1.5 samples, physical units matching xs
        y    = gaussian_smooth(xs, x, σ; skewed = :left)
        # A properly-scaled causal Gaussian (sigma = 1.5 samples) puts most of
        # its weight on the impulse itself and decays away within a few
        # samples; the pre-fix bug produced a near-uniform (boxcar) kernel
        # instead, which keeps neighbouring samples close to the peak's
        # weight far longer than a real Gaussian would.
        @test y[51] > 0.2                  # substantial weight on the impulse itself
        @test y[46] < 0.05 * y[51]          # 5 samples back (~3.3σ): should have decayed away
    end

    @testset "ISI_CV2 — Spiketimes input" begin
        st  = spiketimes(_SPIKE_POP)
        cv2 = ISI_CV2(st)
        @test length(cv2) == _SPIKE_POP.N
        @test all(x -> x >= 0, cv2)
        # for neurons with < 3 spikes, CV2 is 0 by convention
        for (cv, sp) in zip(cv2, st)
            length(sp) < 3 && @test cv == 0
        end
    end

    @testset "ISI_CV2 — population dispatch" begin
        cv2 = ISI_CV2(_SPIKE_POP)
        @test length(cv2) == _SPIKE_POP.N
        @test all(x -> x >= 0, cv2)
    end

    # Synthetic spiketimes: evenly spaced spikes at known rate.
    # firing_rate convolution should recover a value close to the true rate.
    @testset "firing_rate — synthetic 10 Hz neuron (interpolated)" begin
        rate_hz  = 10.0f0   # Hz = spikes/second
        duration = 1000.0f0 # ms
        # Evenly spaced spikes every 100ms
        st = Spiketimes([collect(100.0f0:100.0f0:900.0f0)])
        fr, r = firing_rate(st; interval = 0f0:1f0:duration, τ = 50ms)
        # evaluate at the middle of the train where rate should be stable
        mid_rate = fr(1, 500f0)
        @test mid_rate > 0
        @test isfinite(mid_rate)
    end

    @testset "firing_rate — all-silent spiketimes, shape check" begin
        st = Spiketimes([Float32[], Float32[], Float32[]])
        fr, r = firing_rate(st; interval = 0f0:1f0:200f0)
        mat = fr(1:3, r)
        @test size(mat) == (3, length(r))
        @test all(mat .== 0)
    end

    @testset "firing_rate — population dispatch returns same shape" begin
        st = spiketimes(_SPIKE_POP)
        fr1, r1 = firing_rate(st; interval = 0:1ms:500ms)
        fr2, r2 = firing_rate(_SPIKE_POP; interval = 0:1ms:500ms)
        @test r1 ≈ r2
        @test fr1(1:_SPIKE_POP.N, r1) ≈ fr2(1:_SPIKE_POP.N, r2)
    end

    @testset "firing_rate — non-interpolated returns Matrix" begin
        st = spiketimes(_SPIKE_POP)
        fr, r = firing_rate(st; interval = 0:1ms:500ms, interpolate = false)
        @test fr isa Matrix
        @test size(fr) == (_SPIKE_POP.N, length(r))
        @test all(isfinite, fr)
    end

    # ── Fix regression tests ──────────────────────────────────────────────────

    @testset "Fix 3 — _spiketimes_coo binary search: interval boundaries exact" begin
        # All spikes exactly on boundary must respect strict (lo, hi) semantics.
        st_full = spiketimes(_SPIKE_POP)
        # interval with strict bounds: t > lo and t < hi
        lo, hi = 100f0, 400f0
        st_win = spiketimes(_SPIKE_POP; interval = (lo, hi))
        for n in eachindex(st_win)
            @test all(t -> t > lo && t < hi, st_win[n])
        end
        # subset must not exceed full count
        @test sum(length, st_win) <= sum(length, st_full)
    end

    @testset "Fix 4 — firing_rate matrix shape without intermediate vector" begin
        st = spiketimes(_SPIKE_POP)
        fr, r = firing_rate(st; interval = 0:1ms:500ms, interpolate = false)
        @test fr isa Matrix
        @test size(fr, 1) == _SPIKE_POP.N
        @test size(fr, 2) == length(r)
        @test all(isfinite, fr)
        @test all(fr .>= -1e-10)  # conv can produce tiny fp negatives at boundaries
    end

    @testset "Fix 5 — time_average_fr direct count matches spikes_in_interval" begin
        st = spiketimes(_SPIKE_POP)
        interval = 0:1ms:500ms
        fr_ta, _ = firing_rate(st; interval, time_average = true)
        # manual reference: count spikes in (lo, hi] per neuron / duration_s
        lo, hi = Float32(interval[1]), Float32(interval[end])
        dur_s = (hi - lo) / 1000f0
        ref = [count(t -> t > lo && t <= hi, st[n]) / dur_s for n in eachindex(st)]
        @test fr_ta ≈ Float32.(ref)  atol=1f-4
    end

    @testset "Fix 7 — _init_spiketimes correct length and type" begin
        st = spiketimes(_SPIKE_POP)
        @test st isa Spiketimes
        @test length(st) == _SPIKE_POP.N
        @test all(s -> s isa Vector{Float64}, st)      # spike times are Float64, as the clock
    end

    @testset "Fix 8 — spiketimes(NamedTuple/Vector) no vcat O(N²): neuron count correct" begin
        pop1 = IF(N = 5, param = IFParameter(El = -49mV))
        pop2 = IF(N = 7, param = IFParameter(El = -49mV))
        m = compose(pop1 = pop1, pop2 = pop2, silent = true)
        monitor!(pop1, [:fire]); monitor!(pop2, [:fire])
        sim!(m, 200ms)
        # NamedTuple dispatch
        st_nt = spiketimes(m.pop)
        @test length(st_nt) == pop1.N + pop2.N
        # Vector dispatch
        st_v = spiketimes([pop1, pop2])
        @test length(st_v) == pop1.N + pop2.N
        @test all(s -> s isa Vector{Float64}, st_v)    # spike times are Float64, as the clock
    end

    # ── Bug verification tests ────────────────────────────────────────────────

    @testset "Bug 1 — _retrieve_interval: firing_rate with no interval succeeds" begin
        # _retrieve_interval auto-computes the interval from the spike times when none
        # is provided: tt0=0, ttf=max(spike times), step=20ms.
        st = Spiketimes([Float32[100f0, 200f0, 300f0], Float32[150f0, 250f0]])
        fr, r = @test_nowarn firing_rate(st)
        @test fr isa AbstractArray
        @test last(r) ≈ 300f0
    end

    @testset "Bug 2 — pop_average+interpolate returns correct Vector" begin
        # With interpolate=true (default), rates becomes a ScaledInterpolation.
        # mean(rates, dims=1)[1,:] must still produce a finite Vector of length == length(r).
        st = Spiketimes([Float32[100f0, 200f0, 300f0] for _ in 1:5])
        fr, r = firing_rate(st; interval = 0f0:1f0:400f0, pop_average = true)
        @test fr isa Vector
        @test length(fr) == length(r)
        @test all(isfinite, fr)
    end


    @testset "firing_rate — silent population with a neuron subset" begin
        st = Spiketimes([Float32[] for _ in 1:100])
        iv = 0f0:1f0:100f0
        fr, r = firing_rate(st; interval = iv, neurons = 1:50)
        @test size(fr) == (50, length(iv))
        @test all(iszero, [fr(n, t) for n in (1, 50), t in (0f0, 50f0, 100f0)])
        fr, _ = firing_rate(st; interval = iv, neurons = 1:50, interpolate = false)
        @test size(fr) == (50, length(iv))
        @test all(iszero, fr)
        fr, _ = firing_rate(st; interval = iv, neurons = 1:50, pop_average = true)
        @test size(fr) == (length(iv),)
        @test all(iszero, fr)
    end
end

@testset "merge_spiketimes of several simulations" begin
    # three simulations of a network of two neurons; times in ms, exactly representable
    simulations() = [
        [[1.0, 5.0], [2.0]],
        [[0.5, 3.0], Float64[]],
        [[4.0], [1.5]],
    ]

    # a single simulation: its trains, sorted, neuron by neuron
    @test merge_spiketimes([[[5.0, 1.0], [2.0]]]) == [[1.0, 5.0], [2.0]]

    # without `start`: all the spikes of a neuron, sorted
    @test merge_spiketimes(simulations()) == [[0.5, 1.0, 3.0, 4.0, 5.0], [1.5, 2.0]]

    # with `start`: simulation k is moved by start * (k - 1), in place
    runs = simulations()
    @test merge_spiketimes(runs; start = 10.0) == [[1.0, 5.0, 10.5, 13.0, 24.0], [2.0, 21.5]]
    @test runs == [[[1.0, 5.0], [2.0]], [[10.5, 13.0], Float64[]], [[24.0], [21.5]]]

    # Float32 trains give Float64 results
    merged = merge_spiketimes([Vector{Float32}[[1, 5], [2]], Vector{Float32}[[0.5], [1.5]]])
    @test merged isa Vector{Vector{Float64}} && merged == [[0.5, 1.0, 5.0], [1.5, 2.0]]
end

@testset "CV of the inter-spike intervals" begin
    # ISI 2, 6, 2, 6: mean 4, sample variance 16/3, CV = sqrt(16/3) / 4 = 1/sqrt(3)
    irregular = [0.0, 2.0, 8.0, 10.0, 16.0]
    # ISI 5, 5, 5: no variance
    regular = [5.0, 10.0, 15.0, 20.0]
    # no ISI (zero or one spike) or a single ISI (no variance estimate): 0 by convention
    few = [Float64[], [3.0], [3.0, 9.0]]

    cv = SNNModels.CV([irregular, regular, few...])
    @test cv[1] ≈ 1 / sqrt(3) rtol = 1e-12
    @test cv[2] == 0
    @test all(==(0), cv[3:5])

    # a second train with ISI 1, 1, 7 (mean 3, sample variance 12): the mean enters squared
    @test SNNModels.CV([[0.0, 1.0, 2.0, 9.0]])[1] ≈ sqrt(12) / 3 rtol = 1e-12

    # population, neuron 1 fires at 1, 3, 9, 11, 17 ms (the interval excludes its lower bound):
    # with the interval (0, 10] only 1, 3, 9 count: ISI 2, 6 -> mean 4, sample variance 8, CV = 1/sqrt(2)
    E = IF(N = 3)
    E.records[:fire] = Dict{Symbol,AbstractVector}(
        :time => Float32[1, 2, 3, 3, 9, 11, 17],
        :neurons => [[1], [2], [1], [2], [1], [1], [1]],
    )
    @test SNNModels.CV(E) ≈ [1 / sqrt(3), 0, 0] rtol = 1e-6
    @test SNNModels.CV(E; interval = (0, 10)) ≈ [1 / sqrt(2), 0, 0] rtol = 1e-6
end

@testset "rolling_mean and trolling_mean" begin
    window_means(a, n) = [sum(a[i:(i+n-1)]) / n for i in 1:(length(a)-n+1)]

    a = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    @test SNNModels.rolling_mean(a, 3) ≈ [7 / 3, 14 / 3, 28 / 3, 56 / 3] rtol = 1e-12
    @test SNNModels.rolling_mean(a, 1) == a
    @test SNNModels.rolling_mean(a, 6) == [63 / 6]
    @test_throws AssertionError SNNModels.rolling_mean(a, 0)
    @test_throws AssertionError SNNModels.rolling_mean(a, 7)

    # a series long enough for every thread to get a segment, and one that is not
    long = rand(MersenneTwister(5), 1000)
    for n in (1, 5, 40)
        @test SNNModels.trolling_mean(long, n) ≈ window_means(long, n) rtol = 1e-10
        @test SNNModels.rolling_mean(long, n) ≈ window_means(long, n) rtol = 1e-10
    end
    @test SNNModels.trolling_mean(a, 3) ≈ window_means(a, 3) rtol = 1e-12
    @test_throws AssertionError SNNModels.trolling_mean(a, 7)
end
true
