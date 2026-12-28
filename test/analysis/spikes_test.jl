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

@testset "alpha_function" begin
    alpha = SNNModels.alpha_function
    τ = 10.0f0

    # analytic values of (t/τ) exp(1 - t/τ): peak 1 at t = τ
    @test alpha(τ, τ) ≈ 1
    @test alpha(5.0f0, τ) ≈ 0.5 * exp(0.5) rtol = 1e-6
    @test alpha(2τ, τ) ≈ 2 * exp(-1) rtol = 1e-6
    @test alpha(10τ, τ) ≈ 10 * exp(-9) rtol = 1e-6

    # causal: zero at the onset and before it
    @test alpha(0.0f0, τ) == 0
    @test alpha(-0.5f0, τ) == 0
    @test alpha(-100.0f0, τ) == 0

    # the maximum of a sampled kernel is 1, at τ, whatever τ is
    for τ_k in (0.5f0, 3.0f0, 25.0f0)
        times = Float32.(0:0.01:10τ_k)
        samples = [alpha(t, τ_k) for t in times]
        @test maximum(samples) ≈ 1 atol = 1e-6
        @test times[argmax(samples)] ≈ τ_k atol = 0.01
    end
end

@testset "st_order" begin
    st_order = SNNModels.st_order

    # one vector: the permutation that sorts it
    @test st_order([3.0, 1.0, 2.0]) == [2, 3, 1]
    @test st_order([1.0, 2.0, 3.0]) == [1, 2, 3]
    @test st_order(Float64[]) == Int[]
    @test st_order([7.5]) == [1]

    # trains are compared lexicographically: an empty train is first, a prefix comes before its extension
    @test st_order([[5.0], [1.0, 9.0], [1.0], Float64[]]) == [4, 3, 2, 1]

    # first spike inside the window; its edges belong to it; neurons without a spike in it come last
    for T in (Float32, Float64)
        trains = [T[3, 25], T[12, 14], T[20, 21], T[11, 30], T[40], T[]]
        order = st_order(trains, [1, 2, 3, 4, 5, 6], [[10, 20]])
        @test order[1:3] == [4, 2, 3]            # first spikes 11, 12, 20 (on the upper edge)
        @test sort(order[4:6]) == [1, 5, 6]      # no spike in [10, 20]

        @test st_order([T[10], T[10.5]], [1, 2], [[10, 20]]) == [1, 2]       # lower edge
        @test st_order([T[20], T[10.5]], [1, 2], [[10, 20]]) == [2, 1]       # upper edge
        @test st_order([T[9.5], T[19]], [1, 2], [[10, 20]]) == [2, 1]        # just before the window
        @test st_order([T[20.5], T[19]], [1, 2], [[10, 20]]) == [2, 1]       # just after the window
    end

    # several windows: the first spike over all of them, not the first one found
    trains = [[5.0, 65.0], [15.0], [55.0]]
    @test st_order(trains, [1, 2, 3], [[0.0, 10.0], [50.0, 70.0]]) == [1, 3, 2]
    @test st_order(trains, [1, 2, 3], [[10.0, 20.0], [50.0, 70.0]]) == [2, 3, 1]

    # a subset of the neurons: only those, sorted by their spikes
    trains = [[1.0], [4.0], [2.0], [3.0]]
    @test st_order(trains, [2, 4, 3], [[0.0, 10.0]]) == [3, 4, 2]
    @test st_order(trains, Int[], [[0.0, 10.0]]) == Int[]

    # the window is its first and last element
    @test st_order(trains, [1, 2, 3, 4], [[0.0, 2.5, 10.0]]) == [1, 3, 4, 2]

    # one list of neurons per population
    trains = [[4.0], [2.0], [3.0], [1.0]]
    @test st_order(trains, [[1, 2], [3, 4]], [[0.0, 10.0]]) == [[2, 1], [4, 3]]
    @test st_order(trains, Vector{Int}[], [[0.0, 10.0]]) == Vector{Int}[]
end

@testset "resample_spikes" begin
    # up to 200 000 points the input is returned as it is, without a warning
    X, Y = collect(1:200_000), collect(1:200_000) .* 2
    x, y = @test_logs SNNModels.resample_spikes(X, Y)
    @test x === X && y === Y
    @test SNNModels.resample_spikes(Int[], Int[]) == (Int[], Int[])
    @test SNNModels.resample_spikes(1:5, 1:5) == (1:5, 1:5)

    # above, 200 000 distinct pairs of the input; the warning gives the ratio, rounded up
    Random.seed!(12)
    for (n, ratio) in ((200_001, 2), (300_000, 2), (400_000, 2), (450_000, 3))
        X, Y = collect(1:n), collect(1:n) .* 2
        x, y = @test_logs (:warn, "Subsampling raster plot, 1 out of $ratio spikes") SNNModels.resample_spikes(X, Y)
        @test length(x) == length(y) == 200_000
        @test allunique(x)                    # without replacement
        @test y == 2 .* x                     # the pairs stay together
        @test all(in(1:n), x)
        @test length(X) == n                  # the input is not modified
    end

    # the sample is over the whole input, not its first points
    x, _ = @test_logs (:warn,) SNNModels.resample_spikes(collect(1:400_000), collect(1:400_000))
    @test maximum(x) > 300_000
end

@testset "find_interval_indices" begin
    find = SNNModels.find_interval_indices
    times = [0, 10, 20, 30, 40]

    # first index at or after each bound: a bound on a value takes that value
    @test find(times, [10, 30]) == 2:4
    @test find(times, [0, 40]) == 1:5
    @test find(times, [20, 20]) == 3:3

    # a bound between two values takes the next one
    @test find(times, [5, 25]) == 2:4
    @test find(times, [11, 12]) == 3:3
    @test find(times, [1, 9]) == 2:2

    # any real type, if both arguments have it
    @test find(Float32[0, 0.5, 1, 1.5], Float32[0.5, 1.5]) == 2:4
    @test find([0.0, 0.1, 0.2, 0.3], [0.1, 0.3]) == 2:4
    @test find(0:5:50, [10, 30]) == 3:7

    # the first of repeated values
    @test find([1, 2, 2, 2, 3], [2, 3]) == 2:5
end

@testset "bin_spiketimes of one train: edges" begin
    bin = SNNModels.bin_spiketimes
    dense(train; interval) = bin(train; interval, do_sparse = false)[1]

    # bin k covers [first + (k-1)Δ, first + kΔ); a spike at or before the first element is ignored
    @test dense([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]; interval = 0:1.0:4.0) == [1, 2, 2, 0, 0]
    @test dense([-3.0, -0.1, 0.0]; interval = 0:1.0:4.0) == zeros(5)
    @test bin([0.5]; interval = 0:1.0:4.0, do_sparse = false)[2] == 0:1.0:4.0

    # a window that does not start at 0: a spike on its first element is ignored, a spike just after it is not
    @test dense([100.0, 100.001, 101.0]; interval = 100.0:1.0:103.0) == [1, 1, 0, 0]

    # the bin that starts at the last element is the last one; spikes from its end on are dropped
    @test dense([3.0, 3.9, 4.0, 4.5, 5.0, 100.0]; interval = 0:1.0:4.0) == [0, 0, 0, 2, 2]

    # an interval that is not a multiple of the bin: 0:3:10 holds 0, 3, 6, 9, the bins end at 12
    @test dense([2.0, 3.0, 8.9, 9.0, 11.9, 12.0, 12.5]; interval = 0:3.0:10.0) == [1, 1, 1, 2]

    # one element: one bin
    @test dense([0.5, 1.5]; interval = 0:1.0:0.0) == [1]

    # unsorted trains
    @test dense([2.5, 0.5, 1.5, 1.7]; interval = 0:1.0:3.0) == [1, 2, 1, 0]

    # no spikes, in Float64 and Float32, dense and sparse
    @test dense(Float64[]; interval = 0:1.0:4.0) == zeros(5)
    @test dense(Float32[]; interval = 0:1.0:4.0) == zeros(5)
    empty_counts, _ = bin(Float64[]; interval = 0:1.0:4.0)
    @test empty_counts isa SparseVector && length(empty_counts) == 5 && nnz(empty_counts) == 0

    # sparse and dense agree, and every spike of the window is counted once
    train = [0.2, 0.2, 1.7, 3.3]
    @test Vector(bin(train; interval = 0:1.0:4.0)[1]) == dense(train; interval = 0:1.0:4.0) == [2, 1, 0, 1, 0]
end

@testset "bin_spiketimes of one train: spikes on the time grid" begin
    bin = SNNModels.bin_spiketimes
    dense(train; interval) = bin(train; interval, do_sparse = false)[1]
    edges = 0:0.1:1.0

    # Float64: the spike at 0.1 k opens the bin k + 1, although 0.1 k / 0.1 can be just below k
    @test dense([0.1 * k for k in 1:9]; interval = edges) == [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
    @test dense([0.3, 0.7, 0.30000000000000004, 0.6999999999999999]; interval = edges)[[4, 8]] == [2, 2]
    @test dense([0.25, 0.75]; interval = edges) == [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0]

    # Float32 trains are compared as they are: 0.7f0 is below 0.7, so it is in the bin before the one of 0.7
    @test findall(>(0), dense(Float32[0.3, 0.7]; interval = edges)) == [4, 7]
    @test findall(>(0), dense([0.3, 0.7]; interval = edges)) == [4, 8]

    # the first element is left out in Float32 too; a Float64 spike within rounding of it is on it
    @test dense(Float32[0.0, 0.5]; interval = 0:1.0:4.0) == [1, 0, 0, 0, 0]
    @test dense([1e-7, 0.5]; interval = 0:1.0:4.0) == [1, 0, 0, 0, 0]

    # Float32 times on the 0.125 ms grid are exact after 10 min, where Float32 numbers are 0.06 ms apart
    t0 = 600_000.0
    train = Float32[t0 + 0.5, t0 + 1.0, t0 + 1.5, t0 + 3.0, t0 + 3.125]
    @test dense(train; interval = t0:1.0:(t0 + 4.0)) == [1, 2, 0, 2, 0]
    @test dense(Float64.(train); interval = t0:1.0:(t0 + 4.0)) == [1, 2, 0, 2, 0]

    # at 24 h Float32 numbers are 8 ms apart: the times of different steps are the same number, but none is lost
    late = 86_400_000.0
    train = Float32[late + 8, late + 8.5, late + 16, late + 16.1]
    @test dense(train; interval = late:8.0:(late + 24.0)) == [0, 2, 2, 0]
end

@testset "bin_spiketimes of trains, stimuli and populations" begin
    # trains: one row per neuron
    trains = Spiketimes([[0.5, 1.5, 1.5], Float64[], [2.0, 3.5]])
    counts, r = bin_spiketimes(trains; interval = 0:1.0:4.0)
    @test counts isa Matrix{Float64}
    @test counts == [1 2 0 0 0; 0 0 0 0 0; 0 0 1 1 0]
    @test r == 0:1.0:4.0
    @test bin_spiketimes(trains, 0:1.0:4.0)[1] == counts

    # one neuron: one row
    one_neuron, _ = bin_spiketimes(Spiketimes([[0.5, 2.5]]); interval = 0:1.0:4.0)
    @test one_neuron == [1 0 1 0 0]

    # one model: a recorded stimulus with spikes on the edges of the bins [0,5) [5,10) ..., a recorded
    # Poisson population and a population that is not recorded
    Random.seed!(3)
    E = IF(N = 3, name = "E")
    stim = SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeParameter([2.0, 5.0, 5.0, 12.0], [1, 2, 1, 3]), name = "stim")
    P = PoissonPopulation(N = 6, param = PoissonParameter(40Hz), name = "P")
    unrecorded = IF(N = 2, name = "Q")
    monitor!(stim, [:fire])
    monitor!(P, [:fire])
    sim!(compose(; E, stim, P, unrecorded, silent = true); duration = 200ms)

    expected = [1 1 0 0 0; 0 1 0 0 0; 0 0 1 0 0]
    counts, r = bin_spiketimes(stim; interval = 0:5.0:20.0)
    @test counts == expected && r == 0:5.0:20.0
    @test bin_spiketimes(stim, 0:5.0:20.0)[1] == expected

    # a window that starts at 5: the spikes at 5 are on its first element and are ignored
    @test bin_spiketimes(stim; interval = 5.0:5.0:15.0)[1] == [0 0 0; 0 0 0; 0 1 0]

    # a NamedTuple: the populations and stimuli with a :fire record, in order, with their names
    interval = 0:10.0:200.0
    counts_by_population, r, names = bin_spiketimes((P = P, Q = unrecorded, stim = stim); interval)
    @test names == ["P", "stim"] && r === interval
    @test length(counts_by_population) == 2
    @test counts_by_population[2] == bin_spiketimes(stim; interval)[1]

    # independent count: a spike at t is in the bin floor(t / 10) + 1, and t > 0 for every spike
    trains = spiketimes(P)
    by_hand = zeros(P.N, length(interval))
    for (n, train) in enumerate(trains), t in train
        by_hand[n, floor(Int, t / 10) + 1] += 1
    end
    @test sum(by_hand) > 20
    @test counts_by_population[1] == by_hand

    # do_sparse does not change the result; no recorded population: nothing
    @test bin_spiketimes((P = P,); interval, do_sparse = false)[1][1] == by_hand
    @test isempty(first(bin_spiketimes((Q = unrecorded,); interval)))
    @test last(bin_spiketimes((Q = unrecorded,); interval)) == String[]
end

@testset "_substeps_per_bin" begin
    per_bin = SNNModels._substeps_per_bin

    # a bin of a whole number of sub-steps
    @test per_bin(0:10.0:100.0, 0.1) == 100.0
    @test per_bin(0:1.0:10.0, 0.125) == 8.0
    @test per_bin(0:10:100, 0.1) == 100.0
    @test per_bin(0.0f0:0.1f0:1.0f0, 0.1) == 1.0       # a Float32 step is its decimal value

    # whole up to rounding: 0.3 / 0.1 is 2.9999999999999996
    @test per_bin(0:0.3:3.0, 0.1) == 3.0
    @test per_bin(range(0.0, step = 3.0000001, length = 4), 1.0) == 3.0

    # not whole: the fraction itself
    @test per_bin(0:1.0:10.0, 0.3) ≈ 1 / 0.3 rtol = 1e-12
    @test per_bin(0:1.0:5.0, 0.7) ≈ 1 / 0.7 rtol = 1e-12
    @test per_bin(range(0.0, step = 3.001, length = 4), 1.0) ≈ 3.001 rtol = 1e-12
    @test per_bin(0:0.25:1.0, 1.0) == 0.25             # a sub-step holds four bins
    @test per_bin(0:0.5:2.0, 1.0) == 0.5
    @test per_bin(range(0.0, step = 1e-9, length = 3), 1.0) ≈ 1e-9

    # a bin must have a positive length
    @test_throws ArgumentError per_bin(10.0:-1.0:0.0, 0.1)
    @test_throws ArgumentError per_bin(range(0.0, step = 0.0, length = 3), 0.1)
end

@testset "_check_train_rounding" begin
    check = SNNModels._check_train_rounding

    # a rounding error up to the limit is accepted, silently
    @test @test_logs(check(0.0)) === nothing
    @test @test_logs(check(0.049)) === nothing
    @test @test_logs(check(SNNModels._FLOAT32_TIME_ERROR)) === nothing

    # above it: a warning that names the way out
    @test @test_logs((:warn, r"spike times returned in Float32"), check(0.06)) === nothing
    @test @test_logs((:warn, r"spiketimes\(Float32, p; interval, origin\)"), check(1.0)) === nothing

    # in `spiketimes`: after 24 h Float32 times are 8 ms apart, relative to the origin they are exact
    late, dt = 86_400_000.0, 0.125f0
    Random.seed!(41)
    p = PoissonPopulation(; N = 4, param = PoissonParameter(30Hz), name = "p")
    monitor!(p, [:fire])
    sim!([p]; duration = 200.0, dt, time = Time(late; dt))
    @test_logs (:warn, r"spike times returned in Float32") spiketimes(Float32, p)
    @test_logs spiketimes(Float32, p; origin = late)
    @test_logs spiketimes(p)
end

true

@testset "spike analysis: empty input and bounds outside the data" begin
    # no trains: no rows, one column per bin
    counts, r = bin_spiketimes(Spiketimes(); interval = 0:1.0:3.0)
    @test size(counts) == (0, 4)
    @test r == 0:1.0:3.0

    # the interval has no default
    @test_throws UndefKeywordError bin_spiketimes(NamedTuple())
    @test_throws UndefKeywordError bin_spiketimes(Spiketimes())

    # a bound above all times
    @test_throws ArgumentError SNNModels.find_interval_indices([1, 2, 3], [2, 10])
    @test_throws ArgumentError SNNModels.find_interval_indices([1, 2, 3], [5, 10])
    @test_throws ArgumentError SNNModels.find_interval_indices(Int[], [1, 2])
end
