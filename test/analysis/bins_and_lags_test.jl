# Statistics over the bins of an interval, lags of the correlograms, and rates of several populations, each against a value computed by hand.
using SNNModels, Test, Random, Statistics
@load_units

@testset "Cross-correlogram: lag = t2 - t1" begin
    t1 = [100.0, 300.0, 720.0]
    lags, c = SNNModels.compute_cross_correlogram(t1, t1 .+ 10; bin_width = 1.0, max_lag = 50.0)
    @test lags[argmax(c)] == 10
    @test sum(c) ≈ 3
    lags, c = SNNModels.compute_cross_correlogram(t1, t1 .- 7; bin_width = 1.0, max_lag = 50.0)
    @test lags[argmax(c)] == -7

    # every lag bin against the count over all pairs of (binned) spikes
    Random.seed!(3)
    a, b = sort(rand(60)) .* 1000, sort(rand(80)) .* 1000
    lags, c = SNNModels.compute_cross_correlogram(a, b; bin_width = 5.0, max_lag = 60.0)
    bin(t) = floor(Int, t / 5)
    @test c ≈ [count(bin(y) - bin(x) == k for x in a, y in b) for k in -12:12] atol = 1e-8
end

@testset "Covariance density: 0 on average for independent Poisson trains" begin
    # Poisson trains of 40 and 60 Hz over T = 2 s. The chance level of one lag bin is λx λy Δ (T - |lag|).
    Random.seed!(11)
    T, λx, λy = 2000.0, 0.04, 0.06
    train(λ) = cumsum(randexp(ceil(Int, 3λ * T)) ./ λ) |> t -> t[t.<T]
    for Δ in (1.0, 4.0, 10.0)
        trials = [SNNModels.compute_covariance_density(train(λx), train(λy); bin_width = Δ, max_lag = 500.0)[2] for _ in 1:400]
        chance = λx * λy * Δ * T
        for k in (firstindex(trials[1]), length(trials[1]) ÷ 2 + 1, lastindex(trials[1]))   # lags -500, 0 and 500 ms
            values = getindex.(trials, k)
            @test abs(mean(values)) < 4 * std(values) / sqrt(400) + 0.01 * chance
        end
    end
    # exact: one spike in every bin of both trains leaves no covariance at any lag
    t = collect(0.5:1.0:199.5)
    @test all(<(1e-8), abs.(SNNModels.compute_covariance_density(t, t; bin_width = 1.0, max_lag = 20.0)[2]))
    t = collect(1.0:2.0:199.0)   # one spike in every bin of 2 ms
    @test all(<(1e-8), abs.(SNNModels.compute_covariance_density(t, t; bin_width = 2.0, max_lag = 20.0)[2]))
    # a delay of +10 ms is a peak at +10 ms
    s = sort(rand(200)) .* 5000
    lags, C = SNNModels.compute_covariance_density(s, s .+ 10; bin_width = 1.0, max_lag = 50.0)
    @test lags[argmax(C)] == 10
end

@testset "average_firing_rate: one value per neuron" begin
    st = Spiketimes([collect(5.0:10:1995), collect(2.5:5:1997.5)])   # 100 and 200 Hz
    r = average_firing_rate(st; interval = 0.0:1.0:2000.0)
    @test r isa Vector && length(r) == 2
    @test r ≈ [100, 200] rtol = 0.03       # the kernel (25 ms) starts at the first spike
    # mean of the rate over the bins between the edges
    rates, _ = firing_rate(st; interval = 0.0:1.0:2000.0, interpolate = false)
    @test r ≈ [mean(rates[n, 1:2000]) for n in 1:2]
end

@testset "Only complete bins count" begin
    # regular train, 10 spikes in each of the 10 bins between the edges 0:100:1000
    regular = Spiketimes([collect(5.0:10:995)])
    @test FanoFactor(regular; interval = 0:100ms:1s) == [0]
    @test FanoFactor(regular; interval = 0.0:100.0:1050.0) == [0]   # edges 0 ... 1000
    @test FanoFactor(regular[1]; interval = 0:100:500) == 0       # data after the last edge do not count

    # random trains against counts computed by hand
    Random.seed!(1)
    trains = Spiketimes([sort(rand(300)) .* 1000 for _ in 1:20])
    counts = [count(t -> 100(k - 1) <= t < 100k, x) for x in trains, k in 1:10]
    @test FanoFactor(trains; interval = 0:100ms:1s) ≈ [var(row) / mean(row) for row in eachrow(counts)]
    @test_throws ArgumentError FanoFactor(trains; interval = 0:100:50)

    # asynchronous_state: Fano factor of all counts, mean covariance of the neurons
    P = Identity(N = 3)
    monitor!(P, :fire)
    model = compose(; Exc = P, silent = true)
    Random.seed!(2)
    sim!(model, 1000ms; perturbation! = (; P, kw...) -> (P[1].g .= rand(Float32, 3) .< 0.02))
    counts = [count(t -> 100(k - 1) <= t < 100k, x) for x in spiketimes(P), k in 1:10]
    _, ff, si = asynchronous_state(model, 0:100ms:1s)
    @test ff ≈ var(counts) / mean(counts)
    @test si ≈ mean(cov(counts, dims = 2))
end

@testset "firing_rate: bins longer than the kernel" begin
    st = Spiketimes([collect(5.0:10:995)])    # 100 Hz
    r, _ = firing_rate(st; interval = 0.0:100.0:1000.0, τ = 5.0, interpolate = false)
    @test r[1, :] ≈ [fill(100, 10); 0]        # rate in each bin; no data after 1000 ms
    @test sum(alpha_kernel(; τ = 5.0, interval = 0.0:200.0:1000.0)) * 200 ≈ 1
    @test alpha_kernel(; τ = 25ms, interval = 0.0:1.0:10.0)[26] ≈ 1 / (25 * exp(1)) rtol = 1e-3   # short bins: the alpha function, peak 1/(e τ)
end

@testset "firing_rate of several populations: one time grid" begin
    function pop(name, last_spike)
        E = Identity(; N = 1, name)
        monitor!(E, :fire)
        sim!(compose(; E, silent = true), 1s; perturbation! = (; P, t, kw...) -> (P[1].g[1] = t == last_spike))
        return E
    end
    A, B = pop("A", 900.0), pop("B", 300.0)
    for pops in ([A, B], [B, A], (; A, B))
        rates, interval, names = firing_rate(pops; interpolate = false)
        @test all(r -> size(r, 2) == length(interval), rates)
        @test 880 < last(interval) <= 900.125
        @test names == [p.name for p in pops]
    end
    rates, interval, _ = firing_rate([A, B]; interval = 0:10:500, interpolate = false)
    @test interval == 0:10:500 && size(rates[1], 2) == 51
end

@testset "subpopulations: stimuli of equal name" begin
    E = IF(N = 10)
    poisson(n) = Stimulus(PoissonFixed(rate = 1kHz), E, :ge; neurons = n)
    r = subpopulations((s1 = poisson([1, 2]), s2 = poisson([2, 5])))
    @test sort(only(values(r))) == [1, 2, 5]
end

@testset "spatial_activity: N cells, neurons on the upper edge" begin
    grid_size = (x = [0, 1], y = [0, 1])
    cells(N) = SNNModels.spatial_activity(([0.01], [0.01]), ones(1, 2); T = 1, N, grid_size)[1]
    @test all(size(cells(n)) == (n, n, 2) for n in 1:120)
    # one neuron in each corner of a 2 x 2 grid
    xs, ys = [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]
    avg, _, _ = SNNModels.spatial_activity((xs, ys), reshape([1.0, 2, 3, 4], 4, 1); T = 1, N = 2, grid_size)
    @test avg[:, :, 1] == [1 3; 2 4]
    avg, _, _ = SNNModels.spatial_activity((xs, ys), reshape([1.0, 2, 3, 4], 4, 1); T = 1, L = 0.5, grid_size)
    @test avg[:, :, 1] == [1 3; 2 4]
    # a length that divides the grid up to rounding gives no extra cell; one that does not has a last cell that is partly outside
    size_x(L, x1) = size(SNNModels.spatial_activity(([0.01], [0.01]), ones(1, 1); T = 1, L, grid_size = (x = [0, x1], y = [0, x1]))[1], 1)
    @test size_x(0.1, 0.3) == 3 && size_x(0.3, 1) == 4
end
