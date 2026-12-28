#=
Targets of the dynamics: asynchronous-irregular state, single-bump (attractor) state, kernels
=============================================================================================

Purpose: the functions of src/analysis/targets.jl that summarise a population (`asynchronous_state`, `is_attractor_state`) and the
helpers behind them (`gaussian_kernel`, `gaussian_kernel_estimate`, `get_maxima`, `is_unimodal`, `KDE`, `globalKDE`).

Inputs: kernels and profiles written by hand; populations whose spike records are written directly (one entry per spike).
Outputs: test results. Expected values are the formulas of the docstrings evaluated here by direct loops.
=#
using SNNModels
using Test
using Statistics
@load_units

# Population of `length(trains)` neurons whose spike trains (ms) are `trains`, in the one-entry-per-spike record layout
function _population_with_spikes(trains)
    E = IF(N = length(trains))
    times = Float64[]
    neurons = Vector{Int}[]
    for (n, train) in enumerate(trains), t in train
        push!(times, t)
        push!(neurons, [n])
    end
    E.records[:fire] = Dict{Symbol,AbstractVector}(:time => times, :neurons => neurons)
    return E
end

# profile of a ring of `N` neurons: `peak` spikes at the centre of each bump, Gaussian of width `width` neurons, spread over 300 ms
function _ring_trains(N, centers; peak = 20, width = 4.0)
    return map(1:N) do i
        profile = sum(peak * exp(-min(abs(i - c), N - abs(i - c))^2 / (2width^2)) for c in centers)
        [100.0 + 10k + 0.01i for k in 1:round(Int, profile)]
    end
end

# circular smoothing of `x` with the Gaussian of the docstring: the kernel has `length(x)` samples, from -(L ÷ 2) to L ÷ 2
function _circular_gaussian(x, σ)
    L = length(x)
    half = L ÷ 2
    weights = [exp(-t^2 / (2σ^2)) for t in -half:half]
    weights ./= sum(weights)
    return [sum(weights[t+half+1] * x[mod1(i - t, L)] for t in -half:half) for i in 1:L]
end

@testset "gaussian_kernel" begin
    # odd length: unit spacing, symmetric, unit sum
    kernel = gaussian_kernel(1.5, 7)
    expected = [exp(-t^2 / (2 * 1.5^2)) for t in -3:3]
    @test kernel ≈ expected ./ sum(expected) rtol = 1e-12
    @test sum(kernel) ≈ 1 rtol = 1e-12
    @test kernel == reverse(kernel)
    @test argmax(kernel) == 4

    # even length: points equally spaced from -(L ÷ 2) to L ÷ 2, here -3, -1.8, -0.6, 0.6, 1.8, 3
    even = gaussian_kernel(2.0, 6)
    t = [-3 + 6 * (k - 1) / 5 for k in 1:6]
    expected = exp.(-t .^ 2 ./ (2 * 2.0^2))
    @test even ≈ expected ./ sum(expected) rtol = 1e-12
end

@testset "gaussian_kernel_estimate" begin
    σ = 1.0
    kernel = gaussian_kernel(σ, 9)

    # an impulse becomes the kernel, centred on the impulse, wrapping around the ends with the continuous boundary
    impulse = zeros(9); impulse[2] = 1
    smoothed = gaussian_kernel_estimate(impulse, σ; boundary = :continuous)
    @test length(smoothed) == 9
    @test smoothed ≈ [kernel[mod(i - 2 + 4, 9) - 4 + 5] for i in 1:9] rtol = 1e-10 atol = 1e-15
    @test sum(smoothed) ≈ 1 rtol = 1e-10

    # a constant stays constant on a ring; the result is the circular convolution computed directly
    @test gaussian_kernel_estimate(fill(3.0, 9), σ) ≈ fill(3.0, 9) rtol = 1e-10
    x = [2.0, 2.0, 4.0, 3.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 4.0, 5.0]
    @test gaussian_kernel_estimate(x, 2.0) ≈ _circular_gaussian(x, 2.0) rtol = 1e-10

    # closed boundary: nothing comes from the other end, so the mass of an impulse at the first sample is cut
    first_sample = zeros(9); first_sample[1] = 1
    closed = gaussian_kernel_estimate(first_sample, σ; boundary = :closed)
    @test closed ≈ [i <= 5 ? kernel[5-(i-1)] : 0.0 for i in 1:9] rtol = 1e-10 atol = 1e-15
    @test sum(closed) < 1

    # even length: one sample shorter (docstring); wrong boundary
    @test length(gaussian_kernel_estimate(rand(10), σ)) == 9
    @test_throws ErrorException gaussian_kernel_estimate(x, σ; boundary = :periodic)
end

@testset "get_maxima and is_unimodal" begin
    # strict interior maxima: the plateau (5, 5) and the ends do not count
    @test get_maxima([1, 3, 2, 5, 5, 4, 6, 0]) == [2, 7]
    @test get_maxima([5, 1, 2]) == []
    @test get_maxima([1, 2, 3]) == []

    # two peaks of height 1.0 and 0.5: the smaller one is a bump only if it exceeds `ratio` times the larger one
    two_peaks = [0.0, 1.0, 0.0, 0.5, 0.0]
    @test !is_unimodal(two_peaks, 0.3)
    @test is_unimodal(two_peaks, 0.6)
    @test is_unimodal([0.0, 1.0, 0.0], 0.3)
    @test_throws ArgumentError is_unimodal([1.0, 2.0, 3.0], 0.3)      # no interior maximum
end

@testset "KDE and globalKDE" begin
    # (1/n)(1/h) Σ exp(-(y - t)² / h): at t = 1 both points are at distance 1
    @test SNNModels.KDE(1.0, 2.0, [0.0, 2.0]) ≈ 0.5 * exp(-0.5) rtol = 1e-12
    @test SNNModels.KDE(0.0, 1.0, [0.0]) == 1.0

    ys = [0.0, 1.0, 4.0]
    xs = collect(-1.0:1.0:5.0)
    h = 1.5
    expected = [sum(exp(-(y - x)^2 / h) for y in ys) / (length(ys) * h) for x in xs]
    @test SNNModels.globalKDE(h, ys; xs, distance = identity) ≈ expected rtol = 1e-12
end

@testset "is_attractor_state" begin
    N, σ, interval = 51, 4.0, 0.0:1.0:500.0
    smoothed(E) = _circular_gaussian(average_firing_rate(spiketimes(E); interval), σ)

    # one bump in the middle of the ring: its width is the number of neurons above half of the peak, in units of σ
    E = _population_with_spikes(_ring_trains(N, [26]))
    width, kde = is_attractor_state(E, interval; σ)
    @test kde ≈ smoothed(E) rtol = 1e-8
    @test argmax(kde) == 26
    @test width == count(>(maximum(kde) / 2), kde) / σ
    @test 1 < width < 4

    # a bump across the end of the ring is one bump too (the kernel is periodic)
    E = _population_with_spikes(_ring_trains(N, [2]))
    width_edge, kde = is_attractor_state(E, interval; σ)
    @test kde ≈ smoothed(E) rtol = 1e-8
    @test argmax(kde) == 2
    @test width_edge ≈ width rtol = 0.2

    # the answer does not depend on where the bumps lie on the ring, also for an even number of neurons
    for n in (50, 51), centre in 1:n
        E = _population_with_spikes(_ring_trains(n, [centre]))
        @test is_attractor_state(E, interval; σ)[1] ≈ width rtol = 0.2
        E = _population_with_spikes(_ring_trains(n, [centre, mod1(centre + n ÷ 2, n)]))
        @test is_attractor_state(E, interval; σ)[1] === missing
    end

    # no bump: silent population, same rate for all neurons
    @test is_attractor_state(_population_with_spikes([Float64[] for _ in 1:N]), interval; σ)[1] === missing
    @test is_attractor_state(_population_with_spikes([[100.0, 200.0] for _ in 1:N]), interval; σ)[1] === missing

    # two equal bumps: not a single bump, `false_value` is returned with the profile
    E = _population_with_spikes(_ring_trains(N, [13, 39]))
    @test is_attractor_state(E, interval; σ)[1] === missing
    @test is_attractor_state(E, interval; σ, false_value = false)[1] === false
    @test is_attractor_state(E, interval; σ)[2] ≈ smoothed(E) rtol = 1e-8
end

@testset "asynchronous_state: coefficient of variation" begin
    # neuron 1: ISI 2, 6, 2, 6 ms (mean 4, sample standard deviation sqrt(16/3)); one spike or two spikes give no CV: counted as 0
    E = _population_with_spikes([[10.0, 12.0, 18.0, 20.0, 26.0], [500.0], Float64[]])
    model = compose(; Exc = E, silent = true)
    cv, ff, si = asynchronous_state(model, 0:100ms:1s)
    @test cv ≈ sqrt(16 / 3) / (4 + 1e-6) / 3 rtol = 1e-9
    @test isfinite(ff) && isfinite(si)
end
