#=
Spike trains drawn from rates and counts, for any ratio of the bin to the time step
==================================================================================

Purpose: `sample_spikes` and `infer_spikes` divide the bins of a rate in sub-steps of `dt`. The times and the number of spikes are right when a
bin is not a whole number of sub-steps.

Inputs: rates and counts per bin; the expected numbers are integrals of the rate.
Outputs: test results, with a tolerance of 5 standard deviations of the counts.
=#
using SNNModels
using Test
using Random
@load_units

const RATIOS = ((10.0, 0.1f0), (1.0, 0.3), (0.5, 0.2), (0.5, 0.125), (1.0, 0.7), (0.25, 1.0), (1.0f0, 0.15f0), (1, 0.125))

@testset "sample_spikes: bins of $bin ms, dt = $dt" for (bin, dt) in RATIOS
    Random.seed!(1)
    interval = range(zero(bin), step = bin, length = round(Int, 1000 / bin))
    n = length(interval)
    # 0, 100 and 40 Hz in three parts of 1000 ms
    first_bin, second_bin = round(Int, 300 / bin) + 1, round(Int, 700 / bin) + 1
    rate = [i < first_bin ? 0.0 : i < second_bin ? 100.0 : 40.0 for i in 1:n]
    onset, change = (first_bin - 1) * bin, (second_bin - 1) * bin
    trains = sample_spikes(1000, rate, interval; dt)
    spikes = reduce(vcat, trains)

    @test onset < minimum(spikes) < onset + 3 * dt && 999 - dt < maximum(spikes) <= 1000
    # spikes are at the end of their sub-step: the count up to a sub-step end is that of the integral of the rate
    for (start, stop, hz) in ((onset, change, 100), (change, 1000.0, 40))
        lo, hi = ceil(start / dt) * dt, floor(stop / dt - 1e-6) * dt
        expected = 1000 * hz * (hi - lo) / 1000
        @test abs(count(t -> lo + 1e-3 < t <= hi + 1e-3, spikes) - expected) < 5 * sqrt(expected)
    end
    total = 100 * (change - onset) + 40 * (1000 - change)
    @test abs(length(spikes) - total) < 5 * sqrt(total)
    # the times are ends of sub-steps (the last one may be cut by the end of the interval), at most one spike per sub-step
    dt64 = Float64(string(dt) |> s -> parse(Float64, replace(s, "f0" => "")))
    @test all(t -> abs(t / dt64 - round(t / dt64)) < 1e-6 || t == 1000, spikes)
    @test all(allunique, trains) && all(issorted, trains)
end

@testset "infer_spikes: bins of $bin ms, dt = $dt" for (bin, dt) in RATIOS
    interval = range(5 * one(bin), step = bin, length = 40)
    dt64 = Float64(string(dt) |> s -> parse(Float64, replace(s, "f0" => "")))
    # sub-steps that end in each bin
    ends = [5 + k * dt64 for k in 1:ceil(Int, 40 * bin / dt64)]
    capacity = [count(t -> interval[i] + 1e-6 < t <= interval[i] + bin + 1e-6, ends) for i in 1:40]
    train = only(infer_spikes(capacity, interval; dt))                      # as many spikes as sub-steps: all of them
    @test sort(train) ≈ ends[1:sum(capacity)] atol = 1e-6
    @test_throws ArgumentError infer_spikes(capacity .+ 1, interval; dt)

    counts = min.(capacity, 1)
    train = only(infer_spikes(counts, interval; dt))
    @test length(train) == sum(counts)
    @test [count(t -> interval[i] + 1e-6 < t <= interval[i] + bin + 1e-6, train) for i in 1:40] == counts
end

@testset "Wrong rates" begin
    @test_throws ArgumentError sample_spikes(1, [1.0, NaN], 0.0:1.0:1.0)
    @test_throws ArgumentError sample_spikes(1, [1.0, -1.0], 0.0:1.0:1.0)
    @test_throws ArgumentError sample_spikes(1, [1.0], 0.0:1.0:1.0)
end
true
