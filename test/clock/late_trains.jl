#=
Functions on spike trains at late times
=======================================

Purpose: the functions that shift, cut, sort or generate spike trains compute in Float64: at 24 h they give the result of the same trains at 0.

Inputs: spike trains on the 0.1 ms grid, in Float64, starting at 24 h (where Float32 numbers are 8 ms apart).
Outputs: test results. A Float64 time at 24 h is known to 1.5e-8 ms.
=#
using SNNModels
using Test
using Random
@load_units

const _LATE = 86_400_000.0
_close(a, b) = length(a) == length(b) && all(length(x) == length(y) && all(abs.(x .- y) .< 1e-6) for (x, y) in zip(a, b))

@testset "Spike trains at 24 h" begin
    early = [sort(rand(MersenneTwister(n), 1:5000, 40)) ./ 10 for n in 1:6]
    late = [st .+ _LATE for st in early]
    window = [100.05, 300.05]
    late_window = window .+ _LATE

    @test _close(relative_time!(deepcopy(late), _LATE), early)
    @test _close(interval_standard_spikes(late, [_LATE, _LATE + 500]), early)
    @test _close(interval_standard_spikes!(deepcopy(late), [_LATE, _LATE + 500]; margin = [0.3, 0]), [st .- 0.3 for st in early])
    # the cut is exact to the step
    inside = [filter(t -> window[1] < t <= window[2], st) for st in early]
    @test 50 < sum(length, inside) < 150
    @test _close(spikes_in_interval(late, late_window), [st .+ _LATE for st in inside])
    @test _close(only(spikes_in_intervals(late, [late_window])), [st .- window[1] for st in inside])

    # order of the first spikes in a window: 0.1 ms apart, all the same number in Float32
    first_spikes = [[_LATE + 1, _LATE + 10 + k / 10] for k in (3, 1, 4, 2)]
    @test st_order(first_spikes, [1, 2, 3, 4], [[_LATE + 5, _LATE + 20]]) == [2, 4, 1, 3]
    @test st_order(first_spikes, [[1, 2], [3, 4]], [[_LATE + 5, _LATE + 20]]) == [[2, 1], [4, 3]]
end

@testset "sample_spikes: spikes at the end of every sub-step, dt = $dt" for dt in (0.125f0, 0.1f0)
    # probability 1 in every sub-step
    train = only(sample_spikes(1, fill(1000 / Float64(dt) * 1.01, 5), 10.0f0:1.0f0:14.0f0; dt))
    steps_per_ms = round(Int, 1 / dt)
    @test train == eltype(train).([10 + k / steps_per_ms for k in 1:5*steps_per_ms])
end

@testset "STTC of trains with different precisions" begin
    a, b = Float32[10, 50, 90], [11.0, 52.0, 300.0]
    @test STTC(a, b, 5.0f0, 0:1:400) == STTC(Float64.(a), b, 5.0f0, 0:1:400)
    @test STTC(b, a, 5.0f0, 0:1:400) == STTC(a, b, 5.0f0, 0:1:400)
end
