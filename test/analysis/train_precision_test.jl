#=
Precision of spike trains
=========================

Purpose: spike times are Float64 everywhere. A statistic of a population is the statistic of its `spiketimes`; the functions that return
times return Float64; Float32 trains (a user's data, `spiketimes(Float32, p)`) are accepted by all of them; the generators draw the same
random numbers as with Float32 times.

Inputs: a Poisson population on the 0.1 ms and 0.125 ms grids, started at 0 and at 24 h.
Outputs: test results.
=#
using SNNModels
using Test
using Random
using SNNModels.Distributions
using SNNModels.StatsBase
@load_units

function _recorded_poisson(start, dt; N = 12, duration = 2000.0)
    Random.seed!(41)
    p = PoissonPopulation(; N, param = PoissonParameter(30Hz), name = "p")
    monitor!(p, [:fire])
    sim!([p]; duration, dt, time = Time(start; dt))
    return p
end

# statistics of a population or of its trains `x`, on the window that starts at `t0`
const _STATISTICS = (
    "firing_rate" => (x, t0) -> first(firing_rate(x; interval = (t0+0.0):5.0:(t0+2000.0), interpolate = false)),
    "firing_rate, interpolated" => (x, t0) -> collect(first(firing_rate(x; interval = (t0+0.0):5.0:(t0+2000.0)))),
    "firing_rate, time average" => (x, t0) -> first(firing_rate(x; interval = (t0+0.0):5.0:(t0+2000.0), time_average = true)),
    "bin_spiketimes" => (x, t0) -> first(bin_spiketimes(x; interval = (t0+0.0):1.0:(t0+2000.0))),
    "isi" => (x, t0) -> isi(x),
    "CV" => (x, t0) -> SNNModels.CV(x),
    "ISI_CV" => (x, t0) -> ISI_CV(x),
    "ISI_CV2" => (x, t0) -> ISI_CV2(x),
    "FanoFactor" => (x, t0) -> FanoFactor(x; interval = (t0+0.0):50.0:(t0+2000.0)),
    "STTC" => (x, t0) -> STTC(x, 5ms, (t0+0.0):1.0:(t0+2000.0)),
)

@testset "Statistics of a population are those of its trains: $name, dt = $dt" for (name, f) in _STATISTICS, dt in (0.1f0, 0.125f0)
    p, late = _recorded_poisson(0.0, dt), _recorded_poisson(86_400_000.0, dt)
    trains = spiketimes(p)
    @test isequal(f(p, 0.0), f(trains, 0.0))
    @test isequal(f(late, 86_400_000.0), f(spiketimes(late), 86_400_000.0))
    # the same at 24 h, where a time is known to 1.5e-8 ms
    @test all(isapprox.(f(late, 86_400_000.0), f(p, 0.0); atol = 1e-6))
    # Float32 trains are accepted; at 0.125 ms they hold the same numbers (at 0.1 ms a spike on a bin edge can fall in the other bin)
    from_float32 = f(spiketimes(Float32, p), 0.0)
    @test size(from_float32) == size(f(p, 0.0))
    dt == 0.125f0 && @test all(isapprox.(from_float32, f(p, 0.0); atol = 1e-6))
    @test eltype(f(p, 0.0)) == eltype(f(late, 86_400_000.0))
end

@testset "Types and values of the returned times: dt = $dt" for dt in (0.1f0, 0.125f0)
    p = _recorded_poisson(0.0, dt)
    trains, small = spiketimes(p), spiketimes(Float32, p)
    @test Spiketimes === Vector{Vector{Float64}}
    @test trains isa Spiketimes && spiketimes(Float64, p) == trains && small isa Vector{Vector{Float32}}
    # on the grid of time steps, exactly
    steps_per_ms = round(Int, 1 / dt)
    @test all(t -> t == round(t * steps_per_ms) / steps_per_ms, reduce(vcat, trains))
    @test small == [Float32.(st) for st in trains]
    @test spiketimes([p, p]) isa Spiketimes && spiketimes((; p)) == trains && spiketimes(Float32, [p]) == small
    @test first(SNNModels.spiketimes_split([p, p])) isa Vector{Spiketimes}
    @test Spiketimes(small) isa Spiketimes && Spiketimes([Float32[1, 2]]) == [[1.0, 2.0]]
    @test record(p, :spiketimes) == trains

    # the functions that return times return Float64, for both precisions of the input
    for x in (trains, small)
        @test isi(x) isa Spiketimes && isi(x[1]) isa Vector{Float64}
        @test merge_spiketimes(x) isa Vector{Float64} && issorted(merge_spiketimes(x)) && length(merge_spiketimes(x)) == sum(length, x)
        @test merge_spiketimes([deepcopy(x), deepcopy(x)]; start = 2000.0) isa Spiketimes
        @test spikes_in_interval(x, [100.0, 500.0]) isa Spiketimes
        @test spikes_in_intervals(x, [[100.0, 500.0], [500.0, 900.0]]) isa Vector{Spiketimes}
        @test interval_standard_spikes(x, [100.0, 500.0]) isa Spiketimes
        @test SpikeTimeParameter(x).spiketimes isa Vector{Float64}
        # in place: the type of the argument, computed in Float64
        T = eltype(x[1])
        for shift! in (y -> shift_spikes!(y, -10.3), y -> relative_time!(y, 10.3), y -> interval_standard_spikes!(y, [10.3, 20.0]))
            y = deepcopy(x); shift!(y)
            @test y isa Vector{Vector{T}} && y == [T.(Float64.(st) .- 10.3) for st in x]
        end
    end
    @test isi(p) isa Spiketimes && isi(p) == diff.(trains)
    # a merge of consecutive runs is exact, also from trains that are rounded in place
    merged = merge_spiketimes([deepcopy(trains), deepcopy(trains)]; start = 86_400_000.0)
    @test merged == [vcat(st, st .+ 86_400_000.0) for st in trains]
end

@testset "Spike list from trains" begin
    # one method for both precisions; a Float32 time is read as its decimal value
    @test SpikeTimeParameter([[2.3], [0.1, 3.5]]).spiketimes == [0.1, 2.3, 3.5]
    @test SpikeTimeParameter([[2.3f0], [0.1f0, 3.5f0]]).spiketimes == [0.1, 2.3, 3.5]
    @test SpikeTimeParameter([[2.3f0], [0.1f0, 3.5f0]]).neurons == [2, 1, 2]
end

@testset "Perturbation windows with $T trains in the layout before 1.9.2" for T in (Float32, Float64)
    E = IF(N = 2, name = "E")
    window = Dict{String,Any}("interval" => T[10, 20], "data" => [T[12.5, 13], T[]])
    E.records[:perturbation] = Dict{Symbol,Any}(:fire => Dict{String,Any}("kick" => Dict(1 => window)))
    compact_perturbation_records!(E)
    @test E.records[:perturbation][:fire]["kick"][1]["data"]::Spiketimes == [[12.5, 13.0], []]
end

# ── Generators ───────────────────────────────────────────────────────────────
# The generators as they were with Float32 times (SNNModels 2.6.2): reference for the random numbers drawn. `sample_spikes` added up `dt` in
# Float32; here the time is that of the sub-step, rounded to Float32.
function _sample_spikes_float32(N, rate, interval; dt)
    trains = [Float32[] for _ in 1:N]
    step_number = 0
    for i in eachindex(interval), _ in 1:step(interval)/dt
        step_number += 1
        t = Float32(interval[1] + step_number * dt)
        for n in 1:N
            rand() < rate[i] * Hz * dt * 1.0f0 && push!(trains[n], t)
        end
    end
    return trains
end

function _infer_spikes_float32(n_spikes, interval; dt)
    train = Float32[]
    for i in eachindex(interval)
        local_interval = Float32(interval[i]) .+ (dt:dt:step(interval))
        n_spikes[i] > 0 && append!(train, StatsBase.sample(local_interval, n_spikes[i]; replace = false))
    end
    return train
end

@testset "Generators: same random numbers, times in Float64: dt = $dt" for dt in (0.1f0, 0.125f0)
    interval = 0.0f0:10.0f0:990.0f0
    rate = rand(MersenneTwister(2), 100) .* 80
    same(x, y) = length.(x) == length.(y) && all(all(abs.(a .- b) .< 1e-3) for (a, b) in zip(x, y))

    Random.seed!(7); new = sample_spikes(5, rate, interval; dt)
    Random.seed!(7); old = _sample_spikes_float32(5, rate, interval; dt)
    @test new isa Spiketimes && same(new, old) && sum(length, new) > 100

    counts = rand(MersenneTwister(3), 0:4, 3, 100)
    Random.seed!(8); new = [only(infer_spikes(counts[i, :], interval; dt)) for i in 1:3]
    Random.seed!(8); old = [_infer_spikes_float32(counts[i, :], interval; dt) for i in 1:3]
    @test new isa Spiketimes && same(new, old) && length.(new) == vec(sum(counts, dims = 2))
    @test infer_spiketimes(counts, interval; dt, seed = 8) == new == sample_inputs(1, counts, interval; dt, seed = 8)

    rates = Float64.(counts) .* 10
    Random.seed!(9); old = reduce(vcat, [_sample_spikes_float32(2, rates[i, :], interval; dt) for i in 1:3])
    new = sample_inputs(2, rates, interval; dt, seed = 9)
    @test new isa Spiketimes && same(new, old)

    spikes = BitMatrix(rand(MersenneTwister(4), Bool, 3, 100))
    new = sample_inputs(1, spikes, interval; rate_factor = 1, dt)
    @test new isa Spiketimes && new == [Float64.(interval[findall(spikes[i, :])]) for i in 1:3]
end
