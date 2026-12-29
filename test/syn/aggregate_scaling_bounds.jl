# AggregateScaling: bounds and speed of the target sum `WT`, sign of the weights, checks at construction.
# Expected values: the solution of τe dWT/dt = b (1 - y/Y) for a constant activity y. Below Wmax b = 1 - WT/Wmax in both directions; from Wmax on there is no
# growth and b = 1 for the decrease.
using SNNModels
using Test
using Random
using SNNModels.Distributions: Uniform
@load_units

const _AS_Y = 10Hz

# one neuron with the given input weights and a constant activity `ratio * Y` (`forward!`, which updates y, is not called)
function _as_run(weights, ratio, duration; Wmax = 250.0, Wmin = 0.5, dt = 0.125f0, τe = 100ms)
    pre, post = Identity(N = length(weights)), Identity(N = 1)
    syn = SpikingSynapse(pre, post, :g; conn = reshape(collect(Float64, weights), 1, :))
    scaling = AggregateScaling(1, [syn]; param = AggregateScalingParameter(1, _AS_Y; τe, Wmax, Wmin))
    scaling.y .= ratio * _AS_Y
    T = Time()
    lowest = Inf
    for _ in 1:round(Int, duration / dt)
        update_time!(T, dt)
        SNNModels.plasticity!(scaling, scaling.param, dt, T)
        lowest = min(lowest, scaling.WT[1])
    end
    return (; syn, scaling, lowest, total = sum(abs, syn.W))
end

@testset "AggregateScaling: above the target rate" begin
    # below Wmax: exponential departure from Wmax, rate (y/Y - 1) / (τe Wmax)
    for start in (0.1, 0.5, 0.9) .* 250
        r = _as_run(fill(start / 20, 20), 3.0, 500ms; τe = 50ms, Wmin = 0.1)
        @test r.scaling.WT[1] ≈ 250 - (250 - start) * exp(500 * 2 / (50 * 250)) rtol = 1e-4
        @test r.total ≈ r.scaling.WT[1] rtol = 1e-4
    end
    # from Wmax on: full speed, -2/50 per ms
    for start in (1.2, 2.0) .* 250
        r = _as_run(fill(start / 20, 20), 3.0, 500ms; τe = 50ms, Wmin = 0.1)
        @test r.scaling.WT[1] ≈ start - 20 rtol = 1e-4
    end
end

# τe dWT/dt as in SNNModels 2.6.4
_as_step_264(WT, y, Y, Wmax, τe, dt) = WT + dt * (1 - WT / Wmax) * (1 - y / Y) / τe

@testset "AggregateScaling: bit-identical to 2.6.4 between n Wmin and Wmax ($FT)" for FT in (Float32, Float64)
    Random.seed!(5)
    N = 200
    pre, post = Identity(N = 4, VFT = Vector{FT}), Identity(N = N, VFT = Vector{FT})
    start = 20 .+ 220 .* rand(FT, N)
    syn = SpikingSynapse(pre, post, :g; conn = repeat(start ./ 4, 1, 4))
    scaling = AggregateScaling(N, [syn]; param = AggregateScalingParameter(N, _AS_Y; τe = 100ms, Wmax = 250.0, Wmin = 0.5))
    (; Y, Wmax, τe) = scaling.param
    T, dt, expected, inside, same = Time{FT}(), FT(0.125), copy(scaling.WT), true, true
    for _ in 1:4000
        post.fire .= rand(N) .< 0.00125 * 2                          # 20 Hz, above the target of 10 Hz: growth and decrease
        update_time!(T, dt)
        SNNModels.forward!(scaling, scaling.param, dt, T)
        SNNModels.plasticity!(scaling, scaling.param, dt, T)
        expected .= _as_step_264.(expected, scaling.y, Y, Wmax, τe, dt)
        inside &= all(w -> 2 < w < Wmax, expected)
        same &= scaling.WT == expected
    end
    @test inside && same
    @test extrema(scaling.WT .- start) |> e -> e[1] < -1 && e[2] > 0  # both directions occur
end

@testset "AggregateScaling: from 2 Wmax at 10 times the target rate" begin
    # constant activity: down to the floor n Wmin
    r = _as_run(fill(25.0, 20), 10.0, 10_000ms; τe = 10ms)
    @test r.scaling.WT[1] == 10 && r.total ≈ 10
    # activity proportional to the input, 10 Y at 2 Wmax: it reaches the target rate, at WT = 50. The way out of the slow range just below Wmax
    # takes about 5 s (time constant τe Wmax / 4 = 0.6 s), the approach to 50 has the same time constant: 20 s in all
    pre, post = Identity(N = 20), Identity(N = 1)
    syn = SpikingSynapse(pre, post, :g; conn = fill(25.0, 1, 20))
    scaling = AggregateScaling(1, [syn]; param = AggregateScalingParameter(1, _AS_Y; τe = 10ms))
    T = Time()
    for _ in 1:160_000
        scaling.y .= 10 * _AS_Y * sum(syn.W) / 500
        update_time!(T, 0.125f0)
        SNNModels.plasticity!(scaling, scaling.param, 0.125f0, T)
    end
    @test sum(syn.W) ≈ 50 rtol = 1e-3
end

@testset "AggregateScaling: no mean drift at the target rate with Poisson spikes, WT = $fraction Wmax" for fraction in (0.1, 0.5, 0.9)
    # The mean of 1 - y/Y over a time D is that of 1 - n/(Y D), n the spike count: its standard deviation over N neurons is 1 / sqrt(N Y D).
    # N = 1000, Y = 10 Hz, D = 100 s: 0.001. Bound: 4 standard deviations.
    N, D, Y, Wmax, τe, dt = 1000, 100_000, _AS_Y, 250.0, 1e6, 1.0f0
    bound = 4 / sqrt(N * Y * D)
    pre, post = Identity(N = 1), Identity(N = N)
    syn = SpikingSynapse(pre, post, :g; conn = fill(fraction * Wmax, N, 1))
    scaling = AggregateScaling(N, [syn]; param = AggregateScalingParameter(N, Y; τe, Wmax, Wmin = 0.0))
    scaling.y .= Y
    Random.seed!(1)
    T, start = Time(; dt), copy(scaling.WT)
    for _ in 1:D
        for i in 1:N
            post.fire[i] = rand() < Y * dt
        end
        update_time!(T, dt)
        SNNModels.forward!(scaling, scaling.param, dt, T)
        SNNModels.plasticity!(scaling, scaling.param, dt, T)
    end
    drift = sum(scaling.WT .- start) / N * τe / D / (1 - fraction)      # in units of the factor 1 - WT/Wmax
    @test abs(drift) < bound
end

@testset "AggregateScaling: below the target rate the input grows to Wmax and not beyond" begin
    for start in (0.1, 0.5, 0.9) .* 250
        r = _as_run(fill(start / 20, 20), 0.5, 5000ms; τe = 10ms)
        @test r.scaling.WT[1] ≈ 250 - (250 - start) * exp(-5000 * 0.5 / (10 * 250)) rtol = 1e-3
    end
    r = _as_run(fill(25.0, 20), 0.0, 1000ms)                              # 500 > Wmax: no growth, no decrease
    @test r.scaling.WT[1] == 500
end

@testset "AggregateScaling: WT stays at or above n Wmin and grows from there at once" begin
    r = _as_run(fill(1.0, 100), 10.0, 5000ms)
    @test r.lowest == 50 && r.scaling.WT[1] == 50
    @test all(≈(0.5), r.syn.W)
    r.scaling.y .= 0
    T = Time()
    for _ in 1:8000
        update_time!(T, 0.125f0)
        SNNModels.plasticity!(r.scaling, r.scaling.param, 0.125f0, T)
    end
    @test sum(r.syn.W) ≈ 250 - 200 * exp(-1000 / (100 * 250)) rtol = 1e-3
    # the bound follows the number of inputs
    update_sparse_matrix!(r.syn, SNNModels.sparse(fill(0.5f0, 1, 100) .* (1:100 .<= 40)'))
    SNNModels.plasticity!(r.scaling, r.scaling.param)
    @test r.scaling.WTmin == [20.0]
end

@testset "AggregateScaling: negative weights are scaled like positive ones" begin
    w = [1.0, 2.0, 3.0, 4.0]
    up, down = _as_run(w, 3.0, 20ms), _as_run(-w, 3.0, 20ms)
    @test down.syn.W == -up.syn.W && up.syn.W != w
    mixed = _as_run([4.0, -3.0, 2.0, -1.0], 3.0, 20ms)
    @test sign.(mixed.syn.W) == [1, -1, 1, -1]
    @test mixed.total ≈ mixed.scaling.WT[1] rtol = 1e-5
end

@testset "AggregateScaling: checks at construction" begin
    @test_throws ArgumentError AggregateScalingParameter(3, 0Hz)
    @test_throws ArgumentError AggregateScalingParameter(3, -5Hz)
    @test_throws ArgumentError AggregateScalingParameter(; τa = 100ms, τe = 100ms, Y = Float32[0.01, 0.0])
    @test_throws ArgumentError AggregateScalingParameter(3, 5Hz; τe = 0ms)
    @test_throws ArgumentError AggregateScalingParameter(3, 5Hz; Wmin = 3.0, Wmax = 2.0)
    pre, post = Identity(N = 2), Identity(N = 2)
    syn = SpikingSynapse(pre, post, :g; conn = ones(2, 2))
    @test_throws ArgumentError AggregateScaling(2, [syn]; param = AggregateScalingParameter(1, 5Hz))
    @test_logs (:warn, r"input cannot grow") min_level = SNNModels.Logging.Warn AggregateScaling(2, [syn]; param = AggregateScalingParameter(2, 5Hz; Wmin = 1.0, Wmax = 2.0))
end

@testset "AggregateScaling announces the changes of the weights, also if its constructor did not" begin
    pre, post = Identity(N = 2), Identity(N = 1)
    syn = SpikingSynapse(pre, post, :g; conn = ones(1, 2), delay_dist = SNNModels.Uniform(1.0, 5.0))
    scaling = AggregateScaling(1, [syn]; param = AggregateScalingParameter(1, _AS_Y; τe = 100ms, Wmax = 250.0, Wmin = 0.5))
    syn.param.weights_change = false                             # as in a file of an earlier version
    SNNModels.plasticity!(scaling, scaling.param)
    @test syn.param.weights_change
end

# Files of 2.7.3 and earlier do not hold `weights_change`: a synapse that is rescaled or rewired gets it when the file is read, not at the first rescaling.
@testset "a loaded synapse knows that its weights change: $name" for (name, rule) in (
    "AggregateScaling" => (E, EE) -> AggregateScaling(E, [EE]; param = AggregateScalingParameter(E.N, _AS_Y)),
    "SynapseNormalization" => (E, EE) -> SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 10ms)),
    "Turnover" => (E, EE) -> MetaPlasticity(RandomTurnover(τ = 10ms), EE),
)
    E = IF(; N = 20)
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.5, μ = 1.0), delay_dist = Uniform(1ms, 3ms))
    model = compose(; E, EE, rule = rule(E, EE), silent = true)
    @test EE.param.weights_change
    EE.param.weights_change = false
    loaded = mktempdir() do path
        SNNsave(model; path, name = "model", info = (n = 1,), type = :model)
        SNNload(; path, name = "model", info = (n = 1,), type = :model).model
    end
    @test loaded.syn.EE.param.weights_change
end
