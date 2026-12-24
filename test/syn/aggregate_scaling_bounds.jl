# AggregateScaling: bounds and speed of the target sum `WT`, sign of the weights, checks at construction.
# Expected values: the solution of τe dWT/dt = b (1 - y/Y) for a constant activity y, with b = 1 - WT/Wmax for growth and b = 1 for decrease.
using SNNModels
using Test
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

@testset "AggregateScaling: above the target rate the input falls at a speed that does not depend on it" begin
    for start in (0.1, 0.5, 0.9, 1.0, 2.0) .* 250
        r = _as_run(fill(start / 20, 20), 3.0, 500ms; τe = 50ms, Wmin = 0.1)          # dWT/dt = -2/50 per ms
        @test r.scaling.WT[1] ≈ start - 20 rtol = 1e-4
        @test r.total ≈ r.scaling.WT[1] rtol = 1e-4
    end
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
