#=
One pair of spikes computed by hand, in a run of `train!`: delay 5 ms, presynaptic spike at 20 ms, which arrives at 25 ms.

Outputs   tests: a postsynaptic spike at 23 ms comes before the arrival (depression, 2 ms), one at 28 ms after it (potentiation, 3 ms).
=#
@isdefined(reference_run) || include("reference.jl")

# weight change of one synapse whose neurons fire once
function weight_change(; delay, tpre, tpost, dt)
    A, B = Identity(N = 1), Identity(N = 1)
    rule = STDPGerstner(A_pre = 1.0, A_post = -1.0, τpre = 20ms, τpost = 20ms, Wmax = 100.0, Wmin = 0.0)
    c = SpikingSynapse(A, B, :h; conn = fill(10.0f0, 1, 1), LTPParam = rule, delay_dist = ASM.Dirac(delay))
    c.g = zeros(Float32, 1)                                     # the synapse must not make its target fire: only the given spikes count
    fires_at(pop, t) = SpikeTimeStimulusIdentity(pop, :g; param = SpikeTimeParameter(; neurons = [1], spiketimes = [t]))
    train!([A, B], [c], [fires_at(A, tpre), fires_at(B, tpost)]; duration = 60ms, dt)
    return c.W[1] - 10
end

@testset "pre at 20 ms, delay 5 ms, dt $dt" for dt in (0.1f0, 0.125f0)
    change(tpost) = weight_change(; delay = 5.0, tpre = 20.0, tpost, dt)
    @test change(23.0) ≈ -exp(-2 / 20) atol = 1e-5
    @test change(28.0) ≈ exp(-3 / 20) atol = 1e-5
    @test change(25.0) == 0                                     # arrival and postsynaptic spike in one step do not interact
    @test weight_change(; delay = 0.0, tpre = 20.0, tpost = 23.0, dt) ≈ exp(-3 / 20) atol = 1e-5
end

# one presynaptic neuron, two targets: the first pair has a delay of 5 ms, the second none
@testset "one delay per pair, dt $dt" for dt in (0.1f0, 0.125f0)
    function changes(tpost)
        A, B = Identity(N = 1), Identity(N = 2)
        rule = STDPGerstner(A_pre = 1.0, A_post = -1.0, τpre = 20ms, τpost = 20ms, Wmax = 100.0, Wmin = 0.0)
        c = SpikingSynapse(A, B, :h; conn = fill(10.0f0, 2, 1), LTPParam = rule, delay_dist = ASM.Uniform(1.0, 2.0))
        c.param.delaytime = Float32[5, 0]
        c.g = zeros(Float32, 2)
        fires_at(pop, t) = SpikeTimeStimulusIdentity(pop, :g; param = SpikeTimeParameter(; neurons = collect(1:pop.N), spiketimes = fill(t, pop.N)))
        train!([A, B], [c], [fires_at(A, 20.0), fires_at(B, tpost)]; duration = 60ms, dt)
        return c.W .- 10
    end
    @test changes(23.0) ≈ [-exp(-2 / 20), exp(-3 / 20)] atol = 1e-5
    @test changes(28.0) ≈ [exp(-3 / 20), exp(-8 / 20)] atol = 1e-5
    @test changes(20.0) ≈ [-exp(-5 / 20), 0] atol = 1e-5
end
