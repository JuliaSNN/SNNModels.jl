#=
`partition(model, 1; dt)`: the serial loop runs on the original model.

Inputs    networks with random input, plasticity and turnover; components that only the serial loop supports.
Outputs   tests: results of the serial run for every option, the original objects are used, and the random stream follows the rules of
          several partitions.
=#
@isdefined(test_exact) || include("helpers.jl")

mixed_input(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 1kHz)), poisson_layers(E, I, :ge)...,
                     CurrentStimulus(I; param = CurrentNoise(I; I_base = 300.0, I_dist = PSM.Normal(0.0, 50.0)))]
rewired(EE) = [MetaPlasticity(RandomTurnover(τ = 7.0f0, threshold = 0.2f0, μ = 1.0f0), EE),
               SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))]
rich_network(; kwargs...) = ei_network(; delay = 8, stimuli = mixed_input, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(),
                                       meta = rewired, kwargs...)

@testset "equals the serial run: $exchange, $streams, plastic = $plastic" for exchange in (:in_step, :block),
        streams in (:replay, :independent), plastic in (false, true)

    A = run_serial!(rich_network(); plastic, chunks = [40.0f0, 60.0f0])
    expected = copy(Random.default_rng())
    B = rich_network()
    before = copy(Random.default_rng())
    pm = run_partitions!(B, 1; plastic, exchange, streams, chunks = [40.0f0, 60.0f0])
    @test isempty(differences(A, B, pm))
    @test get_step(pm.time) == 1000

    # the stream of the caller moves at `gather!` only, to that of the serial run
    @test copy(Random.default_rng()) == before != expected
    gather!(pm)
    @test copy(Random.default_rng()) == expected
end

@testset "the stream is that of the call of `partition`" begin
    # draws of the caller between the runs do not matter, and two models receive the same numbers
    run(net) = begin
        pm = partition(net.P, net.C, net.S, 1; dt = PDT)
        rand(7)
        sim!(pm, 10.0f0)
        rand(3)
        sim!(pm, 10.0f0)
        net.P[1].v
    end
    A = run_serial!(rich_network(); chunks = [20.0f0])
    @test run(rich_network()) == A.P[1].v

    # `seed` as `Random.seed!` before the call
    seeded(; kwargs...) = (net = rich_network(); pm = partition(net.P, net.C, net.S, 1; dt = PDT); sim!(pm, 20.0f0; kwargs...); net.P[1].v)
    serial = rich_network()
    Random.seed!(7)
    run_serial!(serial; chunks = [20.0f0])
    @test seeded(; seed = 7) == serial.P[1].v != seeded()
end

@testset "no copy, no exchange" begin
    net = rich_network()
    clock = Time()
    pm = partition(net.P, net.C, net.S, 1; dt = PDT, time = clock)
    whole = only(pm.parts)
    @test all(map(===, whole.P, net.P)) && all(map(===, whole.C, net.C)) && all(map(===, whole.S, net.S))
    @test whole.time === clock && isempty(whole.proxies) && isempty(pm.outboxes) && isempty(whole.firelogs)

    train!(pm, 20.0f0)
    @test get_time(clock) ≈ 20
    @test merged_weights(pm, 1) == PSM.plasticity_value(net.C[1], :W)
    recorded = length.(fire_events(net.P[1]))
    merge_records!(pm)                                   # nothing to merge
    @test length.(fire_events(net.P[1])) == recorded
end

@testset "from a model" begin
    build() = begin
        Random.seed!(1)
        E = IF(N = 64)
        compose(; E, input = Stimulus(PoissonFixed(rate = 3kHz), E, :ge), silent = true)
    end
    serial, model = build(), build()
    Random.seed!(2)
    sim!(serial, 20.0f0; dt = PDT)
    Random.seed!(2)
    sim!(partition(model, 1; dt = PDT), 20.0f0)
    @test serial.pop.E.v == model.pop.E.v && get_time(serial) == get_time(model)
end

@testset "components that are not supported by several partitions" begin
    build() = begin
        Random.seed!(1)
        R, E = Rate(N = 20), IF(N = 100, name = "E")
        EE = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 1.0))
        S = [Stimulus(BalancedParameter(r0 = 1kHz), E, :ge), Stimulus(PoissonLayer(20Hz, N = 100), E, :ge; conn = (p = 0.2, μ = 2.0))]
        monitor!(E, [(:v, [1, 5, 7])]; SAMPLE_SIZE...)
        monitor!(EE, [:W]; SAMPLE_SIZE...)
        network([R, E], [EE, MetaPlasticity(ActivityDependentTurnover(τ = 50.0f0), EE)], S)
    end
    A, B = run_serial!(build(); plastic = true, chunks = [40.0f0]), build()
    @test_throws ArgumentError partition(B.P, B.C, B.S, 2; dt = PDT)
    pm = partition(B.P, B.C, B.S, 1; dt = PDT)
    train!(pm, 40.0f0)
    @test isempty(population_differences(A, (; parts = [(; P = B.P)])))
    @test isempty(record_differences(A, B))
    @test A.C[1].W == B.C[1].W
    @test same(dense_samples(A.C[1], :W), dense_samples(B.C[1], :W))
end

@testset "options" begin
    net = rich_network()
    @test_throws "streams must be" partition(net.P, net.C, net.S, 1; dt = PDT, streams = :shared)
    @test_throws "exchange must be" partition(net.P, net.C, net.S, 1; dt = PDT, exchange = :never)
    # one partition is one thread, as for the others
    @test_throws "neurons_per_thread" PSM.with_neurons_per_thread(() -> partition(net.P, net.C, net.S, 1; dt = PDT), 128)
    @test_throws "workers" sim!(partition(net.P, net.C, net.S, 1; dt = PDT), 1.0f0; workers = 2)
end
