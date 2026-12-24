#=
A model can be partitioned at any time and continued serially after `gather!`: spikes in flight, plasticity variables, deferred weights,
stimulus positions and random stream all go across.

Inputs    networks run serially and in partitions, in turn.
Outputs   tests: the results equal those of one serial run.
=#
@isdefined(test_exact) || include("helpers.jl")

spike_times(E, I) = [Stimulus(SpikeTimeParameter(sort(rand(Float32, 1500) .* 100.0f0), rand(1:500, 1500)), E, :ge;
                               conn = (p = 0.1, μ = 2.0), N = 500)]
mixed_input(E, I) = [spike_times(E, I)..., PoissonStimulus(E, :ge; param = PoissonFixed(rate = 1kHz)), poisson_layers(E, I, :ge)...,
                     PoissonStimulus(I, :ge; param = PoissonVariable(; rate = counting_rate,
                                                                variables = Dict{Symbol,Any}(:n => 0, :list => Float32[])))]
function counting_rate(t, x)
    x[:n] += 1
    x[:n] % 100 == 0 && push!(x[:list], t)
    return x[:n] % 2 == 0 ? 2kHz : 1kHz
end

normalised(EE) = [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))]
scaled(EE) = [AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = 10ms, Wmin = 0.01, Wmax = 5.0))]
const CONTINUED = (
    "no delay" => () -> ei_network(; delay = :none, stimuli = mixed_input),
    "common delay" => () -> ei_network(; delay = 8, stimuli = mixed_input),
    "one delay per synapse" => () -> ei_network(; delay = :het, stimuli = mixed_input),
    "STDP, short-term rule, inhibitory rule, normalisation" =>
        () -> ei_network(; delay = :het, ltp = STDPTriplet(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(), meta = normalised),
    "deferred weights" => () -> ei_network(; delay = 8, ltp = vSTDPParameter(A_LTP = 1.0f-2, θ_LTP = -60.0f0), meta = scaled),
    "deferred weights, delayed potential" =>
        () -> ei_network(; delay = :none, ltp = vSTDPParameter(A_LTP = 1.0f-2, θ_LTP = -60.0f0, delay_uv = 0.7f0)),
    "dense voltage rule, delayed potential" => () -> ei_network(; delay = 8, ltp = vSTDPDenseParameter(delay_uv = 0.7f0)),
    "receptors with an explicit rise" =>
        () -> ei_network(; excitatory = N -> AdEx(; N, name = "E", synapse = PSM.ReceptorSynapse()), exc = :glu, inh = :gaba, μ_layer = 8.0),
    "receptors in a matrix" => () -> ei_network(; excitatory = N -> GLIF(; N, name = "E"), exc = :r1, inh = :r1, μ_layer = 150.0),
    "Tripod" => tripod_network,
    "turnover" => () -> ei_network(; delay = :het, ltp = vSTDPParameter(A_LTP = 1.0f-2, θ_LTP = -60.0f0), stp = MarkramSTPParameterEvent(),
                                   meta = EE -> [MetaPlasticity(RandomTurnover(τ = 7.0f0, threshold = 0.2f0, μ = 1.0f0), EE), normalised(EE)...]),
    ("random population, $name" => () -> source_network(source; stimuli = mixed_input) for (name, source) in pairs(SOURCES))...,
    "several random populations" => () -> source_network(SOURCES.sparse, SOURCES.dense_rates, SOURCES.common_rate, SOURCES.private_rates),
    ("relay driven by $input" => () -> relay_network(input) for input in (:layer, :private, :times, :synapse, :mixed))...,
    "relay, delayed" => () -> relay_network(:mixed; delay = :het),
    "rate units" => rate_network,
)

@testset "partition of a model that has run: $name" for (name, build) in CONTINUED
    A = run_serial!(build(); chunks = [40.0f0, 60.0f0], plastic = true)
    B, clock = build(), Time()
    run_serial!(B; chunks = [40.0f0], plastic = true, time = clock)
    pm = run_partitions!(B, 3; chunks = [60.0f0], plastic = true, time = clock)
    @test isempty(differences(A, B, pm))
    @test get_time(clock) ≈ 100
end

@testset "partition of a model that has run, scattered neurons: $name" for (name, build) in CONTINUED
    A = run_serial!(build(); chunks = [40.0f0, 60.0f0], plastic = true)
    B, clock = build(), Time()
    run_serial!(B; chunks = [40.0f0], plastic = true, time = clock)
    pm = run_partitions!(B, 3; chunks = [60.0f0], plastic = true, time = clock, assignment = assign(B, 3, random_exact_owners))
    @test isempty(differences(A, B, pm))
end

@testset "gather! and continue serially: $name, $(owners === nothing ? "contiguous" : "scattered") neurons" for (name, build) in CONTINUED,
                                                                                    owners in (nothing, random_exact_owners)
    A = run_serial!(build(); chunks = [40.0f0, 30.0f0, 30.0f0], plastic = true)
    B, clock = build(), Time()
    pm = run_partitions!(B, 3; chunks = [40.0f0, 30.0f0], plastic = true, time = clock, assignment = assign(B, 3, owners))
    gather!(pm)
    run_serial!(B; chunks = [30.0f0], plastic = true, time = clock)
    @test isempty(serial_differences(A, B))
    @test all(PSM.plasticity_value(a, :W) == PSM.plasticity_value(b, :W) for (a, b) in zip(A.C, B.C) if a isa SpikingSynapse)
    for (a, b) in zip(A.S, B.S)
        a isa PoissonStimulus && a.param isa PoissonVariable && @test a.param.variables == b.param.variables
        a isa SpikeTimeStimulus && @test (a.next_index, a.next_spike) == (b.next_index, b.next_spike)
    end
end

# What the serial run has left in the synapses (the queues of the spikes in flight) is out of date after the partitions have run.
@testset "serial, partitioned, serial again: $name" for (name, options) in (
    "one trace per synapse" => (; ltp = STDPTriplet(A3_minus = 1.0f-3), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(), meta = normalised),
    "traces that move" => (; ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(),
                           meta = EE -> [MetaPlasticity(RandomTurnover(τ = 7.0f0, threshold = 0.2f0, μ = 1.0f0), EE)]),
    "no rule, normalised" => (; meta = normalised))

    build() = ei_network(; delay = :het, options...)
    A = run_serial!(build(); chunks = [30.0f0, 40.0f0, 30.0f0], plastic = true)
    B, clock = build(), Time()
    run_serial!(B; chunks = [30.0f0], plastic = true, time = clock)
    gather!(run_partitions!(B, 3; chunks = [40.0f0], plastic = true, time = clock))
    run_serial!(B; chunks = [30.0f0], plastic = true, time = clock)
    @test isempty(serial_differences(A, B))
    @test A.C[1].W == B.C[1].W && isequal(PSM._traces_per_synapse(A.C[1]), PSM._traces_per_synapse(B.C[1]))
end

@testset "a partition with an exchange period does not take spikes in flight" begin
    net, clock = ei_network(; delay = 8), Time()
    run_serial!(net; chunks = [40.0f0], time = clock)
    @test_throws "in flight" partition(net.P, net.C, net.S, 2; dt = PDT, exchange = :block, time = clock)
end

@testset "partitioned again with other lists" begin
    build() = ei_network(; delay = :het, ltp = STDPGerstner(), stimuli = mixed_input)
    A = run_serial!(build(); chunks = [30.0f0, 30.0f0, 40.0f0], plastic = true)
    B, clock = build(), Time()
    for (owners, duration) in ((random_owners, 30.0f0), (nothing, 30.0f0), (descending_owners, 40.0f0))
        gather!(run_partitions!(B, 3; chunks = [duration], plastic = true, time = clock, assignment = assign(B, 3, owners)))
    end
    @test isempty(serial_differences(A, B))
end

@testset "steps of a run" begin
    # the number of steps is that of the serial loop, whatever the type of the duration
    for duration in (100.0f0, 100.0, 7.3, 0.25f0), plastic in (false, true)
        serial, clock = Time(), Time()
        run_serial!(ei_network(); chunks = [duration], plastic, time = serial)
        run_partitions!(ei_network(), 2; chunks = [duration], plastic, time = clock)
        @test (duration, plastic, get_step(clock)) == (duration, plastic, get_step(serial))
    end
end
