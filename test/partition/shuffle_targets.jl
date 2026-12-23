#=
`shuffle_targets!` between two runs, and partitions made after it.

Inputs    networks with plasticity and every delay kind, and a multi-receptor synapse, shuffled at the start or with spikes in flight.
Outputs   tests: the partitioned run after the shuffle equals the serial one bit for bit, and so does the continuation after `gather!`.
=#
@isdefined(test_exact) || include("helpers.jl")

function shuffled_receptor_network()
    Random.seed!(4)
    E = GLIF(; N = 300, name = "E", param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0]))
    n = 6000
    EE = SpikingSynapse(E, E; i = rand(1:300, n), j = rand(1:300, n), w = 60 .+ 120 .* randn(n), receptor = rand(1:3, n), delaytime = rand(0:17, n) .* PDT,
                        name = "EE")
    monitor!(E, :fire; monitor_rate = 500Hz, monitor_time = 200ms)
    return network([E], [EE], [Stimulus(PoissonLayer(20Hz, N = 500), E, :r1; conn = (p = 0.1, μ = 300.0))])
end

const SHUFFLED_NETWORKS = (
    "STDP, no delay" => () -> ei_network(; delay = :none, ltp = STDPGerstner()),
    "STDP, common delay" => () -> ei_network(; ltp = STDPGerstner()),
    "STDP and short-term rule, delay per synapse" => () -> ei_network(; delay = :het, ltp = STDPTriplet(), stp = MarkramSTPParameterEvent()),
    "vSTDP" => () -> ei_network(; ltp = vSTDPParameter()),
    "no rule, common delay" => () -> ei_network(),
    "multi-receptor synapse" => shuffled_receptor_network,
)
shuffle_all!(net) = (foreach(c -> shuffle_targets!(c; rng = Xoshiro(7)), net.C); net)

@testset "partitioned == serial after a shuffle: $name" for (name, build) in SHUFFLED_NETWORKS
    test_exact(() -> shuffle_all!(build()); plastic = true, counts = (2, 3))
end

@testset "shuffle with spikes in flight, between two runs: $name" for (name, build) in SHUFFLED_NETWORKS
    durations = (20.0f0, 30.0f0, 20.0f0)
    A, clock = build(), Time()
    for (k, duration) in enumerate(durations)
        k == 2 && shuffle_all!(A)
        run_serial!(A; chunks = [duration], plastic = true, time = clock)
    end

    # partitions, gathered; the shuffle; other partitions, gathered; the serial loop. The slices keep the rounding of vSTDP (blocks of 16 neurons)
    B, clock = build(), Time()
    for (duration, nparts, owners) in zip(durations, (3, 2), (random_exact_owners, nothing))
        nparts == 2 && shuffle_all!(B)
        gather!(run_partitions!(B, nparts; chunks = [duration], plastic = true, time = clock, assignment = assign(B, nparts, owners)))
    end
    run_serial!(B; chunks = [durations[3]], plastic = true, time = clock)
    @test !isempty(fire_events(A.P[1])[1]) && serial_differences(A, B) == String[]
end
