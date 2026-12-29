#=
A partitioned run equals the serial run bit for bit: spikes, records, neuron state, weights, structure and plasticity variables.

Inputs    networks with every supported population, plasticity rule, normalisation, delay and deterministic stimulus.
Outputs   tests, with negative controls that show that a difference of one unit in the last place is seen.
=#
@isdefined(test_exact) || include("helpers.jl")

@testset "delays and exchange modes" begin
    for delay in (:none, 8, :het)
        test_exact(() -> ei_network(; delay))
    end
    for delay in (8, :het)      # the length of a run is a multiple of the exchange period, 8 steps or 0.5 to 0.6 ms
        test_exact(() -> ei_network(; delay); exchange = :block, chunks = [96.0f0], split = [36.0f0, 60.0f0])
    end
    test_exact(tripod_network)
end

@testset "a synapse with very few entries" begin
    # a slice with one synapse must not be taken for a synapse with one common delay
    build() = begin
        net = ei_network(; delay = 8)
        E = net.P[1]
        W = PSM.sparse([1, 40, 41, 290], [3, 3, 7, 9], fill(3.0f0, 4), 300, 300)
        few = SpikingSynapse(E, E, :ge; conn = W, delay_dist = PSM.Distributions.Dirac(1.0f0), name = "few")
        few.param.delaytime = Float32[0.3, 0.5, 1.1, 0.8]
        push!(net.C, few)
        net
    end
    test_exact(build)
end

@testset "stored efficacy without a short-term rule, empty connection" begin
    build() = begin
        net = ei_network(; delay = 8)
        PSM.materialize_efficacy!(net.C[1]) .= rand(Float32, length(net.C[1].W))
        push!(net.C, EmptySynapse())
        net
    end
    test_exact(build)
end

@testset "populations" begin
    populations = (
        (; excitatory = N -> AdEx(; N, name = "E"), μ_layer = 10.0),
        (; excitatory = N -> ExtendedIF(; N, name = "E")),
        (; excitatory = N -> GLIF(; N, name = "E"), exc = :r1, inh = :r1, μ_layer = 150.0),
        (; excitatory = N -> HH(; N, name = "E")),
        (; excitatory = N -> IZ(; N, name = "E")),
        (; excitatory = N -> MorrisLecar(; N, name = "E"), μ_layer = 40.0),
    )
    for kw in populations
        @testset "$(nameof(typeof(kw.excitatory(1))))" begin
            test_exact(() -> ei_network(; kw...))
        end
    end
    @testset "BallAndStick" begin
        test_exact(() -> dendritic_network(N -> BallAndStick(; N, name = "E"), (:d,), [:v_s, :v_d]))
    end
    @testset "Multipod" begin
        test_exact(() -> dendritic_network(N -> Multipod(; N, name = "E"), (:d1, :d2), [:v_s, :v_d1, :v_d2]))
    end
end

@testset "plasticity rules" begin
    for rule in (STDPGerstner, STDPTriplet, STDPWeightDependent, STDPAntiSymmetric, STDPSymmetric, STDPMexicanHat, STDPConfavreux2025,
                 vSTDPParameter, vSTDPDenseParameter)
        @testset "$rule" begin
            A = test_exact(() -> ei_network(; ltp = rule()); plastic = true)
            @test PSM.plasticity_value(A.C[1], :W) != ei_network(; ltp = rule()).C[1].W      # the rule acted
        end
    end
    for rule in (iSTDPRate, iSTDPPotential)
        @testset "$rule" begin
            A = test_exact(() -> ei_network(; ltpI = rule()); plastic = true)
            @test A.C[3].W != ei_network(; ltpI = rule()).C[3].W
        end
    end
    heterogeneous = MarkramSTPParameterHet(τD = fill(200.0f0, 300), τF = fill(1500.0f0, 300), U = Float32.(range(0.1, 0.7; length = 300)))
    for rule in (MarkramSTPParameterTimestep(), MarkramSTPParameterEvent(), heterogeneous)
        @testset "$(nameof(typeof(rule)))" begin
            A = test_exact(() -> ei_network(; stp = rule); plastic = true)
            @test A.C[1].ρ != ei_network(; stp = rule).C[1].ρ
        end
    end
    @testset "delayed potential of vSTDP" begin
        for rule in (vSTDPParameter(delay_uv = 0.7f0), vSTDPDenseParameter(delay_uv = 0.7f0))
            test_exact(() -> ei_network(; ltp = rule); plastic = true)
        end
    end
end

@testset "normalisation and scaling" begin
    scaling(EE) = AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = 10ms, Wmin = 0.01, Wmax = 5.0))
    normalisation(param) = EE -> [SynapseNormalization([EE]; param)]
    for meta in (normalisation(MultiplicativeNorm(τ = 20ms)), normalisation(AdditiveNorm(τ = 20ms)), EE -> [scaling(EE)])
        for ltp in (STDPGerstner(), vSTDPParameter())
            test_exact(() -> ei_network(; ltp, meta); plastic = true)
        end
    end
    # all kinds of rules together
    test_exact(() -> ei_network(; ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(),
                                meta = normalisation(MultiplicativeNorm(τ = 20ms))); plastic = true)
end

@testset "deterministic stimuli" begin
    constant(p) = CurrentStimulus(p; param = CurrentNoise(p; I_base = 385.0))
    test_exact(() -> ei_network(; stimuli = (E, I) -> [constant(E), constant(I)]))

    spike_times(E, I) = [Stimulus(SpikeTimeParameter(sort(rand(Float32, 1500) .* 100.0f0), rand(1:500, 1500)), E, :ge;
                                  conn = (p = 0.1, μ = 2.0), N = 500)]
    test_exact(() -> ei_network(; stimuli = spike_times))
    test_exact(() -> ei_network(; stimuli = (E, I) -> [EmptyStimulus(), poisson_layers(E, I, :ge)...]))
end

@testset "negative controls: the comparison sees small differences" begin
    build(; seed = 1) = ei_network(; seed, ltp = STDPGerstner())
    A = run_serial!(build(); plastic = true)

    # another seed
    B = build(seed = 2)
    @test !isempty(differences(A, B, run_partitions!(B, 3; plastic = true)))

    # one weight changed by one unit in the last place, in one partition
    B = build()
    pm = partition(B.P, B.C, B.S, 3; dt = PDT)
    W = pm.parts[2].C[1].W
    W[10] = nextfloat(W[10])
    train!(pm, 100.0f0; workers = available_workers(3), pin = false)
    @test !isempty(differences(A, B, pm))
end

@testset "several workers" begin
    with_threads(4, "partitions on 2, 3 and 4 threads") do
        build() = ei_network(; ltp = STDPGerstner())
        A = run_serial!(build(); plastic = true)
        for (nparts, workers) in ((2, 2), (3, 3), (4, 4), (8, 3), (8, 4), (4, 1)), pin in (false, true)
            B = build()
            pm = partition(B.P, B.C, B.S, nparts; dt = PDT)
            train!(pm, 100.0f0; workers, pin)
            @test isempty(differences(A, B, pm))
        end
    end
end
