#=
Random structural turnover in partitions follows the serial rule: same draws, same moves between any two neurons of the network.

Inputs    networks with `RandomTurnover`, with several events per run, alone and with every other rule.
Outputs   tests: same structure, weights, delays and spikes as the serial run for every number of partitions.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(UserModels) || include("user_models.jl")

# 20 events in 100 ms
turnover(EE; τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0) = MetaPlasticity(RandomTurnover(; τ, threshold, μ), EE)
only_turnover(EE) = [turnover(EE)]
targets(net) = copy(net.C[1].I)

@testset "structure, weights and spikes equal the serial run" begin
    normalisation(EE) = SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))
    scaling(EE) = AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = 10ms, Wmin = 0.01, Wmax = 5.0))
    noise(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 2kHz)),
                   CurrentStimulus(I; param = CurrentNoise(I; I_dist = PSM.Normal(0.0, 50.0)))]
    # potentiation at every depolarised neuron, bounded below the mean of the new weights
    strong_vstdp(; kwargs...) = vSTDPParameter(; A_LTP = 1.0f-2, θ_LTP = -60.0f0, Wmax = 1.2f0, kwargs...)

    cases = (
        "no delay" => (; delay = :none, meta = only_turnover),
        "common delay" => (; delay = 8, meta = only_turnover),
        "one delay per synapse" => (; delay = :het, meta = only_turnover),
        "private noise after the events" => (; delay = :het, meta = only_turnover, stimuli = noise),
        "STDP" => (; delay = 8, meta = only_turnover, ltp = STDPGerstner()),
        "a trace that the rule does not read" => (; delay = :het, meta = only_turnover, ltp = STDPTriplet(A3_minus = 0.0f0)),
        "traces of an antisymmetric rule" => (; delay = :het, meta = only_turnover, ltp = STDPAntiSymmetric(A_x = 1.0f0, A_y = 1.0f0)),
        "stored efficacy" => (; delay = :het, meta = only_turnover, stp = MarkramSTPParameterEvent()),
        "deferred weights" => (; delay = :none, meta = only_turnover, ltp = strong_vstdp()),
        "deferred weights with delays" => (; delay = :het, meta = only_turnover, ltp = strong_vstdp(delay_uv = 0.7f0)),
        "dense voltage rule" => (; delay = 8, meta = only_turnover, ltp = vSTDPDenseParameter()),
        "before a normalisation" => (; delay = :het, meta = EE -> [turnover(EE), normalisation(EE)], ltp = STDPGerstner()),
        "after a normalisation" => (; delay = :het, meta = EE -> [normalisation(EE), turnover(EE; τ = 20.0f0)], ltp = STDPGerstner()),
        "with a scaling" => (; delay = 8, meta = EE -> [turnover(EE), scaling(EE)], ltp = strong_vstdp()),
        "two rules on one synapse" => (; delay = :het, meta = EE -> [turnover(EE), turnover(EE; τ = 15.0f0, μ = 0.3f0)]),
        "an event at every step" => (; delay = :het, meta = EE -> [turnover(EE; τ = 0.1f0, threshold = 0.01f0)]),
    )
    for (name, kw) in cases
        @testset "$name" begin
            A = test_exact(() -> ei_network(; kw...); plastic = true)
            @test targets(A) != targets(ei_network(; kw...))              # synapses have moved
        end
    end
end

@testset "sampling weights of the targets" begin
    # new targets only among the last neurons, which are in one partition
    build() = begin
        net = ei_network(; delay = :het, meta = only_turnover)
        net.C[5].p[1:250, :] .= 0
        net
    end
    A = test_exact(build; plastic = true)
    @test count(>(250), targets(A)) > 2count(>(250), targets(build()))
end

@testset "weights are copied bit for bit" begin
    # a subnormal weight and a negative zero go through an event, during which subnormal results are flushed to zero
    build() = begin
        net = ei_network(; meta = EE -> [turnover(EE; τ = 0.1f0, threshold = 0.05f0)])
        net.C[1].W .= ifelse.(isodd.(eachindex(net.C[1].W)), 1.0f-40, -0.0f0)
        net
    end
    A = run_serial!(build(); chunks = [1.0f0], plastic = true)
    B = build()
    pm = run_partitions!(B, 3; chunks = [1.0f0], plastic = true)
    @test reinterpret(UInt32, merged_weights(pm, 1)) == reinterpret(UInt32, A.C[1].W)
    @test count(==(reinterpret(UInt32, 1.0f-40)), reinterpret(UInt32, A.C[1].W)) > 100
end

@testset "partitions without synapses" begin
    # Few synapses with different delays, whose neurons fire often: the only synapses of a partition and the largest of its delays
    # move to another partition while spikes are in flight.
    build(ltp) = begin
        Random.seed!(3)
        E = IF(; N = 256, name = "E")
        W = PSM.sparse(collect(101:112), collect(1:12), fill(1.0f0, 12), 256, 256)
        EE = SpikingSynapse(E, E, :ge; conn = W, delay_dist = PSM.Distributions.Dirac(1.0f0), LTPParam = ltp, name = "EE")
        EE.param.delaytime = Float32[0.2k for k in 1:12]
        monitor!(E, :fire; RATE_SIZE...)
        input = PoissonStimulus(E, :ge; param = PoissonFixed(rate = 10kHz, μ = 3.0f0))
        return network([E], [EE, turnover(EE; τ = 3.0f0, threshold = 0.5f0)], [input])
    end
    for ltp in (NoLTP(), STDPGerstner(), STDPTriplet(A3_minus = 1.0f-3), vSTDPParameter(A_LTP = 1.0f-2, θ_LTP = -60.0f0))
        A = test_exact(() -> build(ltp); plastic = true)
        @test length(targets(A)) == 12 && targets(A) != targets(build(ltp))
    end
end

@testset "sim! does not rewire" begin
    build() = ei_network(; meta = only_turnover)
    A = test_exact(build; plastic = false)
    @test targets(A) == targets(build())
end

@testset "the original synapse is not modified by a run" begin
    net = ei_network(; delay = :het, meta = only_turnover, ltp = STDPGerstner())
    EE = net.C[1]
    before = deepcopy((EE.I, EE.colptr, EE.W, EE.param.delaytime))
    pm = run_partitions!(net, 3; plastic = true)
    @test (EE.I, EE.colptr, EE.W, EE.param.delaytime) == before
    @test merged_weights(pm, 1) != EE.W
end

@testset "negative control" begin
    # one weight changed by one unit in the last place
    build() = ei_network(; delay = :het, meta = only_turnover)
    A, B = run_serial!(build(); plastic = true), build()
    pm = partition(B.P, B.C, B.S, 3; dt = PDT)
    W = pm.parts[2].C[1].W
    W .= nextfloat.(W)
    train!(pm, 100.0f0; workers = available_workers(3), pin = false)
    @test !isempty(differences(A, B, pm))
end

@testset "an event sees the rule and the ends of the synapse" begin
    # the bounds of the weights are read from the rule, and whether the population projects onto itself from the targets
    rule = STDPGerstner(Wmax = 7.0f0)
    net = ei_network(; delay = :het, meta = only_turnover, ltp = rule)
    whole = only(partition(net..., 2; dt = PDT).turnovers).rule.synapse
    @test whole.LTPParam === net.C[1].LTPParam && whole.LTPParam.Wmax == 7
    @test whole.targets == net.C[1].targets && whole.targets !== net.C[1].targets
end

@testset "several workers" begin
    with_threads(4, "turnover events on 2, 3 and 4 threads") do
        build() = ei_network(; delay = :het, meta = EE -> [turnover(EE; τ = 0.5f0, threshold = 0.05f0)], ltp = STDPGerstner())
        A = run_serial!(build(); plastic = true)
        for (nparts, workers) in ((2, 2), (4, 4), (8, 3), (5, 2))
            B = build()
            pm = run_partitions!(B, nparts; workers, plastic = true)
            @test isempty(differences(A, B, pm))
        end
    end
end

@testset "refused with an exchange period" begin
    net = ei_network(; delay = 8, meta = only_turnover)
    @test_throws "RandomTurnover" partition(net.P, net.C, net.S, 2; dt = PDT, exchange = :block)
end

@testset "a rule of a user on a rewired synapse" begin
    # a state per neuron stays with the neurons
    A = test_exact(() -> ei_network(; ltp = UserModels.CountingRule(), meta = only_turnover); plastic = true, counts = (2, 3))
    @test targets(A) != targets(ei_network(; meta = only_turnover))

    # values per synapse: how they move is not known
    net = ei_network()
    net.C[1] = with_plasticity(net.C[1]; LTP = UserModels.BoundedRule(ones(Float32, length(net.C[1].W))))
    @test partition(net..., 2; dt = PDT) isa PartitionedModel
    push!(net.C, turnover(net.C[1]))
    @test_throws "synapse EE: `LTPParam.bound` holds one value per synapse, and the rule" partition(net..., 2; dt = PDT)
end
