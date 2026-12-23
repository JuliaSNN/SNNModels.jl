#=
Vectors of the populations that the connections and stimuli read and write.

Purpose   the slice of a synapse or stimulus is wired by name, the original holds the vectors themselves: they must be the same places.
Inputs    networks in which one reference of a synapse, stimulus or rule was replaced after the construction.
Outputs   tests: `partition` names the component and the field; the references that the constructors make are accepted for every kind of target.
=#
@isdefined(test_exact) || include("../helpers.jl")

refusal(f) = try
    f()
    "no error"
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
split_network(net, nparts = 2) = partition(net..., nparts; dt = PDT)

# The component `x` with another value of the field `field`, for the types that are immutable.
replaced(x::T, field::Symbol, value) where {T} = T((f === field ? value : getfield(x, f) for f in fieldnames(T))...)

@testset "refused: `$field` of a synapse is $what" for (field, what, expected, change!) in (
        (:g, "another receptor of its target", "`receptors.glu` of the population E", (c, net) -> c.g = net.P[1].receptors.gaba),
        (:g, "the receptor of a copy", "`receptors.glu` of the population E", (c, net) -> c.g = deepcopy(net.P[1]).receptors.glu),
        (:v_post, "the current of its target", "`v` of the population E", (c, net) -> c.v_post = net.P[1].I),
        (:v_post, "a copy", "`v` of the population E", (c, net) -> c.v_post = copy(c.v_post)),
        (:fireJ, "a copy", "`fire` of the population E", (c, net) -> c.fireJ = copy(c.fireJ)),
        (:fireI, "a copy", "`fire` of the population E", (c, net) -> c.fireI = copy(c.fireI)),
        (:pre_spikes, "the list of another population", "`spikes` of the population E", (c, net) -> c.pre_spikes = net.P[2].spikes),
        (:post_spikes, "the list of another population", "`spikes` of the population E", (c, net) -> c.post_spikes = net.P[2].spikes))
    net = ei_network(; ltp = vSTDPParameter())
    @test split_network(net) isa PartitionedModel
    change!(net.C[1], net)
    message = refusal(() -> split_network(net))
    @test startswith(message, "partition: synapse EE: the field `$field` is not $expected")
    @test occursin("build the component again", message)
end

@testset "a potential that no rule reads" begin
    net = ei_network()
    net.C[1].v_post = net.P[1].I
    @test split_network(net) isa PartitionedModel
end

@testset "refused: the target of a stimulus" begin
    E = IF(; N = 64, name = "E")
    layer = Stimulus(PoissonLayer(10Hz; N = 100), E, :ge; conn = (p = 0.1, μ = 1.0), name = "layer")
    private = PoissonStimulus(E, :ge; param = PoissonFixed(rate = 1kHz), name = "private")
    times = Stimulus(SpikeTimeParameter(Float32[1, 2], [1, 2]), E, :ge; conn = (p = 0.1, μ = 1.0), N = 2, name = "times")
    for s in (layer, private, times)
        @test split_network(network([E], [], [s])) isa PartitionedModel
        message = refusal(() -> split_network(network([E], [], [replaced(s, :g, E.receptors.gaba)])))
        @test startswith(message, "partition: stimulus $(s.name) ($(nameof(typeof(s)))): the field `g` is not `receptors.glu` of the population E")
    end

    # a current stimulus is wired by the vector: any state vector of its population, as in the serial run
    current(field) = replaced(CurrentStimulus(E; param = CurrentNoise(E), name = "current"), :I, field)
    @test split_network(network([E], [], [current(E.w)])).parts[1].S[1].I isa Vector
    @test occursin("current", refusal(() -> split_network(network([E], [], [current(IF(; N = 64).I)]))))
end

@testset "refused: a rule on a synapse that was replaced" begin
    normalisation(EE) = [SynapseNormalization([EE]; name = "norm", param = MultiplicativeNorm(τ = 20ms))]
    turnover(EE) = [MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0), EE; name = "moves")]
    scaling(EE) = [AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = 10ms, Wmin = 0.01, Wmax = 5.0))]

    # `with_plasticity` returns another synapse with the same weights: a normalisation of the old one still acts on them, a turnover does not
    changed(meta, ltp = STDPGerstner()) = (net = ei_network(; meta); net.C[1] = with_plasticity(net.C[1]; LTP = ltp); net)
    test_exact(() -> changed(normalisation); plastic = true, counts = (2,))
    @test occursin("moves (Turnover) acts on a synapse that is not that of the model", refusal(() -> split_network(changed(turnover))))
    # nor does a normalisation that reads weights whose updates are deferred by the new rule
    @test occursin("norm (SynapseNormalization) acts on a synapse", refusal(() -> split_network(changed(normalisation, vSTDPParameter()))))

    net = ei_network(; meta = scaling)
    @test split_network(net) isa PartitionedModel
    net.C[5] = replaced(net.C[5], :fire, copy(net.C[5].fire))
    @test occursin("connection AggregateScaling: the field `fire` is not `fire` of the population E", refusal(() -> split_network(net)))
end

@testset "accepted: the targets of every kind of population" begin
    potentiation = iSTDPPotential()                                         # reads the potential
    onto(p, target...) = (X = IF(; N = 32); network([X, p], [SpikingSynapse(X, p, target...; conn = (p = 0.2, μ = 1.0), LTPParam = potentiation)]))
    for net in (onto(AdEx(; N = 64), :gi), onto(GLIF(; N = 64), :r1), onto(HH(; N = 64), :gi), onto(IZ(; N = 64), :gi),
                onto(ExtendedIF(; N = 64), :gi), onto(MorrisLecar(; N = 64), :gi), onto(Identity(; N = 64), :g), onto(Identity(; N = 64), :h),
                onto(Tripod(; N = 64), :gaba, :d1), onto(BallAndStick(; N = 64), :gaba, :d), onto(Multipod(; N = 64), :gaba, :d2))
        @test refusal(() -> split_network(net)) == "no error"
    end
end

# The receptors `:r1`, `:r2` of a population with alpha receptors are row views of one matrix: a copy of one is not the memory of the population.
@testset "refused: a copy of a receptor that is a view" begin
    function glif_with(make)
        net = alpha_network(:glif, E -> make(E))
        return net
    end
    balanced(E) = [Stimulus(BalancedParameter(r0 = 2kHz, w = 5.0), E, :r1, :r2)]
    rates(E) = (S = SigmoidRate(; N = 100, name = "S"); [S, RateSpikeSynapse(S, E, :r1; conn = (p = 0.3, μ = 100.0), name = "SE")])

    net = glif_with(balanced)
    @test split_network(net) isa PartitionedModel
    s = net.S[1]
    net.S[1] = BalancedStimulus(; GT = Vector{Float32}, GIT = typeof(s.gi), s.param, s.N, ge = copy(s.ge), s.gi, s.r, s.noise, s.targets)
    @test occursin("a target of the stimulus Balanced", refusal(() -> split_network(net)))

    net = glif_with(rates)
    @test split_network(net) isa PartitionedModel
    c = net.C[end]
    net.C[end] = RateSpikeSynapse(; GT = Vector{Float32}, c.name, c.param, c.colptr, c.I, c.W, c.rJ, g = copy(c.g), c.targets)
    @test occursin("connection SE: the field `g` has the type Vector{Float32}", refusal(() -> split_network(net)))
end
