#=
Objects that two components hold in common.

Purpose   in a serial run, what one component writes in a common object the other one reads; in partitions each has its own part or copy.
Inputs    networks whose components share a state, a parameter or a synaptic model.
Outputs   tests: `partition` names both components if a run may change the object; objects that no run changes are accepted, partitioned == serial.
=#
@isdefined(test_exact) || include("../helpers.jl")
@isdefined(UserModels) || include("../user_models.jl")
using .UserModels: FixedGainParameter, GainParameter, Leaky, LeakyParameter, Reader

refusal(f) = try
    f()
    "no error"
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
split_network(net, nparts = 2; kwargs...) = partition(net..., nparts; dt = PDT, kwargs...)

# ---- refused ---------------------------------------------------------------------------------------------------------------------

const COMMON_VECTOR = zeros(Float32, 64)
if_with(name; kwargs...) = IF(; N = 64, name, kwargs...)
leaky_with(name, param) = Leaky(; N = 64, name, param)
rate_of(vector) = PoissonVariable(; rate = (t, x) -> x[:level][1], variables = Dict{Symbol,Any}(:level => vector))
driven(p, param) = PoissonStimulus(p, p isa Leaky ? :g : :ge; param, name = "input")

# Parameters with one value per neuron; the thresholds are the vector `Vt` itself.
function thresholds(Vt)
    param = PSM.make_heterogeneous(AdExParameter(), length(Vt); a = PSM.Uniform(2.0f0, 5.0f0))
    param.Vt = Vt
    return param
end
# The network of `ei_network` with a second synapse E -> E that holds the weights of the first.
function common_weights(; kwargs...)
    net = ei_network(; kwargs...)
    (E, EE) = (net.P[1], net.C[1])
    structure = PSM.SparseMatrixCSC(300, 300, Int.(EE.colptr), Int.(EE.I), copy(EE.W))
    push!(net.C, SpikingSynapse(E, E, :ge; conn = structure, name = "second"))
    net.C[end].W = EE.W
    return net
end

# (description, network, the two places that the message must name)
const SHARING = (
    ("the state of two populations",
     () -> network([if_with("A"; I = COMMON_VECTOR), if_with("B"; I = COMMON_VECTOR)]),
     ("the field `I` of the population A", "the field `I` of the population B")),
    ("two views of one memory",
     () -> network([if_with("A"; I = COMMON_VECTOR), if_with("B"; w = vec(reshape(COMMON_VECTOR, 8, 8)))]),
     ("the field `I` of the population A", "the field `w` of the population B")),
    ("a population that reads the state of another one, which comes later",
     () -> (E = if_with("E"; N = 100); network([Reader(; N = 64, name = "R", source = E.v), E])),
     ("the field `source` of the population R", "the field `v` of the population E")),
    ("a parameter of the library that is the state of a population",
     () -> (E = if_with("E"); network([E, AdEx(; N = 64, name = "F", param = thresholds(E.v))])),
     ("the field `v` of the population E", "the field `param` of the population F")),
    ("a parameter of a user in two populations",
     () -> (gains = GainParameter(; gains = ones(Float32, 64)); network([leaky_with("A", gains), leaky_with("B", gains)])),
     ("the field `param.gains` of the population A", "the field `param.gains` of the population B")),
    ("a parameter of a population and that of a stimulus",
     () -> (A = leaky_with("A", GainParameter(; gains = ones(Float32, 64))); network([A], [], [driven(A, rate_of(A.param.table))])),
     ("the parameter of the stimulus input", "the field `param.table` of the population A")),
    ("the state of a population in the parameter of a stimulus",
     () -> (A = if_with("A"); network([A], [], [driven(A, rate_of(A.v))])),
     ("the parameter of the stimulus input", "the field `v` of the population A")),
    ("the weights of two synapses, one of them plastic",
     () -> common_weights(; ltp = STDPGerstner()),
     ("the field `W` of the connection EE", "the field `W` of the connection second")),
    ("the weights of two synapses, one of them normalised",
     () -> common_weights(; meta = EE -> [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))]),
     ("the field `W` of the connection EE", "the field `W` of the connection second")),
)

@testset "refused: $what" for (what, build, places) in SHARING
    message = refusal(() -> split_network(build()))
    @test all(place -> occursin(place, message), places)
    @test occursin("hold the same object, which a run may change", message) && occursin("own copy", message)
end

@testset "refused: the clock in a component" begin
    clock = Time()
    A = if_with("A")
    message = refusal(() -> split_network(network([A], [], [driven(A, rate_of(clock.t))]); time = clock))
    @test occursin("the parameter of the stimulus input", message) && occursin("the clock", message)
end

# ---- accepted --------------------------------------------------------------------------------------------------------------------

# Two excitatory populations made by `population(name)`, which share what it closes over, driven by a common layer; `target`: their input.
function twin_network(population; target = :ge, N = 160, μ = 6.0, C = (A, B) -> [])
    Random.seed!(1)
    A, B = population("A"), population("B")
    foreach(p -> (monitor!(p, :fire; RATE_SIZE...); monitor!(p, [:v]; SAMPLE_SIZE...)), (A, B))
    AB = SpikingSynapse(A, B, target; conn = (p = 0.1, μ = 1.0), name = "AB")
    return network([A, B], [AB, C(A, B)...], [Stimulus(PoissonLayer(20Hz; N = 200), p, target; conn = (p = 0.2, μ = μ)) for p in (A, B)])
end

@testset "accepted: parameters and synaptic models of the library in two populations" begin
    Vt = Float32.(range(-52, -48; length = 160))
    adex, scalar = thresholds(Vt), AdExParameter()
    synapse, plain = DoubleExpSynapse(), IFParameter()
    table = GLIFParameter(; C = fill(60.0, 160))
    @test ismutable(adex) && adex.Vt isa Vector
    for population in (name -> AdEx(; N = 160, name, param = scalar, synapse), name -> AdEx(; N = 160, name, param = adex, synapse),
                       name -> IF(; N = 160, name, param = plain, synapse))
        test_exact(() -> twin_network(population); counts = (2, 3))
    end
    test_exact(() -> twin_network(name -> GLIF(; N = 160, name, param = table); target = :r1, μ = 150.0); counts = (2,))

    # mutable parameters of two compartment models, and one parameter in an IF and a Tripod
    soma, spike = AdExParameter(), PostSpike()
    tripods = network([Tripod(; N = 64, name, adex = soma, spike) for name in ("A", "B")])
    @test split_network(tripods) isa PartitionedModel
end

@testset "accepted: rules and weights of two synapses" begin
    rule, efficacy = STDPGerstner(), MarkramSTPParameterEvent()
    synapses(A, B) = [SpikingSynapse(p, p, :ge; conn = (p = 0.1, μ = 0.5), LTPParam = rule, STPParam = efficacy, name = "$(p.name) recurrent") for p in (A, B)]
    test_exact(() -> twin_network(name -> IF(; N = 160, name); C = synapses); plastic = true, counts = (2, 3))

    # one vector of weights that no rule changes
    net = common_weights()
    @test net.C[1].W === net.C[5].W
    test_exact(common_weights; counts = (2,))
end

@testset "accepted: the state of a population that its connections and stimuli refer to" begin
    net = ei_network()
    noise(k) = CurrentStimulus(net.P[1]; param = CurrentNoise(net.P[1]; I_base = 10.0k), name = "noise $k")
    append!(net.S, [noise(1), noise(2)])                                    # both write the current of E
    @test net.S[end].I === net.S[end-1].I === net.P[1].I
    @test split_network(net) isa PartitionedModel
end

@testset "accepted: one parameter in several stimuli" begin
    level = Float32[2]
    rising(t, x) = (x[:level][1] += 0.001f0; x[:level][1])
    function build()
        shared = PoissonVariable(; rate = rising, variables = Dict{Symbol,Any}(:level => copy(level)))
        return ei_network(; stimuli = (E, I) -> [PoissonStimulus(E, :ge; param = shared), PoissonStimulus(I, :ge; param = shared)])
    end
    test_exact(build; counts = (2, 3))
end

@testset "accepted: a parameter of a user that no update can change, or that is declared so" begin
    plain = LeakyParameter()
    gains(FixedOrNot) = FixedOrNot(20.0f0, 0.9f0, Float32.(range(0.8, 1.8; length = 160)), Float32[1, 2, 4])
    fixed = gains(FixedGainParameter)
    for param in (plain, fixed)
        test_exact(() -> twin_network(name -> Leaky(; N = 160, name, param); target = :g, μ = 0.5); counts = (2,))
    end
    # control: the same content, not declared `Constant` by the population
    undeclared = gains(GainParameter)
    @test occursin("SNNModels.Constant()", refusal(() -> split_network(network([Leaky(; N = 160, name, param = undeclared) for name in ("A", "B")]))))
end
