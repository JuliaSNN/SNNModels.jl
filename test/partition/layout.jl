#=
Layout of a component (`partition_layout`): what is inferred, what is refused by name, and what is checked during a run.

Inputs    populations and rules defined outside the package (`user_models.jl`), and those of the library.
Outputs   tests: a user population partitioned == serial with and without a declaration, the message of every refusal, the errors of the two
          run-time checks, and that every library type that can be partitioned is declared completely.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")
@isdefined(UserModels) || include("user_models.jl")
using .UserModels: BoundedRule, CountingRule, GainParameter, Leaky, LeakyParameter, UndeclaredBoundedRule, UndeclaredGainParameter

const NOT_DECLARED = "SNNModels.partition_layout(::"       # every refusal of a field says what to write

split_network(net, nparts = 2) = partition(net..., nparts; dt = PDT)
split_population(p, nparts = 2) = split_network(network([p]), nparts)
message_of(f) = try
    f()
    "no error"
catch e
    sprint(showerror, e)
end

# ---- user populations, partitioned == serial --------------------------------------------------------------------------------------

# Recurrent network of leaky neurons with an inhibitory library population.
function leaky_network(param = N -> LeakyParameter(); N = 300, kwargs...)
    Random.seed!(1)
    E, I = Leaky(; N, name = "E", param = param(N)), IF(; N = N ÷ 4, name = "I")
    C = [SpikingSynapse(E, E, :g; conn = (p = 0.1, μ = 0.5), name = "EE", kwargs...), SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 4.0)),
         SpikingSynapse(I, E, :g; conn = (p = 0.2, μ = -0.5))]
    monitor!(E, [:v, :filtered, :fire]; sr = 1000Hz, monitor_rate = 500Hz, monitor_time = 200ms)
    monitor!(E, [:a], :adaptation; SAMPLE_SIZE...)
    monitor!(I, :fire; RATE_SIZE...)
    return network([E, I], C, [Stimulus(PoissonLayer(10Hz, N = 500), I, :ge; conn = (p = 0.1, μ = 2.4))])
end

# state that `population_differences` does not see: the struct field, the number and the common array
function test_user_state(A, pm)
    E = A.P[1]
    slices = [part.P[1] for part in pm.parts]
    @test E.adaptation.a == reduce(vcat, [q.adaptation.a for q in slices])
    @test all(q -> q.phase == E.phase && q.ticks == E.ticks && q.weights == E.weights, slices)
    @test [q.adaptation.n for q in slices] == length.(pm.slices[1])
end

@testset "a plain population needs no declaration" begin
    A = test_exact(leaky_network)
    pm = run_partitions!(leaky_network(), 3)
    test_user_state(A, pm)
    @test A.P[1].ticks == [1000] && 0 < A.P[1].phase < 1

    roles = pm.layouts[1].roles
    per_neuron = (:v, :g, :filtered, :fire)
    @test all(f -> roles[f] === PSM.PerNeuron(), per_neuron)
    @test all(f -> roles[f] === PSM.Shared(), (:weights, :phase, :ticks, :name))
    @test roles.adaptation.roles == (n = PSM.NeuronCount(), a = PSM.PerNeuron(), increment = PSM.Shared())
    @test pm.layouts[1].sends === PSM.SendsSpikes() && pm.layouts[1].draws === nothing
end

# every partition has neurons with low and with high gains
gains(N) = GainParameter(; gains = Float32.(0.8 .+ (1:N) .% 7 ./ 7))

@testset "a parameter per neuron, declared" begin
    A = test_exact(() -> leaky_network(gains))
    @test A.P[1].v != run_serial!(leaky_network()).P[1].v                # the gains act
    pm = run_partitions!(leaky_network(gains), 3)
    test_user_state(A, pm)
    @test [part.P[1].param.gains for part in pm.parts] == [gains(300).gains[r] for r in pm.slices[1]]
    @test all(part -> part.P[1].param.table == [1, 2, 4], pm.parts)

    # scattered neurons
    test_exact(() -> leaky_network(gains); counts = (3,), owners = random_owners)
    net = leaky_network(gains)
    pm = partition(net..., 3; dt = PDT, assignment = assign(net, 3, random_owners))
    @test [part.P[1].param.gains for part in pm.parts] == [gains(300).gains[r] for r in pm.slices[1]]

    # as many gains as entries of the common table
    @test split_population(Leaky(; N = 3, param = GainParameter(gains = Float32[1, 2, 3])), 3).parts[2].P[1].param.table == [1, 2, 4]
end

@testset "a user population is written back and goes on serially" begin
    A = run_serial!(leaky_network(gains); chunks = [40.0f0, 30.0f0])
    B, clock = leaky_network(gains), Time()
    pm = run_partitions!(B, 3; chunks = [40.0f0], time = clock)
    gather!(pm)
    @test B.P[1].ticks == [400] && B.P[1].phase == pm.parts[1].P[1].phase
    run_serial!(B; chunks = [30.0f0], time = clock)
    @test isempty(record_differences(A, B))
    (p, q) = (A.P[1], B.P[1])
    @test (p.v, p.filtered, p.adaptation.a, p.phase, p.ticks) == (q.v, q.filtered, q.adaptation.a, q.phase, q.ticks)
end

@testset "a user rule" begin
    build(; kwargs...) = ei_network(; delay = 8, ltp = CountingRule(; kwargs...))
    A = test_exact(build; plastic = true)
    @test A.C[1].W != build().C[1].W && A.C[1].LTPVars.counter == [1000]
    roles = PSM._complete_layout(A.C[1]).roles.LTPVars.roles
    @test (roles.Npost, roles.post, roles.pre, roles.counter) == (PSM.NeuronCount(), PSM.PerNeuron(), PSM.PerPre(), PSM.Shared())

    # the common counter is changed with the spikes of a part of the neurons
    net = build(pooled = true)
    @test_throws r"synapse EE.*`counter` of CountingState" run_partitions!(net, 2; plastic = true)
end

# E -> E with a rule that has one parameter per synapse
function bounded_network(Rule; kwargs...)
    net = ei_network(; delay = 8, kwargs...)
    nsynapses = length(net.C[1].W)
    bounds = 0.5f0 .+ rand(Xoshiro(3), Float32, nsynapses)
    net.C[1] = with_plasticity(net.C[1]; LTP = Rule(bounds))
    return net
end

@testset "a rule with a parameter per synapse" begin
    message = message_of(() -> split_network(bounded_network(UndeclaredBoundedRule)))
    @test startswith(message, "ArgumentError: partition: synapse EE.LTPParam.bound: the field `bound` of UndeclaredBoundedRule holds an array of size")
    @test occursin("one entry per synapse", message) && occursin("(; bound = SNNModels.PerSynapse())", message)

    # declared: cut with the synapses, contiguous and scattered neurons
    build() = bounded_network(BoundedRule)
    A = test_exact(build; plastic = true)
    test_exact(build; plastic = true, owners = random_owners, counts = (3,))
    @test A.C[1].W != build().C[1].W && A.C[1].LTPParam.bound != build().C[1].LTPParam.bound
    pm = run_partitions!(build(), 3; plastic = true)
    pieces = PSM.Pieces(300, pm.slices[1], [part.C[1] for part in pm.parts])
    @test A.C[1].LTPParam.bound == PSM._merge_parts(PSM.PerSynapse(), [part.C[1].LTPParam.bound for part in pm.parts], pieces)

    # and written back
    gather!(pm)
    @test pm.conns[1].LTPParam.bound == A.C[1].LTPParam.bound
end

@testset "bytes per step of a user population" begin
    net = leaky_network(gains)
    @test partitioned_bytes(net, false) == 0
end

# ---- refused by `partition` -------------------------------------------------------------------------------------------------------

@testset "refused: $(nameof(typeof(population))), $field" for (population, field, reason) in (
        (Leaky(; N = 64, name = "E", param = UndeclaredGainParameter(gains = zeros(64))), "param.gains", "UndeclaredGainParameter"),
        # a multiple of the number of neurons
        (Leaky(; N = 64, name = "E", param = UndeclaredGainParameter(gains = zeros(128))), "param.gains", "(128,)"),
        # the common table has as many entries as neurons
        (Leaky(; N = 3, name = "E", param = UndeclaredGainParameter()), "param.table", "(3,)"),
        (UserModels.Tabled(; N = 64, table = zeros(64)), "table", "Tabled"),
        (UserModels.Transposed(; N = 64), "buffer", "(2, 64)"),
        (UserModels.Doubled(; N = 64), "pairs", "(128,)"),
        (UserModels.Required(; N = 64, size_of_pool = 3), "v", "could not be built to find out"),
        (UserModels.Counted(; N = 64, state = UserModels.CountedState(64, zeros(64))), "state.n", "NeuronCount"),
        (UserModels.Viewed(; N = 64), "shown", "Viewed"),
        (UserModels.Contained(; N = 64), "groups", "Dict"))
    message = message_of(() -> split_population(population))
    @test startswith(message, "ArgumentError: partition: population E.$field")
    @test occursin("`$(last(split(field, '.')))`", message) && occursin(NOT_DECLARED, message)
    @test occursin(reason, message)
end

@testset "refused: a size that follows N in another way, $(nameof(typeof(population)))" for (population, field, content) in (
        (UserModels.Pointers(; N = 64), "pointers", "an array of size (65,)"), (UserModels.Halves(; N = 64), "halves", "an array of size (32,)"),
        (UserModels.Keyed(; N = 64), "gains", "a Dict with 64 entries"), (UserModels.Members(; N = 64), "members", "a Set with 64 entries"),
        (UserModels.Listed(; N = 64), "gains", "a Tuple with 64 entries"))
    message = message_of(() -> split_population(population))
    @test startswith(message, "ArgumentError: partition: population E.$field: the field `$field` of $(nameof(typeof(population))) holds $content, " *
                              "whose size changes with the number of neurons")
    # no role cuts it: the text proposes only a common value
    @test occursin("no role cuts such a value", message) && occursin("SNNModels.Shared()", message) && !occursin("PerNeuron", message)
end

@testset "refused: a value that is computed from the number of neurons" begin
    message = message_of(() -> split_population(UserModels.Halved(; N = 64)))
    @test occursin("population E.half: the field `half` of Halved holds the number 32, which changes with the number of neurons (N = 64) but is not this number", message)
    @test occursin("Compute it from `N`", message) && !occursin("NeuronCount", message)
    message = message_of(() -> split_population(UserModels.Labelled(; N = 64)))
    @test occursin("population E.label: the field `label` of Labelled holds a text of 64 characters", message)
    message = message_of(() -> split_network(ei_network(; delay = 8, ltp = UserModels.HalfRule())))
    @test occursin("the field `half` of HalfState holds the number 150, which changes with the number of neurons", message)
end

@testset "containers with the same size for any number of neurons" begin
    A, B = network([UserModels.Named(; N = 64)]), network([UserModels.Named(; N = 64)])
    run_serial!(A; chunks = [1.0f0])
    pm = run_partitions!(B, 2; chunks = [1.0f0])
    @test pm.layouts[1].roles.constants === PSM.Shared()
    @test A.P[1].v == reduce(vcat, [part.P[1].v for part in pm.parts]) && any(!iszero, A.P[1].v)
end

@testset "the role that a refusal proposes cuts the value: $role" for (role, value) in (
        "PerNeuron" => zeros(64), "PerNeuron" => zeros(64, 3), "PerNeuronColumn" => zeros(3, 64), "PerNeuronSlots" => zeros(128),
        "PerSynapse" => zeros(500), nothing => zeros(3, 128), nothing => view(zeros(64), 1:64), nothing => [zeros(64) for _ in 1:3],
        nothing => Dict(:all => zeros(64)), nothing => Tuple(zeros(64)))
    # as in the parameter of a synapse with 64 postsynaptic neurons and 500 synapses
    probed = PSM.Probed(64; is_parameter = true, nsynapses = 500)
    owner = UndeclaredGainParameter()
    message = message_of(() -> PSM._role_of_content(owner, :gains, value, Any[], probed, "population E.param.gains"))
    proposed = [String(m[1]) for m in eachmatch(r"gains = SNNModels\.(\w+)\(\)", message)]
    @test proposed == [something(role, "Shared")]
    if role !== nothing
        cut = PSM.Cut(64, 1:16; synapses = collect(3:12), nsynapses = 500)
        @test length(PSM._slice_field(getfield(PSM, Symbol(role))(), value, cut, "gains")) < length(value)
    end
end

@testset "a population that sends no spikes" begin
    E, F = UserModels.Counted(; N = 32, state = UserModels.CountedState(31, zeros(32))), IF(; N = 32)
    @test split_population(E) isa PartitionedModel
    synapse = SpikingSynapse(E, F, :ge; conn = (p = 0.5, μ = 1.0))
    @test occursin("population E (Counted) is the source of a synapse, but it does not send spikes",
                   message_of(() -> partition(network([E, F], [synapse])..., 2; dt = PDT)))
    monitor!(E, :fire)
    @test occursin("needs the field `spikes`", message_of(() -> split_population(E)))
end

@testset "the spike list of a population" begin
    # derived from `fire` in every step, or filled by the update: then it is state
    role(p) = PSM._complete_layout(p).roles.spikes
    @test role(UserModels.Tabled(; N = 64)) === PSM.Rebuilt()
    p = UserModels.Tabled(; N = 64, spikes = PSM.fed_spike_index(64))
    @test role(p) === PSM.FedSpikes()
    foreach(i -> PSM._pop_fire!(p.fire, p.spikes, i), (3, 40, 41, 64))
    pm = split_population(p)
    @test [(s = part.P[1].spikes; s.idx[1:s.n]) for part in pm.parts] == [[3], [8, 9, 32]]
    PSM._pop_clear!(p.fire, p.spikes)
    pm.has_run = true                                                          # partitions without a step are not written back
    gather!(pm)
    @test p.spikes.idx[1:p.spikes.n] == [3, 40, 41, 64] == findall(p.fire)
end

@testset "a coincidence that is not refused" begin
    # the table has 4 entries for every number of neurons: the probe proves it, also for 4 neurons
    pm = split_population(UserModels.Tabled(; N = 4))
    @test all(part -> length(part.P[1].table) == 4 && length(part.P[1].v) == 2, pm.parts)
    @test split_population(Leaky(; N = 64, param = UndeclaredGainParameter(gains = zeros(63)))) isa PartitionedModel
end

@testset "the probe leaves the random stream of the caller" begin
    p = Leaky(; N = 64)                                     # its default state is drawn
    before = copy(Random.default_rng())
    split_population(p)
    @test copy(Random.default_rng()) == before

    # nor does the completion of the layouts of the library and of a user rule
    net = ei_network(; ltp = CountingRule(), meta = EE -> [EmptySynapse(), SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))])
    before = copy(Random.default_rng())
    foreach(PSM._complete_layout, (net.P..., net.C...))
    @test copy(Random.default_rng()) == before
end

struct Misspelled <: PSM.AbstractPopulationParameter
    gain::Float32
end
PSM.partition_layout(::Misspelled) = PartitionLayout(; roles = (; gains = PSM.PerNeuron()))
struct WrongRole <: PSM.AbstractPopulationParameter
    gains::Vector{Float32}
end
PSM.partition_layout(::WrongRole) = PartitionLayout(; roles = (; gains = PSM.PerNeuron()))
struct NoisyParameter <: PSM.AbstractPopulationParameter end
PSM.partition_layout(::NoisyParameter) = PartitionLayout(; draws = PSM.PrivateDraws())
PSM.integrate!(p::Leaky, ::NoisyParameter, dt::Float32) = (p.v .+= dt .* randn(Float32, p.N); nothing)

@testset "declarations that cannot hold" begin
    refused(param) = message_of(() -> split_population(Leaky(; N = 64, name = "E", param)))
    @test occursin("population E.param: the layout of Misspelled declares gains, which is not a field", refused(Misspelled(1.0f0)))
    @test occursin("population E.param.gains is declared PerNeuron, which does not fit an array of size (7,)", refused(WrongRole(zeros(7))))
end

@testset "draws declared by the parameter of a population" begin
    p = Leaky(; N = 64, name = "E", param = NoisyParameter())
    @test PSM._complete_layout(p).draws === PSM.PrivateDraws()
    A, B = network([p]), network([deepcopy(p)])
    Random.seed!(2)
    run_serial!(A; chunks = [1.0f0])
    Random.seed!(2)
    pm = run_partitions!(B, 2; chunks = [1.0f0])
    @test A.P[1].v == reduce(vcat, [part.P[1].v for part in pm.parts])
end

@testset "random numbers of a population: a generator in a field" begin
    @test occursin("population E (OwnStream) holds a random number generator: declare `draws`",
                   message_of(() -> split_population(UserModels.OwnStream(; N = 64))))
end

# ---- found during a run ----------------------------------------------------------------------------------------------------------

@testset "a common value that is a sum over the neurons: $field" for (population, field) in (
        (UserModels.Pooled(; N = 64, v = rand(Float32, 64)), "mean"), (UserModels.PooledNumber(; N = 64, v = rand(Float32, 64)), "total"),
        (UserModels.Growing(; N = 64, v = rand(Float32, 64)), "history"))
    pm = split_population(population)
    @test_throws "population E: the field `$field` of $(nameof(typeof(population)))" sim!(pm, 1.0f0; workers = 1)
    @test_throws "population E: the field `$field`" gather!(pm)
    # one partition runs the whole population
    @test sim!(split_population(population, 1), 1.0f0) > 0
end

@testset "an array that the update allocates" begin
    pm = split_population(UserModels.Late(; N = 64))
    @test_throws "the field `buffer` of Late was empty when the model was split" sim!(pm, 1.0f0; workers = 1)
    @test_throws "the field `buffer` of Late was empty" gather!(pm)
    @test sim!(split_population(UserModels.Late(; N = 64), 1), 1.0f0) > 0
end

@testset "an update that replaces a struct" begin
    # the runner reads the parameter once per run, the serial loop at every step
    pm = split_population(UserModels.Replacing(; N = 64))
    @test_throws "the update of the population E puts another parameter in its field `param`" sim!(pm, 1.0f0; workers = 1)
    @test sim!(split_population(UserModels.Replacing(; N = 64), 1), 1.0f0) > 0

    # a common immutable struct in a field of a mutable population is an ordinary common value
    A, B = network([UserModels.Clocking(; N = 64)]), network([UserModels.Clocking(; N = 64)])
    run_serial!(A; chunks = [1.0f0])
    gather!(run_partitions!(B, 2; chunks = [1.0f0]))
    @test A.P[1].state === B.P[1].state && A.P[1].state.phase > 0.9 && A.P[1].v == B.P[1].v

    # with values per neuron, the struct of the original stays and cannot take the new number
    pm = run_partitions!(network([UserModels.Drifting(; N = 64)]), 2; chunks = [1.0f0])
    @test_throws "the immutable type Drift by one with another value of `phase`" gather!(pm)
end

@testset "random numbers that are not declared" begin
    noisy = UserModels.Noisy(; N = 64)
    @test_throws "population E (Noisy) draws random numbers" sim!(split_population(noisy), 1.0f0; workers = 1)
    with_threads(2, "the error of a worker") do
        @test_throws "population E (Noisy) draws random numbers" sim!(split_population(noisy), 1.0f0; workers = 2, pin = false)
    end
    @test sim!(split_population(noisy, 1), 1.0f0) > 0
end

@testset "the library is not checked during a run" begin
    net = tripod_network()
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    @test all(part -> isempty(part.unchecked_draws), pm.parts)
    pm = split_population(Leaky(; N = 64))
    @test all(part -> part.unchecked_draws == [1], pm.parts)
end

# ---- layouts of the library ------------------------------------------------------------------------------------------------------

undeclared(layout::PartitionLayout, name) = vcat(["$name.$f" for f in layout.inferred],
                                                 [undeclared(role, "$name.$f") for (f, role) in pairs(layout.roles)]...)
undeclared(role::PSM.Constant, name) = undeclared(role.layout, name)
undeclared(role, name) = String[]

@testset "every field of the supported library types is declared" begin
    synapses = (DoubleExpSynapse(), PSM.DoubleExpCurrentSynapse(), PSM.SingleExpSynapse(), PSM.CurrentSynapse(), PSM.DeltaSynapse(),
                PSM.Confavreux2025Synapse(), PSM.ReceptorSynapse(), PSM.MultiReceptorSynapse(), AlphaCurrentSynapse(),
                AlphaCurrentSynapse(τ = ones(20, 2)), DoubleAlphaCurrentSynapse((τ_fast = [2.0], τ_slow = [9.0], amp_slow = [0.1])))
    populations = [[model(; N = 20, synapse) for model in (IF, AdEx) for synapse in synapses]..., GLIF(; N = 20), ExtendedIF(; N = 20),
                   GLIF(; N = 20, param = GLIFParameter(; C = fill(60.0, 20))), HH(; N = 20), IZ(; N = 20), MorrisLecar(; N = 20),
                   Tripod(; N = 20), BallAndStick(; N = 20), Multipod(; N = 20), Rate(; N = 20), SigmoidRate(; N = 20), WilsonCowan(; N = 20),
                   Identity(; N = 20), [source(20) for source in SOURCES]...]
    for p in populations
        @test undeclared(PSM._complete_layout(p), nameof(typeof(p))) == String[]
    end

    E = IF(; N = 20)
    synapse(; kwargs...) = SpikingSynapse(E, E, :ge; conn = (p = 0.5, μ = 1.0), kwargs...)
    long_term = (NoLTP(), STDPGerstner(), STDPTriplet(), STDPWeightDependent(), STDPAntiSymmetric(), STDPSymmetric(), STDPMexicanHat(),
                 STDPConfavreux2025(), vSTDPParameter(), vSTDPDenseParameter(), iSTDPRate(), iSTDPPotential())
    short_term = (NoSTP(), MarkramSTPParameterTimestep(), MarkramSTPParameterEvent(),
                  MarkramSTPParameterHet(τD = ones(20), τF = ones(20), U = ones(20)))
    EE = synapse(; delay_dist = PSM.Uniform(0.5f0, 1.5f0))
    connections = [[synapse(; LTPParam = rule) for rule in long_term]..., [synapse(; STPParam = rule) for rule in short_term]..., EE,
                   SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms)), SynapseNormalization([EE]; param = AdditiveNorm(τ = 20ms)),
                   AggregateScaling(20, [EE]; param = AggregateScalingParameter(20, 10Hz)), EmptySynapse(),
                   MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0), EE)]
    for c in connections
        @test undeclared(PSM._complete_layout(c), nameof(typeof(c))) == String[]
    end
end

struct SharedGains <: PSM.AbstractPopulationParameter
    τm::Float32
    threshold::Float32
    gains::Vector{Float32}
end
PSM.partition_layout(::SharedGains) = PartitionLayout(; roles = (; gains = PSM.Shared()))
UserModels._gain(param::SharedGains, i) = param.gains[i]

@testset "negative control: a wrong declaration changes the result" begin
    # Two partitions of a population whose gains are declared common: every slice reads the gains of the first neurons.
    build() = leaky_network(N -> SharedGains(20.0f0, 0.9f0, gains(N).gains))
    A = run_serial!(build())
    B = build()
    @test !isempty(differences(A, B, run_partitions!(B, 2)))
end
