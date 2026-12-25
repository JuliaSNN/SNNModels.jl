#=
Populations that draw random numbers, with `streams = :replay`: the draws of the serial run, at their place in its order.

Inputs    networks with every random population of the library, in both regimes (sparse and dense) and at the change between them, and populations of a user.
Outputs   tests: a partitioned run equals the serial run bit for bit, also from a model that has run and after `gather!`; what is refused.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(UserModels) || include("user_models.jl")
using .UserModels: Flicker, FlickerParameter, Walk, WalkParameter

# Stimuli and a rule that draw from the same stream as the populations.
noisy_stimuli(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 1kHz)), poisson_layers(E, I, :ge)...,
                       CurrentStimulus(I; param = CurrentNoise(I; I_base = 200.0, I_dist = PSM.Normal(0.0, 50.0)))]
turnover(EE) = [MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0), EE)]
const MIXED = (SOURCES.sparse, SOURCES.dense_rates, SOURCES.common_rate, SOURCES.private_rates, SOURCES.sparse_rates, SOURCES.dense)

# Number of steps in which the regime of the population changes, in a serial run of `steps` steps.
function regime_changes(p; steps = 1000)
    regimes = [(PSM.integrate!(p, p.param, PDT); p.spikes.fed) for _ in 1:steps]
    return count(regimes[2:end] .!= regimes[1:end-1])
end

@testset "the populations cover both regimes" begin
    Random.seed!(1)
    @test all(name -> regime_changes(SOURCES[name](160)) == 0, (:sparse, :sparse_rates))
    @test all(name -> regime_changes(SOURCES[name](160)) >= 20, (:private_rates, :common_rate))
    for name in (:dense, :dense_rates)
        p = SOURCES[name](160)
        regime_changes(p)
        @test !p.spikes.fed
    end
end

# ---- partitioned == serial ------------------------------------------------------------------------------------------------------

@testset "$name" for (name, source) in pairs(SOURCES)
    A = test_exact(() -> source_network(source); plastic = true)
    @test all(p -> !isempty(first(fire_events(p))), A.P)
    for owners in OWNERS
        test_exact(() -> source_network(source); counts = (2, 8), owners)
    end
    for owners in (nothing, random_owners)
        test_exact(() -> source_network(source); exchange = :block, chunks = [96.0f0], split = [36.0f0, 60.0f0], counts = (3,), owners)
    end
end

@testset "all random populations, stimuli and turnover, delay $delay" for delay in (:none, :het)
    build() = source_network(MIXED...; delay, stimuli = noisy_stimuli, meta = turnover)
    A = test_exact(build; plastic = true)
    @test all(p -> !isempty(first(fire_events(p))), A.P) && A.C[7].I != build().C[7].I       # the turnover rule acted
    for owners in OWNERS
        test_exact(build; plastic = true, counts = (3,), owners)
    end
end

@testset "the stream goes on as in the serial run" begin
    build() = source_network(MIXED...; stimuli = noisy_stimuli, meta = turnover)
    run_serial!(build(); plastic = true)
    expected = copy(Random.default_rng())
    pm = run_partitions!(build(), 3; plastic = true)
    @test all(part -> part.rng == expected, pm.parts)
    gather!(pm)
    @test copy(Random.default_rng()) == expected
end

@testset "negative control: a replica on another stream" begin
    A, B = run_serial!(source_network(SOURCES.sparse)), source_network(SOURCES.sparse)
    pm = partition(B..., 3; dt = PDT)
    Random.seed!(pm.parts[2].rng, 99)
    sim!(pm, 100.0f0; workers = 1)
    @test "sparse record fire" in differences(A, B, pm)
end

# ---- a population of its own Float64 -------------------------------------------------------------------------------------------

@testset "Float64 populations" begin
    VFT = Vector{Float64}
    sources = (N -> PoissonPopulation(; N, name = "P", VFT, param = PoissonParameter(20Hz; FT = Float64)),
               N -> PoissonPopulation(; N, name = "P", VFT, param = PoissonParameter(range(1.0, 0.4; length = N) .* 1.0; FT = Float64)),
               N -> InhomogeneousPoisson(; N, name = "P", VFT, param = InhomogeneousPoissonParam(FT = Float64, r0 = 200Hz, β = 8.0, τ = 2ms)),
               N -> VariablePoisson(; N, name = "P", VFT, param = VariablePoissonParameter(FT = Float64, r0 = 40kHz, β = 4.0, τ = 5ms)))
    for source in sources, owners in (nothing, random_owners)
        test_exact(() -> source_network(source); counts = (3,), owners)
    end
end

# ---- a model that has run ------------------------------------------------------------------------------------------------------

# The rates change between two serial runs, in place: the regime of the last step, not the rates, decides which numbers the next step draws.
@testset "partition right after a change of the rates: $name" for (name, before, after) in (
        ("dense to sparse", 400Hz, 20Hz), ("sparse to dense", 20Hz, 400Hz))
    build() = source_network(N -> PoissonPopulation(; N, name = "P", param = PoissonParameter(fill(before, N))))
    change_rates!(net) = net.P[1].param.rate .= after
    for owners in (nothing, random_owners)
        A, clock = build(), Time()
        run_serial!(A; chunks = [20.0f0], time = clock)
        change_rates!(A)
        run_serial!(A; chunks = [30.0f0], time = clock)

        B, clock = build(), Time()
        run_serial!(B; chunks = [20.0f0], time = clock)
        @test B.P[1].spikes.fed == (before < 100Hz)
        change_rates!(B)
        pm = run_partitions!(B, 3; chunks = [30.0f0], time = clock, assignment = assign(B, 3, owners))
        @test isempty(differences(A, B, pm))
    end
end

@testset "the regime is written back: $name" for (name, rate) in (("dense", 400Hz), ("sparse", 20Hz))
    # `gather!`, then a change of the rates in the original model and a serial run
    build() = source_network(N -> PoissonPopulation(; N, name = "P", param = PoissonParameter(fill(rate, N))))
    finish!(net, clock) = (net.P[1].param.rate .= 60Hz; run_serial!(net; chunks = [30.0f0], time = clock))
    for owners in (nothing, random_owners)
        A, clock = build(), Time()
        finish!(run_serial!(A; chunks = [20.0f0], time = clock), clock)
        B, clock = build(), Time()
        gather!(run_partitions!(B, 3; chunks = [20.0f0], time = clock, assignment = assign(B, 3, owners)))
        P = B.P[1]
        @test P.spikes.fed == (name == "sparse") && (!P.spikes.fed || P.spikes.idx[1:P.spikes.n] == findall(P.fire))
        finish!(B, clock)
        @test isempty(record_differences(A, B))
    end
end

@testset "spikes of the last step at a clock set back to 0" begin
    build() = (net = source_network(SOURCES.sparse); run_serial!(net; chunks = [30.0f0]); PSM.clear_records!(net.P); net)
    A, B = build(), build()
    @test A.P[1].spikes.n == B.P[1].spikes.n
    fired = Int32[3, 20, 150]                                   # as if they had fired in the last step
    for net in (A, B)
        P = net.P[1]
        PSM._pop_clear!(P.fire, P.spikes)
        foreach(i -> PSM._pop_fire!(P.fire, P.spikes, Int(i)), fired)
    end
    stream = copy(Random.default_rng())
    run_serial!(A; chunks = [10.0f0])
    copy!(Random.default_rng(), stream)
    pm = run_partitions!(B, 3; chunks = [10.0f0], assignment = assign(B, 3, random_owners))
    times, neurons = fire_events(A.P[1])
    @test !isempty(times) && !any(==(0), times)                 # they belong to the last step before
    @test isempty(differences(A, B, pm))
end

# ---- parameters -----------------------------------------------------------------------------------------------------------------

@testset "changes of the rates after `partition` do not reach the partitions" begin
    build() = source_network(SOURCES.sparse_rates)
    A, B = run_serial!(build()), build()
    pm = partition(B..., 3; dt = PDT)
    B.P[1].param.rate .= 900Hz
    sim!(pm, 100.0f0; workers = 1)
    @test isempty(differences(A, B, pm))
    @test [part.P[1].param.rate for part in pm.parts] == [A.P[1].param.rate[r] for r in pm.slices[1]]
    gather!(pm)
    @test all(==(Float32(900Hz)), B.P[1].param.rate)                       # the value of the user stays
end

@testset "rates that do not fit the population" begin
    P = PoissonPopulation(; N = 64, name = "P", param = PoissonParameter(fill(0.01f0, 65)))
    @test_throws "population P.param.rate is declared PerNeuron, which does not fit an array of size (65,)" partition(network([P])..., 2; dt = PDT)
end

# A parameter of a user with an update of its own: one number decides for all the neurons.
struct Volley <: PSM.PoissonParameter
    rate::Float32
end
PSM.integrate!(p::PoissonPopulation, param::Volley, dt::Float32) =
    (fill!(p.fire, rand() < param.rate * dt); p.spikes.fed = false; p.spikes.n = 0; nothing)
struct DeclaredVolley <: PSM.PoissonParameter
    rate::Float32
end
PSM.integrate!(p::PoissonPopulation, param::DeclaredVolley, dt::Float32) = PSM.integrate!(p, Volley(param.rate), dt)
PSM.partition_layout(::DeclaredVolley) = PartitionLayout(; draws = PSM.CommonDraws())

@testset "a parameter type of a user for a Poisson population" begin
    source(param) = N -> PoissonPopulation(; N, name = "P", param)
    net = source_network(source(Volley(0.1f0)))
    @test_throws "or do so for the type of its parameter" sim!(partition(net..., 2; dt = PDT), 1.0f0; workers = 1)
    for streams in (:replay, :independent)
        A = run_serial!(source_network(source(DeclaredVolley(0.1f0))))
        B = source_network(source(DeclaredVolley(0.1f0)))
        @test !isempty(first(fire_events(A.P[1]))) && isempty(differences(A, B, run_partitions!(B, 3; streams)))
    end
end

# ---- models without random populations -----------------------------------------------------------------------------------------

@testset "nothing is added to other models" begin
    pm = run_partitions!(ei_network(), 2; chunks = [1.0f0])
    @test all(part -> isempty(part.random) && isempty(part.population_noise) && isempty(part.unchecked_draws), pm.parts)
end

# ---- populations of a user -----------------------------------------------------------------------------------------------------

flicker(draws; N = 160, kwargs...) = Flicker(; N, param = FlickerParameter(draws), kwargs...)
function flicker_network(draws; own_generator = false)
    kwargs = own_generator ? (; rng = Xoshiro(8)) : (;)
    net = source_network(N -> flicker(draws; N, kwargs...), SOURCES.sparse)
    monitor!(net.P[1], [:v, :columns]; SAMPLE_SIZE...)
    monitor!(net.P[1], [:drive, :total], :state; SAMPLE_SIZE...)
    return net
end

# state that `population_differences` does not see
function test_flicker_state(p, slices, lists)
    N = Int(p.N)
    for (q, r) in zip(slices, lists)
        n = length(r)
        @test q.state.drive == p.state.drive[r] && q.state.total == p.state.total && q.columns == p.columns[:, r]
        @test q.blocks == [p.blocks[r]; p.blocks[N.+r]] && length(q.blocks) == 2n && q.phase == p.phase && q.counts == p.counts
    end
end

@testset "a user population, $(nameof(typeof(draws))), streams = :$streams" for (draws, streams) in (
        (PSM.PrivateDraws(), :replay), (PSM.CommonDraws(), :replay), (PSM.CommonDraws(), :independent))
    build() = flicker_network(draws)
    for owners in (nothing, random_owners)
        A, clock = build(), Time()
        # with `:independent` the other source draws elsewhere: `F` alone must see the serial numbers
        streams === :independent && foreach(net_sources -> filter!(p -> p.name != "sparse", net_sources), (A.P,))
        streams === :independent && filter!(c -> c.name != "sparse E", A.C)
        B = deepcopy(A)
        stream = copy(Random.default_rng())
        run_serial!(A; chunks = [40.0f0, 30.0f0], time = clock)
        @test !isempty(first(fire_events(A.P[1])))

        copy!(Random.default_rng(), stream)
        clock = Time()
        pm = run_partitions!(B, 3; streams, chunks = [40.0f0], time = clock, assignment = assign(B, 3, owners))
        gather!(pm)
        @test (B.P[1].counts[:steps], B.P[1].phase) == (400, pm.parts[1].P[1].phase)
        pm = run_partitions!(B, 2; streams, chunks = [30.0f0], time = clock, assignment = assign(B, 2, owners))
        @test isempty(record_differences(A, B))
        test_flicker_state(A.P[1], [part.P[1] for part in pm.parts], pm.slices[1])
    end
end

@testset "a user population with a generator of its own" begin
    A, B = run_serial!(flicker_network(PSM.PrivateDraws(); own_generator = true)), flicker_network(PSM.PrivateDraws(); own_generator = true)
    pm = run_partitions!(B, 3)
    @test isempty(record_differences(A, B)) && all(part -> part.P[1].rng == A.P[1].rng, pm.parts)
    @test_throws "population F (Flicker) draws random numbers from a generator that it holds" partition(B..., 3; dt = PDT, streams = :independent)
end

@testset "a random population that keeps its state in its parameter" begin
    function build()
        net = network([Walk(; N = 160, param = WalkParameter(zeros(Float32, 160)))])
        monitor!(net.P[1], [:v]; SAMPLE_SIZE...)
        monitor!(net.P[1], [:position], :param; SAMPLE_SIZE...)
        return net
    end
    for owners in (nothing, random_owners)
        A, clock = build(), Time()
        Random.seed!(3)
        run_serial!(A; chunks = [10.0f0], time = clock)
        halfway = copy(A.P[1].param.position)
        run_serial!(A; chunks = [10.0f0], time = clock)

        # the slices follow the state at every step, `gather!` writes it back, and the serial run goes on from it
        B, clock = build(), Time()
        Random.seed!(3)
        pm = run_partitions!(B, 3; chunks = [10.0f0], time = clock, assignment = assign(B, 3, owners))
        @test stacked([part.P[1].param.position for part in pm.parts], pm.slices[1]) == halfway && any(!iszero, halfway)
        gather!(pm)
        run_serial!(B; chunks = [10.0f0], time = clock)
        @test isempty(record_differences(A, B)) && A.P[1].param.position == B.P[1].param.position
    end
end

@testset "a random population that receives input" begin
    E = IF(; N = 64, name = "E")
    with_input(draws) = (F = flicker(draws; N = 64); (F, SpikingSynapse(E, F, :v; conn = (p = 0.2, μ = 1.0), name = "EF"),
                                                       PoissonStimulus(F, :v; param = PoissonFixed(rate = 1kHz), name = "noise")))
    message(draws, streams, which) = (parts = with_input(draws); try
        partition(network([E, parts[1]], which == 2 ? [parts[2]] : [], which == 3 ? [parts[3]] : [])..., 2; dt = PDT, streams)
        "no error"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end)
    for (which, name) in ((2, "EF"), (3, "noise"))
        replayed = message(PSM.PrivateDraws(), :replay, which)
        @test occursin("population F (Flicker) draws random numbers and receives the input of $name", replayed)
        @test occursin("use streams = :independent", replayed)
        # its own neurons only: possible
        @test message(PSM.PrivateDraws(), :independent, which) == "no error"
        for streams in (:replay, :independent)
            common = message(PSM.CommonDraws(), streams, which)
            @test occursin("receives the input of $name", common) && !occursin("use streams", common)
        end
    end
end
