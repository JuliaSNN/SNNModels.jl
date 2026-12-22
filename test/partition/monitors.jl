#=
Monitors that do not record one `Float32` per neuron: subsets of the neurons, values common to all neurons, and values of other types.

Inputs    networks with these monitors, run in one or several chunks.
Outputs   tests: the records equal those of the serial recorder (samples, their order and times); what is refused, with its reason.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(UserModels) || include("user_models.jl")

const RECORD_CHUNKS = [20.0f0, 5.0f0, 35.0f0]

# `build` with the monitors set by `monitors!(P...)` on the populations; the monitors of the test network are removed.
function recorded_by(monitors!, build)
    net = build()
    foreach(PSM.clear_monitor!, net.P)
    monitors!(net.P...)
    return net
end

# The records equal the serial ones for contiguous and scattered partitions, in one and in several runs. Returns the serial network.
function test_monitors(monitors!, build = ei_network; plastic = false, exchange = :in_step, chunks = ([60.0f0], RECORD_CHUNKS))
    A = nothing
    for durations in chunks
        A = run_serial!(recorded_by(monitors!, build); chunks = durations, plastic)
        for nparts in (2, 3, 8), owners in (nothing, random_owners, descending_owners)
            B = recorded_by(monitors!, build)
            run_partitions!(B, nparts; chunks = durations, plastic, exchange, assignment = assign(B, nparts, owners))
            @test (nparts, owners, record_differences(A, B)) == (nparts, owners, String[])
        end
    end
    return A
end

# ---- subsets of the neurons ----------------------------------------------------------------------------------------------------

# the neurons 2, 10, 128, 129, 261 and 294 fire in the first 60 ms
const SUBSETS = (
    "ascending" => collect(5:7:300),
    "in one partition" => [2, 3, 7],                   # empty in the others
    "one neuron" => [299],
    "unsorted" => [261, 2, 129, 128, 10, 294, 3],
    "repeated" => [261, 10, 261, 261, 128, 10],
    "all, ascending" => collect(1:300),
    "all, descending" => collect(300:-1:1),
)

@testset "subset of the neurons: $name" for (name, subset) in SUBSETS
    A = test_monitors((E, I) -> (monitor!(E, [(:v, subset), (:fire, subset)]; sr = 2kHz); monitor!(I, [(:v, [70, 1]), :fire]; sr = 1kHz)))
    @test size(dense_samples(A.P[1], :v), 1) == length(subset)
    length(subset) > 5 && @test !isempty(first(fire_events(A.P[1])))
end

@testset "different subsets, struct fields" begin
    test_monitors() do E, I
        monitor!(E, [(:v, [9, 200]), (:w, [250, 249, 1]), (:fire, [294, 8, 128, 294])]; sr = 1kHz)
        monitor!(E, [(:ge, [100, 5]), :gi], :synvars; sr = 1kHz)
    end
end

@testset "spikes of a subset that is empty in all partitions but one" begin
    # the sample times are those of the serial recorder although no listed neuron fires
    A = test_monitors((E, I) -> monitor!(E, [(:fire, [2])]))
    @test A.P[1].records[:end_time][:fire] ≈ 60
end

@testset "subset with an exchange period and with plasticity" begin
    monitors!(E, I) = monitor!(E, [(:v, [250, 3, 120]), (:fire, collect(300:-3:1))]; sr = 1kHz)
    test_monitors(monitors!; exchange = :block, chunks = ([64.0f0], [24.0f0, 40.0f0]))
    test_monitors(monitors!, () -> ei_network(; ltp = STDPGerstner()); plastic = true)
end

@testset "spikes of a subset merged later, and cleared" begin
    build() = recorded_by((E, I) -> monitor!(E, [(:fire, [261, 2, 129, 128, 10, 294, 3]), (:v, [250, 3])]; sr = 1kHz), ei_network)
    clock = Time()
    A = run_serial!(build(); chunks = [20.0f0], time = clock)
    PSM.clear_records!(A.P)
    run_serial!(A; chunks = [20.0f0, 20.0f0], time = clock)

    B = build()
    pm = partition(B..., 3; dt = PDT, assignment = assign(B, 3, random_owners))
    sim!(pm, 20.0f0; workers = 1, merge = false)
    PSM.clear_records!(B.P)
    sim!(pm, 20.0f0; workers = 1, merge = false)
    @test isempty(first(fire_events(B.P[1])))
    sim!(pm, 20.0f0; workers = 1)
    @test isempty(record_differences(A, B))
end

@testset "subset of the random populations and of a relay" begin
    subsets!(P...) = foreach(p -> monitor!(p, [(:fire, [100, 3, 77, 3])]), P)
    test_monitors(() -> source_network(SOURCES.dense, SOURCES.sparse, SOURCES.private_rates, SOURCES.common_rate); chunks = (RECORD_CHUNKS,)) do P...
        subsets!(filter(p -> p.N >= 100, collect(P))...)
        monitor!(P[5], [(:r, [100, 3, 77]), :pspike]; sr = 1kHz)
    end
    test_monitors(() -> relay_network(:private); chunks = (RECORD_CHUNKS,)) do R, E, X
        subsets!(R, E, X)
        monitor!(R, [(:h, [299, 4])]; sr = 1kHz)
    end
end

@testset "a derived quantity recorded for a subset" begin
    # stored only while the original population records it; `gather!` needs it from all the partitions, also from one that does not record it
    synapse() = AlphaCurrentSynapse(; τ = [2.0, 6.0], names = [:e, :i], polarity = [:exc, :inh])
    build() = ei_network(; excitatory = N -> GLIF(; N, name = "E", synapse = synapse()), exc = :e, inh = :i, μ_layer = 150.0)
    monitors!(E, I) = monitor!(E, [(:syn_curr_exc, [4, 2]), :syn_curr_inh]; sr = 1kHz)
    A = test_monitors(monitors!, build; chunks = ([20.0f0],))
    B = recorded_by((E, I) -> monitor!(E, [(:syn_curr_exc, [4, 2])]; sr = 1kHz), build)
    gather!(run_partitions!(B, 3; chunks = [20.0f0]))
    @test B.P[1].synvars.I_exc == A.P[1].synvars.I_exc && !isempty(B.P[1].synvars.I_exc)
end

# ---- values common to all neurons ----------------------------------------------------------------------------------------------

@testset "a value common to all neurons is recorded once" begin
    common_rate() = source_network(SOURCES.common_rate)
    A = test_monitors(common_rate) do X, E, I
        monitor!(X, [:Erate, (:noise, [1]), :fire]; sr = 1kHz)
    end
    @test size(dense_samples(A.P[1], :Erate)) == (1, 61) && std(dense_samples(A.P[1], :Erate)) > 0

    # numbers and arrays of a population of a user: `Float32` (dense) and integers
    leaky() = (Random.seed!(1); network([UserModels.Leaky(; N = 300, name = "E")]))
    A = test_monitors(E -> monitor!(E, [:phase, :ticks, :weights, :v]; sr = 1kHz), leaky)
    @test length(dense_samples(A.P[1], :phase)) == 61 && last(A.P[1].records[:ticks])[1] > 500

    # parameters: one number for all neurons, one value per neuron
    param = PSM.make_heterogeneous(AdExParameter(), 300; τm = PSM.Uniform(5.0f0, 15.0f0))
    test_monitors((E, I) -> monitor!(E, [:τm, (:El, Int[]), :Vt], :param; sr = 1kHz), () -> ei_network(; excitatory = N -> AdEx(; N, name = "E", param));
                  chunks = ([5.0f0],))
end

# ---- samples that are not columns of `Float32` ---------------------------------------------------------------------------------

@testset "samples of other types" begin
    A = test_monitors() do E, I
        monitor!(E, [:tabs, (:fire, [3, 1])]; sr = 1kHz)                       # integers
        monitor!(I, [(:tabs, [70, 2, 70])]; sr = 500Hz)
    end
    @test length(A.P[1].records[:tabs]) > 50 && A.P[1].records[:tabs][1] isa Vector{<:Integer}

    # `Float64` vectors, matrices with a list of neurons
    test_monitors((E, X, S, W) -> monitor!(X, [:x, (:r, [250, 9])]; sr = 1kHz), () -> rate_network(; VFT = Vector{Float64}); chunks = (RECORD_CHUNKS,))
    A = test_monitors(() -> tripod_network(; N = 160); chunks = ([10.0f0, 5.0f0],)) do E, I
        monitor!(E, [(:g, [150, 3, 80]), :h], :synvars_d1; sr = 1kHz)
    end
    @test size(A.P[1].records[:synvars_d1_g][1], 1) == 3

    # the list counts along the receptors of a matrix with a column per neuron
    synapse = DoubleAlphaCurrentSynapse((τ_fast = fill(2.0, 3), τ_slow = fill(9.0, 3), amp_slow = fill(0.1, 3)))
    ports() = (E = IF(; N = 96, name = "E", synapse); E.receptors.ports .= reshape(1:3*96, 3, 96); network([E]))
    A = test_monitors(E -> monitor!(E, [(:ports, [3, 1])], :receptors; sr = 1kHz), ports; chunks = ([PDT],))
    @test A.P[1].records[:receptors_ports][1] == reshape(1:3*96, 3, 96)[[3, 1], :]
end

@testset "samples of other types after `clear_records!`" begin
    build() = recorded_by((E, I) -> monitor!(E, [:tabs]; sr = 1kHz), ei_network)
    A, clock = build(), Time()
    run_serial!(A; chunks = [20.0f0], time = clock)
    PSM.clear_records!(A.P)
    run_serial!(A; chunks = [20.0f0], time = clock)
    B = build()
    pm = run_partitions!(B, 3; chunks = [20.0f0])
    PSM.clear_records!(B.P)
    sim!(pm, 20.0f0; workers = 1)
    @test isempty(record_differences(A, B)) && A.P[1].records[:start_time][:tabs] > 20
end

# ---- negative control -----------------------------------------------------------------------------------------------------------

@testset "negative control: the comparison sees a changed order" begin
    monitors!(list) = (E, I) -> monitor!(E, [(:v, list), (:fire, list), (:tabs, list)]; sr = 10kHz)
    A = run_serial!(recorded_by(monitors!([10, 261]), ei_network))
    B = recorded_by(monitors!([261, 10]), ei_network)
    run_partitions!(B, 3)
    @test Set(record_differences(A, B)) == Set(["E record v", "E record tabs"])      # one spike per step: the same events
end

# ---- refused --------------------------------------------------------------------------------------------------------------------

@testset "monitors that are refused" begin
    function message(population, monitor)
        monitor!(population, monitor...)
        try
            partition(network([population])..., 2; dt = PDT)
            "no error"
        catch e
            e isa ArgumentError ? e.msg : rethrow()
        end
    end
    flicker = UserModels.Flicker(; N = 64)
    for (population, monitor, reason) in (
            (Tripod(; N = 64), ([:ic],), "work array"), (PoissonPopulation(; N = 64), ([:randcache],), "work array"),
            (IF(; N = 64), ([:N],), "number of neurons"), (Identity(; N = 64), ([:nwriters],), "belongs to the implementation"),
            (IF(; N = 64), ([:spikes],), "belongs to the implementation"), (flicker, ([:blocks],), "several values per neuron"),
            (UserModels.Flicker(; N = 64), ([:counts],), "does not store a value of type Dict"),
            (IF(; N = 64), ([(:v, [3, 65])],), "lists the neuron 65, which is not in 1:64"),
            (IF(; N = 64), ([(:fire, [0])],), "lists the neuron 0, which is not in 1:64"))
        text = message(population, monitor)
        @test occursin("the monitor of ", text) && occursin(population.name, text) && occursin(reason, text)
    end
end
