#=
Partitions that own scattered neurons (`assignment`): a partitioned run equals the serial run bit for bit, in the numbers of the original
populations.

Inputs    the networks of the other files, with random, interleaved and descending assignments (`OWNERS`, `helpers.jl`).
Outputs   tests: spikes, records, state, weights and structure equal those of the serial run; `gather!`; random streams; requests that are refused.
=#
@isdefined(test_exact) || include("helpers.jl")

normalised(EE) = [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))]
scaled(EE) = [AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = 10ms, Wmin = 0.01, Wmax = 5.0))]
rewired(EE) = [MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0), EE)]
private_noise(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 2kHz)), poisson_layers(E, I, :ge)...,
                       CurrentStimulus(I; param = CurrentNoise(I; I_base = 300.0, I_dist = PSM.Normal(0.0, 50.0)), neurons = collect(1:3:75)),
                       PoissonStimulus(E, :gi; param = PoissonFixed(rate = 1kHz), neurons = [290, 3, 290, 150])]

# potentiation at every depolarised neuron: the deferred weights change
strong_vstdp(; kwargs...) = vSTDPParameter(; A_LTP = 1.0f-2, θ_LTP = -60.0f0, kwargs...)

# ---- every kind of synapse and rule ---------------------------------------------------------------------------------------------

const SCATTERED_COUNTS = (2, 3, 8)
const SCATTERED_RULES = (
    "no rule" => (;),
    "STDP" => (; ltp = STDPGerstner()),
    "short-term rule" => (; stp = MarkramSTPParameterEvent()),
    "normalisation" => (; ltp = STDPGerstner(), meta = normalised),
    "scaling, inhibitory rule" => (; ltpI = iSTDPRate(), meta = scaled),
    "turnover" => (; ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), meta = EE -> [rewired(EE)..., normalised(EE)...]),
)

@testset "$kind, delay $delay, $rule" for (kind, owners) in pairs(OWNERS), delay in (:none, 8, :het), (rule, kw) in SCATTERED_RULES
    test_exact(() -> ei_network(; delay, kw...); plastic = rule != "no rule", counts = SCATTERED_COUNTS, owners)
end

# the filters of this rule round a neuron by its place in the slice: lists with the rounding of the serial run
@testset "vSTDP, delay $delay, delayed potential $delay_uv" for delay in (:none, 8, :het), delay_uv in (0.0f0, 0.7f0)
    for meta in (EE -> (), scaled, rewired)
        test_exact(() -> ei_network(; delay, ltp = strong_vstdp(; delay_uv), meta); plastic = true, counts = SCATTERED_COUNTS,
                   owners = random_exact_owners)
    end
    test_exact(() -> ei_network(; delay, ltp = vSTDPDenseParameter(; delay_uv)); plastic = true, counts = (3,), owners = random_owners)
end

@testset "exchange period, $kind" for (kind, owners) in pairs(OWNERS)
    for delay in (8, :het)
        test_exact(() -> ei_network(; delay, stimuli = private_noise); exchange = :block, chunks = [96.0f0], split = [36.0f0, 60.0f0],
                   counts = SCATTERED_COUNTS, owners)
    end
end

@testset "private and common noise, $kind" for (kind, owners) in pairs(OWNERS)
    test_exact(() -> ei_network(; delay = :het, stimuli = private_noise, ltp = STDPGerstner()); plastic = true, counts = SCATTERED_COUNTS, owners)
end

# ---- populations ----------------------------------------------------------------------------------------------------------------

@testset "multicompartment populations" begin
    for owners in OWNERS
        test_exact(tripod_network; counts = SCATTERED_COUNTS, owners)
    end
    test_exact(() -> dendritic_network(N -> BallAndStick(; N, name = "E"), (:d,), [:v_s, :v_d]); counts = (3,), owners = random_owners)
    test_exact(() -> dendritic_network(N -> Multipod(; N, name = "E"), (:d1, :d2), [:v_s, :v_d1, :v_d2]); counts = (3,), owners = random_owners)
end

@testset "synaptic models rounded by position" begin
    # lists with the rounding of the serial run
    for (synapse, μ_layer) in ((SingleExpSynapse(), 2.0), (CurrentSynapse(), 200.0))
        test_exact(() -> ei_network(; excitatory = N -> IF(; N, name = "E", synapse), μ_layer); counts = SCATTERED_COUNTS, owners = random_exact_owners)
    end
end

@testset "parameters of the neurons" begin
    # a vector and a table with a row map: each neuron keeps its own
    τm = Float32.(range(5, 15; length = 300))
    different(N) = AdEx(; N, name = "E", param = PSM.make_heterogeneous(AdExParameter(), N; τm = PSM.Uniform(5.0f0, 15.0f0)))
    A = test_exact(() -> ei_network(; excitatory = different, μ_layer = 10.0); counts = (3,), owners = random_owners)
    @test A.P[1].param.τm isa Vector && !allequal(A.P[1].param.τm)

    τ = Indexed(1.5f0 .+ 7.5f0 .* rand(Xoshiro(4), Float32, 8, 2), PSM.sample_rows(Xoshiro(5), 8, 300))
    build() = ei_network(; excitatory = N -> GLIF(; N, name = "E", synapse = AlphaCurrentSynapse(; τ)), exc = :r1, inh = :r2, μ_layer = 150.0)
    test_exact(build; counts = (3,), owners = random_owners)
    net = build()
    pm = partition(net.P, net.C, net.S, 3; dt = PDT, assignment = assign(net, 3, random_owners))
    @test all(p -> pm.parts[p].P[1].synapse.τ.index == τ.index[pm.slices[1][p]], 1:3)
end

# ---- the lists ------------------------------------------------------------------------------------------------------------------

@testset "assignments that differ between the populations" begin
    build() = ei_network(; delay = :het, ltp = STDPGerstner(), stimuli = private_noise)
    A = run_serial!(build(); plastic = true)
    kinds = (random_owners, interleaved_owners, descending_owners, (N, nparts) -> sort(random_owners(N, nparts)))
    for of_E in kinds, of_I in kinds
        B = build()
        pm = run_partitions!(B, 3; plastic = true, assignment = [of_E(300, 3), of_I(75, 3)])
        @test isempty(differences(A, B, pm))
    end
end

@testset "contiguous partitions given by an assignment" begin
    # the bounds of the default slices: the same lists, and no merge
    build() = ei_network(; ltp = STDPGerstner())
    A, B = run_serial!(build(); plastic = true), build()
    default = partition(B.P, B.C, B.S, 3; dt = PDT)
    assignment = [contiguous_owners(length.(default.slices[i])) for i in 1:2]
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, assignment)
    @test pm.slices == default.slices && all(lists -> all(r -> r isa UnitRange, lists), pm.slices)
    @test all(pm.in_order) && all(part -> isempty(part.merging.spare), pm.parts)
    train!(pm, 100.0f0; workers = 1)
    @test isempty(differences(A, B, pm))

    reversed = partition(B.P, B.C, B.S, 3; dt = PDT, assignment = [descending_owners(300, 3), assignment[2]])
    @test reversed.in_order == [false, true]
end

@testset "one neuron per partition" begin
    build(; delay = :none, kw...) = begin
        Random.seed!(5)
        E, I = IF(; N = 8, name = "E"), IF(; N = 8, name = "I")
        dk = delay_keywords(delay)
        EE = SpikingSynapse(E, E, :ge; conn = (p = 0.6, μ = 3.0), LTPParam = STDPGerstner(), name = "EE", delay_keywords(delay)...)
        IE = SpikingSynapse(I, E, :gi; conn = (p = 0.5, μ = 2.0), name = "IE", dk...)
        foreach(p -> monitor!(p, [:v, :fire]; SAMPLE_SIZE...), (E, I))
        return network([E, I], [EE, IE, rewired(EE)...], [PoissonStimulus(p, :ge; param = PoissonFixed(rate = 8kHz, μ = 3.0f0)) for p in (E, I)])
    end
    for delay in (:none, 8, :het), owners in (nothing, interleaved_owners, descending_owners, random_owners)
        A, B = run_serial!(build(; delay); plastic = true), build(; delay)
        pm = run_partitions!(B, 8; plastic = true, assignment = assign(B, 8, owners))
        @test all(list -> length(list) == 1, pm.slices[1])
        @test !isempty(first(fire_events(A.P[1]))) && isempty(differences(A, B, pm))
        gather!(pm)
        @test B.P[1].v == A.P[1].v && B.C[1].I == A.C[1].I && B.C[1].W == A.C[1].W
    end
end

# ---- order of the spikes --------------------------------------------------------------------------------------------------------

@testset "spikes of a step in ascending order" begin
    # many neurons fire in the same step, in all the partitions
    strong(E, I) = [PoissonStimulus(p, :ge; param = PoissonFixed(rate = 20kHz, μ = 3.0f0)) for p in (E, I)]
    build() = ei_network(; delay = :none, stimuli = strong)
    for owners in OWNERS
        net = build()
        pm = partition(net.P, net.C, net.S, 3; dt = PDT, assignment = assign(net, 3, owners))
        merged_steps = 0
        for _ in 1:200
            run_partitioned!(pm, 1; workers = 1)
            fired = [findall(part.P[1].fire) for part in pm.parts]
            expected = sort(reduce(vcat, [Int[pm.slices[1][p][k] for k in fired[p]] for p in 1:3]))
            merged_steps += !issorted(reduce(vcat, [pm.slices[1][p][fired[p]] for p in 1:3]))
            for part in pm.parts
                spikes = part.proxies[1].spikes
                @test spikes.idx[1:spikes.n] == expected
                @test !any(part.proxies[1].fire)                    # nothing reads the flags in this network
            end
        end
        @test merged_steps > 20                                     # concatenation would not give this order
    end
end

@testset "flags of the presynaptic spikes: written if something reads them" begin
    strong(E, I) = [PoissonStimulus(p, :ge; param = PoissonFixed(rate = 20kHz, μ = 3.0f0)) for p in (E, I)]
    split(; kw...) = (net = ei_network(; stimuli = strong, kw...); (net, partition(net.P, net.C, net.S, 3; dt = PDT)))
    spikes_of(proxy) = proxy.spikes.idx[1:proxy.spikes.n]
    agree(pm) = all(findall(proxy.fire) == spikes_of(proxy) for part in pm.parts for proxy in part.proxies)
    empty_flags(pm) = !any(any(proxy.fire) for part in pm.parts for proxy in part.proxies)
    nspikes(pm) = sum(proxy.spikes.n for proxy in pm.parts[1].proxies)

    # a function of the user may read them: they follow the kind of each run
    _, pm = split(; delay = :none)
    look = LocalPerturbation((; kwargs...) -> nothing)
    seen = 0
    for _ in 1:20
        run_partitioned!(pm, 3; workers = 1)
        @test empty_flags(pm)
        run_partitioned!(pm, 3; workers = 1, perturbation! = look)
        @test agree(pm)
        seen += nspikes(pm)
    end
    @test seen > 0

    # only the proxy of the population whose connection reads them: E -> E, not I -> E
    for (rule, reads) in ((STDPGerstner(), false), (vSTDPDenseParameter(), true))
        _, pm = split(; delay = :none, ltp = rule)
        seen = 0
        for _ in 1:20
            run_partitioned!(pm, 3; workers = 1, plastic = true)
            for part in pm.parts
                @test findall(part.proxies[1].fire) == (reads ? spikes_of(part.proxies[1]) : Int[])
                @test !any(part.proxies[2].fire)
            end
            seen += pm.parts[1].proxies[1].spikes.n
        end
        @test seen > 0
    end

    # a monitor of the presynaptic spikes
    net = ei_network(; stimuli = strong, delay = :none)
    monitor!(net.C[1], [:fireJ]; SAMPLE_SIZE...)
    pm = partition(net.P, net.C, net.S, 3; dt = PDT)
    run_partitioned!(pm, 50; workers = 1)
    @test pm.parts[1].flagged == [true, false] && !any(pm.parts[2].flagged)
end

@testset "records" begin
    function monitored(E, I)
        monitor!(E, [:v, :w, :fire]; sr = 2kHz)
        monitor!(E, [:ge, :gi], :synvars; sr = 1kHz)
        monitor!(I, [:v]; sr = 1 / 0.7f0)
        monitor!(I, :fire)
    end
    build(; kw...) = begin
        net = ei_network(; monitors = Symbol[], kw...)
        foreach(PSM.clear_monitor!, net.P)
        monitored(net.P...)
        net
    end
    for owners in OWNERS, nparts in SCATTERED_COUNTS
        A, B = run_serial!(build(); chunks = [20.0f0, 5.0f0, 35.0f0]), build()
        pm = partition(B.P, B.C, B.S, nparts; dt = PDT, assignment = assign(B, nparts, owners))
        # the spikes of the first two runs wait in the partitions
        for (duration, merge) in ((20.0f0, false), (5.0f0, false), (35.0f0, true))
            sim!(pm, duration; workers = available_workers(nparts), pin = false, merge)
        end
        @test (nparts, record_differences(A, B)) == (nparts, String[])
    end

    # matrices whose first (Tripod) or last dimension is the neurons
    synapse = DoubleAlphaCurrentSynapse((τ_fast = fill(2.0, 3), τ_slow = fill(9.0, 3), amp_slow = fill(0.1, 3)))
    ports() = begin
        E = IF(; N = 96, name = "E", synapse)
        monitor!(E, [:ports], :receptors; SAMPLE_SIZE...)
        E.receptors.ports .= reshape(1:3*96, 3, 96)
        network([E])
    end
    B = ports()
    run_partitions!(B, 3; chunks = [PDT], assignment = assign(B, 3, random_owners))
    @test dense_samples(B.P[1], :receptors_ports)[:, :, 1] == reshape(1:3*96, 3, 96)
end

@testset "several workers" begin
    with_threads(4, "scattered partitions on 2, 3 and 4 threads") do
        build() = ei_network(; delay = :het, ltp = STDPGerstner(), meta = rewired)
        A = run_serial!(build(); plastic = true)
        for (nparts, workers) in ((2, 2), (3, 3), (4, 4), (8, 3), (8, 4), (4, 1)), owners in OWNERS
            B = build()
            pm = run_partitions!(B, nparts; workers, plastic = true, assignment = assign(B, nparts, owners))
            @test isempty(differences(A, B, pm))
        end
    end
end

# ---- random streams --------------------------------------------------------------------------------------------------------------

@testset "streams = :independent" begin
    # Input of a step per neuron, in the numbers of the population: listed neurons receive it, each with its own base current.
    E = IF(; N = 256, name = "E")
    base = Float32.(1:256)
    listed = [250, 3, 70, 4]
    current = CurrentStimulus(E; param = CurrentNoise(; I_base = base, I_dist = PSM.Normal(0.0, 0.0), α = zeros(Float32, 256)), neurons = listed)
    counts = PoissonStimulus(E, :ge; param = PoissonFixed(rate = 200kHz, μ = 1.0f0), neurons = listed)      # 20 per step: never 0 in practice
    for streams in (:replay, :independent), owners in OWNERS
        pm = partition([E], [], [current, counts], 4; dt = PDT, streams, assignment = [owners(256, 4)])
        foreach(part -> PSM._run_stimuli!(part, Ref(PDT)), pm.parts)
        I = stacked([part.P[1].I for part in pm.parts], pm.slices[1])
        g = stacked([part.P[1].receptors.glu for part in pm.parts], pm.slices[1])
        @test sort(findall(!=(0), I)) == sort(listed) && I[listed] == base[listed]
        @test sort(findall(!=(0), g)) == sort(listed)
    end

    # reproducible, and different from the replayed noise
    activity(; kwargs...) = begin
        net = ei_network(; stimuli = private_noise)
        pm = run_partitions!(net, 3; assignment = assign(net, 3, random_owners), kwargs...)
        (fire_events(net.P[1]), stacked([part.P[1].v for part in pm.parts], pm.slices[1]))
    end
    first_run = activity(streams = :independent)
    @test activity(streams = :independent, workers = 1, chunks = [30.0f0, 70.0f0]) == first_run != activity()

    # without private noise it is the serial run
    build() = ei_network(; ltp = STDPGerstner(), meta = rewired)
    A, B = run_serial!(build(); plastic = true), build()
    @test isempty(differences(A, B, run_partitions!(B, 3; plastic = true, streams = :independent, assignment = assign(B, 3, random_owners))))
end

# ---- requests -------------------------------------------------------------------------------------------------------------------

@testset "assignments that are refused" begin
    net = ei_network()
    message(assignment, nparts = 3) = try
        partition(net.P, net.C, net.S, nparts; dt = PDT, assignment)
        "no error"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
    E, I = interleaved_owners(300, 3), interleaved_owners(75, 3)
    @test message([E, I]) == "no error" == message((E, I))
    @test occursin("1 vectors for 2 populations", message([E]))
    @test occursin("one vector of partition numbers per population", message(E))
    @test occursin("one vector of partition numbers per population", message([Float32.(E), I]))
    @test occursin("population I: it has 300 entries for 75 neurons", message([E, E]))
    @test occursin("population E: the neuron 3 is given to the partition 3, which is not in 1:2", message([E, I], 2))
    @test occursin("population I: the neuron 1 is given to the partition 0", message([E, I .- 1]))
    @test occursin("population I: the partition(s) 1, 3 have no neuron", message([E, fill(2, 75)]))
    @test occursin("needs a model made by `compose`", message((; E, I)))
    # also checked when nothing is split
    @test occursin("not in 1:1", message([E, I], 1)) && message([fill(1, 300), fill(1, 75)], 1) == "no error"

    # the lists for which the rounding may differ are announced
    @test_logs (:warn, r"rounding errors") match_mode = :any partition(net.P, net.C, net.S, 2; dt = PDT, assignment = assign(net, 2, random_owners))
    even = ei_network(; N = 256)
    @test_logs partition(even.P, even.C, even.S, 2; dt = PDT, assignment = assign(even, 2, random_exact_owners))
end

@testset "assignment by the names of the populations" begin
    build() = (net = ei_network(); PSM.compose(; I = net.P[2], E = net.P[1], EE = net.C[1], EI = net.C[2], silent = true))
    model = build()
    owners = (; E = random_owners(300, 3), I = interleaved_owners(75, 3))
    pm = partition(model, 3; dt = PDT, assignment = owners)
    for (i, p) in enumerate(pm.pops), k in 1:3
        @test pm.slices[i][k] == findall(==(k), p === model.pop.E ? owners.E : owners.I)
    end
    by_position = partition(model, 3; dt = PDT, assignment = [owners[name] for name in keys(model.pop)])
    @test by_position.slices == pm.slices
    @test_throws "names the populations E, X, the model has E, I" partition(model, 3; dt = PDT, assignment = (; E = owners.E, X = owners.I))
end

# ---- partitions of very different size ------------------------------------------------------------------------------------------
# The small partitions wait for the large one at every meeting: a missing meeting would let them read what is not written yet.

unequal_owners(N, nparts) = [i <= 32(nparts - 1) ? cld(i, 32) + 1 : 1 for i in 1:N]

function test_unequal(build; nparts = min(3, Threads.nthreads()), chunks = [30.0f0, 30.0f0], owners = unequal_owners, kwargs...)
    A, B = run_serial!(build(); chunks, plastic = true), build()
    gather!(run_partitions!(B, nparts; chunks, plastic = true, assignment = assign(B, nparts, owners), kwargs...))
    @test full_differences(A, B) == String[] && length(fire_events(A.P[1])[1]) > 100
    return nothing
end

@testset "several workers" begin
    with_threads(2, "unequal and scattered partitions on several threads") do
        @testset "unequal partitions, $exchange" for exchange in (:in_step, :block)
            test_unequal(() -> ei_network(; N = 2400, delay = 2, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(τD = 60.0f0, τF = 200.0f0), μ_layer = 4.0); exchange)
        end
        @testset "unequal partitions, weights of rates that are updated and recorded in every step" begin
            test_unequal(() -> begin
                net = mixed_network(; N = 1200)
                monitor!(net.C[findfirst(c -> c isa RateSynapse, net.C)], [:W]; sr = 1 / PDT, monitor_time = 70ms)
                net
            end)
        end
        @testset "by blocks of $D steps, scattered neurons, many spikes per step, unequal weights" for D in (2, 8)
            build() = (net = ei_network(; N = 320, delay = D, μ_layer = 60.0); net.C[1].W .*= rand(Xoshiro(1), Float32, length(net.C[1].W)); net)
            test_unequal(build; chunks = [16.0f0, 16.0f0], exchange = :block, owners = random_exact_owners)
        end
    end
end
