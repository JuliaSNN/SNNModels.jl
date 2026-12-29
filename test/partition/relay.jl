#=
Relay populations (`Identity`) and rate units in a partitioned run.

Inputs    relays driven by stimuli that log their writes (sparse update in the serial run), by synapses, and by both; rate units with a current.
Outputs   tests: a partitioned run equals the serial run bit for bit, and which update of the relay it uses. The continuation of such models is tested in
          `continuation.jl`.
=#
@isdefined(test_exact) || include("helpers.jl")

const STIMULI_ONLY = (:layer, :private, :times)

@testset "relay driven by $input" for input in (:layer, :private, :times, :synapse, :mixed)
    A = test_exact(() -> relay_network(input))
    @test all(p -> !isempty(first(fire_events(p))), A.P[1:2])
    for owners in OWNERS
        test_exact(() -> relay_network(input); counts = (3, 8), owners)
    end
end

@testset "relay driven by $input, exchange period" for input in (:layer, :mixed), owners in (nothing, random_owners)
    test_exact(() -> relay_network(input; delay = 8); exchange = :block, chunks = [96.0f0], split = [36.0f0, 60.0f0], counts = (3,), owners)
end

@testset "the slices use the sparse update where the serial run does" begin
    is_sparse(p) = p.tracked && p.spikes.fed && PSM._list_driven(p)
    for input in (STIMULI_ONLY..., :synapse, :mixed)
        A = run_serial!(relay_network(input); chunks = [5.0f0])
        pm = run_partitions!(relay_network(input), 3; chunks = [5.0f0])
        @test is_sparse(A.P[1]) == (input in STIMULI_ONLY)
        @test all(part -> is_sparse(part.P[1]) == is_sparse(A.P[1]), pm.parts)
    end
end

@testset "input that waits in the relay" begin
    # `g` was written by the last step or by the user, `fire` holds the spikes of the last step
    build() = begin
        net = relay_network(:layer)
        net.P[1].g[[4, 170, 299]] .= 2.0f0
        net.P[1].fire[[9, 170]] .= true
        net
    end
    A = build()
    # the serial relay does not know what was written by hand: its first step must be dense
    A.P[1].tracked = false
    run_serial!(A; chunks = [20.0f0])
    B = build()
    pm = run_partitions!(B, 3; chunks = [20.0f0], assignment = assign(B, 3, random_owners))
    @test isempty(differences(A, B, pm))
end

@testset "written back while driven by stimuli" begin
    # the list of the original relay is out of date after `gather!`: the serial run that goes on must not read it
    net, clock = relay_network(:private), Time()
    run_serial!(net; chunks = [30.0f0], time = clock)
    @test net.P[1].spikes.fed
    pm = run_partitions!(net, 3; chunks = [20.0f0], time = clock)
    while !any(part -> any(part.P[1].fire), pm.parts)              # up to a step with spikes
        run_partitioned!(pm, 1; workers = 1)
    end
    gather!(pm)
    steps = get_step(clock)
    @test any(net.P[1].fire)
    PSM.clear_records!(net.P)
    reset_time!(clock)
    run_serial!(net; chunks = [PDT, 10.0f0], time = clock)
    @test !any(==(0), first(fire_events(net.P[1])))

    whole, clock = relay_network(:private), Time()
    run_serial!(whole; chunks = [steps * PDT], time = clock)
    PSM.clear_records!(whole.P)
    reset_time!(clock)
    run_serial!(whole; chunks = [PDT, 10.0f0], time = clock)
    @test full_differences(whole, net) == String[]
end

@testset "rate units, $VFT" for VFT in (Vector{Float32}, Vector{Float64})
    build() = rate_network(; VFT)
    # samples of `Float64` are stored as vectors: `monitors.jl`
    A = test_exact(build)
    @test all(p -> std(p.r) > 0, A.P[2:4])
    for owners in OWNERS
        test_exact(build; counts = (3, 8), owners)
    end
end

@testset "rate units with a current stimulus" begin
    build() = begin
        net = rate_network()
        noise(p) = CurrentStimulus(p; param = CurrentNoise(p; I_base = 1.0, I_dist = PSM.Normal(0.0, 2.0)))
        append!(net.S, noise.(net.P[2:4]))
        net
    end
    for owners in (nothing, random_owners)
        test_exact(build; counts = (2, 3), owners)
    end
end

@testset "rate units have no spikes" begin
    X = Rate(; N = 64, name = "X")
    @test PSM._complete_layout(X).sends === PSM.SendsValues(:r)
    # `:fire` is not a field: nothing is recorded, in a serial run too
    @test_throws Exception monitor!(X, :fire) === nothing && partition(network([X])..., 2; dt = PDT)
end
