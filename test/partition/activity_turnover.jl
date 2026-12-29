#=
Activity-dependent turnover in partitions: at an event the least active synapses of the whole connection move, whatever the number of partitions.

Inputs    networks with `ActivityDependentTurnover`, with several events per run, alone and with other rules.
Outputs   tests: same activity traces, structure, weights and spikes as the serial run.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")

# 20 events in 100 ms; the traces are short, so that the least active synapses change between two events
activity_turnover(EE; τ = 5.0f0, fraction = 0.1f0, μ = 1.0f0) = MetaPlasticity(ActivityDependentTurnover(; τ, fraction, τpre = 20.0f0, τpost = 30.0f0, μ), EE)
least_active(EE) = [activity_turnover(EE)]
rules_of(net) = [c for c in net.C if c isa Turnover]

const ACTIVITY_CASES = (
    "no delay" => (; delay = :none, meta = least_active),
    "one delay per synapse" => (; delay = :het, meta = least_active),
    "STDP and stored efficacy" => (; delay = 8, meta = least_active, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent()),
    "deferred weights" => (; delay = :het, meta = least_active, ltp = vSTDPParameter(; A_LTP = 1.0f-2, θ_LTP = -60.0f0, Wmax = 1.2f0)),
    "with a random turnover and a normalisation" => (; delay = :het, ltp = STDPGerstner(), meta = EE -> [
        activity_turnover(EE), SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms)),
        MetaPlasticity(RandomTurnover(τ = 7.0f0, threshold = 0.1f0, μ = 1.0f0), EE)]),
    "an event at every step" => (; delay = 8, meta = EE -> [activity_turnover(EE; τ = 0.1f0, fraction = 0.01f0)]),
)

@testset "partitioned == serial: $name" for (name, kw) in ACTIVITY_CASES
    build() = ei_network(; μ_layer = 4.0, kw...)
    A = nothing
    # the filters of `vSTDPParameter` are rounded as in the serial run for blocks of 16 neurons only (see `partition`)
    scattered = name == "deferred weights" ? (random_exact_owners,) : (random_owners, descending_owners)
    for owners in (nothing, scattered...)
        A = test_exact(build; plastic = true, owners)
    end
    @test A.C[1].I != build().C[1].I && !allequal(rules_of(A)[1].p_values)

    # the traces of the whole populations, the threshold and the activity of the synapses are written back
    for nparts in (2, 3, 8)
        B = build()
        pm = run_partitions!(B, nparts; plastic = true)
        @test all(iszero, rules_of(B)[1].pre)                                    # a run does not modify the original rule
        gather!(pm)
        for (a, b) in zip(rules_of(A), rules_of(B)), f in (:pre, :post, :p_rewire, :p_values)
            @test (nparts, f, getfield(a, f) == getfield(b, f)) == (nparts, f, true)
        end
    end
end

@testset "a synapse between two populations" begin
    # nothing else reads the spikes of the postsynaptic population
    build() = begin
        net = source_network(SOURCES.sparse; μ = 6.0)
        XE = net.C[1]
        return network(net.P[1:2], [XE, activity_turnover(XE)], net.S)
    end
    for owners in (nothing, random_owners)
        A = test_exact(build; plastic = true, owners)
        @test A.C[1].I != build().C[1].I && any(>(0), A.C[2].post)
    end
end

@testset "sim! moves nothing" begin
    build() = ei_network(; μ_layer = 4.0, meta = least_active)
    A = test_exact(build)
    @test A.C[1].I == build().C[1].I && all(iszero, A.C[5].pre)
end

@testset "written back and partitioned again, from $(start / 1000) s, dt = $dt, reset: $reset" for start in (0.0, 2100e3), dt in TIME_STEPS, reset in (false, true)
    build() = ei_network(; μ_layer = 4.0, last(ACTIVITY_CASES[5])...)
    durations = (21.0, 20.0, 16.0)
    restart!(net, clock) = reset && reset_time!((; pop = net.P, syn = net.C, stim = net.S, time = clock))
    A, clock = build(), Time(start; dt)
    for (k, duration) in enumerate(durations)
        k > 1 && restart!(A, clock)
        run_serial!(A; chunks = [duration], dt, plastic = true, time = clock)
    end
    B, clock = build(), Time(start; dt)
    for (k, (duration, nparts, owners)) in enumerate(zip(durations, (3, 2), (random_owners, nothing)))
        k > 1 && restart!(B, clock)
        gather!(run_partitions!(B, nparts; chunks = [duration], dt, plastic = true, time = clock, assignment = assign(B, nparts, owners)))
    end
    restart!(B, clock)
    run_serial!(B; chunks = [durations[3]], dt, plastic = true, time = clock)
    @test record_differences(A, B) == String[] && A.P[1].v == B.P[1].v
    @test all(f -> getfield(A.C[1], f) == getfield(B.C[1], f), (:I, :colptr, :W)) && A.C[5].pre == B.C[5].pre && A.C[5].post == B.C[5].post
end

@testset "a reset without writing back" begin
    build() = ei_network(; μ_layer = 4.0, delay = :het, meta = least_active)
    A, clock = build(), Time()
    run_serial!(A; chunks = [23.0], plastic = true, time = clock)
    reset_time!(clock)
    run_serial!(A; chunks = [20.0], plastic = true, time = clock)
    B, clock = build(), Time()
    pm = partition(B..., 3; dt = PDT, time = clock)
    train!(pm, 23.0; workers = available_workers(3), pin = false)
    reset_time!(clock)
    train!(pm, 20.0; workers = available_workers(3), pin = false)
    @test differences(A, B, pm) == String[]
end

@testset "refused with an exchange period" begin
    @test_throws "ActivityDependentTurnover moves synapses" partition(ei_network(; delay = 8, meta = least_active)..., 2; dt = PDT, exchange = :block)
end

@testset "bytes per step between two events" begin
    # with parameters of a concrete type: the keyword constructor makes an `ActivityDependentTurnover{Any}`, for which the serial step allocates as well
    param = ActivityDependentTurnover{Float32}(-1, 1000, 0.1, 20, 30, 1)
    for owners in (nothing, random_owners)
        @test partitioned_bytes(ei_network(; μ_layer = 4.0, meta = EE -> [MetaPlasticity(param, EE)]), true; owners) == 0
        random = RandomTurnover(; τ = 1000.0f0, threshold = 0.1f0, μ = 1.0f0)
        @test partitioned_bytes(ei_network(; meta = EE -> [MetaPlasticity(random, EE)]), true; owners) == 0
    end
end
