#=
Whether partitions still belong to the state of their model, and what a run that does not happen or does not end leaves behind.

Inputs    networks with delays, plasticity and monitors, run by the serial loop and in partitions in every order.
Outputs   tests: partitions that are out of date, and a model that is behind its partitions, are refused and stay as they are; the documented sequences give the
          results of the serial run; a run of 0 steps changes nothing; after a run that failed the original model goes on from before it.
=#
@isdefined(test_exact) || include("helpers.jl")

refused_with(f) = try
    f()
    "no error"
catch e
    e isa ArgumentError ? e.msg : "unexpected $(typeof(e)): $(sprint(showerror, e))"
end

function monitored_network(; kwargs...)
    net = ei_network(; delay = :het, ltp = STDPGerstner(), μ_layer = 4.0, kwargs...)
    monitor!(net.C[1], [:W]; SAMPLE_SIZE...)
    monitor!(net.S[1], [:g]; SAMPLE_SIZE...)
    return net
end
model_on(net, clock) = (; pop = net.P, syn = net.C, stim = net.S, time = clock)
split_on(net, clock, nparts = 2; kwargs...) = partition(net.P, net.C, net.S, nparts; dt = PDT, time = clock, kwargs...)
train_one!(pm, duration; kwargs...) = train!(pm, duration; workers = 1, pin = false, kwargs...)
serial!(net, clock, duration) = run_serial!(net; plastic = true, chunks = [duration], time = clock)

# ---- partitions that are out of date -------------------------------------------------------------------------------------------

@testset "the model has run without its partitions: $what, $nparts partitions" for nparts in (1, 2), reset in (false, true),
    (what, go_on!) in ("serial run" => (net, clock) -> serial!(net, clock, 5.0), "one step" => (net, clock) -> train!(net.P, net.C, net.S, PDT, clock),
                       "other partitions" => (net, clock) -> gather!(run_partitions!(net, 3; chunks = [5.0], time = clock, workers = 1)),
                       "parallel" => (net, clock) -> Threads.nthreads() > 1 && sim!(net.P, net.C, net.S; dt = PDT, duration = 5.0, time = clock, parallel = 2))

    what == "parallel" && Threads.nthreads() == 1 && continue
    net, clock = monitored_network(), Time()
    pm = split_on(net, clock, nparts)
    train_one!(pm, 10.0)
    gather!(pm)
    go_on!(net, clock)
    reset && reset_time!(model_on(net, clock))                              # the time 0 says nothing about the state
    before, time = deepcopy(net), get_time(clock)

    @test occursin("out of date", refused_with(() -> gather!(pm)))
    @test occursin("out of date", refused_with(() -> train_one!(pm, 1.0)))
    @test full_differences(before, net) == String[] && get_time(clock) == time
    @test split_on(net, clock, nparts) isa PartitionedModel
end

@testset "two partitioned models of one model" begin
    net, clock = monitored_network(), Time()
    a, b = split_on(net, clock), split_on(net, clock, 3)
    train_one!(a, 5.0)
    @test occursin("out of date", refused_with(() -> train_one!(b, 5.0))) && occursin("out of date", refused_with(() -> gather!(b)))
    train_one!(a, 5.0)
    gather!(a)
    @test occursin("out of date", refused_with(() -> gather!(b)))
    @test full_differences(run_serial!(monitored_network(); plastic = true, chunks = [5.0, 5.0]), net) == String[]
end

# ---- a model that is behind its partitions -------------------------------------------------------------------------------------

@testset "a model whose state is in its partitions is refused" begin
    net, clock = monitored_network(), Time()
    pm = split_on(net, clock)
    model = model_on(net, clock)
    @test modelcopy(model) isa NamedTuple                                      # the partitions have not run
    train_one!(pm, 10.0)
    before = deepcopy(net)
    uses = ("sim!" => () -> sim!(model, 1ms), "train!" => () -> train!(model, 1ms), "no step" => () -> sim!(model, 0ms),
            "vectors" => () -> sim!(net.P, net.C, net.S; duration = 1.0f0, time = clock), "one step" => () -> sim!(net.P, net.C, net.S, PDT, clock),
            "partition" => () -> partition(model, 3; dt = PDT), "one partition" => () -> partition(model, 1; dt = PDT),
            "modelcopy" => () -> modelcopy(model), "a copy" => () -> sim!(deepcopy(model), 1ms), "perturbation_test" => () -> perturbation_test(model, 1ms),
            "perturbation_tests" => () -> perturbation_tests(model, 1ms, (; control = (;))),
            "parallel" => () -> Threads.nthreads() > 1 ? sim!(model, 1ms; parallel = 2) : sim!(model, 1ms))
    @testset "$name" for (name, use) in uses
        @test occursin("gather!", refused_with(use))
    end
    reset_time!(clock)
    @test occursin("gather!", refused_with(() -> sim!(model, 1ms)))            # a reset does not bring the state back
    clock.t[1], clock.tt[1] = 10, 100
    @test full_differences(before, net) == String[]

    gather!(pm)
    @test all(((_, use),) -> refused_with(use) == "no error", uses)
end

# ---- the documented sequences ---------------------------------------------------------------------------------------------------

@testset "run, gather!, run, reset, clear, run, serial, partition again: dt = $dt, merge = $merge" for dt in TIME_STEPS, merge in (true, false)
    function sequence!(net, clock, run!, bring_back!)
        model = model_on(net, clock)
        run!(8.0)
        bring_back!()
        bring_back!()
        run!(8.0)
        reset_time!(model)
        clear_records!(model)
        run!(8.0)
        bring_back!()
        reset_time!(model)
        bring_back!()
        run!(8.0)
        bring_back!()
        return net
    end
    A, clock = monitored_network(), Time(; dt)
    run!(duration) = run_serial!(A; plastic = true, chunks = [duration], time = clock, dt)
    sequence!(A, clock, run!, () -> nothing)
    run!(5.0)
    run!(5.0)

    B, clockB = monitored_network(), Time(; dt)
    pm = partition(B.P, B.C, B.S, 3; dt, time = clockB)
    sequence!(B, clockB, duration -> train_one!(pm, duration; merge), () -> gather!(pm))
    run_serial!(B; plastic = true, chunks = [5.0], time = clockB, dt)          # the model goes on by itself
    pm = partition(B.P, B.C, B.S, 2; dt, time = clockB)
    train_one!(pm, 5.0)
    gather!(pm)
    @test full_differences(A, B) == String[] && (clock.t, clock.tt) == (clockB.t, clockB.tt)
end

# `reset_time!(model)` shifts the stored times of the original model, `gather!` those of the partitions: the model holds them before it runs again.
@testset "reset, then gather! without a run, exchange = $exchange" for exchange in (:in_step, :block)
    build() = ei_network(; delay = 5, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), μ_layer = 4.0, stimuli = (E, I) -> [poisson_layers(E, I, :ge)...,
        Stimulus(SpikeTimeParameter(sort(rand(300) .* 60.0), rand(1:50, 300)), E, :ge; conn = (p = 0.1, μ = 2.0), N = 50)])
    A, clock = build(), Time()
    serial!(A, clock, 25.0)
    reset_time!(model_on(A, clock))
    B, clockB = build(), Time()
    pm = split_on(B, clockB, 3; exchange)
    train_one!(pm, 25.0)
    reset_time!(model_on(B, clockB))
    gather!(pm)
    # by blocks the time of a spike is moved to its emission and back, off the grid after a reset: equal up to the rounding
    @test filter(name -> exchange === :in_step || !contains(name, "last_"), full_differences(A, B)) == String[]
    @test all(field -> isapprox(replace(getfield(A.C[1].LTPVars, field), -Inf => 0), replace(getfield(B.C[1].LTPVars, field), -Inf => 0)), (:last_pre, :last_post))
    @test maximum(B.C[1].LTPVars.last_post) <= 0 && B.S[3].last_call == [0]
    serial!(A, clock, 30.0)
    copy!(Random.default_rng(), PSM._stream_after(pm.parts))
    serial!(B, clockB, 30.0)
    @test !any(contains("W"), full_differences(A, B))
end

@testset "the waiting spikes come with gather!" begin
    A = run_serial!(monitored_network(); plastic = true, chunks = [20.0, 20.0])
    B, clock = monitored_network(), Time()
    pm = split_on(B, clock)
    train_one!(pm, 20.0; merge = false)
    gather!(pm)
    @test !isempty(fire_events(B.P[1])[1])
    serial!(B, clock, 20.0)
    merge_records!(pm)                                                          # nothing is left to merge
    @test full_differences(A, B) == String[] && issorted(fire_events(B.P[1])[1])
end

# ---- runs without a step --------------------------------------------------------------------------------------------------------

@testset "a run of $steps steps changes nothing" for steps in (0, -8)
    # spikes in flight, whose arrival steps belong to dt = 0.1 ms
    build() = (net = monitored_network(); clock = Time(); serial!(net, clock, 10.0); (net, clock))
    net, clock = build()
    before, stream = deepcopy(net), copy(Random.default_rng())
    state(T) = (T.t[1], T.tt[1], T.dt)
    time = state(clock)
    for dt in (0.1f0, 0.2f0), nparts in (1, 2)
        pm = partition(net.P, net.C, net.S, nparts; dt, time = clock)
        @test run_partitioned!(pm, steps; plastic = true, workers = 1) == 0
        @test train!(pm, steps * dt; workers = 1) == 0
        gather!(pm)
        Threads.nthreads() > 1 && train!(net.P, net.C, net.S; dt, duration = steps * dt, time = clock, parallel = 2)
        @test (dt, nparts, full_differences(before, net), state(clock)) == (dt, nparts, String[], time)
        @test Random.default_rng() == stream
    end

    # between two runs by blocks: the period does not go back
    build_block() = ei_network(; delay = 8)
    A, B = run_serial!(build_block(); chunks = [8.0, 8.0]), build_block()
    pm = partition(B.P, B.C, B.S, 2; dt = PDT, exchange = :block)
    foreach(n -> run_partitioned!(pm, n; workers = 1), (80, steps, steps, 80))
    gather!(pm)
    @test full_differences(A, B) == String[]
end

# ---- runs that are refused or fail ----------------------------------------------------------------------------------------------

@testset "a refused run changes nothing" begin
    A, B, clock = serial!(monitored_network(), Time(), 10.0), monitored_network(), Time()
    pm = split_on(B, clock)
    for wrong in ((; workers = 3), (; neurons_per_thread = 64), (; pin = :always), (; perturbation! = identity), (; seed = 5, workers = 3))
        @test refused_with(() -> train!(pm, 1.0; wrong...)) != "no error"
    end
    full, time = clock.tt[1], clock.t[1]
    foreach(T -> T.tt[1] = typemax(Int) - 1, (clock, (part.time for part in pm.parts)...))
    @test occursin("cannot count", refused_with(() -> train_one!(pm, 1.0)))
    foreach(T -> T.tt[1] = full, (clock, (part.time for part in pm.parts)...))
    monitor!(B.P[2], [:v])
    @test occursin("monitors", refused_with(() -> train_one!(pm, 1.0)))
    PSM.clear_monitor!(B.P[2])
    monitor!(B.P[2], :fire; RATE_SIZE...)

    # a record whose variable has another size now
    size_of = B.C[1].records[:meta][:snapshot_size]
    size_of[:W], B.C[1].records[:start_time][:W] = (3,), 0.0
    @test occursin("holds samples of size", refused_with(() -> train_one!(pm, 1.0)))
    size_of[:W] = size(B.C[1].W)
    delete!(B.C[1].records[:start_time], :W)

    @test pm.status === :ready && !clock.is_in_partitions && clock.nruns == 0
    train_one!(pm, 10.0)
    gather!(pm)
    @test full_differences(A, B) == String[]
end

# a global variable: the partitions copy what a rate function holds
const RATE_IS_BROKEN = Ref(false)
@testset "after a run that failed the model goes on from before it" begin
    rate(t, v) = RATE_IS_BROKEN[] && t > 12 ? error("no rate") : 1kHz
    build() = monitored_network(; stimuli = (E, I) -> [PoissonStimulus(E, :ge; param = PoissonVariable(; rate, variables = Dict{Symbol,Any}())), poisson_layers(E, I, :ge)...])
    A = run_serial!(build(); plastic = true, chunks = [10.0, 10.0])
    B, clock = build(), Time()
    pm = split_on(B, clock)
    train_one!(pm, 10.0)
    gather!(pm)
    before = deepcopy(B)
    RATE_IS_BROKEN[] = true
    @test_throws "no rate" train_one!(pm, 10.0)
    RATE_IS_BROKEN[] = false
    for use in (() -> train_one!(pm, 1.0), () -> gather!(pm), () -> merge_records!(pm))
        @test occursin("stopped by an error or an interrupt", refused_with(use))
    end
    @test get_time(clock) == 10 && PSM.plasticity_value(B.C[1], :W) == PSM.plasticity_value(before.C[1], :W)
    pm = split_on(B, clock)                                                       # with the random stream that `gather!` has set
    train_one!(pm, 10.0)
    gather!(pm)
    @test full_differences(A, B) == String[]

    # the state of a successful run was not written back: it is lost with the partitions
    train_one!(pm, 5.0)
    RATE_IS_BROKEN[] = true
    @test_throws "no rate" train_one!(pm, 10.0)
    RATE_IS_BROKEN[] = false
    @test occursin("gather!", refused_with(() -> serial!(B, clock, 1.0)))
end
