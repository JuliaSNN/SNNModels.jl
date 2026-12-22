#=
Records of a partitioned run: the same samples, spikes and sample times as the serial recorder, at a cost that does not depend on what was
recorded before.

Inputs    networks with every kind of monitor, run in one or several chunks.
Outputs   tests: the records equal those of the serial run; the bytes and the time of a short run after a long one; what is refused.
=#
@isdefined(test_exact) || include("helpers.jl")

# Two populations driven by layers; `monitors!(E, I)` sets the monitors.
function recorded_network(monitors!; kwargs...)
    net = ei_network(; monitors = Symbol[], kwargs...)
    foreach(PSM.clear_monitor!, net.P)
    monitors!(net.P...)
    return net
end

# The records of a partitioned run equal the serial ones for runs in one and in several chunks. `runner!(pm, duration)` runs one chunk.
# Returns the serial network of the last case.
function test_records(build; chunks = ([60.0f0], [20.0f0, 5.0f0, 35.0f0]), counts = (1, 2, 3, 8), runner! = nothing, plastic = false)
    A = nothing
    for durations in chunks
        A = run_serial!(build(); chunks = durations, plastic)
        for nparts in counts
            B = build()
            workers = available_workers(nparts)
            pm = partition(B.P, B.C, B.S, nparts; dt = PDT)
            for duration in durations
                runner! === nothing ? (plastic ? train! : sim!)(pm, duration; workers, pin = false) : runner!(pm, duration, workers)
            end
            merge_records!(pm)
            @test (nparts, record_differences(A, B)) == (nparts, String[])
        end
    end
    return A
end
n_samples(p, key) = size(dense_samples(p, key), ndims(p.records[key]))

# ---- samples --------------------------------------------------------------------------------------------------------------------

@testset "sampling rate" begin
    # every step (sr of 1/dt and above), every 10 steps, and a period of 7 steps, which does not divide the chunks
    A = test_records(() -> recorded_network((E, I) -> begin
        monitor!(E, [:v]; sr = 20kHz)
        monitor!(E, [:w]; sr = 1kHz)
        monitor!(I, [:v]; sr = 1 / 0.7f0)
        monitor!(I, :fire)
    end))
    @test [n_samples(A.P[1], :v), n_samples(A.P[1], :w), n_samples(A.P[2], :v)] == [601, 61, 86]
end

@testset "sample at time 0" begin
    A = test_records(() -> recorded_network((E, I) -> monitor!(E, [:v, :fire]; sr = 1kHz)); chunks = ([0.5f0], [0.5f0, 0.7f0]))
    @test n_samples(A.P[1], :v) == 2 && A.P[1].records[:start_time][:v] == 0

    # a model that has run before has no such sample, in the first run of its partitions nor in the next ones
    started() = recorded_network((E, I) -> monitor!(E, [:v, :fire]; sr = 1kHz))
    A = run_serial!(started(); chunks = [10.0f0], time = Time(5.0f0))
    B = started()
    run_partitions!(B, 3; chunks = [10.0f0], time = Time(5.0f0))
    @test isempty(record_differences(A, B)) && A.P[1].records[:start_time][:v] > 5

    # spikes of the previous simulation are still flagged when the clock is set back to 0: they are recorded at time 0
    build() = begin
        net = recorded_network((E, I) -> monitor!(E, [:v, :fire]; sr = 1kHz))
        net.P[1].fire[[3, 150, 151, 290]] .= true
        net
    end
    A = test_records(build; chunks = ([20.0f0],))
    @test count(==(0), first(fire_events(A.P[1]))) == 4
end

@testset "variables of struct fields, matrices" begin
    A = test_records(() -> recorded_network((E, I) -> monitor!(E, [:ge, :gi], :synvars; sr = 1kHz)))
    @test size(dense_samples(A.P[1], :synvars_ge)) == (300, 61)
    A = test_records(() -> tripod_network(; N = 256); counts = (1, 3))
    @test ndims(A.P[1].records[:synvars_d1_g]) == 3
end

@testset "size of the buffers" begin
    monitored(; kwargs...) = () -> recorded_network((E, I) -> monitor!(E, [:v, :fire]; sr = 1kHz, kwargs...))
    test_records(monitored())                                                            # default sizes
    test_records(monitored(monitor_time = 100ms, monitor_rate = 100Hz))                  # sized once
    # too small: the buffers grow, with one warning per record
    test_records(monitored(monitor_time = 15ms, monitor_rate = 1Hz))
    # default size of 1000 ms, exceeded in the second run
    test_records(monitored(monitor_rate = 1Hz); chunks = ([990.0f0, 20.0f0],), counts = (1, 3))
end

@testset "merge = false" begin
    build() = recorded_network((E, I) -> (monitor!(E, [:v, :fire]; sr = 1kHz); monitor!(I, :fire)))
    later!(pm, duration, workers) = sim!(pm, duration; workers, pin = false, merge = false)
    test_records(build; runner! = later!)
    # merged by a later run
    first_only!(pm, duration, workers) = sim!(pm, duration; workers, pin = false, merge = duration != 20.0f0)
    test_records(build; runner! = first_only!)

    # the spikes are in the partitions until the merge, the other variables are not
    net = build()
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    later!(pm, 60.0f0, 1)
    @test isempty(first(fire_events(net.P[1]))) && n_samples(net.P[1], :v) == 61
    merge_records!(pm)
    events = map(copy, fire_events(net.P[1]))
    @test !isempty(first(events))
    merge_records!(pm)                                   # nothing left
    @test fire_events(net.P[1]) == events
end

@testset "records cleared between two runs" begin
    build() = recorded_network((E, I) -> monitor!(E, [:v, :fire]; sr = 1kHz))
    clock = Time()
    A = run_serial!(build(); chunks = [30.0f0], time = clock)
    PSM.clear_records!(A.P)
    run_serial!(A; chunks = [20.0f0], time = clock)

    B = build()
    pm = run_partitions!(B, 3; chunks = [30.0f0])
    PSM.clear_records!(B.P)
    sim!(pm, 20.0f0; workers = 1)
    @test isempty(record_differences(A, B))
    @test A.P[1].records[:start_time][:v] > 30
end

@testset "steps with the same recorded time" begin
    # The clock is a Float64, the recorded times are Float32: after 2^21 ms two steps out of three have the same time. The spikes must
    # keep the order of the steps.
    run!(net, simulate!) = (Random.seed!(3); clock = Time{Float64}(2.0^21); simulate!(net, clock); net)
    strong_input(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 20kHz, μ = 3.0f0))]
    build() = recorded_network((E, I) -> monitor!(E, :fire); stimuli = strong_input)
    A = run!(build(), (net, time) -> run_serial!(net; chunks = [40.0f0], time))
    B = run!(build(), (net, time) -> run_partitions!(net, 3; chunks = [40.0f0], time))
    times, neurons = fire_events(A.P[1])
    @test !issorted(collect(zip(times, neurons)))                  # the case is reached
    @test isempty(record_differences(A, B))
end

@testset "with an exchange period and with plasticity" begin
    build() = ei_network(; delay = 8, ltp = STDPGerstner())
    test_records(build; plastic = true)
    A = run_serial!(ei_network(; delay = 8); chunks = [40.0f0, 24.0f0])
    B = ei_network(; delay = 8)
    run_partitions!(B, 3; exchange = :block, chunks = [40.0f0, 24.0f0])
    @test isempty(record_differences(A, B))
end

@testset "several workers write to one buffer" begin
    with_threads(4, "records of 4 and 8 partitions on 4 threads") do
        # slices of 16 to 48 neurons: the bounds share cache lines
        build() = recorded_network((E, I) -> monitor!(E, [:v, :w, :fire]; sr = 20kHz))
        A = run_serial!(build())
        for nparts in (4, 8), repetition in 1:3
            B = build()
            run_partitions!(B, nparts; workers = 4)
            @test isempty(record_differences(A, B))
        end
    end
end

# ---- cost -----------------------------------------------------------------------------------------------------------------------

# Smallest bytes and time (s) of ten runs of 5 ms after `history` ms, with buffers that hold the whole simulation.
function short_run_cost(history)
    net = recorded_network((E, I) -> monitor!(E, [:v, :w, :fire]; sr = 10kHz, monitor_time = 2100ms, monitor_rate = 100Hz))
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    run(duration) = sim!(pm, duration; workers = 1, pin = false)
    foreach(run, (5.0f0, 5.0f0, history))
    costs = [@timed(run(5.0f0)) for _ in 1:10]
    return (; bytes = minimum(c.bytes for c in costs), time = minimum(c.time for c in costs))
end

@testset "the cost of a run does not depend on the history" begin
    short_run_cost(5.0f0)                                            # compilation
    after_short, after_long = short_run_cost(5.0f0), short_run_cost(2000.0f0)      # the long history holds 48 MB of samples
    @test after_long.bytes < after_short.bytes + 10_000
    @test after_long.bytes < 200_000                                 # one sample of the history per step would be 240 kB
    @test after_long.time < 3 * after_short.time
end

# ---- refused --------------------------------------------------------------------------------------------------------------------

@testset "monitors that are refused" begin
    message(monitors!) = try
        net = recorded_network(monitors!)
        partition(net.P, net.C, net.S, 2; dt = PDT)
        "no error"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
    @test occursin("subset", message((E, I) -> monitor!(E, [(:v, [1, 2])])))
    counters = message((E, I) -> monitor!(I, [:tabs]))
    @test occursin("dense array", counters) && occursin("tabs of the population I", counters)

    # one value per dendrite, not per neuron
    T = Tripod(; N = 64, name = "T")
    monitor!(T, [:ic])
    @test_throws "no value per neuron" partition(network([T])..., 2; dt = PDT)

    # monitors set after the partition
    net = recorded_network((E, I) -> monitor!(E, [:v]))
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    monitor!(net.P[1], [:w])
    @test_throws "monitors of the population E have changed" sim!(pm, 1.0f0; workers = 1)
end
