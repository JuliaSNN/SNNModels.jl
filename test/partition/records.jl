#=
Records of a partitioned run: the same samples, spikes and sample times as the serial recorder, at a cost that does not depend on what was
recorded before.

Inputs    networks with every kind of monitor, run in one or several chunks.
Outputs   tests: the records equal those of the serial run; the bytes of a short run after a long one; what is refused.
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

    # spikes of the previous simulation are still flagged when the clock is set back to 0: they belong to its last step, and are not recorded at time 0
    build() = begin
        net = recorded_network((E, I) -> monitor!(E, [:v, :fire]; sr = 1kHz))
        net.P[1].fire[[3, 150, 151, 290]] .= true
        net
    end
    A = test_records(build; chunks = ([20.0f0],))
    @test !any(==(0), first(fire_events(A.P[1]))) && A.P[1].records[:start_time][:fire] == 0
end

@testset "variables of struct fields, matrices" begin
    A = test_records(() -> recorded_network((E, I) -> monitor!(E, [:ge, :gi], :synvars; sr = 1kHz)))
    @test size(dense_samples(A.P[1], :synvars_ge)) == (300, 61)
    A = test_records(() -> tripod_network(; N = 256); counts = (1, 3))
    @test ndims(A.P[1].records[:synvars_d1_g]) == 3
end

@testset "variables whose last dimension is the neurons" begin
    synapse() = DoubleAlphaCurrentSynapse((τ_fast = fill(2.0, 3), τ_slow = fill(9.0, 3), amp_slow = fill(0.1, 3)))
    build() = begin
        net = ei_network(; N = 96, excitatory = N -> IF(; N, name = "E", synapse = synapse()), exc = :r1, inh = :r2, μ_layer = 40.0,
                         monitors = Symbol[])
        monitor!(net.P[1], [:ports], :receptors; SAMPLE_SIZE...)           # a matrix (receptors x neurons)
        # the buffers are empty after each step: a value that stays is written into them
        net.P[1].receptors.ports .= reshape(1:3*96, 3, 96)
        net
    end
    A = test_records(build; chunks = ([0.0f0 + PDT],), counts = (3,))
    @test dense_samples(A.P[1], :receptors_ports)[:, :, 1] == reshape(1:3*96, 3, 96)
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

@testset "records cleared between two runs, merge = $merge" for merge in (true, false)
    build() = recorded_network((E, I) -> (monitor!(E, [:v, :fire]; sr = 1kHz); monitor!(I, :fire)))
    # 30 ms, `clear!(P)`, 20 ms: with `merge = false` the spikes of the first run are still in the partitions when they are cleared
    clear_all!(P) = PSM.clear_records!(P)
    clear_fire!(P) = PSM.clear_records!(P[1], :fire)         # one variable of one population
    set_again!(P) = (PSM.clear_monitor!(P[1]); monitor!(P[1], [:v, :fire]; sr = 1kHz))

    for clear! in (clear_all!, clear_fire!, set_again!)
        clock = Time()
        A = run_serial!(build(); chunks = [30.0f0], time = clock)
        clear!(A.P)
        run_serial!(A; chunks = [20.0f0], time = clock)
        @test !isempty(first(fire_events(A.P[1])))

        B = build()
        pm = partition(B.P, B.C, B.S, 3; dt = PDT)
        sim!(pm, 30.0f0; workers = 1, merge)
        clear!(B.P)
        sim!(pm, 20.0f0; workers = 1, merge)
        merge_records!(pm)
        @test (nameof(clear!), record_differences(A, B)) == (nameof(clear!), String[])
        clear! === clear_all! && @test A.P[1].records[:start_time][:v] > 30 && A.P[1].records[:start_time][:fire] > 30
    end
end

# The records start again at 0, those of the connections and stimuli too, whose recorders in the partitions have seen the time before the reset.
@testset "warm-up, clear, reset, record: merge = $merge, last run of $last ms" for merge in (true, false), last in (20.0f0, 0.5f0)
    build() = begin
        net = ei_network(; delay = :het, ltp = STDPGerstner(), meta = EE -> [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 2ms))])
        monitor!(net.C[1], [:W, :g]; sr = 1kHz)
        monitor!(net.C[5], [:W1]; sr = 1kHz)
        monitor!(net.S[1], [:g, :W]; sr = 1kHz)
        monitor!(net.P[1], [:tabs]; sr = 1kHz)                                 # not stored in columns
        net
    end
    function protocol!(net, clock, run!)
        model = (; pop = net.P, syn = net.C, stim = net.S, time = clock)
        run!(20.0f0)
        clear_records!(model)
        reset_time!(model)
        run!(20.0f0)
        reset_time!(clock)                                                      # without a clear: the older samples lie at negative times
        run!(last)
    end
    A, clock = build(), Time()
    protocol!(A, clock, duration -> run_serial!(A; chunks = [duration], plastic = true, time = clock))
    B, clockB = build(), Time()
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, time = clockB)
    protocol!(B, clockB, duration -> train!(pm, duration; workers = 1, merge))
    gather!(pm)
    @test full_differences(A, B) == String[]
    for x in (B.C[1], B.C[5], B.S[1]), key in x.records[:data]
        @test (x.records[:start_time][key], x.records[:end_time][key]) == (-20, last == 20 ? 20 : 0)
    end
end

@testset "warm-up, reset, record: weights of rates that are updated" begin
    build() = (net = mixed_network(; N = 64); foreach(c -> c isa RateSynapse && monitor!(c, [:W, :g]; sr = 1kHz), net.C); net)
    durations = (10.0f0, 5.0f0, 0.5f0)
    A, clock = build(), Time()
    foreach(duration -> (reset_time!(clock); run_serial!(A; chunks = [duration], plastic = true, time = clock)), durations)
    B, clock = build(), Time()
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, time = clock)
    foreach(duration -> (reset_time!(clock); train!(pm, duration; workers = 1)), durations)
    gather!(pm)
    @test full_differences(A, B) == String[]
end

@testset "records cleared before the merge" begin
    net = recorded_network((E, I) -> monitor!(E, :fire))
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    sim!(pm, 30.0f0; workers = 1, merge = false)
    PSM.clear_records!(net.P)
    merge_records!(pm)
    @test isempty(first(fire_events(net.P[1]))) && isempty(net.P[1].records[:start_time])
end

@testset "every step has its own recorded time in a long simulation" begin
    # after 2^21 ms two steps out of three were the same `Float32`
    run!(net, simulate!) = (Random.seed!(3); clock = Time(2.0^21; dt = PDT); simulate!(net, clock); net)
    strong_input(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 20kHz, μ = 3.0f0))]
    build() = recorded_network((E, I) -> monitor!(E, :fire); stimuli = strong_input)
    A = run!(build(), (net, time) -> run_serial!(net; chunks = [40.0f0], time))
    B = run!(build(), (net, time) -> run_partitions!(net, 3; chunks = [40.0f0], time))
    times, neurons = fire_events(B.P[1])
    @test eltype(times) === Float64 && issorted(collect(zip(times, neurons)))
    @test length(unique(times)) > 1.5length(unique(Float32.(times)))        # the case is reached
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

# Network and partitions after a run of `history` ms, with buffers that hold the whole simulation.
function run_with_history(history)
    net = recorded_network((E, I) -> monitor!(E, [:v, :w, :fire]; sr = 10kHz, monitor_time = 2100ms, monitor_rate = 100Hz))
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    foreach(duration -> short_run!(pm, duration), (5.0f0, 5.0f0, history))
    return net, pm
end
short_run!(pm, duration = 5.0f0) = sim!(pm, duration; workers = 1, pin = false)

# Smallest number of bytes of ten short runs after `history` ms.
short_run_bytes(history) = (pm = last(run_with_history(history)); minimum(_ -> (@allocated short_run!(pm)), 1:10))

@testset "the cost of a run does not depend on the history" begin
    short_run_bytes(5.0f0)                                           # compilation
    after_short, after_long = short_run_bytes(5.0f0), short_run_bytes(2000.0f0)    # the long history holds 48 MB of samples
    @test after_long < after_short + 10_000
    @test after_long < 200_000                                       # one sample of the history per step would be 240 kB
end

@testset "a run does not rewrite the history" begin
    # The bytes do not show work done in place, such as sorting all the events again. Marks that such work would move are written over the
    # history: descending times for the spikes, a constant for the samples.
    net, pm = run_with_history(50.0f0)
    fire, v = net.P[1].records[:fire], net.P[1].records[:v]
    times, neurons = fire[:times_buf], fire[:neurons_buf]
    events, samples = written_events(net.P[1]), n_samples(net.P[1], :v)
    @test events > 1
    times[1:events] .= -(1:events)
    neurons[1:events] .= events:-1:1
    v[:, 1:samples] .= 1.0f6

    short_run!(pm)
    @test fire[:times_buf] === times && fire[:neurons_buf] === neurons && net.P[1].records[:v] === v
    @test times[1:events] == -(1:events) && neurons[1:events] == events:-1:1 && all(==(1.0f6), v[:, 1:samples])
    @test written_events(net.P[1]) > events && n_samples(net.P[1], :v) == samples + 50
end

# ---- refused --------------------------------------------------------------------------------------------------------------------

@testset "monitors changed after the partition" begin
    refused = "monitors of the population E have changed"
    # `before!` sets the monitors at the call of `partition`, `after!` changes them
    function test_refused(before!, after!)
        net = recorded_network((E, I) -> before!(E))
        pm = partition(net.P, net.C, net.S, 2; dt = PDT)
        after!(net.P[1])
        @test_throws refused sim!(pm, 1.0f0; workers = 1)
        return nothing
    end
    both!(E) = monitor!(E, [:v, :fire])
    remove!(E, key) = filter!(!=(key), E.records[:data])

    # added
    test_refused(E -> monitor!(E, [:v]), E -> monitor!(E, [:w]))
    test_refused(E -> monitor!(E, [:v]), E -> monitor!(E, :fire))
    test_refused(E -> nothing, E -> monitor!(E, :fire))
    # removed
    test_refused(both!, E -> remove!(E, :v))
    test_refused(both!, E -> remove!(E, :fire))
    test_refused(both!, PSM.clear_monitor!)
    # restricted to a subset of the neurons
    test_refused(both!, E -> E.records[:indices][:fire] = [1, 2])
    test_refused(both!, E -> (PSM.clear_monitor!(E); monitor!(E, [:v, (:fire, [1, 2])])))
    test_refused(both!, E -> (PSM.clear_monitor!(E); monitor!(E, [(:v, [1, 2]), :fire])))
    # another subset, or all the neurons; the list of the monitor is changed in place
    subset!(E) = monitor!(E, [(:v, [1, 2]), (:fire, [3, 200])])
    test_refused(subset!, E -> E.records[:indices][:v] = [1, 3])
    test_refused(subset!, E -> E.records[:indices][:fire][1] = 4)
    test_refused(subset!, E -> (PSM.clear_monitor!(E); both!(E)))
end
