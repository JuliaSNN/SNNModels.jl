#=
The clock of a partitioned model: long simulations, resets between two runs, and periodic rules beyond 2^24 steps.

Inputs    networks in which everything reads the clock: event-driven short-term plasticity, STDP, periodic rules, spike lists, rates and records.
Outputs   tests: partitioned == serial for every start time and after every reset; the other changes of the clock are refused; a rule with a period of n
          steps acts at every n-th step, once.
=#
@isdefined(test_exact) || include("helpers.jl")

# ---- networks and their comparison ---------------------------------------------------------------------------------------------

const OTHER_DT = only(filter(!=(PDT), TIME_STEPS))

periodic_rules(EE) = [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 2ms)),
                      AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = 5ms, Wmin = 0.01, Wmax = 5.0)),
                      MetaPlasticity(RandomTurnover(τ = 3.0f0, threshold = 0.1f0, μ = 1.0f0), EE)]

# Network whose stimuli are given in times of the model, from `start` (ms) on.
function clock_network(start = 0.0; delay = :het, kwargs...)
    slow(t, x) = 1kHz + 0.5kHz * Float32(sin((t - x[:start]) / 5))
    stimuli(E, I) = [
        Stimulus(SpikeTimeParameter(start .+ sort(rand(1500) .* 60.0), rand(1:500, 1500)), E, :ge; conn = (p = 0.1, μ = 2.0), N = 500),
        PoissonStimulus(E, :ge; param = PoissonInterval(rate = 3kHz, intervals = [[start + 5.0, start + 25.3]])),
        PoissonStimulus(I, :ge; param = PoissonVariable(; rate = slow, variables = Dict{Symbol,Any}(:start => start))),
        poisson_layers(E, I, :ge)...]
    net = ei_network(; delay, stimuli, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(), meta = periodic_rules, kwargs...)
    monitor!(net.P[1], [:tabs, :w]; SAMPLE_SIZE...)          # `:tabs` is not stored in columns
    monitor!(net.P[1], [:ge], :synvars; SAMPLE_SIZE...)
    return net
end
as_model(net, clock) = (; pop = net.P, syn = net.C, stim = net.S, time = clock)

# Everything that differs between two models which have both been written back: records, states, stored times, spike lists.
function model_differences(A, B)
    out = record_differences(A, B)
    compare(name, x, y, fields) = foreach(fields) do f
        PSM._same_value(getfield(x, f), getfield(y, f)) || push!(out, "$name.$f")
    end
    for (p, q) in zip(A.P, B.P)
        compare(p.name, p, q, filter(f -> !(f in (:id, :records, :spikes)), fieldnames(typeof(p))))
        get(p.records, :tabs, nothing) == get(q.records, :tabs, nothing) || push!(out, "$(p.name) record tabs")
        p.records[:meta][:last_call] == q.records[:meta][:last_call] || push!(out, "$(p.name) time of the last record")
    end
    for (c, d) in zip(A.C, B.C)
        fields = c isa SpikingSynapse ? (:W, :I, :colptr, :ρ, :LTPVars, :STPVars) : c isa AggregateScaling ? (:Wt, :WT, :WTmin, :y, :μ) :
                 c isa SynapseNormalization ? (:W0, :W1, :μ) : (:p_values, :p_rewire)
        compare(string(nameof(typeof(c))), c, d, fields)
        # without the delays in steps: a turnover event at the last step leaves them to the next step in the serial run only
        c isa SpikingSynapse && compare("$(c.name).param", c.param, d.param, (:delaytime, :buffer, :spike_ring, :pos, :drain))
    end
    foreach((s, r) -> s isa SpikeTimeStimulus && compare("SpikeTimeStimulus", s, r, (:next_spike, :next_index, :last_call, :fire)), A.S, B.S)
    return out
end

# ---- start time ------------------------------------------------------------------------------------------------------------------

@testset "a simulation that starts at $(start / 1000) s, dt = $dt ms" for dt in (PDT, OTHER_DT), start in (0.0, 600e3, 2100e3, 86_400e3)
    A, clock = clock_network(start), Time(start; dt)
    run_serial!(A; plastic = true, chunks = [15.0, 25.0, 10.0], time = clock, dt)
    @test clock.t[1] == start + 50 && A.C[1].STPVars.last_spike isa Vector{Float64} && maximum(A.C[1].STPVars.last_spike) > start + 40
    @test 1 < A.S[1].next_index[1] < 1500
    # one sample per ms, whatever the time step and the kind of record
    @test length(A.P[1].records[:tabs]) == size(dense_samples(A.P[1], :v), 2) == 50 + (start == 0)

    # partitioned, written back, partitioned in another way, and serial again
    for owners in (nothing, random_owners)
        B, clock = clock_network(start), Time(start; dt)
        for (nparts, duration) in ((3, 15.0), (2, 25.0))
            gather!(run_partitions!(B, nparts; plastic = true, chunks = [duration], time = clock, dt, assignment = assign(B, nparts, owners)))
        end
        run_serial!(B; plastic = true, chunks = [10.0], time = clock, dt)
        @test model_differences(A, B) == String[] && clock.t[1] == start + 50
    end
end

# ---- a clock off the grid of time steps ----------------------------------------------------------------------------------------
# A clock that does not lie on the grid of its time step (a start at 0.03 ms or 1234.56 ms at dt = 0.1 ms) keeps its base: the step counter and the time at
# which the grid was taken. A partition must not take the base again at the start of a run: the times of the records and of the stored spikes would differ in the
# last bit from those of the serial run.

# phases: (dt, groups of runs); a group is run in one partitioned model and written back; the serial run makes the same runs on the same clock.
off_grid_phases(scheme, dt, other) = scheme == :one_partition ? [(dt, [[21.3, 20.1, 30.0]])] :
                                     scheme == :gathered ? [(dt, [[21.3], [20.1], [30.0]])] : [(other, [[21.3]]), (dt, [[20.1, 30.0]])]

@testset "the clock off the grid: start $start ms, dt = $dt ms, $scheme" for start in (0.03, 1234.56), dt in (PDT, OTHER_DT),
                                                                           scheme in (:one_partition, :gathered, :dt_changed)
    build() = ei_network(; delay = 8, μ_layer = 4.0, ltp = STDPGerstner())
    phases = off_grid_phases(scheme, dt, only(filter(!=(dt), TIME_STEPS)))
    clock_state(T) = (T.t[1], T.tt[1], T.t0, T.tt0, T.dt)

    A, clockA = build(), Time(start; dt = first(phases)[1])
    for (step, groups) in phases, durations in groups
        run_serial!(A; plastic = true, chunks = durations, dt = step, time = clockA)
    end

    B, clockB = build(), Time(start; dt = first(phases)[1])
    runs = 0
    for (step, groups) in phases, group in groups
        parts = (2, 3)[mod1(runs += 1, 2)]                                  # the number of partitions alternates
        gather!(run_partitions!(B, parts; plastic = true, chunks = group, dt = step, time = clockB, assignment = assign(B, parts, random_owners)))
    end

    # the clock and its base, the recorded times and the stored spike times are those of the serial run, to the bit
    @test clock_state(clockB) === clock_state(clockA)
    for k in 1:2
        @test fire_events(A.P[k]) == fire_events(B.P[k])
        @test all(((a, b),) -> a === b, zip(fire_events(A.P[k])[1], fire_events(B.P[k])[1]))
    end
    @test A.C[1].LTPVars.last_pre == B.C[1].LTPVars.last_pre && A.C[1].LTPVars.last_post == B.C[1].LTPVars.last_post
    @test A.C[1].LTPVars.last_post != zeros(300) && !isempty(fire_events(A.P[1])[1])
    @test model_differences(A, B) == String[]
end

# ---- reset -----------------------------------------------------------------------------------------------------------------------

# Runs of the durations `chunks` with a reset before each but the first one. `simulate!(duration)` makes a run.
function run_with_resets!(simulate!, reset!, chunks)
    for (k, duration) in enumerate(chunks)
        k == 1 || reset!()
        simulate!(duration)
    end
end
const RESETS = (; model = (net, clock) -> reset_time!(as_model(net, clock)), clock = (net, clock) -> reset_time!(clock),
                written = (net, clock) -> (clock.t[1] = 0; clock.tt[1] = 0))

@testset "reset of the $name between two runs, from $(start / 1000) s, dt = $dt ms" for (name, reset!) in pairs(RESETS), start in (0.0, 600e3), dt in (PDT, OTHER_DT)
    chunks = [30.0, 20.0, 15.0]
    A, clock = clock_network(), Time(start; dt)
    run_with_resets!(duration -> run_serial!(A; plastic = true, chunks = [duration], time = clock, dt), () -> reset!(A, clock), chunks)
    @test clock.t[1] == 15 && isapprox(A.P[1].records[:start_time][:fire], -50; atol = 1.01dt) && maximum(A.C[1].STPVars.last_spike) == 15

    # spikes merged at the end of every run, or once
    for merge in (true, false)
        B, clock = clock_network(), Time(start; dt)
        pm = partition(B..., 3; dt, time = clock)
        run_with_resets!(duration -> train!(pm, duration; workers = available_workers(3), pin = false, merge), () -> reset!(B, clock), chunks)
        merge_records!(pm)
        gather!(pm)
        @test model_differences(A, B) == String[] && clock.t[1] == 15
    end

    # written back, or merged, after the reset and before the next run
    B, clock = clock_network(), Time(start; dt)
    pm = partition(B..., 2; dt, time = clock)
    train!(pm, 30.0; workers = 1, merge = false)
    reset!(B, clock)
    merge_records!(pm)
    train!(pm, 20.0; workers = 1)
    reset!(B, clock)
    gather!(pm)
    @test clock.t[1] == 0
    run_serial!(B; plastic = true, chunks = [15.0], time = clock, dt)
    @test model_differences(A, B) == String[]
end

@testset "a reset is not the same as going on" begin
    A, B = clock_network(), clock_network()
    clock = Time()
    run_serial!(A; plastic = true, chunks = [30.0, 20.0])                    # a new clock for every call, as in a script without a model
    foreach(duration -> run_serial!(B; plastic = true, chunks = [duration], time = clock), (30.0, 20.0))
    @test !isempty(model_differences(A, B))
end

@testset "a model that has run on another clock" begin
    # the vector form of `sim!` starts at time 0 by default: the times stored before are shifted at the first step
    build() = (net = clock_network(); run_serial!(net; plastic = true, chunks = [30.0]); net)
    A = build()
    run_serial!(A; plastic = true, chunks = [20.0], time = Time())
    B = build()
    gather!(run_partitions!(B, 3; plastic = true, chunks = [20.0], time = Time()))
    @test model_differences(A, B) == String[]
end

@testset "a reset between two samples" begin
    # the samples follow the counter, which restarts: the same records as in the serial run
    chunks = [10.5, 10.5, 2.0]
    A, clock = clock_network(), Time()
    run_with_resets!(duration -> run_serial!(A; plastic = true, chunks = [duration], time = clock), () -> reset_time!(clock), chunks)
    B, clock = clock_network(), Time()
    pm = partition(B..., 3; dt = PDT, time = clock)
    run_with_resets!(duration -> train!(pm, duration; workers = 1), () -> reset_time!(clock), chunks)
    gather!(pm)
    @test model_differences(A, B) == String[]
end

# ---- other changes of the clock ------------------------------------------------------------------------------------------------

message_of(f) = try
    f()
    "no error"
catch e
    e isa ArgumentError ? e.msg : rethrow()
end

@testset "a clock that was moved between two runs is refused" begin
    moved = "the clock can only be reset to 0"
    clock = Time()
    B = clock_network()
    pm = run_partitions!(B, 2; plastic = true, chunks = [10.0], time = clock)
    run() = message_of(() -> train!(pm, 1.0; workers = 1))

    clock.t[1] = 100
    @test occursin("the clock of the model is at 100.0 ms (step 100), but the partitions are at 10.0 ms (step 100)", run()) && occursin(moved, run())
    clock.t[1] = 5                                                          # earlier, but not 0
    @test occursin(moved, run())
    clock.t[1] = 10
    @test run() == "no error"
    run_serial!(B; plastic = true, chunks = [1.0], time = clock)             # the original model, or another partitioned model
    @test occursin(moved, run())

    # what the message says: write back, set the clock, partition again
    serial, clock = clock_network(), Time()
    run_serial!(serial; plastic = true, chunks = [10.0], time = clock)
    clock.t[1] = 40
    run_serial!(serial; plastic = true, chunks = [10.0], time = clock)
    B, clock = clock_network(), Time()
    pm = gather!(run_partitions!(B, 2; plastic = true, chunks = [10.0], time = clock))
    clock.t[1] = 40
    gather!(run_partitions!(B, 3; plastic = true, chunks = [10.0], time = clock))
    @test model_differences(serial, B) == String[]

    # one partition runs on the clock of the model
    clock = Time()
    pm = run_partitions!(clock_network(), 1; plastic = true, chunks = [1.0], time = clock)
    clock.t[1] = 100
    @test message_of(() -> train!(pm, 1.0)) == "no error" && clock.t[1] == 101
end

@testset "a run that was stopped by an error is not continued" begin
    failing(t, x) = t > 2 ? error("no rate") : 1kHz
    net = ei_network(; stimuli = (E, I) -> [PoissonStimulus(E, :ge; param = PoissonVariable(; rate = failing, variables = Dict{Symbol,Any}()))])
    pm = partition(net..., 2; dt = PDT)
    @test_throws "no rate" sim!(pm, 5.0; workers = 1)
    @test occursin("stopped by an error", message_of(() -> sim!(pm, 1.0; workers = 1)))        # the clock of the model is still at 0: not a reset
    @test occursin("stopped by an error", message_of(() -> gather!(pm)))
end

@testset "limits of the clock" begin
    limited(clock) = message_of(() -> sim!(partition(ei_network()..., 2; dt = PDT, time = clock), 1.0; workers = 1))
    full = Time()
    full.tt[1] = typemax(Int64) - 3
    @test occursin("cannot count", limited(full))
    @test occursin("is not finite", message_of(() -> sim!(partition(ei_network()..., 2; dt = PDT), Inf; workers = 1)))
end

# ---- periodic rules beyond 2^24 steps ------------------------------------------------------------------------------------------
# From 2^24 on neighbouring steps are the same `Float32`.

const PERIODS = (normalisation = 7, scaling = 11, turnover = 13)            # steps
rule_of(name) = EE -> [name === :normalisation ? SynapseNormalization([EE]; param = MultiplicativeNorm(τ = Float32(PERIODS.normalisation) * PDT)) :
                       name === :scaling ? AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = Float32(PERIODS.scaling) * PDT,
                                                                                                         Wmin = 0.01, Wmax = 5.0)) :
                       MetaPlasticity(RandomTurnover(τ = Float32(PERIODS.turnover) * PDT, threshold = 0.3f0, μ = 1.0f0), EE)]
# What changes at an event of the rule only.
trace_of(name, C) = name === :normalisation ? copy(C[5].μ) : name === :scaling ? copy(C[5].Wt) : copy(C[1].I)

late_clock(steps) = Time(steps / round(Int, 1 / PDT); dt = PDT)
const LATE = 2^24 + 1001

@testset "the $name acts once per period, $exchange, D = $D" for name in keys(PERIODS), (exchange, D) in ((:in_step, 1), (:block, 1), (:block, 4))
    name === :turnover && exchange === :block && continue                   # refused: it needs all partitions at one step
    build() = ei_network(; delay = 8, ltp = STDPGerstner(), meta = rule_of(name), μ_layer = 4.0)
    net, clock = build(), late_clock(LATE)
    @test clock.tt[1] == LATE
    pm = partition(net..., 2; dt = PDT, time = clock, exchange, D)

    # runs of one exchange period: an event shows in the partition that holds the neurons
    events = Int[]
    trace() = [trace_of(name, part.C) for part in pm.parts]
    nsteps = 400
    run_partitioned!(pm, nsteps; plastic = true, workers = 1)                # until the rule finds other weights at every event
    before = trace()
    for _ in 1:60
        run_partitioned!(pm, D; plastic = true, workers = 1)
        now = trace()
        now == before || push!(events, clock.tt[1])
        before = now
    end
    period = PERIODS[name]
    is_event(stop) = fld(stop, period) > fld(stop - D, period)
    @test events == filter(is_event, range(LATE + nsteps + D; step = D, length = 60))
end

@testset "records and rules beyond 2^24 steps" begin
    build() = begin
        net = clock_network(late_clock(LATE).t[1])
        monitor!(net.P[2], [:v, :tabs]; sr = 1 / (3PDT), monitor_time = 200ms)
        net
    end
    A, clock = build(), late_clock(LATE)
    run_serial!(A; plastic = true, chunks = [20.0, 10.0], time = clock)
    steps = LATE .+ (1:round(Int, 30 / PDT))
    @test size(dense_samples(A.P[2], :v), 2) == length(A.P[2].records[:tabs]) == count(step -> step % 3 == 0, steps)
    B, clock = build(), late_clock(LATE)
    pm = run_partitions!(B, 3; plastic = true, chunks = [20.0, 10.0], time = clock)
    gather!(pm)
    @test model_differences(A, B) == String[]

    # with an exchange period, without plasticity
    fixed() = (net = ei_network(; delay = 8); monitor!(net.P[2], [:v, :tabs]; sr = 1 / (3PDT), monitor_time = 200ms); net)
    A = run_serial!(fixed(); chunks = [20.0, 12.0], time = late_clock(LATE))
    B = fixed()
    pm = run_partitions!(B, 3; exchange = :block, D = 4, chunks = [20.0, 12.0], time = late_clock(LATE))
    @test differences(A, B, pm) == String[] && B.P[2].records[:tabs] == A.P[2].records[:tabs]
end
