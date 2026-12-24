#=
Plasticity with transmission delays: the serial run, the threaded one and those of partitions that exchange their spikes in every step or by blocks are the same.

Purpose   A synapse sees a presynaptic spike when it arrives. A partition that knows the spikes some steps late, but before they arrive, has then all that the rules
          need, so that the exchange period does not show in any result.

Inputs    E/I networks with every rule, one delay common to all pairs or one per pair, run with `train!`.
Outputs   tests: the whole state (weights, efficacies, input, traces, short-term state, spikes in flight) after `gather!`, and at the end of the serial
          continuation, equals that of the serial run; what cannot be exact with `exchange = :block` is refused.
=#
@isdefined(test_exact) || include("helpers.jl")

# ---- comparison of the whole state of two serial networks --------------------------------------------------------------------------------

# not state: work arrays, and caches that are filled again when they are needed
const DERIVED = (:Wcur, :cache, :decay)

function rule_state_differences!(out, name, a, b)
    for f in fieldnames(typeof(a))
        f in DERIVED && continue
        x, y = getfield(a, f), getfield(b, f)
        x isa AbstractArray ? note!(out, "$name.$f", x, y) : isequal(x, y) || push!(out, "$name.$f")
    end
    return out
end

# Lists of a ring read from its present slot: the slot of a gathered model is another one.
in_flight(param, ring) = [ring[mod(param.pos[1] + k, length(ring))+1] for k in 1:length(ring)-1]

function flight_differences!(out, name, a, b)
    a isa PSM.SpikingSynapseDelayParameter || return out
    isequal(in_flight(a, a.spike_ring), in_flight(b, b.spike_ring)) || push!(out, "$name spikes in flight")
    isequal(in_flight(a, a.efficacy_ring), in_flight(b, b.efficacy_ring)) || push!(out, "$name efficacies in flight")
    (a.idle, a.pair_traces, a.delaytime) == (b.idle, b.pair_traces, b.delaytime) || push!(out, "$name delay parameter")
    return out
end

function full_differences(A, B; records = true)
    out = serial_differences(A, B; records)
    for (a, b) in zip(A.C, B.C)
        a isa SpikingSynapse || continue
        note!(out, "$(a.name) W with the pending updates", PSM.plasticity_value(a, :W), PSM.plasticity_value(b, :W))
        note!(out, "$(a.name) g", a.g, b.g)
        rule_state_differences!(out, "$(a.name) LTPVars", a.LTPVars, b.LTPVars)
        rule_state_differences!(out, "$(a.name) STPVars", a.STPVars, b.STPVars)
        flight_differences!(out, a.name, a.param, b.param)
    end
    return out
end

# ---- networks ----------------------------------------------------------------------------------------------------------------------------

const HET_STP = MarkramSTPParameterHet(τD = collect(range(50.0f0, 200.0f0; length = 300)), τF = fill(400.0f0, 300), U = collect(range(0.1f0, 0.6f0; length = 300)))
const EVENT_STP, STEP_STP = MarkramSTPParameterEvent(τD = 60.0f0, τF = 200.0f0), MarkramSTPParameterTimestep(τD = 60.0f0, τF = 200.0f0)
const VOLTAGE = (; A_LTP = 1.0f-3, A_LTD = 1.0f-3, θ_LTP = -60.0f0)

# name => (long-term, short-term rule of E -> E, long-term rule of I -> E)
const PLASTIC = [
    "STDPGerstner" => (STDPGerstner(A_pre = 1.0f-2, A_post = -1.0f-2), EVENT_STP, iSTDPRate(η = 0.1f0)),
    "STDPConfavreux2025" => (STDPConfavreux2025(κ = -1.0f0), STEP_STP, NoLTP()),
    "STDPWeightDependent" => (STDPWeightDependent(η = 1.0f-2), HET_STP, NoLTP()),
    "STDPAntiSymmetric" => (STDPAntiSymmetric(A_x = 1.0f0, A_y = 1.0f0), NoSTP(), iSTDPPotential(η = 0.01f0, v0 = -55.0f0, τy = 20.0f0)),
    "STDPSymmetric" => (STDPSymmetric(A_x = 1.0f0, A_y = 1.0f0), EVENT_STP, NoLTP()),
    "STDPTriplet" => (STDPTriplet(A3_minus = 1.0f-2), STEP_STP, NoLTP()),
    "STDPTriplet, nearest" => (STDPTriplet(A3_minus = 0.0f0, nearest = true), HET_STP, NoLTP()),
    "STDPMexicanHat" => (STDPMexicanHat(A = 1.0f-2), NoSTP(), NoLTP()),
    "vSTDPDenseParameter" => (vSTDPDenseParameter(; VOLTAGE...), EVENT_STP, NoLTP()),
    "vSTDPDenseParameter, delayed potential" => (vSTDPDenseParameter(; VOLTAGE..., delay_uv = 0.7f0), NoSTP(), NoLTP()),
    "vSTDPParameter" => (vSTDPParameter(; VOLTAGE...), EVENT_STP, NoLTP()),
    "Markram, events" => (NoLTP(), EVENT_STP, NoLTP()),
    "Markram, time steps" => (NoLTP(), STEP_STP, NoLTP()),
]
normalisation(EE) = [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 2.0f0))]
plastic_network(rules, delay; meta = EE -> ()) = ei_network(; delay, ltp = rules[1], stp = rules[2], ltpI = rules[3], meta, μ_layer = 4.0)

# ---- runs --------------------------------------------------------------------------------------------------------------------------------
# Two runs of the partitions, `gather!`, and a serial continuation.

const PARTITIONED_STEPS, CONTINUED_STEPS = (120, 60), 60

# about as many steps, multiples of all exchange periods
steps_for(periods) = (block = lcm(periods...); block .* cld.(PARTITIONED_STEPS, block))

in_ms(steps, dt) = [Float32(n * dt) for n in steps]

function gathered_run(build, nparts, owners; dt, steps = PARTITIONED_STEPS, prepare! = (net, clock) -> nothing, plastic = true, kwargs...)
    net, clock = build(), Time(; dt)
    prepare!(net, clock)
    pm = partition(net.P, net.C, net.S, nparts; dt, time = clock, assignment = assign(net, nparts, owners), kwargs...)
    foreach(t -> (plastic ? train! : sim!)(pm, t; workers = available_workers(nparts), pin = false), in_ms(steps, dt))
    gather!(pm)
    return net, clock
end

serial_run(build, steps; dt, prepare! = (net, clock) -> nothing, plastic = true) = begin
    net, clock = build(), Time(; dt)
    prepare!(net, clock)
    run_serial!(net; chunks = in_ms(steps, dt), plastic, dt, time = clock)
end

"""
    test_all_modes(build; periods, dt, prepare!, counts, plastic)

The state at `gather!` and after a serial continuation (always plastic) equals that of the serial run, for `:in_step` and for `:block` with each of `periods` (steps).
Returns the serial network.
"""
function test_all_modes(build; periods, dt, prepare! = (net, clock) -> nothing, counts = ((2, nothing), (3, random_exact_owners), (8, nothing)), plastic = true)
    steps = steps_for(periods)
    at_gather = serial_run(build, steps; dt, prepare!, plastic)
    at_end, clock_end = build(), Time(; dt)
    prepare!(at_end, clock_end)
    run_serial!(at_end; chunks = in_ms(steps, dt), plastic, dt, time = clock_end)
    run_serial!(at_end; chunks = in_ms((CONTINUED_STEPS,), dt), plastic = true, dt, time = clock_end)

    for (nparts, owners) in counts, D in (nothing, periods...)
        exchange = D === nothing ? (;) : (; exchange = :block, D)
        net, clock = gathered_run(build, nparts, owners; dt, steps, prepare!, plastic, exchange...)
        @test (nparts, D, full_differences(at_gather, net)) == (nparts, D, String[])
        run_serial!(net; chunks = in_ms((CONTINUED_STEPS,), dt), plastic = true, dt, time = clock)
        @test (nparts, D, full_differences(at_end, net)) == (nparts, D, String[])
    end
    return at_end
end

# the smallest delay, and a shorter period: `:het` has delays of 0.5 to 1.5 ms, 8 is common to all
exchange_periods(delay, dt) = delay === :het ? (round(Int, 0.5 / dt), 3) : (Int(PSM._delay_in_steps(8 * PDT, dt)), 3)

# the network spikes and its rules change the weights or the efficacies: the comparison can fail
function test_is_active(net, build)
    @test length(fire_events(net.P[1])[1]) > 100
    EE, initial = net.C[1], build().C[1]
    EE.LTPParam isa NoLTP || @test count(PSM.plasticity_value(EE, :W) .!= initial.W) > length(EE.W) ÷ 10
    EE.STPParam isa NoSTP || @test count(EE.ρ .!= 1) > length(EE.W) ÷ 10
end

@testset "serial = partitions, in step and by blocks: $name, delay $delay, dt = $dt" for (name, rules) in PLASTIC, delay in (8, :het), dt in TIME_STEPS
    build() = plastic_network(rules, delay)
    A = test_all_modes(build; periods = exchange_periods(delay, dt), dt)
    test_is_active(A, build)
end

# `D` equal to the longest delay: the partitions have nothing left to wait for, but the synapses keep one trace each
@testset "all pairs arrive after one period" begin
    build() = begin
        net = plastic_network(PLASTIC[1][2], :het)
        foreach(c -> c isa SpikingSynapse && (c.param.delaytime .= range(0.51f0, 0.59f0; length = length(c.W))), net.C)     # 6 steps, not the same number of ms
        net
    end
    test_all_modes(build; periods = (6, 2), dt = 0.1f0)
end

# The delay less the period is a whole number of steps of the whole synapse. A product with `dt` in Float32, rounded up again, is one step too long for long delays.
@testset "long delays" begin
    build() = begin
        net = plastic_network(PLASTIC[1][2], :het)
        EE = net.C[1]
        EE.param.delaytime .= Float32.(mod.(1:length(EE.W), 7) .+ 5 .+ 3000 .* (mod.(1:length(EE.W), 50) .== 0)) .* 0.1f0
        net
    end
    clock_steps(net) = PSM._delay_steps_of(net.C[1], 0.1f0)
    net = build()
    steps = clock_steps(net)
    pm = partition(net.P, net.C, net.S, 3; dt = 0.1f0, exchange = :block, D = 5)
    pieces = PSM.Pieces(300, pm.slices[1], [part.C[1] for part in pm.parts])
    @test PSM._merge_parts(PSM.PerSynapse(), [part.C[1].param.delaysteps for part in pm.parts], pieces) == steps .- 5
    @test allequal(size(part.C[1].param.buffer, 2) for part in pm.parts)
end

# A model rewired with spikes in flight, then partitioned: one pair left, pairs with equal delays, or none. How the delays are stored does not change, neither in the
# partitions nor at `gather!`, and the turnover of the partitions gives what the serial one gives.
@testset "partitioned after a rewiring: $what, $name" for (name, rules) in (PLASTIC[1], PLASTIC[11], "no rule" => (NoLTP(), NoSTP(), NoLTP())), turns in (false, true),
    (what, delay, kept) in (("one pair", :het, 1), ("equal delays", :het, 200), ("no pair", :het, 0), ("no pair, common delay", 8, 0))

    turnover(EE) = turns ? [MetaPlasticity(RandomTurnover(; τ = 2.0f0, threshold = 0.5f0, μ = 1.0f0), EE)] : ()
    build() = begin
        net = plastic_network(rules, delay; meta = turnover)
        EE = net.C[1]
        # the first `kept` pairs have the same delay, the others longer ones
        delay === :het && (EE.param.delaytime .= [s <= kept ? 0.7f0 : 1.0f0 + 0.1f0 * (s % 5) for s in eachindex(EE.W)])
        net
    end
    rewire!(net, clock) = begin
        run_serial!(net; chunks = in_ms((90,), PDT), plastic = true, dt = PDT, time = clock)
        EE = net.C[1]
        @test sum(length, EE.param.spike_ring; init = 0) + count(!iszero, EE.param.buffer) > 0         # spikes in flight
        PSM.update_sparse_matrix!(EE, PSM.sparse(EE.I[1:kept], PSM._presyn_index(EE)[1:kept], EE.W[1:kept], 300, 300))
    end
    # both serial runs first: a new network restarts the random stream that the gathered model continues
    end_of_whole = serial_run(build, (120, 60); dt = PDT, prepare! = rewire!)
    A = serial_run(build, (120,); dt = PDT, prepare! = rewire!)
    @test length(A.C[1].W) == kept && length(A.C[1].param.delaytime) == (delay === :het ? (kept == 1 ? 2 : kept) : 1)
    for nparts in (2, 5)
        net, clock = gathered_run(build, nparts, nothing; dt = PDT, steps = (70, 50), prepare! = rewire!)
        @test (nparts, full_differences(A, net)) == (nparts, String[])
        run_serial!(net; chunks = in_ms((60,), PDT), plastic = true, dt = PDT, time = clock)
        @test (nparts, full_differences(end_of_whole, net)) == (nparts, String[])
    end
end

# The deferred updates of the weights are pending when the model is partitioned. A turnover in the partitions acts on a copy of the whole synapse: they are added once.
@testset "partitioned with deferred weights and spikes in flight, then a turnover, delay $delay" for delay in (8, :het)
    build() = plastic_network(PLASTIC[11][2], delay; meta = EE -> [MetaPlasticity(RandomTurnover(; τ = 2.0f0, threshold = 0.5f0, μ = 1.0f0), EE)])
    run_first!(net, clock) = begin
        run_serial!(net; chunks = in_ms((95,), PDT), plastic = true, dt = PDT, time = clock)
        @test PSM.plasticity_value(net.C[1], :W) != net.C[1].W
    end
    A = serial_run(build, (70, 50); dt = PDT, prepare! = run_first!)
    for nparts in (2, 5)
        net, _ = gathered_run(build, nparts, nothing; dt = PDT, steps = (70, 50), prepare! = run_first!)
        @test (nparts, full_differences(A, net)) == (nparts, String[])
    end
end

# Increments of removed pairs are in flight when the model is partitioned, and still so when the gathered model gets another time step, which drops them.
@testset "another time step after a rewiring and a run in partitions" begin
    build() = begin
        net = plastic_network((NoLTP(), NoSTP(), NoLTP()), :het)
        # the pairs that stay have 0.1 ms, one step with both time steps; the others 1 ms, 10 and 5 steps
        net.C[1].param.delaytime .= [s <= 200 ? 0.1f0 : 1.0f0 for s in eachindex(net.C[1].W)]
        net
    end
    rewire!(net, clock) = begin
        run_serial!(net; chunks = in_ms((90,), 0.1f0), plastic = true, dt = 0.1f0, time = clock)
        EE = net.C[1]
        PSM.update_sparse_matrix!(EE, PSM.sparse(EE.I[1:200], PSM._presyn_index(EE)[1:200], EE.W[1:200], 300, 300))
    end
    serial = serial_run(build, (3,); dt = 0.1f0, prepare! = rewire!)
    gathered, _ = gathered_run(build, 3, nothing; dt = 0.1f0, steps = (3,), prepare! = rewire!)
    @test full_differences(serial, gathered) == String[]
    for net in (serial, gathered)
        param = net.C[1].param
        @test any(!iszero, param.buffer) && (param.removed_delays, param.removed_steps) == ([1.0f0], [7])
        PSM._delay_steps!(param, 0.2f0, 300)
        @test iszero(param.buffer) && isempty(param.removed_delays)
    end
end

@testset "threaded = serial: $name, delay $delay" for (name, rules) in PLASTIC, delay in (8, :het)
    build() = plastic_network(rules, delay)
    serial = serial_run(build, (180,); dt = PDT)
    minimum_operations = PSM.SYN_MIN_OPS[]
    try
        PSM.SYN_MIN_OPS[] = 0
        set_neurons_per_thread!(128)
        threaded = serial_run(build, (180,); dt = PDT)
        @test full_differences(serial, threaded) == String[]
        Threads.nthreads() == 1 || @test threaded.C[1].chunkptr.builds > 0
    finally
        set_neurons_per_thread!(0)
        PSM.SYN_MIN_OPS[] = minimum_operations
    end
end

# ---- weights that something else changes ---------------------------------------------------------------------------------------------------

@testset "normalisation: $name, delay $delay, dt = $dt" for (name, rules) in ("with a rule" => PLASTIC[1][2], "with deferred weights" => PLASTIC[11][2],
                                                                        "without rule" => (NoLTP(), NoSTP(), NoLTP())),
    delay in (8, :het), dt in TIME_STEPS

    build() = begin
        net = plastic_network(rules, delay; meta = normalisation)
        net.C[1].W .*= range(0.5f0, 1.5f0; length = length(net.C[1].W))        # not yet normalised: the first event changes all weights
        net
    end
    A = test_all_modes(build; periods = exchange_periods(delay, dt), dt, counts = ((2, nothing), (3, random_exact_owners)))
    @test PSM.plasticity_value(A.C[1], :W) != build().C[1].W
end

# ---- models that have run ------------------------------------------------------------------------------------------------------------------

# Run with input, then without it until no spike is in flight: the traces and the short-term state are not those of a new model.
function run_and_fall_silent!(net, clock)
    dt = clock.dt
    run_serial!(net; chunks = in_ms((150,), dt), plastic = true, dt, time = clock)
    foreach(c -> c isa SpikingSynapse && c.g !== nothing && fill!(c.g, 0), net.C)
    train!(net.P, net.C, PSM.AbstractStimulus[]; dt, duration = Float32(200 * dt), time = clock)
    return nothing
end

@testset "a model that has run before it is partitioned: $name, delay $delay, dt = $dt" for (name, rules) in PLASTIC[[1, 2, 3, 6, 11, 13]], delay in (8, :het),
    dt in TIME_STEPS

    build() = plastic_network(rules, delay)
    net, clock = build(), Time(; dt)
    run_and_fall_silent!(net, clock)
    @test all(c -> !(c isa SpikingSynapse) || all(isempty, c.param.spike_ring), net.C)
    rules[2] isa NoSTP || @test !all(==(net.C[1].STPVars.x[1]), net.C[1].STPVars.x)
    test_all_modes(build; periods = exchange_periods(delay, dt), dt, prepare! = run_and_fall_silent!, counts = ((3, random_exact_owners),))
end

# ---- runs without plasticity ---------------------------------------------------------------------------------------------------------------

@testset "sim! by blocks, then train! after gather!: $name" for (name, rules) in PLASTIC[[1, 2, 6]]
    test_all_modes(() -> plastic_network(rules, :het); periods = (5, 3), dt = 0.1f0, plastic = false, counts = ((2, nothing), (3, random_exact_owners)))
end

# The long-term rules follow the mode of the step in which a spike arrives, so the runs of one partitioned model may differ in mode.
@testset "sim! and train! in turn by blocks, long-term rules" begin
    build() = plastic_network((STDPGerstner(A_pre = 1.0f-2, A_post = -1.0f-2), NoSTP(), iSTDPRate(η = 0.1f0)), :het)
    turns = (true, false, true)
    A, clock = build(), Time(; dt = PDT)
    foreach(plastic -> run_serial!(A; chunks = [6.0f0], plastic, time = clock), turns)
    B, clock = build(), Time(; dt = PDT)
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, exchange = :block, D = 5, time = clock)
    foreach(plastic -> (plastic ? train! : sim!)(pm, 6.0f0; workers = available_workers(3), pin = false), turns)
    gather!(pm)
    @test full_differences(A, B) == String[]
end

# The short-term state follows the mode of the emission, which a partition does not know when the spikes of the last run reach it.
@testset "sim! and train! in turn by blocks, short-term rule with one delay per pair: refused" begin
    run!(pm, plastic) = (plastic ? train! : sim!)(pm, 6.0f0; workers = available_workers(2), pin = false)
    make(stp, delay; kwargs...) = (net = ei_network(; delay, stp); partition(net.P, net.C, net.S, 2; dt = PDT, kwargs...))
    for first_mode in (true, false)
        pm = make(EVENT_STP, :het; exchange = :block, D = 5)
        run!(pm, first_mode)
        run!(pm, first_mode)
        @test_throws "EE" run!(pm, !first_mode)
        @test_throws "gather!" run!(pm, !first_mode)
        @test run!(pm, first_mode) isa Real                                        # refused before the run: the model can go on
        for accepted in (make(EVENT_STP, 8; exchange = :block, D = 4), make(EVENT_STP, :het))
            foreach(plastic -> run!(accepted, plastic), (first_mode, !first_mode))
            @test !accepted.interrupted
        end
    end
end

# The switch of a rule on the partitions between two runs. The long-term rule is followed at the arrival. The short-term one with one delay per pair belongs to the step
# of the emission, which the partitions do not know: refused, also when only one partition is switched.
@testset "a rule switched on the partitions between two runs by blocks" begin
    run!(pm) = train!(pm, 6.0f0; workers = available_workers(2), pin = false)
    switch_net!(net, switch!, state) = switch!(net.C[1], state)
    switch_parts!(pm, switch!, state; parts = pm.parts) = foreach(part -> switch!(part.C[1], state), parts)

    for state in (false, true)
        build(delay) = (net = plastic_network(PLASTIC[1][2], delay); foreach(switch! -> switch_net!(net, switch!, !state), (set_STP!, set_LTP!)); net)
        split(net, clock) = partition(net.P, net.C, net.S, 2; dt = PDT, exchange = :block, D = 5, time = clock)

        for (switch!, delay) in ((set_LTP!, :het), (set_LTP!, 8), (set_STP!, 8))
            A, clock = build(delay), Time(; dt = PDT)
            run_serial!(A; chunks = [6.0f0], plastic = true, time = clock)
            switch_net!(A, switch!, state)
            run_serial!(A; chunks = [6.0f0], plastic = true, time = clock)
            B, clock = build(delay), Time(; dt = PDT)
            pm = split(B, clock)
            run!(pm)
            switch_parts!(pm, switch!, state)
            run!(pm)
            gather!(pm)
            @test (switch!, delay, full_differences(A, B)) == (switch!, delay, String[])
        end

        # short-term rule, one delay per pair: the spikes emitted in the last run follow the switch of that run
        B, clock = build(:het), Time(; dt = PDT)
        pm = split(B, clock)
        run!(pm)
        switch_parts!(pm, set_STP!, state; parts = pm.parts[2:2])
        @test_throws ArgumentError run!(pm)
        switch_parts!(pm, set_STP!, state)
        @test_throws "gather!" run!(pm)
        gather!(pm)
        A = run_serial!(build(:het); chunks = [6.0f0], plastic = true)
        switch_net!(A, set_STP!, state)
        @test full_differences(A, B) == String[]
        switch_parts!(pm, set_STP!, !state)                                        # refused before the run: switched back, the model can go on
        @test run!(pm) isa Real
    end
end

# With the short-term rule switched off nothing follows the emissions, so the mode may change.
@testset "sim! and train! in turn by blocks, the short-term rule switched off" begin
    build() = (net = plastic_network(PLASTIC[1][2], :het); set_STP!(net.C[1], false); net)
    turns = (true, false, true)
    A, clock = build(), Time(; dt = PDT)
    foreach(plastic -> run_serial!(A; chunks = [6.0f0], plastic, time = clock), turns)
    B, clock = build(), Time(; dt = PDT)
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, exchange = :block, D = 5, time = clock)
    foreach(plastic -> (plastic ? train! : sim!)(pm, 6.0f0; workers = available_workers(3), pin = false), turns)
    gather!(pm)
    @test full_differences(A, B) == String[]
end

# ---- services ------------------------------------------------------------------------------------------------------------------------------

@testset "gather! before a run, and twice" begin
    build() = plastic_network(PLASTIC[2][2], :het)
    B, clock = build(), Time(; dt = 0.1f0)
    run_and_fall_silent!(B, clock)
    A = deepcopy(B)
    pm = partition(B.P, B.C, B.S, 3; dt = 0.1f0, exchange = :block, D = 5, time = clock)
    gather!(pm)
    @test full_differences(A, B) == String[]

    A = serial_run(build, PARTITIONED_STEPS; dt = 0.1f0, prepare! = run_and_fall_silent!)
    foreach(t -> train!(pm, t; workers = available_workers(3), pin = false), in_ms(PARTITIONED_STEPS, 0.1f0))
    gather!(pm)
    gather!(pm)
    @test full_differences(A, B) == String[]
end

@testset "the clock is reset between two runs by blocks, delay $delay" for delay in (8, :het)
    build() = plastic_network(PLASTIC[1][2], delay)
    as_model(net, clock) = (; pop = net.P, syn = net.C, stim = net.S, time = clock)
    A, clock = build(), Time(; dt = PDT)
    run_serial!(A; chunks = [12.0f0], plastic = true, time = clock)
    reset_time!(as_model(A, clock))
    run_serial!(A; chunks = [6.0f0], plastic = true, time = clock)

    B, clock = build(), Time(; dt = PDT)
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, exchange = :block, D = 5, time = clock)
    train!(pm, 12.0f0; workers = available_workers(3), pin = false)
    reset_time!(as_model(B, clock))
    train!(pm, 6.0f0; workers = available_workers(3), pin = false)
    gather!(pm)
    @test filter(!contains("last_"), full_differences(A, B)) == String[]
    # the shifted times are negative, off the grid of the steps: equal up to the rounding of a difference
    for (a, b) in zip(A.C[1:1], B.C[1:1]), f in (:LTPVars => :last_pre, :LTPVars => :last_post, :STPVars => :last_spike)
        x, y = getfield(getfield(a, f[1]), f[2]), getfield(getfield(b, f[1]), f[2])
        @test all(k -> x[k] == y[k] || abs(x[k] - y[k]) < 1e-9, eachindex(x))
    end
end

@testset "saved after a run by blocks, loaded and continued" begin
    build() = plastic_network(PLASTIC[1][2], :het)
    A = serial_run(build, (PARTITIONED_STEPS..., CONTINUED_STEPS); dt = PDT)
    B, clock = gathered_run(build, 3, nothing; dt = PDT, exchange = :block, D = 5)
    stream = copy(Random.default_rng())                                       # the file holds no random stream, as in a serial run
    loaded = mktempdir() do dir
        save_model(; model = (; pop = B.P, syn = B.C, stim = B.S, time = clock), path = dir, name = "blocks", info = (; v = 1))
        load_model(dir, "blocks", (; v = 1)).model
    end
    copy!(Random.default_rng(), stream)
    C = network(loaded.pop, loaded.syn, loaded.stim)
    @test any(!isempty, C.C[1].param.spike_ring)                               # spikes in flight, with their efficacies
    run_serial!(C; chunks = in_ms((CONTINUED_STEPS,), PDT), plastic = true, time = loaded.time)
    @test full_differences(A, C; records = false) == String[]                 # a loaded model has no records
end

# ---- monitors with an exchange period --------------------------------------------------------------------------------------------------------

const RECORDED = (sr = 1kHz, monitor_time = 200ms)

@testset "records of the rules by blocks equal the serial ones, delay $delay" for delay in (8, :het)
    build() = begin
        net = plastic_network(PLASTIC[1][2], delay)
        EE, IE = net.C[1], net.C[3]
        monitor!(EE, [:W, :ρ, :g, :v_post, :fireI]; RECORDED...)
        monitor!(EE, [:tpre, :tpost], :LTPVars; RECORDED...)
        monitor!(IE, [(:tpost, [4, 8, 2])], :LTPVars; RECORDED...)
        delay === :het || monitor!(EE, [:u, :x], :STPVars; RECORDED...)
        net
    end
    A = run_serial!(build(); chunks = [12.0f0, 6.0f0], plastic = true)
    for (nparts, owners) in ((2, nothing), (3, random_exact_owners))
        B = build()
        run_partitions!(B, nparts; chunks = [12.0f0, 6.0f0], plastic = true, exchange = :block, D = 5, assignment = assign(B, nparts, owners))
        for (a, b) in zip(A.C, B.C), key in get(a.records, :data, ())
            @test (key, same(dense_samples(a, key), dense_samples(b, key))) == (key, true)
        end
        @test length(unique(dense_samples(A.C[1], :LTPVars_tpre))) > 10
    end
end

@testset "monitors of what a partition knows late are refused by name" begin
    refused(name, group...; delay = :het, exchange = :block) = begin
        net = plastic_network(PLASTIC[1][2], delay)
        monitor!(net.C[1], [name], group...; RECORDED...)
        partition(net.P, net.C, net.S, 2; dt = PDT, exchange)
    end
    for variable in (:u, :x, :_ρ, :last_spike)
        @test_throws "$variable" refused(variable, :STPVars)
        @test refused(variable, :STPVars; delay = 8) isa PSM.PartitionedModel            # one common delay: values at the arrival
        @test refused(variable, :STPVars; exchange = :in_step) isa PSM.PartitionedModel
    end
    for delay in (8, :het)
        @test_throws "fireJ" refused(:fireJ; delay)
        @test_throws "delaytime" refused(:delaytime, :param; delay)
    end
end

# ---- `sim!` between two runs of `train!` ----------------------------------------------------------------------------------------------------
# A run of `sim!` starts with the current weights of the voltage rule, which defers its changes, in the partitions as in the serial simulation.

const TRAIN_SIM_TRAIN = ((120, true), (120, false), (120, true))

@testset "train!, sim!, train!: delay $delay, dt = $dt" for delay in (8, :het), dt in TIME_STEPS
    build() = plastic_network((vSTDPParameter(; VOLTAGE...), NoSTP(), NoLTP()), delay)
    # `build` seeds the random stream: a network runs to its end before the next one is built. `by_hand`: the weights are written back before `sim!`.
    function serial_phases(; by_hand)
        net, clock = build(), Time(; dt)
        for (steps, plastic) in TRAIN_SIM_TRAIN
            plastic || @test net.C[1].W != PSM.plasticity_value(net.C[1], :W)        # changes are pending
            by_hand && !plastic && foreach(c -> c isa SpikingSynapse && sync_traces!(c), net.C)
            run_serial!(net; chunks = in_ms((steps,), dt), plastic, dt, time = clock)
            plastic || @test net.C[1].W == PSM.plasticity_value(net.C[1], :W)
        end
        return net
    end
    serial = serial_phases(; by_hand = false)
    @test serial_differences(serial, serial_phases(; by_hand = true)) == String[]

    period = exchange_periods(delay, dt)[2]
    for nparts in (1, 3), exchange in ((;), (; exchange = :block, D = period))
        net, time = build(), Time(; dt)
        pm = partition(net.P, net.C, net.S, nparts; dt, time, exchange...)
        for (steps, plastic) in TRAIN_SIM_TRAIN
            (plastic ? train! : sim!)(pm, only(in_ms((steps,), dt)); workers = available_workers(nparts), pin = false)
        end
        gather!(pm)
        @test (nparts, exchange, full_differences(serial, net)) == (nparts, exchange, String[])
    end
end
