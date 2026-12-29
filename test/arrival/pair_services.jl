#=
One transmission delay per pair: changes of the synapse while spikes are in flight.

Outputs   tests: rewiring, another rule, another time step, copy and file. The spikes in flight arrive once, at the synapses that then exist, and the traces of the
          synapses move with them.
=#
@isdefined(PAIR_RULES) || include("pair_delays.jl")
const SA = ASM.SparseArrays

# three presynaptic neurons, four targets, delays in steps of 0.1 ms: one per pair, or a number for all pairs
service_synapse(; ltp = NoLTP(), stp = NoSTP(), delays = [12, 3, 7, 12, 0, 9]) = begin
    W = SA.sparse([1, 2, 3, 1, 4, 2], [1, 1, 2, 2, 3, 3], Float32[1, 2, 4, 8, 16, 32], 4, 3)
    c = SpikingSynapse(Identity(N = 3), Identity(N = 4), :g; conn = W, LTPParam = ltp, STPParam = stp,
                       delay_dist = delays isa Number ? ASM.Dirac(delays / 10) : ASM.Uniform(0.5, 1.5))
    # `W` in CSC order: (1,1), (2,1), (1,2), (3,2), (2,3), (4,3)
    delays isa Number || (c.param.delaytime = Float32.(delays ./ 10))
    c
end
const QUIET_RULE = STDPGerstner(A_pre = 0.0, A_post = 0.0, Wmax = 100.0)               # leaves the weights as they are

# Steps of the synapse alone: `emissions[n]` lists the neurons that fire in step n, `events[n](c)` returns the synapse used from step n on. Returns the
# deliveries as `(step, target) => input`.
function deliveries!(c, steps, emissions; events = Dict{Int,Function}(), dt = n -> 0.1f0, clock = Time())
    received = Dict{Tuple{Int,Int},Float32}()
    for n in steps
        haskey(events, n) && (c = events[n](c))
        c.fireJ .= in.(1:length(c.fireJ), Ref(get(emissions, n, Int[])))
        update_time!(clock, dt(n))
        fill!(c.g, 0)
        ASM.prepare_spikes!(c)
        update_traces!(c, c.param, dt(n), clock)
        ASM.forward!(c, c.param, dt(n), clock)
        plasticity!(c, c.param, dt(n), clock)
        ASM.release_spikes!(c)
        foreach(i -> c.g[i] == 0 || (received[(n, i)] = c.g[i]), eachindex(c.g))
    end
    return received, c
end

const EMITTED = Dict(2 => [1, 2], 4 => [1], 5 => [3])
const UNCHANGED = Dict((5, 2) => 2 + 32, (7, 2) => 2, (9, 1) => 8, (14, 1) => 1, (14, 3) => 4, (16, 1) => 1, (14, 4) => 16)

@testset "without a change" begin
    for ltp in (QUIET_RULE, NoLTP())
        received, _ = deliveries!(service_synapse(; ltp), 1:30, EMITTED)
        @test received == UNCHANGED
    end
end

@testset "another rule, spikes in flight" begin
    change(rules) = c -> ASM.with_plasticity(c; rules...)
    on, off = (; LTP = QUIET_RULE), (; LTP = NoLTP(), STP = NoSTP())
    for (start, first, second) in ((NoLTP(), on, off), (QUIET_RULE, off, on), (QUIET_RULE, on, on)), (a, b) in ((3, 6), (5, 6), (2, 14))
        received, _ = deliveries!(service_synapse(; ltp = start), 1:30, EMITTED; events = Dict(a => change(first), b => change(second)))
        @test received == UNCHANGED
    end

    # the new long-term rule has seen no spike; the source is unchanged
    c = service_synapse(; ltp = STDPGerstner())
    deliveries!(c, 1:30, EMITTED)
    @test any(!iszero, c.LTPVars.tpre) && length(c.LTPVars.tpre) == length(c.W)
    new = ASM.with_plasticity(c; LTP = STDPTriplet(A3_minus = 0.1))
    @test (length(new.LTPVars.r1), length(new.LTPVars.r2)) == (6, 6) && all(iszero, new.LTPVars.r1)
    @test any(!iszero, c.LTPVars.tpre)
    # only the short-term rule changes: the traces stay
    @test ASM.with_plasticity(c; STP = MarkramSTPParameterEvent()).LTPVars.tpre === c.LTPVars.tpre
    # a rule of the same type, in place
    ASM.update_plasticity!(c; LTP = STDPGerstner(A_pre = 1.0))
    @test c.LTPVars.tpre == zeros(Float32, 6)
end

# without rule the synapse keeps increments, unless its weights are expected to change
@testset "a rule installed with spikes in flight sees them arrive if the synapse has kept them" begin
    install(c) = ASM.with_plasticity(c; LTP = STDPConfavreux2025(η = 1.0, α = 1.0, κ = 0.0, γ = 0.0, Wmax = 100.0))    # +1 at every arrival
    arrivals(c) = (W = copy(c.W); c = last(deliveries!(c, 1:30, Dict(2 => [1]); events = Dict(3 => install))); c.W .- W)
    buffered, kept = service_synapse(), service_synapse()
    ASM.expect_weight_changes!(kept)
    @test arrivals(kept) == [1, 1, 0, 0, 0, 0]
    @test arrivals(buffered) == zeros(6)
end

@testset "a spike keeps its efficacy when the long-term rule changes" begin
    stp = MarkramSTPParameterEvent()
    plain, _ = deliveries!(service_synapse(; ltp = QUIET_RULE, stp), 1:30, EMITTED)
    changed, _ = deliveries!(service_synapse(; ltp = QUIET_RULE, stp), 1:30, EMITTED; events = Dict(5 => c -> ASM.with_plasticity(c; LTP = STDPConfavreux2025(η = 0.0, Wmax = 100.0))))
    @test changed == plain && length(plain) == length(UNCHANGED)
end

# a delay parameter put into another synapse with the same connectivity
@testset "a used delay parameter in another synapse" begin
    without, with = service_synapse(; ltp = QUIET_RULE), service_synapse(; ltp = STDPTriplet(A3_minus = 0.1, Wmax = 100.0), stp = MarkramSTPParameterEvent())
    deliveries!(without, 1:30, Dict(n => [1, 2, 3] for n in 1:30))              # its queues have grown, without efficacies
    with.param = without.param
    received, _ = deliveries!(with, 31:90, Dict(n => [1, 2, 3] for n in 31:90))
    @test received[(31, 3)] == 4 && received[(42, 3)] == 4                      # emitted before, without efficacy: that of the synapse, 1
    @test 0 < received[(43, 3)] < 4
    @test (length(with.LTPVars.r1), length(with.LTPVars.r2)) == (6, 6)
    @test all(queue -> length(queue.efficacy) == length(queue.synapse), with.param.events.queues)
end

@testset "rewiring: the spikes in flight arrive through the new connectivity" begin
    # (2,1) and (4,3) are kept, with their delays 3 and 9; (4,1) and (3,3) are new, with the mean delay
    new = SA.sparse([2, 4, 4, 3], [1, 1, 3, 3], Float32[5, 6, 7, 9], 4, 3)
    c = service_synapse(; ltp = QUIET_RULE)
    mean_delay = sum(c.param.delaytime) / 6                                  # 7.17 steps: 8
    received, c = deliveries!(c, 1:30, EMITTED; events = Dict(6 => c -> (ASM.update_sparse_matrix!(c, new); c)))
    before = Dict((5, 2) => 34)
    @test ceil(10mean_delay) == 8
    @test received == merge(before, Dict((7, 2) => 5, (10, 4) => 6, (12, 4) => 6, (13, 3) => 9, (14, 4) => 7))

    # the trace moves with its synapse, that of a new synapse starts at 0
    c = service_synapse(; ltp = STDPGerstner(τpre = 20.0))
    deliveries!(c, 1:6, EMITTED)
    c.LTPVars.tpre .= 1:6
    ASM.update_sparse_matrix!(c, new)
    @test c.I == [2, 4, 3, 4] && c.LTPVars.tpre == [2, 0, 0, 6]
end

@testset "turnover" begin
    c = service_synapse(; ltp = STDPGerstner(), stp = MarkramSTPParameterEvent())
    deliveries!(c, 1:6, EMITTED)
    old = Dict((Int(c.I[s]), j) => (c.W[s], c.param.delaytime[s]) for j in 1:3 for s in c.colptr[j]:(c.colptr[j+1]-1))
    c.LTPVars.tpre .= c.param.delaytime                                      # marks the synapse
    ASM.synaptic_turnover!(c; p_values = Float32[0, 1, 1, 0, 1, 0], p_rewire = 0.5)
    @test c.LTPVars.tpre == c.param.delaytime && length(c.param.delaytime) == 6
    kept = count(haskey(old, (Int(c.I[s]), j)) && old[(Int(c.I[s]), j)] == (c.W[s], c.param.delaytime[s]) for j in 1:3 for s in c.colptr[j]:(c.colptr[j+1]-1))
    @test kept == 3

    # neuron 1 fired in step 4: each of its synapses, moved or not, still receives this spike at its delay
    received, _ = deliveries!(c, 7:30, Dict{Int,Vector{Int}}())
    expected = [(4 + round(Int, 10c.param.delaytime[s]), Int(c.I[s])) for s in c.colptr[1]:(c.colptr[2]-1)]
    @test all(in(keys(received)), filter(arrival -> arrival[1] > 6, expected))
end

@testset "all but one synapse removed" begin
    c = service_synapse(; ltp = STDPGerstner())
    deliveries!(c, 1:6, EMITTED)
    ASM.update_sparse_matrix!(c, SA.sparse([1], [1], Float32[3], 4, 3))      # delay of 12 steps
    trace = copy(c.LTPVars.tpre)
    received, _ = deliveries!(c, 7:30, Dict(20 => [1, 2, 3]))
    @test length(c.W) == length(trace) == 1
    @test received == Dict((14, 1) => 3, (16, 1) => 3)                       # and the one of step 20 at 32
end

@testset "another time step" begin
    # as with one common delay: with other delays in steps the spikes in flight are dropped, later ones arrive after their delay
    c = service_synapse(; ltp = QUIET_RULE)
    received, _ = deliveries!(c, 1:40, Dict(2 => [1], 20 => [1]); dt = n -> n < 4 ? 0.1f0 : 0.05f0)
    @test received == Dict((26, 2) => 2)                                     # 0.3 ms: 6 steps; 1.2 ms: 24 steps, step 44
end

# One rule for every synapse: the spikes in flight are dropped if a delay has another number of steps, also when the longest one has not, and stay otherwise.
@testset "another time step, the same longest delay: $name" for (name, ltp, stp, weights_change) in (
    ("a rule", QUIET_RULE, NoSTP(), false), ("both kinds of rules", QUIET_RULE, MarkramSTPParameterEvent(), false),
    ("no rule", NoLTP(), NoSTP(), false), ("no rule, weights that change", NoLTP(), NoSTP(), true))

    # delays of 1 and 0.4 ms: with 0.25 ms 4 and 2 steps, with 0.3 ms 4 and 2 steps, with 0.32 ms 4 and 2, with 0.45 ms 3 and 1
    build() = begin
        c = service_synapse(; ltp, stp, delays = [10, 4, 10, 10, 4, 4])
        weights_change && ASM.expect_weight_changes!(c)
        c
    end
    steps_of(dt) = [ASM._delay_in_steps(d, dt) for d in (1.0f0, 0.4f0)]
    @test steps_of(0.25f0) == steps_of(0.3f0) == [4, 2] && steps_of(0.2f0) == [5, 2] && steps_of(0.34f0) == [3, 2] && steps_of(0.4f0) == [3, 1]
    emitted = Dict(2 => [1], 12 => [1])
    arrivals(first_dt, second_dt) = sort!(collect(keys(first(deliveries!(build(), 1:20, emitted; dt = n -> n < 4 ? first_dt : second_dt)))))
    @test arrivals(0.25f0, 0.3f0) == [(4, 2), (6, 1), (14, 2), (16, 1)]        # the same steps: nothing changes
    @test arrivals(0.34f0, 0.4f0) == [(13, 2), (15, 1)]                       # 3 steps for the longest delay before and after, but 1 instead of 2
    @test arrivals(0.25f0, 0.2f0) == [(14, 2), (17, 1)]
end

# A rewiring that leaves every synapse where it is: whatever its order with a new time step, the deliveries are those of the synapse that is not rewired, dropped or
# not. The delays of 1 and 0.4 ms are 4 and 2 steps of 0.25 and of 0.3 ms, but 5 and 2 steps of 0.2 ms.
@testset "another time step and a rewiring, $(kind) delay: $name" for kind in ("common", "one per pair"), (name, ltp, stp, weights_change) in (
    ("long-term rule", QUIET_RULE, NoSTP(), false), ("short-term rule", NoLTP(), MarkramSTPParameterEvent(), false),
    ("both kinds of rules", QUIET_RULE, MarkramSTPParameterEvent(), false),
    ("no rule", NoLTP(), NoSTP(), false), ("no rule, weights that change", NoLTP(), NoSTP(), true))

    build() = begin
        c = service_synapse(; ltp, stp, delays = kind == "common" ? 10 : [10, 4, 10, 10, 4, 4])
        weights_change && ASM.expect_weight_changes!(c)
        c
    end
    in_place(c) = (ASM.update_sparse_matrix!(c); c)
    by_matrix(c) = (ASM.update_sparse_matrix!(c, SA.sparse(Int.(c.I), Int.(ASM._presyn_index(c)), copy(c.W), 4, 3)); c)

    emitted = Dict(2 => [1], 3 => [2], 12 => [1, 3])
    run(second_dt, events) = first(deliveries!(build(), 1:20, emitted; events, dt = n -> n < 4 ? 0.25f0 : second_dt))
    for second_dt in (0.3f0, 0.2f0)
        untouched = run(second_dt, Dict{Int,Function}())
        # the first spike is kept with 0.3 ms and dropped with 0.2 ms
        @test any(arrival -> arrival[1] < 12, keys(untouched)) == (second_dt == 0.3f0)
        # rewired one step before the new time step, together with it, and one step later
        for rewire in (in_place, by_matrix), step in (3, 4, 5)
            @test run(second_dt, Dict{Int,Function}(step => rewire)) == untouched
        end
    end
end

@testset "another time step, one common delay" begin
    build() = SpikingSynapse(Identity(N = 1), Identity(N = 1), :g; conn = ones(Float32, 1, 1), delay_dist = ASM.Dirac(1.0), LTPParam = STDPGerstner(τpre = 20.0, Wmax = 9.0),
                             STPParam = MarkramSTPParameterEvent())
    emitted = Dict(2 => [1], 12 => [1])
    function arrivals(second_dt)
        c = build()
        received, _ = deliveries!(c, 1:20, emitted; dt = n -> n < 4 ? 0.25f0 : second_dt)
        return sort!(collect(keys(received))), trace_values(c, :tpre)
    end
    @test arrivals(0.3f0)[1] == [(6, 1), (16, 1)]                             # 4 steps for both
    @test arrivals(0.2f0)[1] == [(17, 1)]
    # the trace: one spike seen at step 17, decayed by the end of step 20
    @test arrivals(0.2f0)[2] ≈ [exp(-4 * 0.2 / 20)]
end

@testset "the clock is set back with spikes in flight" begin
    for (delays, set_back!) in Iterators.product((LONGEST_DELAY, mixed_delays()), (reset_time!, clock -> (clock.t[1] = 3.0; clock.tt[1] = 30)))
        dt, p = 0.1, test_protocol(0.1; delay = LONGEST_DELAY)
        make() = make_synapse(Float32, initial_weights(), delays, dt; ltp = LONG_TERM_RULES[6][2], stp = SHORT_TERM_RULES[1][2])
        whole, c = make(), make()
        g = drive!(whole, p)
        # `drive!` does not run the components' reaction to the clock, which `train!` calls in every step
        follow!(clock) = ASM.follow_clock!(c, ASM.ClockReading(clock), get_time(clock))
        clock = Time()
        follow!(clock)
        first_part = drive!(c, p; steps = 1:317, clock)
        follow!(clock)
        set_back!(clock)
        follow!(clock)
        second_part = drive!(c, p; steps = 318:nsteps(p), clock)
        @test hcat(first_part, second_part) ≈ g rtol = 1e-6
        @test c.W ≈ whole.W rtol = 1e-5
        delays isa Matrix && @test c.ρ == whole.ρ                             # intervals in whole steps: the efficacies do not feel the clock
    end
end

# Three spikes of different steps arrive together at one target. Their sum depends on the order of the additions: that of the emissions, also if the queues are made again.
@testset "the order of the spikes in flight when they are queued again" begin
    pre, post = Identity(N = 3), Identity(N = 1)
    build() = begin
        c = SpikingSynapse(pre, post, :g; conn = Float32[1.0f8 -1.0f8 1], delay_dist = ASM.Uniform(0.5, 1.5))
        c.param.delaytime = Float32[0.9, 0.7, 0.5]
        ASM.expect_weight_changes!(c)
        c
    end
    emissions = Dict(1 => [1], 3 => [2], 5 => [3])                           # all arrive in step 10
    sums = map((Dict{Int,Function}(), Dict(7 => c -> (ASM.invalidate_arrivals!(c); c)))) do events
        first(deliveries!(build(), 1:12, emissions; events))
    end
    @test (1.0f8 - 1.0f8) + 1.0f0 == 1 && (1.0f0 - 1.0f8) + 1.0f8 == 0         # the order matters
    @test sums[1] == sums[2] == Dict((10, 1) => 1)
end

# Continuation of a synapse with every kind of state against one that is not interrupted. `at_interruption` is called for this one, in the same step.
function continued(interrupt; ltp = LONG_TERM_RULES[6][2], at_interruption = c -> nothing)
    dt, W0, delays = 0.1, initial_weights(), mixed_delays()
    p = test_protocol(dt; delay = LONGEST_DELAY)
    make() = make_synapse(Float32, W0, delays, dt; ltp, stp = SHORT_TERM_RULES[1][2])
    whole, c, clock = make(), make(), Time()
    clock_whole = Time()
    drive!(whole, p; steps = 1:317, clock = clock_whole)                     # within a burst
    drive!(c, p; steps = 1:317, clock)
    at_interruption(whole)
    c, clock = interrupt(c, clock)
    @test drive!(c, p; steps = 318:nsteps(p), clock) == drive!(whole, p; steps = 318:nsteps(p), clock = clock_whole)
    @test isequal(synapse_state(c), synapse_state(whole))
end

@testset "copy" begin
    continued((c, clock) -> deepcopy((c, clock)))
end

function through_modelcopy(c, clock)
    pre, post = Identity(N = NPRE, name = "pre"), Identity(N = NPOST, name = "post")
    copied = ASM.modelcopy(compose(; pre, post, c, time = clock, silent = true))
    @test copied.syn.c.param !== c.param && copied.syn.c.param.spike_ring[1] !== c.param.spike_ring[1]
    return copied.syn.c, copied.time
end

function through_file(c, clock)
    mktempdir() do dir
        pre, post = Identity(N = NPRE, name = "pre"), Identity(N = NPOST, name = "post")
        save_model(; model = compose(; pre, post, c, time = clock, silent = true), path = dir, name = "pair", info = (; v = 1))
        loaded = load_model(dir, "pair", (; v = 1))
        loaded = hasproperty(loaded, :model) ? loaded.model : loaded
        @test !loaded.syn.c.param.events.valid                               # the queues are made again
        # the time of the last step, which `train!` sets and the hand-driven steps of this file do not, is set by the loading
        foreach(vars -> hasproperty(vars, :last_call) && (vars.last_call .= -Inf), (loaded.syn.c.LTPVars, loaded.syn.c.STPVars))
        (loaded.syn.c, loaded.time)
    end
end

@testset "modelcopy" begin
    continued(through_modelcopy)
end

@testset "file" begin
    continued(through_file)
end
