#=
Rewiring with spikes in flight, when it leaves synapses with equal delays, with one synapse, or with none.

A synapse stores one delay for all pairs or one per pair, and the two forms do not only differ in memory: with one common delay the short-term state advances at
the arrivals and the long-term rule has one trace per neuron, with one delay per pair it advances at the emissions and there is one trace per synapse. So a rewiring
must not go from one form to the other.

Method    The rewired synapse is compared, bit for bit, with a twin that keeps the removed synapses, with weight 0: the delays of the twin never become equal.
Outputs   tests: deliveries, traces and short-term state of the synapses that remain.
=#
@isdefined(service_synapse) || include("pair_services.jl")

const EVENT_RULE = MarkramSTPParameterEvent(τD = 5.0, τF = 20.0)
# (name, long-term rule, short-term rule, whether the weights are expected to change)
const KINDS = [("long-term rule", STDPGerstner(A_pre = 0.0, A_post = 0.0, Wmax = 100.0, τpre = 5.0), NoSTP(), false), ("short-term rule", NoLTP(), EVENT_RULE, false),
               ("both kinds of rules", QUIET_RULE, EVENT_RULE, false), ("no rule", NoLTP(), NoSTP(), false), ("no rule, weights that change", NoLTP(), NoSTP(), true)]

function rewirable_synapse(kind; delays)
    _, ltp, stp, weights_change = kind
    c = service_synapse(; ltp, stp, delays)
    weights_change && ASM.expect_weight_changes!(c)
    return c
end

# The weights of `c` with only the synapses `kept` (positions in CSC order): the others are removed, or stay with weight 0 for the twin.
function weights_of(c, kept; twin)
    I, J, W = Int.(c.I), Int.(ASM._presyn_index(c)), copy(c.W)
    twin && return SA.sparse(I, J, [s in kept ? W[s] : 0.0f0 for s in eachindex(W)], 4, 3)
    return SA.sparse(I[kept], J[kept], W[kept], 4, 3)
end
keep_only(kept; twin) = c -> (ASM.update_sparse_matrix!(c, weights_of(c, kept; twin)); c)

# value of the presynaptic trace that every synapse sees, by (target, neuron)
function traces_by_pair(c)
    c.LTPParam isa NoLTP && return Dict()
    traces, pairs = trace_values(c, :tpre), zip(Int.(c.I), Int.(ASM._presyn_index(c)))
    return Dict((i, j) => length(traces) == length(c.W) ? traces[s] : traces[j] for (s, (i, j)) in enumerate(pairs))
end

# deliveries, traces of the synapses that remain, short-term state of the neurons
function outcome(kind, delays, kept, emitted; twin, step = 6, steps = 1:40)
    received, c = deliveries!(rewirable_synapse(kind; delays), steps, emitted; events = Dict{Int,Function}(step => keep_only(kept; twin)))
    W = weights_of(c, 1:length(c.W); twin = false)
    traces = filter(((pair, _),) -> W[pair...] != 0, traces_by_pair(c))
    return received, traces, c.STPParam isa NoSTP ? () : (copy(c.STPVars.u), copy(c.STPVars.x)), c
end

# spikes of all neurons before, at and after the rewiring in step 6, also two of a neuron in flight together
const BUSY = Dict(2 => [1, 2], 4 => [1, 3], 5 => [2], 6 => [1], 9 => [1, 2, 3], 20 => [1, 2, 3])

# positions: (1,1), (2,1), (1,2), (3,2), (2,3), (4,3)
@testset "$what, $(kind[1])" for kind in KINDS, (what, delays, kept) in (
    ("equal delays remain, shorter than the longest", [12, 5, 12, 5, 5, 9], [2, 4, 5]), ("equal delays remain, the longest", [12, 5, 12, 5, 5, 9], [1, 3]),
    ("another longest delay", [12, 5, 7, 5, 5, 9], [2, 3, 6]), ("one synapse remains", [12, 5, 7, 5, 5, 9], [2]),
    ("no synapse remains", [12, 5, 7, 5, 5, 9], Int[]), ("one common delay, two synapses remain", 7, [2, 4]), ("one common delay, no synapse remains", 7, Int[]))

    received, traces, short_term, c = outcome(kind, delays, kept, BUSY; twin = false)
    expected, expected_traces, expected_short_term, _ = outcome(kind, delays, kept, BUSY; twin = true)
    @test received == expected
    @test traces == expected_traces
    @test short_term == expected_short_term
    @test (length(c.param.delaytime) == 1) == (delays isa Number)
end

# The removed synapses come back while spikes are in flight. The common delay is not forgotten in between.
@testset "one common delay, without synapses for some steps, $(kind[1])" for kind in KINDS
    restore(W) = c -> (ASM.update_sparse_matrix!(c, W); c)
    whole = weights_of(service_synapse(; delays = 7), 1:6; twin = false)
    run(twin) = deliveries!(rewirable_synapse(kind; delays = 7), 1:40, BUSY; events = Dict{Int,Function}(6 => keep_only(Int[]; twin), 11 => restore(whole)))
    (received, c), (expected, reference) = run(false), run(true)
    @test received == expected && any(arrival -> 11 <= arrival[1] < 16, keys(received))      # those of steps 4, 5, 6 and 9
    @test traces_by_pair(c) == traces_by_pair(reference) && c.param.delaytime == [0.7f0]
    c.STPParam isa NoSTP || @test (c.STPVars.u, c.STPVars.x) == (reference.STPVars.u, reference.STPVars.x)
end

@testset "different delays, without synapses for some steps, $(kind[1])" for kind in KINDS
    # there is no mean delay: the new synapses have none, and only later spikes reach them
    c = rewirable_synapse(kind; delays = [12, 5, 7, 5, 5, 9])
    whole = weights_of(c, 1:6; twin = false)
    received, c = deliveries!(c, 1:40, BUSY; events = Dict{Int,Function}(6 => keep_only(Int[]; twin = false), 11 => c -> (ASM.update_sparse_matrix!(c, whole); c)))
    @test c.param.delaytime == zeros(6)
    @test Set(first.(filter(arrival -> arrival[1] >= 11, keys(received)))) ⊆ Set(kind[4] || !(kind[2] isa NoLTP && kind[3] isa NoSTP) ? [20] : [11, 12, 13, 14, 16, 20])
end

@testset "a new synapse gets the common delay itself, not a rounded mean" begin
    for n in 1:60
        c = SpikingSynapse(Identity(N = 1), Identity(N = 61), :g; conn = SA.sparse(1:n, ones(Int, n), ones(Float32, n), 61, 1), delay_dist = ASM.Dirac(0.7))
        ASM.update_sparse_matrix!(c, SA.sparse(1:(n+1), ones(Int, n + 1), ones(Float32, n + 1), 61, 1))
        @test c.param.delaytime == [0.7f0]
    end
end

# Equal delays that are stored one by one stay so: a turnover in the middle of a run changes neither the state nor the kind of synapse.
@testset "turnover with equal delays stored one by one, $(kind[1])" for kind in KINDS
    stay(c) = (ASM.synaptic_turnover!(c; p_values = ones(Float32, length(c.W)), p_rewire = 0.0); c)      # an event that moves no synapse
    run(events) = deliveries!(rewirable_synapse((kind[1], kind[2], kind[3], true); delays = fill(7, 6)), 1:40, BUSY; events)
    (received, c), (expected, reference) = run(Dict{Int,Function}(6 => stay)), run(Dict{Int,Function}())
    @test received == expected && length(c.param.delaytime) == 6
    @test traces_by_pair(c) == traces_by_pair(reference)
    c.STPParam isa NoSTP || @test (c.STPVars.u, c.STPVars.x) == (reference.STPVars.u, reference.STPVars.x)
end

# The synapse `c` and the clock, written to a file and read again.
function saved_and_loaded(c, clock)
    loaded, loaded_clock = mktempdir() do dir
        model = compose(; pre = Identity(N = length(c.fireJ), name = "pre"), post = Identity(N = length(c.fireI), name = "post"), c, time = clock, silent = true)
        save_model(; model, path = dir, name = "rewired", info = (; v = 1))
        file = load_model(dir, "rewired", (; v = 1))
        model = hasproperty(file, :model) ? file.model : file
        (model.syn.c, model.time)
    end
    # set by the loading of a model, not by the steps driven by hand
    foreach(vars -> hasproperty(vars, :last_call) && (vars.last_call .= -Inf), (loaded.LTPVars, loaded.STPVars))
    return loaded, loaded_clock
end

# A file written after the rewiring and before the next step, when the delays in steps are not known.
@testset "a file with a rewired synapse, $(kind[1])" for kind in KINDS, kept in ([2, 4, 5], [2], Int[])
    whole = rewirable_synapse(kind; delays = [12, 5, 12, 5, 5, 9])
    clock = Time()
    deliveries!(whole, 1:5, BUSY; clock)
    keep_only(kept; twin = false)(whole)
    loaded, loaded_clock = saved_and_loaded(whole, clock)
    @test first(deliveries!(loaded, 6:40, BUSY; clock = loaded_clock)) == first(deliveries!(whole, 6:40, BUSY; clock))
    @test loaded.param.delaytime == whole.param.delaytime
end

# Increments that wait in the buffer keep the delay of the synapse that sent them, also when this synapse is gone: they follow the rule for a new time step. The first
# synapse has a delay of 1.2 ms, 12 steps of 0.1 ms and 6 of 0.2 ms; that of the others is one step with both. Neuron 1 fires in step 2 and before the new time step.
@testset "increments of a removed synapse and a new time step" begin
    others = 2:6
    install(c) = ASM.with_plasticity(c; LTP = QUIET_RULE)
    run(new_dt, events) = first(deliveries!(service_synapse(; delays = [12, 1, 1, 1, 1, 1]), 1:40, Dict(2 => [1], new_dt - 1 => [1]);
                                            events = Dict{Int,Function}(events...), dt = n -> n < new_dt ? 0.1f0 : 0.2f0))
    remove = keep_only(others; twin = false)
    sort_columns(c) = (ASM.update_sparse_matrix!(c); c)

    # still in flight at the new time step: all increments are dropped, whenever the synapse was removed and whatever came after
    for (new_dt, events) in ((6, [6 => remove]), (6, [4 => remove]), (14, [3 => remove]), (9, [3 => remove, 5 => sort_columns, 7 => keep_only(1:4; twin = false)]),
                             (9, [3 => install, 5 => remove]), (9, [3 => remove, 5 => install]))
        @test run(new_dt, events) == Dict((3, 2) => 2)
    end
    # arrived everywhere: the removed synapse has no effect any more
    @test run(15, [3 => remove]) == Dict((3, 2) => 2, (14, 1) => 1, (15, 2) => 2)
    # nothing was in flight when the synapse was removed
    quiet = first(deliveries!(service_synapse(; delays = [12, 1, 1, 1, 1, 1]), 1:20, Dict(5 => [1]); events = Dict{Int,Function}(3 => remove), dt = n -> n < 6 ? 0.1f0 : 0.2f0))
    @test quiet == Dict((6, 2) => 2)
end

@testset "a file between the removal and the new time step" begin
    c = service_synapse(; delays = [12, 1, 1, 1, 1, 1])
    clock = Time()
    deliveries!(c, 1:3, Dict(2 => [1]); clock)
    keep_only(2:6; twin = false)(c)
    loaded, loaded_clock = saved_and_loaded(c, clock)
    @test isempty(first(deliveries!(loaded, 4:40, Dict{Int,Vector{Int}}(); clock = loaded_clock, dt = n -> 0.2f0)))
end
