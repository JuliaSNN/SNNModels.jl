#=
Event-driven voltage rule (`vSTDPParameter`) with one transmission delay per pair.

Purpose   The rule defers the potentiation: a weight is brought up to date when a spike arrives at its synapse, once per epoch, and when it is read. With one delay per
          pair all of this happens at the arrivals of each synapse by itself. The result must not show it.

Method    Against the slow reference, over several epochs; against the clock-driven rule `vSTDPDenseParameter`, also when a constant changes in the middle of a run; and
          bit for bit against the same synapse when all pairs have its delay.
Inputs    the protocol, the reference and the delays of `reference.jl` and `pair_delays.jl`.
Outputs   tests: weights, input, reading of the weights, bounds, changes of the constants and of the synapse with spikes in flight.
=#
@isdefined(service_synapse) || include("pair_services.jl")

event_rule(; kwargs...) = FT -> vSTDPParameter(; FT, merge(VOLTAGE_RULE, NamedTuple(kwargs))...)
dense_rule(; kwargs...) = FT -> vSTDPDenseParameter(; FT, merge(VOLTAGE_RULE, NamedTuple(kwargs))...)

const LONG_RUN = 3500                                     # 350 ms or more: the default epoch has 150 ms
# spikes of both populations in every part of the run
long_protocol(dt) = test_protocol(dt; steps = LONG_RUN, delay = LONGEST_DELAY)

current_weights_of(c) = copy(plasticity_value(c, :W))

# The deferred potentiation is a difference of two values of an accumulator, times an amplitude: at the end of an epoch of `n` time constants the accumulator is
# larger than what it adds by up to exp(n), and loses as many digits. In Float64, with the default epoch, exp(10) * eps() = 5e-12, the limit here. The error also
# grows with the potentiation, so this limit holds for the protocols of this file, not in general. The largest error found is 4e-13 against the reference, and 2e-12
# against the clock-driven rule with weights that go from one bound to the other.
const DEFERRED_TOLERANCE = Dict(Float64 => (W = 5e-12, ρ = 1e-13, g = 5e-12), Float32 => REFERENCE_TOLERANCE[Float32])

# ---- several epochs ------------------------------------------------------------------------------------------------------------------

@testset "against the reference: epoch of $epoch τx, $FT, dt $dt, $what" for epoch in (0.3, 2.0, 10.0), FT in (Float32, Float64), dt in (0.1, 0.125),
    (what, stp) in ("alone" => no_short_term_rule, "with a short-term rule" => SHORT_TERM_RULES[1][2])

    p, W0, delays = long_protocol(dt), initial_weights(), mixed_delays()
    c = make_synapse(FT, W0, delays, dt; ltp = event_rule(; epoch), stp)
    g = drive!(c, p)
    reference = run_reference(c, p, W0, delays)

    errors = largest_errors(c, g, reference)
    @test errors.W <= DEFERRED_TOLERANCE[FT].W
    @test errors.ρ <= DEFERRED_TOLERANCE[FT].ρ
    @test errors.g <= DEFERRED_TOLERANCE[FT].g
    @test maximum(abs.(reference.W .- W0)) > 0.05 * (WMAX - WMIN)
end

# The depression is clamped at the arrival, the potentiation when the weight is brought up to date.
@testset "against the clock-driven rule, weights at the bound $bound, $FT, delays $kind" for FT in (Float32, Float64), kind in ("per pair", "common"),
    (bound, amplitudes) in (WMIN => (; A_LTD = 0.2, A_LTP = 2e-2), WMAX => (; A_LTD = 0.01, A_LTP = 6e-2))

    dt, W0, p = 0.1, initial_weights(), long_protocol(0.1)
    delays = kind == "common" ? 30 : mixed_delays()
    event, dense = (make_synapse(FT, W0, delays, dt; ltp = rule(; amplitudes...)) for rule in (event_rule, dense_rule))
    at_bound = 0
    for steps in Iterators.partition(1:nsteps(p), 50)
        input = drive!(event, p; steps)
        @test maximum(abs.(input .- drive!(dense, p; steps))) <= DEFERRED_TOLERANCE[FT].g * WMAX * NPRE
        W = current_weights_of(event)
        @test maximum(abs.(W .- dense.W)) <= DEFERRED_TOLERANCE[FT].W * (WMAX - WMIN)
        at_bound += count(==(bound), W)
    end
    @test at_bound > 100
end

# ---- reading the weights ---------------------------------------------------------------------------------------------------------------

# The weights read every seven steps, from the synapse with mixed delays and from one with a common delay for each value of the delay.
function weights_read(delays; plastic = n -> true, synchronise = false)
    p, clock, W0 = test_protocol(0.1; delay = LONGEST_DELAY), Time(), initial_weights()
    c = make_synapse(Float32, W0, delays, 0.1; ltp = event_rule(; epoch = 1.0))
    values = map(Iterators.partition(1:nsteps(p), 7)) do steps
        drive!(c, p; steps, plastic, clock)
        synchronise && steps[end] % 5 == 0 && sync_traces!(c)
        as_matrix(plasticity_value(c, :W))
    end
    return values, c
end

@testset "weights read between the arrivals, $name" for (name, kwargs) in ("train!" => (;), "sim! and train! in turn" => (; plastic = n -> isodd(n ÷ 70)),
                                                                          "written into W now and then" => (; synchronise = true))
    delays = mixed_delays()
    mixed, c = weights_read(delays; kwargs...)
    for d in unique(delays)
        common, _ = weights_read(d; kwargs...)
        @test all(W[delays.==d] == V[delays.==d] for (W, V) in zip(mixed, common))
    end
    haskey(kwargs, :synchronise) || @test current_weights_of(c) != c.W         # updates are pending
end

@testset "reading does not change the state" begin
    p, W0, delays = test_protocol(0.1; delay = LONGEST_DELAY), initial_weights(), mixed_delays()
    whole = make_synapse(Float32, W0, delays, 0.1; ltp = event_rule(; epoch = 1.0))
    drive!(whole, p)
    _, read = weights_read(delays)
    @test isequal(synapse_state(read), synapse_state(whole))
end

@testset "the trace of a synapse starts at the arrival" begin
    delays = mixed_delays()
    c = make_synapse(Float64, initial_weights(), delays, 0.1; ltp = event_rule(; epoch = 0.2))
    response(c, 2)                                            # 80 steps, one spike in step 3
    trace = as_matrix(plasticity_value(c, :LTPVars, :x, 8.0))
    @test all(iszero, trace[:, setdiff(1:NPRE, 2)])
    @test trace[:, 2] ≈ (1 - 0.1 / 15) .^ (77 .- delays[:, 2]) ./ 15
end

# All synapses are brought up to date in blocks of presynaptic columns, in threads for a synapse that is large enough. With the same amplitude for all synapses of a
# neuron, the result is that of the synapse with one amplitude per neuron.
@testset "all weights brought up to date at once, in blocks of columns" begin
    npre, npost, rng = 512, 400, MersenneTwister(5)
    build(delays) = SpikingSynapse(Identity(N = npre), Identity(N = npost), :g; conn = Float32.(rand(MersenneTwister(6), npost, npre) .< 0.5), delay_dist = delays,
                                   LTPParam = vSTDPParameter(Wmax = 1.005))
    common, pairs = build(ASM.Dirac(1.0)), build(ASM.Uniform(0.5, 1.5))
    x, K, read_at = 0.1 .* rand(rng, npre), 1e3 .* rand(rng, npost), rand(rng, length(common.W))
    for c in (common, pairs)
        ASM._ev_check!(c, c.LTPVars, c.LTPParam, 0.125f0)
        c.LTPVars.x .= c === common ? x : x[ASM._presyn_index(c)]
        c.LTPVars.K .= K
        c.LTPVars.snap .= read_at .* K[c.I]                       # the accumulator at the last arrival
        c.LTPVars.pw .= (0.8, 1 / 0.8)
    end
    blocks = deepcopy(pairs)
    foreach(sync_traces!, (common, pairs))
    set_neurons_per_thread!(64)
    try
        @test ASM._col_nchunks(npre, length(blocks.W)) > 1 || Threads.nthreads() == 1
        sync_traces!(blocks)
    finally
        set_neurons_per_thread!(0)
    end
    @test pairs.W == common.W && pairs.LTPVars.x == common.LTPVars.x[ASM._presyn_index(common)]
    @test isequal(synapse_state(blocks), synapse_state(pairs))
    @test count(==(1.005f0), pairs.W) > 100 && all(iszero, pairs.LTPVars.K)
end

# ---- constants that change in the middle of a run ----------------------------------------------------------------------------------------

@testset "$what changes with spikes in flight" for (what, change, dt) in (
    ("the time step, other delays in steps", (;), 0.125), ("the amplitude", (; A_LTP = 1.2e-2), 0.1), ("the upper bound", (; Wmax = 7.0), 0.1),
    ("the time constant of the trace", (; τx = 25.0), 0.1))

    first_half, second_half = 1:330, 331:700
    p, W0 = test_protocol(0.1; delay = LONGEST_DELAY), initial_weights()
    later = Protocol(p.pre, p.post, p.V, dt)
    event, dense = map((event_rule, dense_rule)) do rule
        c, clock = make_synapse(Float64, W0, mixed_delays(), 0.1; ltp = rule()), Time()
        drive!(c, p; steps = first_half, clock)
        c.LTPParam = rule(; change...)(Float64)
        g = drive!(c, later; steps = second_half, clock)
        (current_weights_of(c), g)
    end
    @test event[1] ≈ dense[1] rtol = 1e-12
    @test event[2] ≈ dense[2] rtol = 1e-12
end

@testset "the epoch changes with spikes in flight" begin
    p, W0, delays = test_protocol(0.1; delay = LONGEST_DELAY), initial_weights(), mixed_delays()
    plain, changed = (make_synapse(Float64, W0, delays, 0.1; ltp = event_rule()) for _ in 1:2)
    g, clock = drive!(plain, p), Time()
    first_part = drive!(changed, p; steps = 1:330, clock)
    changed.LTPParam = event_rule(; epoch = 0.7)(Float64)
    @test hcat(first_part, drive!(changed, p; steps = 331:nsteps(p), clock)) ≈ g rtol = 1e-12
    @test current_weights_of(changed) ≈ current_weights_of(plain) rtol = 1e-12
end

@testset "the rule is switched off for some steps" begin
    p, W0, delays = test_protocol(0.1; delay = LONGEST_DELAY), initial_weights(), mixed_delays()
    weights = map((event_rule(), dense_rule())) do rule
        c, clock = make_synapse(Float64, W0, delays, 0.1; ltp = rule), Time()
        for (steps, state) in ((1:200, true), (201:330, false), (331:nsteps(p), true))
            set_LTP!(c, state)
            drive!(c, p; steps, clock)
        end
        current_weights_of(c)
    end
    @test weights[1] ≈ weights[2] rtol = 1e-12
end

# ---- changes of the synapse with spikes in flight ------------------------------------------------------------------------------------------

# values by (target, neuron)
by_pair(c, values) = Dict((Int(i), Int(j)) => value for (i, j, value) in zip(c.I, ASM._presyn_index(c), values))

# `change(c)` before the step 331; returns the synapse at the end of the protocol
function changed_in_flight(change; delays = mixed_delays(), stp = no_short_term_rule)
    p, clock = test_protocol(0.1; delay = LONGEST_DELAY), Time()
    c = make_synapse(Float32, initial_weights(), delays, 0.1; ltp = event_rule(; epoch = 1.0), stp)
    drive!(c, p; steps = 1:330, clock)
    change(c)
    drive!(c, p; steps = 331:nsteps(p), clock)
    return c
end

@testset "rewiring: the pairs that remain go on, $what" for (what, stp) in ("alone" => no_short_term_rule, "with a short-term rule" => SHORT_TERM_RULES[1][2])
    untouched = changed_in_flight(sync_traces!; stp)          # the rewiring writes the pending updates into the weights
    keep_two_thirds!(c) = begin
        sync_traces!(c)
        kept = filter(s -> s % 3 != 0, eachindex(c.W))
        ASM.update_sparse_matrix!(c, SA.sparse(Int.(c.I[kept]), Int.(ASM._presyn_index(c)[kept]), c.W[kept], NPOST, NPRE))
    end
    rewired = changed_in_flight(keep_two_thirds!; stp)
    @test length(rewired.W) == 20
    for values in (current_weights_of, c -> trace_values(c, :x))
        all_pairs = by_pair(untouched, values(untouched))
        @test all(all_pairs[pair] == value for (pair, value) in by_pair(rewired, values(rewired)))
    end
end

# Between two steps the state is that of the synapses before the first rewiring: what reads or writes the weights must not go beyond it.
@testset "several rewirings and a reading between two steps, delay $what" for (what, delays) in ("none" => nothing, "common" => 20, "per pair" => mixed_delays())
    p, clock = test_protocol(0.1; delay = LONGEST_DELAY), Time()
    c = make_synapse(Float32, initial_weights(), delays, 0.1; ltp = event_rule())
    whole = SA.sparse(Int.(c.I), Int.(ASM._presyn_index(c)), fill(5.0f0, length(c.W)), NPOST, NPRE)
    drive!(c, p; steps = 1:330, clock)
    ASM.update_sparse_matrix!(c, SA.sparse([1, 2], [1, 3], Float32[4, 6], NPOST, NPRE))
    drive!(c, p; steps = 331:400, clock)

    ASM.update_sparse_matrix!(c, whole)
    @test current_weights_of(c) == fill(5.0f0, length(whole.nzval))
    ASM.update_sparse_matrix!(c, whole)
    ASM.update_sparse_matrix!(c)
    @test c.W == fill(5.0f0, length(whole.nzval)) && length(c.LTPVars.snap) == length(c.W)
    drive!(c, p; steps = 401:nsteps(p), clock)
    @test all(isfinite, current_weights_of(c))
end

@testset "synapses that move keep their trace, in the precision of the trace" begin
    W = SA.sparse([1, 3, 5, 2, 4], [1, 1, 1, 2, 2], Float32[1, 2, 4, 8, 16], 8, 2)
    c = SpikingSynapse(Identity(N = 2), Identity(N = 8), :g; conn = W, LTPParam = vSTDPParameter(Wmax = 100.0), delay_dist = ASM.Uniform(0.5, 1.5))
    deliveries!(c, 1:6, Dict(2 => [1, 2]))
    marks() = Float64.(c.param.delaytime) .+ 1e-12            # one value per synapse, with digits that Float32 does not have
    sync_traces!(c)                                           # the stored values are those of this step
    c.LTPVars.x .= marks()

    # the first synapse of the first column goes to the last place
    c.I[1] = 7
    order = [2, 3, 1, 4, 5]
    delays = c.param.delaytime[order]
    ASM.update_sparse_matrix!(c)
    @test (c.I, c.param.delaytime) == ([3, 5, 7, 2, 4], delays)
    @test c.LTPVars.x == marks()

    ASM.synaptic_turnover!(c; p_values = Float32[0, 1, 1, 0, 1], p_rewire = 0.5)
    @test c.LTPVars.x == marks()
end

# A synapse that gets another presynaptic neuron: `c.J` is changed, `update_sparse_matrix!(c)` puts the synapses in the new order. The clock-driven rule, whose weights
# are never pending, goes through the same changes.
@testset "synapses that change their presynaptic neuron, delay $what" for (what, delays) in ("none" => nothing, "common" => 20, "per pair" => mixed_delays())
    p, clocks = test_protocol(0.1; delay = LONGEST_DELAY), (Time(), Time())
    keep = [(i, j) for j in 1:NPRE for i in 1:NPOST if isodd(i + j)]
    W0 = initial_weights()
    event, dense = map((event_rule(; epoch = 1.0), dense_rule())) do rule
        c = make_synapse(Float64, W0, delays, 0.1; ltp = rule)
        ASM.update_sparse_matrix!(c, SA.sparse(first.(keep), last.(keep), [c.W[(j-1)*NPOST+i] for (i, j) in keep], NPOST, NPRE))
        c
    end
    for (steps, moved) in ((1:330, 1), (331:400, 4), (401:nsteps(p), nothing))
        inputs = map((c, clock) -> drive!(c, p; steps, clock), (event, dense), clocks)
        @test maximum(abs.(inputs[1] .- inputs[2])) <= 1e-9
        @test maximum(abs.(current_weights_of(event) .- dense.W)) <= 1e-9 * (WMAX - WMIN)
        moved === nothing && continue
        for c in (event, dense)
            ASM.ensure_transpose!(c)
            free = first(j for j in 1:NPRE if !((c.I[moved], j) in zip(c.I, c.J)))
            c.J[moved] = free
            ASM.update_sparse_matrix!(c)
        end
        @test (event.I, event.J) == (dense.I, dense.J)
    end
end

# The rule puts the spikes of the step in the queues before the delivery. A step that an error stops in between does not count for the arrivals (failed_step.jl): the
# next one must not find its spikes there. The amplitudes are 0 because only the arrivals are repaired, not what the rule had changed before the error.
@testset "a step that stops before the delivery" begin
    quiet = vSTDPParameter(A_LTD = 0.0, A_LTP = 0.0, Wmax = 100.0)
    function stopped_step(c)
        c.fireJ .= true
        ASM.prepare_spikes!(c)
        update_traces!(c, c.param, 0.1f0, Time())
        ASM.release_spikes!(c)
        return c
    end
    for step in (3, 5, 7)
        received, _ = deliveries!(service_synapse(; ltp = quiet), 1:30, EMITTED; events = Dict(step => stopped_step))
        @test received == UNCHANGED
    end
end

@testset "the rule is installed with spikes in flight" begin
    # it sees those that the synapse has kept, as another rule does; its own state starts at rest
    c = service_synapse(; ltp = STDPGerstner(Wmax = 100.0))
    clock = Time()
    deliveries!(c, 1:4, EMITTED; clock)
    new = ASM.with_plasticity(c; LTP = vSTDPParameter(Wmax = 100.0))
    @test new.LTPVars.x == zeros(6)
    deliveries!(new, 5:5, EMITTED; clock)                     # the spikes of step 2 arrive at (2,1), that of step 5 at (2,3)
    @test findall(!iszero, new.LTPVars.x) == [2, 5]
    ASM.update_plasticity!(new; LTP = vSTDPParameter(Wmax = 50.0))
    deliveries!(new, 6:6, EMITTED; clock)
    @test new.LTPVars.x == zeros(6)
end

# another long-term rule in `continued` (pair_services.jl); a file holds weights without pending updates, so the other synapse writes them too
@testset "copy, model and file" begin
    ltp = event_rule(; epoch = 1.0)
    continued((c, clock) -> deepcopy((c, clock)); ltp)
    continued(through_modelcopy; ltp)
    continued(through_file; ltp, at_interruption = sync_traces!)
end
