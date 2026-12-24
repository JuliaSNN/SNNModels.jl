#=
`shuffle_targets!`: the postsynaptic targets of a synapse permuted among its synapses, with everything that depends on the storage.

Inputs    the test networks of `test/partition/helpers.jl` with every delay kind and plasticity rule, and small synapses driven by hand.
Outputs   tests: what a synapse keeps, the invariants of the storage, runs equal to those of a synapse built with the new connectivity, spikes in flight,
          repeated pairs and autapses, and the failures, which leave the synapse as it was.
=#
@isdefined(test_exact) || include("../partition/helpers.jl")

# ---- tools ----------------------------------------------------------------------------------------------------------------------

const ShuffleDirac = PSM.Distributions.Dirac
const SHUFFLE_DELAYS = (:none, 8, :het)

presynaptic_neurons(c) = PSM._column_index(c.colptr)
pairs_of(c) = collect(zip(c.I, presynaptic_neurons(c)))
in_degrees(c) = [count(==(i), c.I) for i in 1:length(c.fireI)]

# What a synapse keeps: its presynaptic neuron, weight, delay and receptor; the synapses in an order that does not depend on the targets.
function kept_values(c)
    n = length(c.W)
    delays = c.param isa SpikingSynapseParameter || isempty(c.param.delaytime) ? zeros(n) :
             length(c.param.delaytime) == 1 ? fill(c.param.delaytime[1], n) : c.param.delaytime
    receptors = c.param isa PSM.SpikingSynapseReceptorParameter ? c.param.receptor : zeros(Int, n)
    return sort(collect(zip(presynaptic_neurons(c), PSM.plasticity_value(c, :W), delays, receptors)))
end

# Synapses that spikes on the way have reached or will reach, as (presynaptic neuron, weight, receptor, steps until the arrival): what the shuffle must keep.
# The increments of a delay buffer have left the synapses and are not listed.
in_flight(c) = c.param isa PSM.SpikingSynapseReceptorParameter ? sort(in_flight(c, c.param)) : NTuple{4,Float64}[]
function in_flight(c, param)
    (; pos, nslots, dconst, spike_ring, pending, receptor) = param
    J = presynaptic_neurons(c)
    entry(s, steps) = (Float64(J[s]), Float64(c.W[s]), Float64(receptor[s]), Float64(steps))

    # queues: the slot `k` is delivered when the position of the ring reaches it
    queued = [entry(s, mod(k - 1 - pos, nslots)) for queues in pending for (k, queue) in enumerate(queues) for s in queue]

    # lists of spikes, delivered `dconst` steps after they were written; the slot that is written next has been delivered
    listed = [entry(s, mod(k - 1 + dconst - pos, nslots)) for (k, spikes) in enumerate(spike_ring) if k - 1 != pos for j in spikes
              for s in c.colptr[j]:(c.colptr[j+1]-1)]
    return [queued; listed]
end

# After a run every delay in steps is that of the delay in ms beside it.
broken_delay_tables(::SpikingSynapseParameter) = String[]
broken_delay_tables(param::PSM.SpikingSynapseDelayParameter) = broken_delay_tables(param.delaytime, param.delaysteps, param.dt[1])
broken_delay_tables(param::PSM.SpikingSynapseReceptorParameter) = broken_delay_tables(param.delaytime, param.dsteps, param.dt)
broken_delay_tables(times, steps, dt) = isnan(dt) || steps == PSM._delay_in_steps.(times, dt) ? String[] : ["delays in steps"]

# Names of the invariants of the storage that do not hold.
function broken_invariants(c)
    out = String[]
    J = presynaptic_neurons(c)
    all(j -> issorted(view(c.I, c.colptr[j]:(c.colptr[j+1]-1))), 1:(length(c.colptr)-1)) || push!(out, "columns not sorted")
    diff(c.rowptr) == in_degrees(c) || push!(out, "rowptr")
    if PSM.has_transpose(c)
        c.J == J || push!(out, "J")
        # the synapses of every row, by ascending presynaptic neuron
        rows = [c.index[c.rowptr[i]:(c.rowptr[i+1]-1)] for i in 1:length(c.fireI)]
        all(i -> all(==(i), c.I[rows[i]]) && issorted(J[rows[i]]), eachindex(rows)) || push!(out, "index")
        sort(c.index) == 1:length(c.I) || push!(out, "index is not a permutation")
    end
    append!(out, broken_delay_tables(c.param))
    return out
end

# Network `net` with synapses built anew from the connectivity of those of `source`. `state`: with the state of the rules and the delays too.
function with_fresh_synapses(net, source; state = false)
    for (k, c) in enumerate(source.C)
        c isa SpikingSynapse || continue
        pre, post = (net.P[findfirst(p -> p.id == c.targets[side], source.P)] for side in (:pre, :post))
        net.C[k] = c.param isa PSM.SpikingSynapseReceptorParameter ? fresh_receptor_synapse(c, pre, post) : fresh_synapse(c, pre, post)
        if state
            net.C[k].LTPVars, net.C[k].STPVars, net.C[k].param = deepcopy((c.LTPVars, c.STPVars, c.param))
            net.C[k].ρ = copy(c.ρ)
        end
    end
    return net
end

function fresh_synapse(c, pre, post)
    delayed = c.param isa PSM.SpikingSynapseDelayParameter
    fresh = SpikingSynapse(pre, post, c.targets[:sym]; conn = matrix(c), delay_dist = delayed ? ShuffleDirac(1.0f0) : nothing,
                           LTPParam = c.LTPParam, STPParam = c.STPParam, name = c.name)
    delayed && (fresh.param.delaytime = copy(c.param.delaytime))
    return fresh
end
fresh_receptor_synapse(c, pre, post) = SpikingSynapse(pre, post; i = c.I, j = presynaptic_neurons(c), w = c.W, receptor = Int.(c.param.receptor),
    delaytime = isempty(c.param.delaytime) ? nothing : c.param.delaytime, name = c.name)

shuffle_all!(net; seed = 7) = (foreach(c -> shuffle_targets!(c; rng = Xoshiro(seed)), net.C); net)

# Recurrent population with a multi-receptor synapse that has repeated pairs and autapses.
function receptor_net(delay; N = 300, n = 6000, wide = false)
    Random.seed!(4)
    weights = wide ? 30 .* randn(n) .* 10.0 .^ rand(-2:0, n) : 60 .+ 120 .* randn(n)
    E = GLIF(; N, name = "E", param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0]))
    steps = delay === :none ? nothing : delay === :het ? rand(0:17, n) : fill(delay, n)
    EE = SpikingSynapse(E, E; i = rand(1:N, n), j = rand(1:N, n), w = weights, receptor = rand(1:3, n),
                        delaytime = steps === nothing ? nothing : steps .* PDT, name = "EE")
    monitor!(E, :fire; monitor_rate = 500Hz, monitor_time = 200ms)
    return network([E], [EE], [Stimulus(PoissonLayer(20Hz, N = 500), E, :r1; conn = (p = 0.1, μ = 300.0))])
end

# One step by hand: the presynaptic neurons `spikes` fire. Returns what arrives at the target variable.
function step_by_hand!(c, pre, spikes, dt)
    fill!(pre.fire, false)
    pre.fire[spikes] .= true
    PSM._publish_spikes!(pre)
    fill!(c.g, 0)
    PSM.forward!(c, c.param, dt, Time())
    return copy(c.g)
end

# ---- storage --------------------------------------------------------------------------------------------------------------------

@testset "what a synapse keeps and the invariants of the storage, delay $delay" for delay in SHUFFLE_DELAYS
    single = ei_network(; delay, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent())
    single.C[1].W .= rand(Float32, length(single.C[1].W))                    # distinct weights
    single.C[1].ρ .= rand(Float32, length(single.C[1].W))
    for c in (single.C..., receptor_net(delay).C...)
        before, kept, degrees, colptr = deepcopy(c), kept_values(c), in_degrees(c), copy(c.colptr)
        @test shuffle_targets!(c; rng = Xoshiro(3)) === c
        @test broken_invariants(c) == String[]
        @test (kept_values(c), in_degrees(c), c.colptr) == (kept, degrees, colptr)
        @test count(!=(0), c.I .- before.I) > length(c.I) ÷ 2                # the targets have moved

        # the efficacy stays with the weight, and the same generator gives the same targets
        isempty(c.ρ) || @test sort(collect(zip(c.W, c.ρ))) == sort(collect(zip(before.W, before.ρ)))
        shuffle_targets!(before; rng = Xoshiro(3))
        @test (before.I, before.W) == (c.I, c.W)
    end
end

@testset "random stream" begin
    c = ei_network().C[1]
    Random.seed!(11)
    a = shuffle_targets!(deepcopy(c)).I
    @test a == shuffle_targets!(deepcopy(c); rng = Xoshiro(11)).I
    state = copy(Random.default_rng())
    shuffle_targets!(c; rng = Xoshiro(1))
    @test state == Random.default_rng()                                       # a generator of the caller: the stream of the task does not move
end

@testset "the transposed arrays are built only if they are needed" begin
    c = ei_network().C[1]
    shuffle_targets!(c)
    @test isempty(c.J) && isempty(c.index)
    PSM.ensure_transpose!(c)
    shuffle_targets!(c)
    @test PSM.has_transpose(c) && broken_invariants(c) == String[]
end

@testset "a synapse that does not name its populations is taken as joining two" begin
    E = IF(N = 40)
    for missing_name in (:pre, :post)
        c = SpikingSynapse(E, E, :ge; conn = (p = 0.5, μ = 1.0))
        delete!(c.targets, missing_name)
        shuffle_targets!(c; rng = Xoshiro(1))
        @test broken_invariants(c) == String[] && any(((i, j),) -> i == j, pairs_of(c))
    end
end

@testset "synapses without entries, or with one" begin
    E, F = IF(N = 5), IF(N = 7)
    for entries in (0, 1)
        W = PSM.sparse(fill(2, entries), fill(3, entries), ones(Float32, entries), 7, 5)
        c = SpikingSynapse(E, F, :ge; conn = W, delay_dist = ShuffleDirac(1.0f0), LTPParam = STDPGerstner())
        shuffle_targets!(c)
        @test length(c.I) == entries && broken_invariants(c) == String[]
    end
end

# ---- runs after the shuffle -----------------------------------------------------------------------------------------------------

const SHUFFLED_RULES = [
    [(; ltp = rule()) for rule in (STDPGerstner, STDPConfavreux2025, STDPMexicanHat, STDPTriplet, STDPWeightDependent, STDPSymmetric, STDPAntiSymmetric,
                                   vSTDPParameter, vSTDPDenseParameter)];
    # a threshold that the potentials cross: the potentiation is deferred to the next presynaptic spike, and is pending at the shuffle
    (; ltp = vSTDPParameter(θ_LTP = -56mV));
    [(; ltpI = rule()) for rule in (iSTDPRate, iSTDPPotential)];
    [(; stp = rule) for rule in (MarkramSTPParameterEvent(), MarkramSTPParameterTimestep(),
                                 MarkramSTPParameterHet(τD = fill(200.0f0, 300), τF = fill(1500.0f0, 300), U = Float32.(range(0.1, 0.7; length = 300))))];
]

# Runs of a shuffled network and of one built with the same connectivity, before (`first_run = 0`) or after some activity.
function test_equals_fresh(build; plastic, first_run = 0.0f0, kwargs...)
    A, clock = build(), Time()
    first_run > 0 && run_serial!(A; chunks = [first_run], plastic, time = clock)

    # what is known before the shuffle: the current weights, with the updates that a rule has deferred, and the synapses in flight
    weights, flying = map(kept_values, A.C), map(in_flight, A.C)
    rule = A.C[1].LTPParam
    deferring = first_run > 0 && rule isa vSTDPParameter && rule.θ_LTP == -56
    deferring && @test count(PSM.plasticity_value(A.C[1], :W) .!= A.C[1].W) > 100
    shuffle_all!(A)
    @test map(kept_values, A.C) == weights && map(in_flight, A.C) == flying
    @test all(c -> c.W == PSM.plasticity_value(c, :W), A.C)                    # nothing is left deferred on the old targets
    @test all(c -> broken_invariants(c) == String[], A.C)

    # the other network has the same past, without a shuffle, and then the synapses made by the constructor
    B, clock_B = build(), Time()
    first_run > 0 && run_serial!(B; chunks = [first_run], plastic, time = clock_B)
    with_fresh_synapses(B, A; state = first_run > 0)

    before = [copy(PSM.plasticity_value(c, :W)) for c in A.C]
    for (net, time) in ((A, clock), (B, clock_B))
        Random.seed!(5)
        run_serial!(net; chunks = [80.0f0], plastic, time)
    end
    @test !isempty(fire_events(A.P[1])[1])
    @test serial_differences(A, B) == String[]
    return A, before
end

@testset "a run equals that of a synapse built with the same connectivity: $(rule), delay $delay" for rule in SHUFFLED_RULES, delay in SHUFFLE_DELAYS
    for first_run in (0.0f0, 40.0f0)
        A, before = test_equals_fresh(() -> ei_network(; delay, rule...); plastic = true, first_run)
        haskey(rule, :stp) ? (@test any(!=(1), A.C[1].ρ)) : @test any(k -> before[k] != PSM.plasticity_value(A.C[k], :W), (1, 3))
    end
end

@testset "a run of a multi-receptor synapse, delay $delay" for delay in SHUFFLE_DELAYS
    test_equals_fresh(() -> receptor_net(delay); plastic = false)
    A, _ = test_equals_fresh(() -> receptor_net(delay); plastic = false, first_run = 20.0f0)
    @test delay === :none || !isempty(in_flight(A.C[1]))                       # there is something to lose
end

@testset "threaded kernels after the shuffle: $name" for (name, build) in (
    "STDP" => () -> ei_network(; ltp = STDPGerstner(), delay = :het), "no rule" => () -> ei_network(), 
    # weights of very different sizes: the sum of the inputs that arrive together shows the order in which they are added
    "receptors" => () -> receptor_net(:het; n = 40_000, wide = true),
    "receptors, common delay" => () -> receptor_net(8))

    # the tables of the chunks are made in the first run; the queues of the synapses in flight are divided by target
    function run(threaded)
        net, clock = build(), Time()
        run_part!() = run_serial!(net; chunks = [20.0f0], plastic = true, time = clock)
        serial_or_threaded(f) = threaded ? PSM.with_neurons_per_thread(f, 64) : f()
        operations = PSM.SYN_MIN_OPS[]
        try
            threaded && (PSM.SYN_MIN_OPS[] = 0)                               # threaded at every step
            serial_or_threaded(run_part!)
            threaded && name == "receptors" && @test length(net.C[1].param.pending) > 1
            shuffle_all!(net)
            serial_or_threaded(run_part!)
        finally
            PSM.SYN_MIN_OPS[] = operations
        end
        return net
    end
    A = run(false)
    @test !isempty(fire_events(A.P[1])[1])
    @test serial_differences(A, run(true)) == String[]
end

# ---- spikes in flight -----------------------------------------------------------------------------------------------------------

# Synapse from E (3 neurons) onto F (40) with two targets per neuron and weights of its own, and the steps of delay of every synapse.
function hand_driven(; delays, kwargs...)
    E, F = IF(N = 3, name = "E"), IF(N = 40, name = "F")
    W = PSM.sparse([1, 2, 3, 4, 5, 6], [1, 1, 2, 2, 3, 3], Float32[1, 2, 4, 8, 16, 32], 40, 3)
    c = SpikingSynapse(E, F, :ge; conn = W, delay_dist = ShuffleDirac(0.5f0), kwargs...)
    delays isa Number || (c.param.delaytime = Float32.(delays .* 0.125))
    return c, E
end
input_of(c, spikes; steps = nothing, at = nothing) = (g = zeros(Float32, 40);
    for j in spikes, s in c.colptr[j]:(c.colptr[j+1]-1)
        (steps === nothing || steps[s] == at) && (g[c.I[s]] += c.W[s])
    end; g)

# Input of step `n` after the shuffle for spikes of the neurons 1 and 2 in the step before it and of 2 and 3 in the first step after it.
steps_of(c) = length(c.param.delaytime) == 1 ? fill(4, 6) : round.(Int, c.param.delaytime ./ 0.125)
expected_input(c_before, c, n) = input_of(c_before, [1, 2]; steps = steps_of(c_before), at = n) .+ input_of(c, [2, 3]; steps = steps_of(c), at = n - 1)
const UNEQUAL_DELAYS = [2, 3, 4, 2, 3, 4]

@testset "in flight as spike lists: they arrive at the new targets, delays $delays, $(nameof(typeof(rule)))" for (delays, rule) in
        ((4, NoLTP()), (4, STDPGerstner()), (UNEQUAL_DELAYS, STDPGerstner()))
    c, E = hand_driven(; delays, LTPParam = rule)
    step_by_hand!(c, E, [1, 2], 0.125f0)
    @test any(!isempty, c.param.spike_ring)
    old = copy(c.I)
    shuffle_targets!(c; rng = Xoshiro(1))
    @test c.I != old
    @test all(n -> step_by_hand!(c, E, n == 1 ? [2, 3] : Int[], 0.125f0) == expected_input(c, c, n), 1:6)
end

@testset "in flight as increments: they arrive at the old targets, later spikes at the new ones" begin
    c, E = hand_driven(; delays = UNEQUAL_DELAYS)
    step_by_hand!(c, E, [1, 2], 0.125f0)
    @test any(!iszero, c.param.buffer)
    old = deepcopy(c)
    shuffle_targets!(c; rng = Xoshiro(1))
    @test c.I != old.I
    @test all(n -> step_by_hand!(c, E, n == 1 ? [2, 3] : Int[], 0.125f0) == expected_input(old, c, n), 1:6)
end

@testset "in flight in a multi-receptor synapse: they arrive at the new targets, receptor $delay" for delay in (4, :het)
    E = IF(N = 3, name = "E")
    F = GLIF(N = 40, name = "F", param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0]))
    steps = delay === :het ? [2, 3, 4, 2, 3, 4] : fill(4, 6)
    c = SpikingSynapse(E, F; i = 1:6, j = [1, 1, 2, 2, 3, 3], w = [1, 2, 4, 8, 16, 32], receptor = [1, 2, 1, 2, 1, 2], delaytime = steps .* 0.125)
    step_by_hand!(c, E, [1, 3], 0.125f0)
    @test any(!isempty, c.param.spike_ring) || any(!isempty, c.param.pending[1])
    before = copy(c.I)
    shuffle_targets!(c; rng = Xoshiro(1))
    @test c.I != before

    arrived = zeros(Float32, 2, 40)
    for n in 1:4
        expected = zeros(Float32, 2, 40)
        for j in (1, 3), s in c.colptr[j]:(c.colptr[j+1]-1)
            c.param.dsteps[s] == n && (expected[c.param.receptor[s], c.I[s]] += c.W[s])
        end
        g = step_by_hand!(c, E, Int[], 0.125f0)
        @test g == expected
        arrived .+= g
    end
    @test sum(arrived) == 1 + 2 + 16 + 32                                     # none is lost
end

# ---- repeated pairs, autapses, failures -----------------------------------------------------------------------------------------

has_repeats(c) = !allunique(pairs_of(c))
has_autapses(c) = any(((i, j),) -> i == j, pairs_of(c))

@testset "repeated pairs and autapses" begin
    E, F = IF(N = 40), IF(N = 40)
    for p in (0.05, 0.5, 0.9), seed in 1:5
        recurrent = SpikingSynapse(E, E, :ge; conn = (; p, μ = 1.0))
        shuffle_targets!(recurrent; rng = Xoshiro(seed))
        @test !has_repeats(recurrent) && !has_autapses(recurrent) && broken_invariants(recurrent) == String[]
        forward = SpikingSynapse(E, F, :ge; conn = (; p, μ = 1.0))
        shuffle_targets!(forward; rng = Xoshiro(seed))
        @test !has_repeats(forward) && (p < 0.5 || has_autapses(forward))      # (i, i) are neurons of two populations
    end

    # a multi-receptor synapse can have both: they stay allowed only if they were there
    G = GLIF(N = 40, param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0]))
    edges(i, j) = SpikingSynapse(G, G; i, j, w = ones(length(i)), receptor = 1)
    n = 600
    free = shuffle_targets!(edges(rand(Xoshiro(1), 1:40, n), rand(Xoshiro(2), 1:40, n)); rng = Xoshiro(1))
    @test has_repeats(free) && has_autapses(free)
    grid = [(i, j) for j in 1:40 for i in 1:40 if i != j && (i + j) % 3 == 0]
    strict = shuffle_targets!(edges(first.(grid), last.(grid)); rng = Xoshiro(1))
    @test !has_repeats(strict) && !has_autapses(strict)
end

every_field(c) = (c.I, c.J, c.index, c.rowptr, c.colptr, c.W, c.ρ, deepcopy(c.param))
unchanged(c, before) = all(PSM._same_value(x, y) for (x, y) in zip(every_field(c), before))

# The presynaptic neuron `j` ends on the neurons 1 to `j`. The degrees leave one arrangement without repeated pairs, the one there is: a random draw does not
# find it. (A full matrix has as many arrangements as its columns have orders, and some draws end on one.)
triangular(N) = PSM.sparse([Float32(i <= j) * (i + 100j) for i in 1:N, j in 1:N])

@testset "failures leave the synapse as it was" begin
    E, F = IF(N = 40), IF(N = 40)
    rigid = SpikingSynapse(E, F, :ge; conn = triangular(40), LTPParam = STDPGerstner(), delay_dist = PSM.Uniform(0.5f0, 1.5f0))
    @test length(rigid.W) == 40 * 41 ÷ 2
    before = deepcopy(every_field(rigid))
    for seed in 1:10
        @test_throws "no other targets" shuffle_targets!(rigid; rng = Xoshiro(seed))
        @test unchanged(rigid, before)
    end

    # a single-receptor synapse with a repeated pair: the rules cannot tell the two synapses apart
    c = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 1.0))
    c.I[2] = c.I[1]
    before = deepcopy(every_field(c))
    @test_throws "more than once" shuffle_targets!(c; rng = Xoshiro(1))
    @test unchanged(c, before)
end

# ---- rules of a user ------------------------------------------------------------------------------------------------------------

struct TaggedRule <: PSM.LTPParameter end
struct TaggedVariables <: PSM.LTPVariables
    tags::Vector{Float32}                                                     # one per synapse
    active::Vector{Bool}
end
PSM.plasticityvariables(::TaggedRule, Npre, Npost) = TaggedVariables(Float32[], [true])
struct UndeclaredRule <: PSM.LTPParameter end
struct UndeclaredVariables <: PSM.LTPVariables
    tags::Vector{Float32}
    active::Vector{Bool}
end
PSM.plasticityvariables(::UndeclaredRule, Npre, Npost) = UndeclaredVariables(Float32[], [true])
PSM.partition_layout(::TaggedVariables) = PartitionLayout(; roles = (; tags = PSM.PerSynapse(), active = PSM.Shared()))

@testset "state per synapse of a rule of a user" begin
    E = IF(N = 40)
    c = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 1.0), LTPParam = TaggedRule())
    c.W .= rand(Float32, length(c.W))
    append!(c.LTPVars.tags, c.W)
    order = copy(c.W)
    shuffle_targets!(c)
    @test c.LTPVars.tags == c.W != order

    # what the vector holds is not known: refused before anything changes
    c = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 1.0), LTPParam = UndeclaredRule())
    append!(c.LTPVars.tags, c.W)
    before = deepcopy(every_field(c))
    @test_throws "UndeclaredVariables.tags" shuffle_targets!(c)
    @test unchanged(c, before)
end
