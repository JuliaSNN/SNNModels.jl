#=
`gather!` of multi-receptor synapses after a run with an exchange period: the spikes of the last period, which only the partitions hold, and the
synapses waiting in the queues of the slices are put into the delay state of the whole synapse.

Inputs    networks whose multi-receptor synapses have one common delay or several, run with `exchange = :block`, gathered, and continued.
Outputs   tests: the state at the gather and the continuation, serial or in partitions by steps, equal those of one serial run bit for bit.
=#
@isdefined(test_exact) || include("helpers.jl")

# ---- networks -------------------------------------------------------------------------------------------------------------------

# Multi-receptor synapse with repeated pairs and autapses; `steps(i)`: delay in steps of a synapse onto the neuron `i`. Weights of very different sizes:
# the sum of the inputs that arrive together depends on their order.
function block_receptor_synapse(pre, post, n, steps; dt, sign = 1, targets = 1:Int(post.N), name)
    i, j = rand(targets, n), rand(1:Int(pre.N), n)
    w = sign .* 90 .* (rand(n) .- 0.2) .* 10.0 .^ rand(-2:0, n)
    return SpikingSynapse(pre, post; i, j, w, receptor = rand(1:3, n), delaytime = [steps(k) for k in i] .* dt, name)
end

function block_receptor_network(steps; dt, N = 300, targets = 1:N, edges = 9000)
    Random.seed!(1)
    E = GLIF(; N, name = "E", param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0]))
    I = IF(; N = N ÷ 4, name = "I")
    EE = block_receptor_synapse(E, E, edges, steps; dt, targets, name = "EE")
    IE = block_receptor_synapse(I, E, 2000, i -> 9; dt, sign = -1, name = "IE")
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 3.0), name = "EI", delay_dist = PSM.Distributions.Dirac(8dt))
    # strong input: both populations fire in every period, so that spikes are in flight at any step
    input = [[Stimulus(PoissonLayer(20Hz, N = 500), E, r; conn = (p = 0.1, μ = 600.0)) for r in (:r1, :r3)];
             Stimulus(PoissonLayer(40Hz, N = 500), I, :ge; conn = (p = 0.2, μ = 20.0))]
    foreach(p -> monitor!(p, :fire; monitor_rate = 500Hz, monitor_time = 200ms), (E, I))
    monitor!(E, [:v]; SAMPLE_SIZE...)
    return network([E, I], [EE, IE, EI], input)
end

const BLOCK_RECEPTORS = (
    # name, builder, period D (steps)
    "common delay, period = delay" => (dt -> block_receptor_network(i -> 8; dt), 8),
    "common delay, shorter period" => (dt -> block_receptor_network(i -> 11; dt), 4),
    "one delay per synapse" => (dt -> block_receptor_network(i -> rand(8:20); dt), 8),
    "one delay per synapse, shorter period" => (dt -> block_receptor_network(i -> rand(5:20); dt), 4),
    # the first neurons have one delay, equal to the period, the last ones no synapse: so do the slices of some partitions
    "slices with one delay, and without synapses" => (dt -> block_receptor_network(i -> i <= 150 ? 8 : rand(8:20); dt, targets = 1:200), 8),
)

# ---- state in flight ------------------------------------------------------------------------------------------------------------

# What waits in the synapse, by the number of steps until it arrives (0: the next step). For each neuron the order of its synapses counts, that of
# the synapses of different neurons does not.
function waiting(c)
    (; param, I) = c
    slot(ahead) = mod(param.pos + ahead, param.nslots) + 1
    # with a common delay the list of the step that is `back` steps before the next one arrives in `dconst - back` steps
    param.dconst >= 0 && return [copy(param.spike_ring[slot(-back)]) for back in 1:param.dconst]
    isempty(param.pending) && return [Tuple{Int,Int}[] for _ in 1:param.nslots]
    return [sort([(Int(I[s]), Int(s)) for queues in param.pending for s in queues[slot(ahead)]]; by = first) for ahead in 0:(param.nslots-1)]
end
receptor_synapses(net) = [c for c in net.C if c.param isa PSM.SpikingSynapseReceptorParameter]
delay_tables(c) = (c.param.dconst, c.param.nslots, c.param.dsteps, c.param.dt, length(c.param.spike_ring), size(c.param.acc))

block_run!(net, nparts, D, steps; dt, time, owners = nothing) =
    run_partitions!(net, nparts; chunks = [Float32(steps * dt)], dt, exchange = :block, D, time, assignment = assign(net, nparts, owners))

# ---- tests ----------------------------------------------------------------------------------------------------------------------

@testset "state at the gather and continuation: $name, dt = $dt, from $(start / 1000) s" for (name, (build, D)) in BLOCK_RECEPTORS, dt in TIME_STEPS,
                                                                                             start in (0.0, 2100e3)
    first_steps, next_steps = 160, 120
    A, clock = build(dt), Time(start; dt)
    run_serial!(A; chunks = [Float32(first_steps * dt)], dt, time = clock)
    at_gather = deepcopy(A.C)
    run_serial!(A; chunks = [Float32(next_steps * dt)], dt, time = clock)

    for (nparts, owners) in ((1, nothing), (2, nothing), (3, random_owners), (5, descending_owners), (5, nothing)), exchange in (:serial, :in_step)
        B, clock = build(dt), Time(start; dt)
        gather!(block_run!(B, nparts, D, first_steps; dt, time = clock, owners))

        for (serial, gathered) in zip(receptor_synapses((; C = at_gather)), receptor_synapses(B))
            @test sum(length, waiting(gathered)) > 0                          # spikes are in flight
            @test (nparts, waiting(gathered)) == (nparts, waiting(serial))
            @test isequal(delay_tables(gathered), delay_tables(serial)) && all(iszero, gathered.param.acc)
        end

        duration = Float32(next_steps * dt)
        exchange === :serial ? run_serial!(B; chunks = [duration], dt, time = clock) :
            gather!(run_partitions!(B, 2; chunks = [duration], dt, time = clock, assignment = assign(B, 2, random_owners)))
        @test (nparts, exchange, serial_differences(A, B)) == (nparts, exchange, String[])
    end
    @test length(fire_events(A.P[1])[1]) > 300
end

@testset "gathered twice, run on, gathered again" begin
    build(dt = PDT) = block_receptor_network(i -> rand(8:20); dt)
    A, clock = build(), Time()
    run_serial!(A; chunks = [Float32(160PDT)], time = clock)
    B, clock = build(), Time()
    pm = block_run!(B, 3, 8, 80; dt = PDT, time = clock)
    gather!(pm)
    sim!(pm, Float32(80PDT); workers = available_workers(3), pin = false)
    gather!(pm)
    gather!(pm)                                                               # the queues are made again, not added to
    @test waiting(A.C[1]) == waiting(B.C[1]) && serial_differences(A, B) == String[]
end

@testset "one period, and a run shorter than the delays" begin
    for steps in (8, 16), delay in (i -> 20, i -> rand(18:20))
        build() = (net = block_receptor_network(delay; dt = PDT); net.P[1].v .= -40; net)
        A, B = run_serial!(build(); chunks = [Float32(steps * PDT)]), build()
        gather!(block_run!(B, 2, 8, steps; dt = PDT, time = Time()))
        @test sum(length, waiting(B.C[1])) > 0 && waiting(A.C[1]) == waiting(B.C[1])
    end
end

@testset "synapses without delays, and without entries" begin
    # without delays there is no exchange period
    no_delay = block_receptor_network(i -> 0; dt = PDT)
    @test_throws "zero delay" partition(no_delay..., 2; dt = PDT, exchange = :block)

    build() = (net = block_receptor_network(i -> 8; dt = PDT);
               push!(net.C, SpikingSynapse(net.P[1], net.P[1]; i = Int[], j = Int[], w = Float32[], receptor = Int[], name = "empty")); net)
    A, B, clock = run_serial!(build(); chunks = [Float32(160PDT)]), build(), Time()
    gather!(block_run!(B, 3, 8, 80; dt = PDT, time = clock))
    run_serial!(B; chunks = [Float32(80PDT)], time = clock)
    @test serial_differences(A, B) == String[]
end

@testset "spikes in flight: refused with an exchange period, as in a single-receptor synapse, delay $delay" for delay in (i -> 8, i -> rand(8:20))
    B, clock = block_receptor_network(delay; dt = PDT), Time()
    gather!(block_run!(B, 2, 8, 80; dt = PDT, time = clock))
    filter!(c -> c.param isa PSM.SpikingSynapseReceptorParameter, B.C)
    @test_throws "in flight" partition(B..., 2; dt = PDT, exchange = :block, time = clock)
    @test partition(B..., 2; dt = PDT, exchange = :in_step, time = clock) isa PSM.PartitionedModel
end
