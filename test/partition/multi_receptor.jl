#=
Multi-receptor synapses in partitions: one connection whose synapses end on several receptors of a neuron, each with its own delay.

Inputs    recurrent networks with a multi-receptor synapse without delays, with one common delay and with one delay per synapse.
Outputs   tests: the partitioned run equals the serial run bit for bit, also with spikes in flight at the start, after `gather!`, and in partitions whose
          synapses have one delay, or that have none.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")

const RECEPTOR_COUNT = 4
receptor_population(N, name) = GLIF(; N, name, param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0, 3.0]))

# Random edges with repeated pairs and autapses; `delay`: `:none`, a number of steps, or `:het`.
function receptor_synapse(pre, post, n; delay, dt, μ = 60.0, targets = 1:Int(post.N), name)
    i, j = rand(targets, n), rand(1:Int(pre.N), n)
    steps = delay === :none ? nothing : delay === :het ? rand(0:17, n) : fill(delay, n)
    return SpikingSynapse(pre, post; i, j, w = μ .+ 2μ .* randn(n), receptor = rand(1:RECEPTOR_COUNT, n),
                          delaytime = steps === nothing ? nothing : steps .* dt, name)
end

function receptor_network(; delay = :het, seed = 1, N = 300, dt = PDT, edges = nothing)
    Random.seed!(seed)
    E, I = receptor_population(N, "E"), IF(; N = N ÷ 4, name = "I")
    EE = edges === nothing ? receptor_synapse(E, E, 6000; delay, dt, name = "EE") : edges(E)
    IE = receptor_synapse(I, E, 2000; delay, dt, μ = -30.0, name = "IE")
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 3.0), name = "EI", LTPParam = STDPGerstner(), delay_keywords(delay)...)
    input = [Stimulus(PoissonLayer(20Hz, N = 500), E, r; conn = (p = 0.1, μ = 200.0)) for r in (:r1, :r3)]
    foreach(p -> monitor!(p, :fire; monitor_rate = 500Hz, monitor_time = 200ms), (E, I))
    monitor!(E, [:v]; SAMPLE_SIZE...)
    monitor!(E, [:I], :synvars; SAMPLE_SIZE...)
    return network([E, I], [EE, IE, EI], input)
end

const RECEPTOR_DELAYS = (:none, 8, :het)
control(; kwargs...) = (net = receptor_network(; kwargs...); fill!(net.C[1].W, 0); net)

@testset "partitioned == serial, delay $delay" for delay in RECEPTOR_DELAYS, plastic in (false, true)
    for owners in (nothing, random_owners, interleaved_owners, descending_owners)
        A = test_exact(() -> receptor_network(; delay); owners, plastic)
        @test fire_events(A.P[1]) != fire_events(run_serial!(control(; delay); plastic).P[1])       # the synapse matters
    end
end

@testset "partitioned == serial with an exchange period" begin
    build(delay) = () -> begin
        net = receptor_network(; delay = 8, edges = E -> begin
            n = 6000
            steps = delay === :het ? rand(8:20, n) : fill(delay, n)
            SpikingSynapse(E, E; i = rand(1:300, n), j = rand(1:300, n), w = 60 .+ 120 .* randn(n), receptor = rand(1:RECEPTOR_COUNT, n),
                           delaytime = steps .* PDT, name = "EE")
        end)
        net
    end
    for delay in (8, 11, :het), owners in (nothing, random_owners)
        A = run_serial!(build(delay)(); chunks = [36.0f0, 60.0f0])
        for nparts in (2, 3)
            B = build(delay)()
            @test min_delay_steps(B.C, PDT) == 8
            pm = run_partitions!(B, nparts; chunks = [36.0f0, 60.0f0], exchange = :block, assignment = assign(B, nparts, owners))
            @test pm.D == 8 && differences(A, B, pm) == String[]
        end
    end
    # a synapse without delays
    @test_throws "zero delay" partition(receptor_network(; delay = :none)..., 2; dt = PDT, exchange = :block)
end

@testset "partitions with one delay, and without synapses" begin
    # The delays depend on the target: several ones in the whole, one in some partitions, no synapse in the last neurons.
    uneven(E) = begin
        n = 6000
        i = rand(1:190, n)
        SpikingSynapse(E, E; i, j = rand(1:300, n), w = 60 .+ 120 .* randn(n), receptor = rand(1:RECEPTOR_COUNT, n),
                       delaytime = [k <= 100 ? 5 : rand(1:12) for k in i] .* PDT, name = "EE")
    end
    build() = receptor_network(; edges = uneven)
    slices = partition(build()..., 3; dt = PDT).parts
    @test isempty(slices[3].C[1].W) && !isempty(slices[1].C[1].W)
    test_exact(build)

    # the queues of the partition without synapses turn with the others: the state written back is that of the serial run
    A, B = run_serial!(build(); chunks = [21.3f0, 20.0f0]), build()
    clock = Time()
    gather!(run_partitions!(B, 3; chunks = [21.3f0], time = clock, assignment = assign(B, 3, descending_owners)))
    run_serial!(B; chunks = [20.0f0], time = clock)
    @test record_differences(A, B) == String[] && A.P[1].v == B.P[1].v
end

# Queue of every neuron and arrival step: the order of the synapses of different neurons in a queue has no effect.
in_flight(c) = [[(Int(c.I[s]), Int(s)) for queues in c.param.pending for s in queues[slot]] for slot in 1:c.param.nslots if !isempty(c.param.pending)]
by_neuron(slots) = [sort(slot; by = first) for slot in slots]

@testset "spikes in flight, from $(start / 1000) s, dt = $dt, delay $delay, reset: $reset" for start in (0.0, 2100e3), dt in TIME_STEPS, delay in RECEPTOR_DELAYS,
                                                                                               reset in (false, true)
    durations = (20.0, 20.0, 15.0)
    restart!(net, clock) = reset && reset_time!((; pop = net.P, syn = net.C, stim = net.S, time = clock))
    A, clock = receptor_network(; delay, dt), Time(start; dt)
    middle = nothing
    for (k, duration) in enumerate(durations)
        k > 1 && restart!(A, clock)
        k == 3 && (middle = deepcopy(A.C[1]))
        run_serial!(A; chunks = [duration], dt, plastic = true, time = clock)
    end

    B, clock = receptor_network(; delay, dt), Time(start; dt)
    for (k, (duration, nparts, owners)) in enumerate(zip(durations, (3, 2), (random_owners, nothing)))
        k > 1 && restart!(B, clock)
        before = deepcopy(B.C[1].param)
        pm = run_partitions!(B, nparts; chunks = [duration], dt, plastic = true, time = clock, assignment = assign(B, nparts, owners))
        @test PSM._same_value(before, B.C[1].param)                              # a run does not modify the original synapse
        gather!(pm)
    end
    c, p = B.C[1], middle.param
    @test (c.param.pos, c.param.nslots, c.param.dconst, c.param.dsteps, c.param.spike_ring) == (p.pos, p.nslots, p.dconst, p.dsteps, p.spike_ring)
    @test by_neuron(in_flight(c)) == by_neuron(in_flight(middle)) && (delay !== :het || any(!isempty, in_flight(c)))
    restart!(B, clock)
    run_serial!(B; chunks = [durations[3]], dt, plastic = true, time = clock)
    @test record_differences(A, B) == String[] && A.P[1].v == B.P[1].v && A.C[3].W == B.C[3].W
end

@testset "a model that has run on several threads" begin
    # the queues are then divided into chunks of neurons
    build() = receptor_network(; N = 600)
    A = run_serial!(build(); chunks = [20.0f0, 20.0f0])
    B, clock = build(), Time()
    PSM.with_neurons_per_thread(() -> run_serial!(B; chunks = [20.0f0], time = clock), 64)
    @test length(B.C[1].param.pending) > 1
    pm = run_partitions!(B, 3; chunks = [20.0f0], time = clock)
    @test differences(A, B, pm) == String[]
end

@testset "a normalisation of a multi-receptor synapse" begin
    build() = begin
        net = receptor_network()
        net.C[1].W .= abs.(net.C[1].W)
        push!(net.C, SynapseNormalization([net.C[1]]; param = MultiplicativeNorm(τ = 10ms)))
        net
    end
    test_exact(build; plastic = true, owners = random_owners, counts = (2, 3))
end

@testset "refused" begin
    net = receptor_network()
    EE, param = net.C[1], RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0)
    @test_throws ArgumentError MetaPlasticity(param, EE)
    # a rule built without its constructor
    push!(net.C, PSM.Turnover(; param, synapse = EE, targets = Dict(:synapses => [EE.id], :post => EE.targets[:post]), ST = typeof(EE)))
    @test_throws "multi-receptor synapse EE, which cannot be rewired" partition(net..., 2; dt = PDT)

    net, clock = receptor_network(; delay = 8), Time()
    run_serial!(net; chunks = [20.0f0], time = clock)
    @test_throws "in flight" partition(net..., 2; dt = PDT, exchange = :block, time = clock)

    net = receptor_network()
    net.C[1].g = copy(net.C[1].g)
    @test_throws "synapse EE: the field `g` is not the receptor matrix" partition(net..., 2; dt = PDT)
end

@testset "bytes per step, delay $delay" for delay in RECEPTOR_DELAYS
    for plastic in (false, true), owners in (nothing, random_owners)
        @test (plastic, partitioned_bytes(receptor_network(; delay), plastic; owners)) == (plastic, 0)
    end
end
