#=
`gather!` of a run with an exchange period: the spikes of the last period, which only the partitions hold, are put into the delay state of the synapses.

Inputs    networks with one delay for all synapses (ring of spike lists), with one per synapse (buffer of increments, or spike lists if the weights may change) and with a stored efficacy, run
          with `exchange = :block`, gathered, and continued serially or in other partitions.
Outputs   tests: the continuation equals one serial run bit for bit; what is refused.
=#
@isdefined(test_exact) || include("helpers.jl")

# Weights of very different sizes onto neurons that fire at nearly every step: the sum of the increments that arrive in a step depends on their order.
function wide_weights!(net; decades = -2:4, shift = 0.5f0)
    for c in net.C
        c isa SpikingSynapse && (c.W .= (rand(Float32, length(c.W)) .- shift) .* 10.0f0 .^ rand(decades, length(c.W)))
    end
    return net
end

const BLOCK_NETWORKS = (
    # name, builder, period D (steps; :smallest is the smallest delay)
    "common delay, period = delay" => (() -> ei_network(; delay = 8), :smallest),
    "common delay, shorter period" => (() -> ei_network(; delay = 8), 4),
    "one delay per synapse" => (() -> ei_network(; delay = :het), 4),
    "one delay per synapse, increments of very different sizes" => (() -> wide_weights!(ei_network(; delay = :het, μ_layer = 20.0)), 4),
    # spike lists and queues instead of the buffer: the path of a synapse under a normalisation
    "one delay per synapse, weights that may change" => (() -> (net = ei_network(; delay = :het); foreach(PSM.expect_weight_changes!, net.C); net), 4),
    "short-term rule, common delay" => (() -> ei_network(; delay = 8, stp = MarkramSTPParameterEvent()), 4),
    "stored efficacy, common delay" => (() -> (net = ei_network(; delay = 8); PSM.materialize_efficacy!(net.C[1]) .= rand(Float32, length(net.C[1].W)); net), 4),
)

# The delay buffers and the rings of spike lists of two serial networks, read from their current slot: the slot of the gathered model is another one.
function delay_differences(A, B)
    out = String[]
    for (a, b) in zip(A.C, B.C)
        (a isa SpikingSynapse && a.param isa PSM.SpikingSynapseDelayParameter) || continue
        pa, pb = a.param, b.param
        size(pa.buffer) == size(pb.buffer) && length(pa.spike_ring) == length(pb.spike_ring) || (push!(out, "$(a.name) sizes"); continue)
        for ahead in 0:(size(pa.buffer, 2)-1)
            cols = (mod(pa.pos[1] + ahead, size(pa.buffer, 2)) + 1, mod(pb.pos[1] + ahead, size(pb.buffer, 2)) + 1)
            size(pa.buffer, 1) == 0 || same(pa.buffer[:, cols[1]], pb.buffer[:, cols[2]]) || push!(out, "$(a.name) buffer +$ahead")
        end
        for ahead in 0:(length(pa.spike_ring)-1)
            lists = (pa.spike_ring[mod(pa.pos[1] + ahead, length(pa.spike_ring))+1], pb.spike_ring[mod(pb.pos[1] + ahead, length(pb.spike_ring))+1])
            lists[1] == lists[2] || push!(out, "$(a.name) ring +$ahead")
        end
    end
    return out
end
block_differences(A, B) = vcat(serial_differences(A, B), delay_differences(A, B))

# All partitions with the period, then `gather!`, then the rest of the run in the serial loop.
function block_then_serial(build, D, nparts, owners, durations; dt, start)
    B, clock = build(), Time(start; dt)
    D === :smallest && (D = PSM.min_delay_steps(B.C, dt))
    pm = partition(B.P, B.C, B.S, nparts; dt, exchange = :block, D, time = clock, assignment = assign(B, nparts, owners))
    sim!(pm, first(durations); workers = available_workers(nparts), pin = false)
    gather!(pm)
    foreach(duration -> run_serial!(B; chunks = [duration], dt, time = clock), durations[2:end])
    return B, pm
end

@testset "serial continuation after a block run: $name, dt = $dt, from $(start / 1000) s" for (name, (build, D)) in BLOCK_NETWORKS,
    dt in TIME_STEPS, start in (0.0, 0.03, 2100e3)

    durations = Float32.([280, 240] .* dt)        # 280 steps are a multiple of every period used
    A = run_serial!(build(); chunks = durations, dt, time = Time(start; dt))
    for (nparts, owners) in ((2, nothing), (3, random_owners), (8, nothing))
        B, _ = block_then_serial(build, D, nparts, owners, durations; dt, start)
        @test (nparts, block_differences(A, B)) == (nparts, String[])
    end
end

# Right after `gather!` the delay state is that of the serial run at the same step.
@testset "state at the gather: $name, dt = $dt" for (name, (build, D)) in BLOCK_NETWORKS, dt in TIME_STEPS
    duration = Float32(280 * dt)
    A = run_serial!(build(); chunks = [duration], dt)
    for (nparts, owners) in ((2, nothing), (3, random_owners))
        B, _ = block_then_serial(build, D, nparts, owners, [duration]; dt, start = 0.0)
        @test (nparts, block_differences(A, B)) == (nparts, String[])
    end
end

# Dense connections with delays of 4 to 12 steps: every cell of the buffer receives many increments of the last period, of very different sizes, so the
# order in which they are added shows in the last bits.
function dense_network(; N = 96)
    Random.seed!(3)
    E = IF(; N, name = "E")
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.9, μ = 1.0), name = "EE", delay_keywords(:het)...)
    input = [Stimulus(PoissonLayer(40Hz, N = 500), E, :ge; conn = (p = 0.2, μ = 30.0))]
    monitor!(E, :fire; RATE_SIZE...)
    return wide_weights!(network([E], [EE], input); decades = -2:1, shift = 0.3f0)
end

@testset "increments added in the order of the serial run, dt = $dt" for dt in TIME_STEPS
    durations = Float32.([100, 60] .* dt)         # the network is active in the last steps of the first run
    A = run_serial!(dense_network(); chunks = durations, dt)
    @test count(!iszero, A.P[1].records[:fire][:neurons_buf]) > 500                # the neurons fire a few at every step
    at_gather = run_serial!(dense_network(); chunks = durations[1:1], dt)
    for (nparts, owners) in ((2, nothing), (3, nothing), (3, descending_owners))
        B, _ = block_then_serial(dense_network, 4, nparts, owners, durations; dt, start = 0.0)
        @test (nparts, block_differences(A, B)) == (nparts, String[])
        B, _ = block_then_serial(dense_network, 4, nparts, owners, durations[1:1]; dt, start = 0.0)
        @test (nparts, block_differences(at_gather, B)) == (nparts, String[])
    end
end

@testset "partitioned again by steps after a block run, and gathered twice" begin
    build() = ei_network(; delay = :het)
    A = run_serial!(build(); chunks = [24.0f0, 24.0f0])
    B, clock = build(), Time()
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, exchange = :block, D = 4, time = clock)
    sim!(pm, 24.0f0; workers = available_workers(3), pin = false)
    gather!(pm)
    gather!(pm)                                           # the original model is rebuilt, not added to
    again = run_partitions!(B, 2; chunks = [24.0f0], time = clock, assignment = assign(B, 2, random_owners))
    gather!(again)
    @test serial_differences(A, B) == String[]
end

@testset "what stays refused" begin
    B, clock = ei_network(; delay = 8), Time()
    pm = partition(B.P, B.C, B.S, 2; dt = PDT, exchange = :block, time = clock)
    sim!(pm, 24.0f0; workers = available_workers(2), pin = false)
    gather!(pm)
    @test_throws "in flight" partition(B.P, B.C, B.S, 2; dt = PDT, exchange = :block, time = clock)

    E = GLIF(; N = 100, name = "E", param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0]))
    n = 1000
    EE = SpikingSynapse(E, E; i = rand(1:100, n), j = rand(1:100, n), w = fill(50.0, n), receptor = rand(1:2, n), delaytime = fill(8 * PDT, n), name = "EE")
    pm = partition([E], [EE], AbstractStimulus[], 2; dt = PDT, exchange = :block)
    @test_throws "multi-receptor" gather!(pm)
end

# The weight at arrival is delivered, so the exchange period does not show although the weights change while spikes are in flight.
@testset "normalisation of a synapse without rule, one delay per synapse" begin
    meta = EE -> [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 2.0f0))]
    build() = begin
        net = ei_network(; delay = :het, meta)
        net.C[1].W .*= rand(Float32, length(net.C[1].W))           # not yet normalised: the first event changes all weights
        net
    end
    A = test_exact(build; plastic = true, exchange = :block, counts = (2, 5), chunks = [90.0f0], split = [36.0f0, 60.0f0])     # periods of 6 steps
    @test A.C[1].W != build().C[1].W
end

@testset "a run with plasticity is gathered and continued" begin
    # WAITS FOR PHASE 4 (`exchange = :block` with a rule and one delay per pair, refused until then): `delay = :het`
    B, clock = ei_network(; delay = 8, ltp = STDPGerstner()), Time()
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, exchange = :block, D = 4, time = clock)
    train!(pm, 24.0f0; workers = available_workers(3), pin = false)
    gather!(pm)
    run_serial!(B; chunks = [12.0f0], plastic = true, time = clock)
    @test all(isfinite, B.C[1].W) && get_time(clock) ≈ 36
end
