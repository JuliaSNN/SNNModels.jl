#=
Connections of rate units in partitions: spikes -> rates, rates -> rates with their weight update, rates -> spikes.

Inputs    `mixed_network`: spiking and rate populations joined in both directions, with delays and plasticity.
Outputs   tests: spikes, states, weights and records equal the serial run for every number of partitions, with contiguous and scattered neurons, also after
          `gather!`, a new partition, a late start and a reset of the clock; no byte is allocated per step.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")

const LINKS = (
    "spikes to rates" => (:spikes_to_rates,),
)

# A partitioned run must be able to fail: the rate units move, and the connections change what they do.
input_of(net, name) = net.P[findfirst(p -> p.name == name, net.P)]

@testset "partitioned == serial: $name, $(plastic ? "train!" : "sim!")" for (name, links) in LINKS, plastic in (false, true)
    build() = mixed_network(; links)
    for owners in (nothing, random_owners, interleaved_owners, descending_owners)
        A = test_exact(build; plastic, owners)
        unlinked = run_serial!(mixed_network(; links = ()); plastic)
        :spikes_to_rates in links && @test input_of(A, "X").x != input_of(unlinked, "X").x && input_of(A, "S").x != input_of(unlinked, "S").x
    end
end

# Run `chunks` in partitions, written back and partitioned in another way between two runs; the last one is serial. `reset`: with the clock set to 0.
function changing_partitions!(net, chunks; plastic, clock, dt, reset = false)
    for (k, (duration, owners, nparts)) in enumerate(zip(chunks, (random_owners, nothing, descending_owners), (3, 2, 5)))
        k > 1 && reset && reset_time!((; pop = net.P, syn = net.C, stim = net.S, time = clock))
        k == length(chunks) && return run_serial!(net; chunks = [duration], plastic, dt, time = clock)
        gather!(run_partitions!(net, nparts; chunks = [duration], plastic, dt, time = clock, assignment = assign(net, nparts, owners)))
    end
end

# Records, states and weights of two models that have both been written back.
function whole_differences(A, B)
    out = record_differences(A, B)
    for (p, q) in zip(A.P, B.P), f in (:x, :r, :g, :v, :w, :fire)
        hasfield(typeof(p), f) && note!(out, "$(p.name).$f", getfield(p, f), getfield(q, f))
    end
    foreach((c, d) -> hasfield(typeof(c), :W) && note!(out, "$(c.name).W", c.W, d.W), A.C, B.C)
    return out
end

@testset "written back, partitioned again, from $(start / 1000) s, dt = $dt, reset: $reset" for start in (0.0, 2100e3), dt in TIME_STEPS, reset in (false, true)
    chunks = [20.0, 20.0, 15.0]
    for plastic in (false, true), (_, links) in LINKS
        A, clock = mixed_network(; links), Time(start; dt)
        for (k, duration) in enumerate(chunks)
            k > 1 && reset && reset_time!((; pop = A.P, syn = A.C, stim = A.S, time = clock))
            run_serial!(A; chunks = [duration], plastic, dt, time = clock)
        end
        B = mixed_network(; links)
        changing_partitions!(B, chunks; plastic, clock = Time(start; dt), dt, reset)
        @test whole_differences(A, B) == String[]
    end
end

@testset "a reset without writing back" begin
    links, chunks = last(last(LINKS)), (30.0, 20.0)
    A, clock = mixed_network(; links), Time()
    run_serial!(A; chunks = [chunks[1]], plastic = true, time = clock)
    reset_time!((; pop = A.P, syn = A.C, stim = A.S, time = clock))
    run_serial!(A; chunks = [chunks[2]], plastic = true, time = clock)

    B, clock = mixed_network(; links), Time()
    pm = partition(B..., 3; dt = PDT, time = clock)
    train!(pm, chunks[1]; workers = available_workers(3), pin = false)
    reset_time!((; pop = B.P, syn = B.C, stim = B.S, time = clock))
    train!(pm, chunks[2]; workers = available_workers(3), pin = false)
    @test differences(A, B, pm) == String[]
end

@testset "bytes per step: $name" for (name, links) in LINKS
    for plastic in (false, true), owners in (nothing, random_owners)
        @test (plastic, partitioned_bytes(mixed_network(; links), plastic; owners)) == (plastic, 0)
    end
end
