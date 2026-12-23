#=
No allocation per step, with and without a transmission delay, for every rule, in the steps of `train!` and `sim!`. In threaded steps a block of
arguments is allocated for every fork, with and without delay: a delay must add nothing to it.

The spike lists of the ring grow until each has held the largest number of spikes of a step: their memory is reserved first.
=#
@isdefined(reference_run) || include("reference.jl")

function run_steps!(c, pre, post, clock, dt, n, plastic)
    for k in 1:n
        column = mod1(k, size(pre, 2))
        copyto!(c.fireJ, 1, pre, (column - 1) * NPRE + 1, NPRE)
        copyto!(c.fireI, 1, post, (column - 1) * size(post, 1) + 1, size(post, 1))
        update_time!(clock, 0.1f0)
        ASM.prepare_spikes!(c)
        plastic && update_traces!(c, c.param, dt, clock)
        ASM.forward!(c, c.param, dt, clock)
        plastic && plasticity!(c, c.param, dt, clock)
        ASM.release_spikes!(c)
    end
    return nothing
end

# Memory for a spike of every neuron in every step: the lists and queues otherwise grow until each has held its largest number of spikes.
function reserve_spikes_in_flight!(param)
    foreach(list -> sizehint!(list, NPRE), param.spike_ring)
    foreach(list -> sizehint!(list, NPRE), param.efficacy_ring)
    for queue in param.events.queues
        resize!(queue.synapse, length(param.delaysteps))
        resize!(queue.efficacy, length(param.delaysteps))
    end
    return nothing
end

# bytes of 200 steps less those of one step, after the compilation and the first allocations of the state
function bytes_of_steps(c, plastic)
    p, clock, dt = test_protocol(0.1; npost = length(c.fireI)), Time(), eltype(c.W)(0.1)
    pre, post = Matrix{Bool}(p.pre), Matrix{Bool}(p.post)
    run_steps!(c, pre, post, clock, dt, 200, plastic)
    c.param isa ASM.SpikingSynapseDelayParameter && reserve_spikes_in_flight!(c.param)
    bytes(n) = @allocated run_steps!(c, pre, post, clock, dt, n, plastic)
    bytes(1)
    return bytes(201) - bytes(1)
end

const ALLOCATION_RULES = [
    [(name, ltp, no_short_term_rule) for (name, ltp) in LONG_TERM_RULES];
    [(name, no_rule, stp) for (name, stp) in SHORT_TERM_RULES];
    [("both kinds", LONG_TERM_RULES[1][2], SHORT_TERM_RULES[1][2]), ("no rule", no_rule, no_short_term_rule)]
]

# `:pair`: one delay per pair, from 0 to 8 steps
const CASES = [(name, ltp, stp, FT, delay) for (name, ltp, stp) in ALLOCATION_RULES, FT in (Float32, Float64), delay in (nothing, 0, 8, :pair)
               if !(delay === :pair && ltp(FT) isa vSTDPParameter)]
delays_of(delay, npost) = delay === :pair ? [mod(3i + 2j, 9) for i in 1:npost, j in 1:NPRE] : delay

@testset "bytes per step: $name, $FT, delay $delay" for (name, ltp, stp, FT, delay) in CASES
    for plastic in (true, false)
        c = make_synapse(FT, initial_weights(), delays_of(delay, NPOST), 0.1; ltp, stp)
        @test (plastic, bytes_of_steps(c, plastic)) == (plastic, 0)
    end
end

# `@allocated` counts the memory of all threads
if Threads.nthreads() > 1
    with_threaded_kernels() do
        @testset "bytes per threaded step: $name, $FT" for (name, ltp, stp) in ALLOCATION_RULES, FT in (Float32, Float64)
            for plastic in (true, false)
                undelayed, zero_delay, delayed = map((nothing, 0, 8)) do delay
                    c = make_synapse(FT, initial_weights(npost = NPOST_THREADED), delay, 0.1; ltp, stp)
                    bytes = bytes_of_steps(c, plastic)
                    @test c.chunkptr.builds > 0                       # the threaded kernels were used
                    bytes
                end
                @test (plastic, zero_delay, delayed) == (plastic, undelayed, undelayed)
            end
        end

        # The kernels fork as often as without delay, or once more per trace; the memory of a fork does not depend on the number of spikes.
        @testset "bytes per threaded step, one delay per pair: $name, $FT" for (name, ltp, stp) in ALLOCATION_RULES, FT in (Float32, Float64)
            ltp(FT) isa vSTDPParameter && continue
            c = make_synapse(FT, initial_weights(npost = NPOST_THREADED), delays_of(:pair, NPOST_THREADED), 0.1; ltp, stp)
            @test bytes_of_steps(c, true) <= 200 * 1000
            ltp === no_rule && stp === no_short_term_rule || @test c.param.events.threaded
        end
    end
end
