#=
No allocation per step, with and without a transmission delay, for every rule, in the steps of `train!` and `sim!`.

The spike lists of the ring grow until each has held the largest number of spikes of a step: their memory is reserved first.
=#
@isdefined(reference_run) || include("reference.jl")

function run_steps!(c, pre, post, clock, dt, n, plastic)
    for k in 1:n
        column = mod1(k, size(pre, 2))
        copyto!(c.fireJ, 1, pre, (column - 1) * NPRE + 1, NPRE)
        copyto!(c.fireI, 1, post, (column - 1) * NPOST + 1, NPOST)
        update_time!(clock, 0.1f0)
        ASM.prepare_spikes!(c)
        plastic && update_traces!(c, c.param, dt, clock)
        ASM.forward!(c, c.param, dt, clock)
        plastic && plasticity!(c, c.param, dt, clock)
        ASM.release_spikes!(c)
    end
    return nothing
end

# bytes of 200 steps less those of one step, after the compilation and the first allocations of the state
function bytes_of_steps(c, plastic)
    p, clock, dt = test_protocol(0.1), Time(), eltype(c.W)(0.1)
    pre, post = Matrix{Bool}(p.pre), Matrix{Bool}(p.post)
    run_steps!(c, pre, post, clock, dt, 200, plastic)
    c.param isa ASM.SpikingSynapseDelayParameter && foreach(list -> sizehint!(list, NPRE), c.param.spike_ring)
    bytes(n) = @allocated run_steps!(c, pre, post, clock, dt, n, plastic)
    bytes(1)
    return bytes(201) - bytes(1)
end

const ALLOCATION_RULES = [
    [(name, ltp, no_short_term_rule) for (name, ltp) in LONG_TERM_RULES];
    [(name, no_rule, stp) for (name, stp) in SHORT_TERM_RULES];
    [("both kinds", LONG_TERM_RULES[1][2], SHORT_TERM_RULES[1][2]), ("no rule", no_rule, no_short_term_rule)]
]

@testset "bytes per step: $name, $FT, delay $delay" for (name, ltp, stp) in ALLOCATION_RULES, FT in (Float32, Float64), delay in (nothing, 0, 8)
    for plastic in (true, false)
        c = make_synapse(FT, initial_weights(), delay, 0.1; ltp, stp)
        @test (plastic, bytes_of_steps(c, plastic)) == (plastic, 0)
    end
end
