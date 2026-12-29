#=
Bytes allocated by the steps of a partitioned run.

Inputs    a network of `helpers.jl` and the options of the run.
Outputs   `bytes_of_steps`, `partitioned_bytes`, `reserve_spike_lists!`.
=#
@isdefined(test_exact) || include("helpers.jl")

const LOOP_STEPS = 300

# The lists of the spikes or synapses in flight (delays with a rule or in a multi-receptor synapse, one common delay) grow until each has held the largest number
# of a step.
function reserve_spike_lists!(C)
    for c in C
        if c isa SpikingSynapse && c.param isa PSM.SpikingSynapseReceptorParameter
            foreach(list -> sizehint!(list, length(c.fireJ)), c.param.spike_ring)
            foreach(queues -> foreach(list -> sizehint!(list, length(c.W)), queues), c.param.pending)
        end
        c isa SpikingSynapse && c.param isa PSM.SpikingSynapseDelayParameter || continue
        foreach(list -> sizehint!(list, length(c.fireJ)), c.param.spike_ring)
        foreach(list -> sizehint!(list, length(c.fireJ)), c.param.efficacy_ring)
        for queue in c.param.events.queues                             # their vectors keep the length of the largest number
            resize!(queue.synapse, length(c.W))
            resize!(queue.efficacy, length(c.W))
        end
    end
    return nothing
end

# Bytes of `LOOP_STEPS` steps less those of one step: what the loop allocates once does not count.
function bytes_of_steps(loop!)
    bytes(n) = @allocated loop!(n)
    bytes(1); bytes(1)                         # compilation
    return bytes(LOOP_STEPS + 1) - bytes(1)
end

function partitioned_bytes(net, plastic; streams = :replay, exchange = :in_step, owners = nothing)
    pm = partition(net.P, net.C, net.S, 3; dt = PDT, streams, exchange, assignment = assign(net, 3, owners))
    run_partitioned!(pm, 480; plastic, workers = 1)
    foreach(part -> reserve_spike_lists!(part.C), pm.parts)
    PSM._open_records!(pm, 2LOOP_STEPS * pm.D, 2LOOP_STEPS * pm.D * PDT)

    barrier = PSM.PartitionBarrier(1)
    loop! = exchange === :in_step ? PSM._loop_in_step! : PSM._loop_block!
    return bytes_of_steps(n -> loop!(pm, 1:3, n * pm.D, barrier, plastic))
end
