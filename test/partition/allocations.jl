#=
Memory allocated by a step of the serial loop and of the loop of a partitioned run.

Inputs    networks with every kind of delay, plasticity rule and stimulus, recorded.
Outputs   tests: the bytes of the loop do not depend on the number of steps.
=#
@isdefined(test_exact) || include("helpers.jl")

const LOOP_STEPS = 300

# The lists of the spikes in flight (one common delay, no plasticity) grow until each has held the largest number of spikes of a step.
function reserve_spike_lists!(C)
    for c in C
        c isa SpikingSynapse && c.param isa PSM.SpikingSynapseDelayParameter || continue
        foreach(list -> sizehint!(list, length(c.fireJ)), c.param.spike_ring)
    end
    return nothing
end

# Bytes of `LOOP_STEPS` steps less those of one step: what the loop allocates once does not count.
function bytes_of_steps(loop!)
    bytes(n) = @allocated loop!(n)
    bytes(1); bytes(1)                         # compilation
    return bytes(LOOP_STEPS + 1) - bytes(1)
end

function serial_bytes(net, plastic)
    run_serial!(net; chunks = [50.0f0], plastic)
    reserve_spike_lists!(net.C)
    step! = plastic ? PSM._train_step! : PSM._sim_step!
    T, dtr = Time(50.0f0), Ref(PDT)
    T.tt[1] = 500
    PSM._allocate_records!(net.P, net.C, net.S, PDT, 150.0f0)
    return bytes_of_steps(n -> PSM._run_loop!(step!, net.P, net.C, net.S, PDT, dtr, 1:n, T, nothing, 0.0f0))
end

function partitioned_bytes(net, plastic; streams = :replay, exchange = :in_step)
    pm = partition(net.P, net.C, net.S, 3; dt = PDT, streams, exchange)
    run_partitioned!(pm, 480; plastic, workers = 1)
    foreach(part -> reserve_spike_lists!(part.C), pm.parts)
    PSM._open_records!(pm, 2LOOP_STEPS * pm.D, 2LOOP_STEPS * pm.D * PDT)

    barrier = PSM.PartitionBarrier(1)
    loop! = exchange === :in_step ? PSM._loop_in_step! : PSM._loop_block!
    return bytes_of_steps(n -> loop!(pm, 1:3, n * pm.D, barrier, plastic))
end

random_input(E, I) = [
    PoissonStimulus(E, :ge; param = PoissonFixed(rate = 2kHz)),
    PoissonStimulus(I, :ge; param = PoissonFixed(rate = 30kHz, μ = 0.1f0), neurons = collect(1:2:75)),
    CurrentStimulus(I; param = CurrentNoise(I; I_base = 300.0, I_dist = PSM.Normal(0.0, 50.0))),
    poisson_layers(E, I, :ge)...,
]
normalisation(param) = EE -> [SynapseNormalization([EE]; param)]
scaling(EE) = [AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = 2ms, Wmin = 0.01, Wmax = 5.0))]

# the periodic rules act several times in the steps that are measured
const RULES = (
    "no rule" => (;),
    "STDP" => (; ltp = STDPGerstner()),
    "vSTDP" => (; ltp = vSTDPParameter()),
    "vSTDP, delayed potential" => (; ltp = vSTDPParameter(delay_uv = 0.7f0)),
    "dense vSTDP" => (; ltp = vSTDPDenseParameter()),
    "inhibitory STDP" => (; ltpI = iSTDPRate()),
    "STP, every step" => (; stp = MarkramSTPParameterTimestep()),
    "STP, at the spikes" => (; stp = MarkramSTPParameterEvent()),
    "multiplicative normalisation" => (; ltp = STDPGerstner(), meta = normalisation(MultiplicativeNorm(τ = 2ms))),
    "additive normalisation" => (; ltp = STDPGerstner(), meta = normalisation(AdditiveNorm(τ = 2ms))),
    "scaling" => (; meta = scaling),
    "random input" => (; stimuli = random_input),
)

@testset "bytes per step, delay $delay, $rule" for delay in (:none, 8, :het), (rule, kw) in RULES
    build() = ei_network(; delay, kw...)
    for plastic in (false, true)
        @test (plastic, serial_bytes(build(), plastic)) == (plastic, 0)
        @test (plastic, partitioned_bytes(build(), plastic)) == (plastic, 0)
    end
    rule == "random input" && @test partitioned_bytes(build(), true; streams = :independent) == 0
end

@testset "bytes per step with an exchange period" begin
    @test partitioned_bytes(ei_network(; delay = 8, stimuli = random_input), false; exchange = :block) == 0
end
