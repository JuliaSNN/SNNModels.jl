#=
Memory allocated by a step of the serial loop and of the loop of a partitioned run.

Inputs    networks with every kind of delay, plasticity rule and stimulus, recorded.
Outputs   tests: the bytes of the loop do not depend on the number of steps.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")

function serial_bytes(net, plastic)
    run_serial!(net; chunks = [50.0f0], plastic)
    reserve_spike_lists!(net.C)
    step! = plastic ? PSM._train_step! : PSM._sim_step!
    T, dtr, grid = Time(50.0; dt = PDT), Ref(PDT), PSM._time_grid(PDT)
    PSM._allocate_records!(net.P, net.C, net.S, PDT, 150.0f0)
    return bytes_of_steps(n -> PSM._run_loop!(step!, net.P, net.C, net.S, PDT, dtr, n, grid, T, nothing, 0.0, true))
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
    "stored spike times" => (; ltp = STDPGerstner(), stp = MarkramSTPParameterEvent()),
)

@testset "bytes per step, delay $delay, $rule" for delay in (:none, 8, :het), (rule, kw) in RULES
    build() = ei_network(; delay, kw...)
    for plastic in (false, true)
        @test (plastic, serial_bytes(build(), plastic)) == (plastic, 0)
        @test (plastic, partitioned_bytes(build(), plastic)) == (plastic, 0)
        @test (plastic, partitioned_bytes(build(), plastic; owners = random_owners)) == (plastic, 0)
    end
    if rule == "random input"
        @test partitioned_bytes(build(), true; streams = :independent) == 0
        @test partitioned_bytes(build(), true; streams = :independent, owners = random_owners) == 0
    end
end

@testset "bytes per step, variables of a struct are recorded" begin
    function build()
        net = ei_network(; delay = :none, ltp = STDPTriplet())
        monitor!(net.P[1], [:ge, (:gi, [3, 1])], :synvars; SAMPLE_SIZE...)
        return net
    end
    @test serial_bytes(build(), true) == 0
    @test partitioned_bytes(build(), true) == 0 && partitioned_bytes(build(), true; owners = random_owners) == 0
end

@testset "bytes per step of $model" for model in (IF, AdEx, ExtendedIF, GLIF, HH, IZ, MorrisLecar, Tripod, BallAndStick, Multipod)
    for plastic in (false, true)
        @test partitioned_bytes(network([model(; N = 96)]), plastic) == 0
        @test partitioned_bytes(network([model(; N = 96)]), plastic; owners = random_owners) == 0
    end
end

@testset "bytes per step of the $name population" for (name, source) in pairs(SOURCES)
    for streams in (:replay, :independent), owners in (nothing, random_owners)
        @test partitioned_bytes(source_network(source), true; streams, owners) == 0
    end
end

@testset "bytes per step of a relay driven by $input" for input in (:layer, :private, :synapse)
    for owners in (nothing, random_owners)
        @test partitioned_bytes(relay_network(input), false; owners) == 0
    end
end

@testset "bytes per step of rate units" begin
    for owners in (nothing, random_owners)
        @test partitioned_bytes(rate_network(), false; owners) == 0
    end
end

@testset "bytes per step of the monitors of a subset" begin
    function recorded(subset)
        net = ei_network(; monitors = Symbol[])
        PSM.clear_monitor!(net.P[1])
        monitor!(net.P[1], [(:v, subset), (:fire, subset)]; sr = 10kHz, monitor_time = 400ms, monitor_rate = 900Hz)
        return net
    end
    for subset in (collect(5:7:300), [200, 3, 200, 150, 4]), owners in (nothing, random_owners)
        @test serial_bytes(recorded(subset), false) == 0
        @test partitioned_bytes(recorded(subset), false; owners) == 0
    end
end

@testset "bytes per step with an exchange period" begin
    for owners in (nothing, random_owners)
        @test partitioned_bytes(ei_network(; delay = 8, stimuli = random_input), false; exchange = :block, owners) == 0
        # plastic steps: the same rules with one common delay and with one delay per pair
        for delay in (8, :het)
            @test partitioned_bytes(ei_network(; delay, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent()), true; exchange = :block, owners) == 0
        end
    end
end
