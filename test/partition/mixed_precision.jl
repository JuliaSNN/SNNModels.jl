#=
Delays of partitioned synapses in a model with populations of two precisions.

Purpose   A model with one `Float64` population has a `Float64` clock, and the step of the run is a `Float64`. The serial loop gives every synapse the step
          in its own precision (`Float32`), and rounds the delays up to whole steps with it. A delay close to a whole number of steps rounds to another number of
          steps with the `Float64` step: 1.00001 ms is 10 steps of the `Float32` step 0.1 ms and 11 steps of the `Float64` one.
Inputs    networks with a `Float64` rate population (unconnected) and a synapse with a delay of 1.00001 ms: one delay, one delay per synapse with turnover events, and a
          multi-receptor synapse.
Outputs   tests: the delays in steps, the period of `exchange = :block`, and the partitioned runs equal the serial ones.
=#
@isdefined(test_exact) || include("helpers.jl")

# 10.0001 steps of 0.1 ms, at the tolerance of the rounding: 10 steps with the step in `Float32`, 11 in `Float64`
const NUDGED_DELAY = 1.00001f0

# Rate units in `Float64`, without connections (`:block` does not support them), added to a network: they make the clock of the model `Float64`.
function with_double_rates(net)
    X = Rate(; N = 64, name = "X", VFT = Vector{Float64})
    return network([net.P..., X], net.C, net.S)
end

# One delay for all the synapses.
function single_delay_network()
    Random.seed!(1)
    E = IF(; N = 64, name = "E")
    monitor!(E, :fire; RATE_SIZE...)
    monitor!(E, [:v]; SAMPLE_SIZE...)
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.3, μ = 2.0), delay_dist = PSM.Distributions.Dirac(NUDGED_DELAY), name = "EE")
    return with_double_rates(network([E], [EE], [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 4kHz, μ = 3.0f0))]))
end

# One delay per synapse, half of them close to a whole number of steps, and a turnover rule that rewires the synapses every 50 steps.
function turnover_network()
    Random.seed!(1)
    E = IF(; N = 96, name = "E")
    monitor!(E, :fire; RATE_SIZE...)
    monitor!(E, [:v]; SAMPLE_SIZE...)
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 2.0), delay_dist = PSM.Uniform(0.5f0, 1.5f0), name = "EE")
    EE.param.delaytime[1:2:end] .= NUDGED_DELAY
    rule = MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.1f0, μ = 2.0f0), EE)
    return with_double_rates(network([E], [EE, rule], [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 4kHz, μ = 3.0f0))]))
end

# A synapse of four receptors, all with the delay.
function receptor_delay_network()
    Random.seed!(1)
    E = GLIF(; N = 64, name = "E", param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0, 3.0]))
    monitor!(E, :fire; RATE_SIZE...)
    monitor!(E, [:v]; SAMPLE_SIZE...)
    n = 1500
    EE = SpikingSynapse(E, E; i = rand(1:64, n), j = rand(1:64, n), w = 60 .+ 60 .* randn(n), receptor = rand(1:4, n), delaytime = fill(NUDGED_DELAY, n), name = "EE")
    return with_double_rates(network([E], [EE], [Stimulus(PoissonLayer(20Hz, N = 500), E, :r1; conn = (p = 0.1, μ = 200.0))]))
end

const PRECISION_NETWORKS = ("one delay" => single_delay_network, "one delay per synapse, turnover" => turnover_network, "multi-receptor" => receptor_delay_network)

# Delay in steps that the serial loop uses for the synapse `c` at the step `dt`: the loop has rounded them.
function serial_delay_steps(build, dt)
    net = run_serial!(build(); chunks = [1.0f0], dt)
    c = net.C[1]
    return c.param isa PSM.SpikingSynapseReceptorParameter ? Int.(c.param.dsteps) : Int.(c.param.delaysteps)
end

@testset "the delay in steps is that of the serial loop: $name" for (name, build) in PRECISION_NETWORKS
    serial = serial_delay_steps(build, PDT)
    @test PSM._model_float(build().P) == Float64

    # the nudged delays are 10 steps with the step in the precision of the synapse, not 11 (in the turnover network every other delay is nudged)
    nudged = name == "one delay per synapse, turnover" ? serial[1:2:end] : serial
    @test all(==(10), nudged)
    @test PSM._delay_in_steps(NUDGED_DELAY, 0.1) == 11          # the case distinguishes the two precisions

    # the step of the run as a `Float64` (0.1, or the `Float32` of the tests widened) gives the steps of the serial loop
    net = build()
    for dt in (0.1, Float64(PDT))
        @test PSM._delay_steps_of(net.C[1], dt) == serial
        @test PSM.min_delay_steps(net.C[1:1], dt) == minimum(serial)
    end
end

@testset "partitioned == serial, nudged delay: $name" for (name, build) in PRECISION_NETWORKS
    plastic = name == "one delay per synapse, turnover"
    for owners in (nothing, random_owners)
        test_exact(build; owners, plastic, counts = (2, 3))
    end
end

# The exchange period is the smallest delay: 10 steps, not 11.
@testset "exchange = :block with a delay close to a whole number of steps: $name" for (name, build) in PRECISION_NETWORKS[[1, 3]]
    net = build()
    @test partition(net..., 3; dt = Float64(PDT), exchange = :block).D == 10
    for owners in (nothing, random_owners)
        test_exact(build; owners, exchange = :block, chunks = [96.0f0], split = [36.0f0, 60.0f0], counts = (3,))
    end
end
