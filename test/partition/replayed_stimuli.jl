#=
Random input in partitions (`streams = :replay`): every partition replays all the draws of the serial step and applies those of its own
neurons.

Inputs    networks with Poisson input, current noise and layers, on all the neurons or on a part of them.
Outputs   tests: the runs equal the serial run bit for bit, the input of two partitions is independent, the stream of the caller does not
          move, and the serial stimulus makes the draws of a reference loop.
=#
@isdefined(test_exact) || include("helpers.jl")

noise(p; σ = 100.0, α = 0.5, I_base = 350.0, kwargs...) =
    CurrentStimulus(p; param = CurrentNoise(p; I_base, I_dist = PSM.Normal(0.0, σ), α), kwargs...)
private_poisson(p; rate = 2kHz, μ = 1.0f0, kwargs...) = PoissonStimulus(p, :ge; param = PoissonFixed(; rate, μ), kwargs...)

@testset "the input of different partitions is independent" begin
    # neuron k of partition 1 against neuron k of partition 2, in unconnected neurons with the same parameters
    for (name, stimulus, duration) in (("PoissonStimulus", private_poisson, 200.0f0), ("CurrentNoise", noise, 50.0f0))
        @testset "$name" begin
            build() = (Random.seed!(1); E = IF(; N = 2048, name = "E"); network([E], [], [stimulus(E)]))
            pm = run_partitions!(build(), 4; chunks = [duration])
            a, b = pm.parts[1].P[1].v, pm.parts[2].P[1].v
            serial = run_serial!(build(); chunks = [duration]).P[1].v
            # 512 pairs: the correlation of independent neurons has a standard error of 0.044; neurons held at the reset potential
            # may be equal by chance, as often as in the serial run
            @test abs(cor(a, b)) < 0.2
            @test count(a .== b) == count(serial[1:512] .== serial[513:1024])
        end
    end
end

@testset "noise equals the serial run" begin
    cases = (
        "Poisson" => (E, I) -> [private_poisson(E), private_poisson(I)],
        "Poisson, several spikes per step" => (E, I) -> [private_poisson(E; rate = 25kHz, μ = 0.1f0)],
        "current noise" => (E, I) -> [noise(E), noise(I; α = 0.0)],
        "several kinds share the stream" => (E, I) -> [private_poisson(E), noise(E), poisson_layers(E, I, :ge)..., private_poisson(I)],
        "subsets of the neurons" => (E, I) -> [private_poisson(E; neurons = :p_post, p_post = 0.3), private_poisson(I),
                                               noise(E; neurons = collect(1:3:300))],
        "subsets inside one partition" => (E, I) -> [private_poisson(E; neurons = [290, 295, 290], rate = 5kHz), noise(E; neurons = collect(1:9)),
                                                     private_poisson(E; neurons = collect(20:30)), poisson_layers(E, I, :ge)...],
    )
    for (name, stimuli) in cases
        @testset "$name" begin
            test_exact(() -> ei_network(; stimuli))
            test_exact(() -> ei_network(; stimuli); exchange = :block, chunks = [96.0f0], split = [36.0f0, 60.0f0], counts = (3,))
        end
    end
    @testset "with plasticity" begin
        test_exact(() -> ei_network(; ltp = STDPGerstner(), stimuli = last(cases[4])); plastic = true)
    end
end

@testset "target of a current stimulus" begin
    # the field written by the stimulus is not always `I`
    build() = begin
        net = ei_network()
        E = net.P[1]
        push!(net.S, CurrentStimulus(E, :w; param = CurrentNoise(E; I_base = 3.0, I_dist = PSM.Normal(0.0, 1.0))))
        net
    end
    A = test_exact(build)
    @test std(A.P[1].w) > 0.5 && all(==(0), A.P[1].I)
end

# Rate that follows a random walk stored in `variables` and draws from the stream of the step.
function wandering_rate(t, variables)
    variables[:rate] = clamp(variables[:rate] + 0.05f0 * randn(Float32), 0.5f0, 4.0f0)
    variables[:trace][1] += variables[:rate]
    return variables[:rate]
end

@testset "stimulus parameters with state" begin
    state() = Dict{Symbol,Any}(:rate => 2.0f0, :trace => zeros(Float32, 1))
    # the two stimuli share one state: it moves twice per step
    build() = begin
        shared = state()
        stimuli(E, I) = [PoissonStimulus(p, :ge; param = PoissonVariable(; variables = shared, rate = wandering_rate)) for p in (E, I)]
        ei_network(; stimuli)
    end
    A = test_exact(build)

    B = build()
    pm = run_partitions!(B, 3)
    @test B.S[1].param.variables == state()                       # the run has its own copies
    variables(p) = pm.parts[p].S[1].param.variables
    @test variables(1) !== variables(2)
    @test variables(1) == variables(2) == A.S[1].param.variables
    @test pm.parts[1].S[2].param.variables === variables(1)       # shared inside a partition, as in the model
end

# Parameter type of a user, which may come with its own `stimulate!`.
struct UserRate <: PoissonStimulusParameter end

@testset "parameters that cannot be replayed are refused" begin
    refuse(stimuli) = try
        net = ei_network(; stimuli)
        partition(net.P, net.C, net.S, 2; dt = PDT)
        "no error"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
    # a rate that reads the network would see a copy that never changes
    reads_network(E, I) = [PoissonStimulus(E, :ge; param = PoissonVariable(; variables = Dict{Symbol,Any}(:v => E.v), rate = (t, x) -> 1kHz))]
    @test occursin("state of the network", refuse(reads_network))
    @test occursin("UserRate", refuse((E, I) -> [PoissonStimulus(E, :ge; param = UserRate())]))
end

@testset "the stream of the caller is left alone" begin
    build() = ei_network(; stimuli = (E, I) -> [private_poisson(E)])
    for workers in (1, available_workers(2))
        net = build()
        before = copy(Random.default_rng())
        pm = run_partitions!(net, 2; workers)
        @test copy(Random.default_rng()) == before
        gather!(partition(net.P, [], net.S, 2; dt = PDT))         # nothing drawn: `gather!` sets the same stream
        @test copy(Random.default_rng()) == before
        # all partitions have consumed the same draws
        @test pm.parts[1].rng == pm.parts[2].rng != before
    end
end

# Reference of the serial sampling: the loop written out, with the same draws.
function reference_poisson!(g, neurons, λ, μ)
    pos = 0
    while true
        gap = -log1p(-rand()) / λ
        pos + 1.0 + gap >= length(neurons) + 1.0 && break
        pos += 1 + floor(Int, gap)
        g[neurons[pos]] += μ * Float32(PSM._zt_poisson(λ))
    end
end

@testset "serial sampling" begin
    E = IF(N = 200)
    for (neurons, rate) in ((collect(1:200), 1kHz), (collect(3:7:200), 1kHz), (collect(1:200), 30kHz))
        s = private_poisson(E; neurons, rate, μ = 0.3f0)
        Random.seed!(5)
        E.receptors.glu .= 0
        for _ in 1:200
            stimulate!(s, s.param, Time(), PDT)
        end
        expected, after = copy(s.g), rand()
        Random.seed!(5)
        g = zeros(Float32, 200)
        foreach(_ -> reference_poisson!(g, neurons, Float64(s.param.rate * PDT), s.param.μ), 1:200)
        @test expected == g && any(!=(0), g)
        @test after == rand()
    end

    # no allocation per step
    bytes(s) = (stimulate!(s, s.param, Time(), PDT); T = Time(); @allocated stimulate!(s, s.param, T, PDT))
    @test bytes(private_poisson(E)) == 0
end
