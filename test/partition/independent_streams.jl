#=
`partition(...; streams = :independent)`: private noise is drawn by each partition for its own neurons, common draws stay common.

Inputs    networks with private noise, layers and turnover, for fixed seeds.
Outputs   tests of the statistics of the input, of the common draws, of the reproducibility and of the cost.

Statistical tests. The seeds are fixed, so each test gives the same numbers at every run. A tolerance is TOLERANCE = 4 standard errors
(SE) of the estimate under the hypothesis tested; the SE is stated at each test. An estimate of a correct sampler exceeds 4 SE with
probability 6e-5, for a new seed.
=#
@isdefined(test_exact) || include("helpers.jl")

const TOLERANCE = 4
const SEEDS = 1:5

poisson_noise(p, sym = :ge; rate = 2kHz, μ = 1.0f0, kwargs...) = PoissonStimulus(p, sym; param = PoissonFixed(; rate, μ), kwargs...)
current_noise(p; σ = 2.0, kwargs...) = CurrentStimulus(p; param = CurrentNoise(p; I_base = 3.0, I_dist = PSM.Normal(0.0, σ)), kwargs...)

independent(net, nparts; kwargs...) = partition(net.P, net.C, net.S, nparts; dt = PDT, streams = :independent, kwargs...)

# Unconnected neurons with the stimuli `stimuli(E)`; the stream of the caller is seeded after the construction.
function driven_population(stimuli; N = 256, seed = 1)
    E = IF(; N, name = "E")
    net = network([E], [], stimuli(E))
    Random.seed!(seed)
    return net
end

# ---- the input itself -----------------------------------------------------------------------------------------------------------
# The stimulus phase of the runner without the neuron model: input (neurons x steps) written into `field` at every step.

excitation(p) = p.receptors.glu
inhibition(p) = p.receptors.gaba
current(p) = p.I

function input_of_phase!(run_phase!, pops, field, steps)
    N = sum(p -> length(field(p)), pops)
    input = zeros(Float64, N, steps)
    for t in 1:steps
        foreach(p -> fill!(field(p), 0), pops)
        run_phase!()
        input[:, t] = reduce(vcat, [field(p) for p in pops])
    end
    return input
end

partitioned_input!(pm, field; steps = 400, population = 1) =
    input_of_phase!([part.P[population] for part in pm.parts], field, steps) do
        foreach(part -> PSM._run_stimuli!(part, Ref(PDT)), pm.parts)
    end
serial_input!(net, field; steps = 400) = input_of_phase!(net.P, field, steps) do
    foreach(s -> stimulate!(s, s.param, Time(), PDT), net.S)
end

# Correlation of the paired samples of two inputs. SE = 1 / sqrt(number of pairs) for independent samples.
uncorrelated(a, b) = abs(cor(vec(a), vec(b))) < TOLERANCE / sqrt(length(a))
rows(input, slice) = view(input, slice, :)

@testset "the option" begin
    net = ei_network()
    @test partition(net.P, net.C, net.S, 2; dt = PDT).streams === :replay            # the default
    @test_throws "streams must be :replay or :independent" partition(net.P, net.C, net.S, 2; dt = PDT, streams = :shared)
    @test_throws ArgumentError partition(net.P, net.C, net.S, 2; dt = PDT, streams = :shared)
end

# ---- statistics of private noise -------------------------------------------------------------------------------------------------

@testset "private noise of different partitions is uncorrelated: $name" for (name, stimulus, field) in (
        ("Poisson", poisson_noise, excitation), ("current", current_noise, current))
    # neuron k of partition a against neuron k of partition b: 64 neurons x 400 steps = 25600 pairs, tolerance 0.025
    for seed in SEEDS
        pm = independent(driven_population(E -> [stimulus(E)]; seed), 4)
        input = partitioned_input!(pm, field)
        slices = pm.slices[1]
        @test all(uncorrelated(rows(input, slices[a]), rows(input, slices[b])) for a in 1:4 for b in 1:a-1)
        # one step later in the other partition: streams that overlap with a shift of one step
        @test all(uncorrelated(input[slices[a], 2:end], input[slices[b], 1:end-1]) for a in 1:4 for b in 1:4 if a != b)
    end
end

@testset "mean and variance of the input agree with the serial run: $name" for (name, stimulus, field, mean_, var_, fourth) in (
        # expected mean, variance and fourth central moment of one sample: Poisson counts of mean λ = 0.2 and 3, normal noise with σ = 2
        ("Poisson", E -> poisson_noise(E), excitation, 0.2, 0.2, 0.2 + 3 * 0.2^2),
        ("Poisson, several spikes per step", E -> poisson_noise(E; rate = 30kHz), excitation, 3.0, 3.0, 3.0 + 3 * 3.0^2),
        ("current", current_noise, current, 3.0, 4.0, 3 * 4.0^2))
    N, steps, nseeds = 256, 400, length(SEEDS)
    M = N * steps * nseeds                                  # 512000 samples
    SE_mean, SE_var = sqrt(var_ / M), sqrt((fourth - var_^2) / M)
    build(seed) = driven_population(E -> [stimulus(E)]; N, seed)

    inputs = Dict(
        :serial => [serial_input!(build(seed), field; steps) for seed in SEEDS],
        :independent => [partitioned_input!(independent(build(seed), 4), field; steps) for seed in SEEDS],
    )
    pooled = Dict(mode => reduce(vcat, vec.(x)) for (mode, x) in inputs)
    for mode in (:serial, :independent)
        @test abs(mean(pooled[mode]) - mean_) < TOLERANCE * SE_mean
        @test abs(var(pooled[mode]) - var_) < TOLERANCE * SE_var
        # Sum over the population at each step: its variance is N var_ only if the neurons are independent. The sum is close to normal:
        # relative SE sqrt(2 / number of steps) = 0.032.
        population = reduce(vcat, [vec(sum(x; dims = 1)) for x in inputs[mode]])
        @test abs(var(population) / (N * var_) - 1) < TOLERANCE * sqrt(2 / (steps * nseeds))
    end
    # difference of two independent estimates: SE larger by sqrt(2)
    @test abs(mean(pooled[:serial]) - mean(pooled[:independent])) < TOLERANCE * sqrt(2) * SE_mean
    @test abs(var(pooled[:serial]) - var(pooled[:independent])) < TOLERANCE * sqrt(2) * SE_var
end

@testset "two private stimuli on the same neurons are uncorrelated" begin
    # equal rates on two receptors: 256 neurons x 400 steps = 102400 pairs, tolerance 0.0125
    for seed in SEEDS
        build() = driven_population(E -> [poisson_noise(E, :ge), poisson_noise(E, :gi)]; seed)
        excitatory = partitioned_input!(independent(build(), 4), excitation)
        inhibitory = partitioned_input!(independent(build(), 4), inhibition)       # the same run, read at the other receptor
        @test uncorrelated(excitatory, inhibitory)
        @test excitatory != inhibitory
    end
end

@testset "streams do not overlap" begin
    # the first 10000 words of every stream, the common one included, for neighbouring seeds: a stream that starts within 10000 draws of
    # another one repeats its words; 64-bit words of unrelated streams coincide with probability 1e-8 or less
    words = UInt64[]
    for seed in 1:2
        net = driven_population(E -> [poisson_noise(E), current_noise(E), poisson_noise(E, :gi)]; seed)
        pm = independent(net, 8)
        @test all(length(part.noise) == 3 for part in pm.parts)
        streams = [last(entry) for part in pm.parts for entry in part.noise]
        for stream in (streams..., pm.parts[1].rng)
            rng = copy(stream)
            # one draw at a time: filling an array would run other generators, started from the stream
            append!(words, [rand(rng, UInt64) for _ in 1:10_000])
        end
    end
    @test allunique(words)
end

@testset "target neurons" begin
    # partition 1 has all the targets of the first stimulus; neuron 200, in partition 4, is listed twice in the second one
    stimuli(E) = [poisson_noise(E; neurons = collect(1:9)), poisson_noise(E, :gi; neurons = [200, 130, 200], rate = 20kHz)]
    build() = driven_population(stimuli)
    pm = independent(build(), 4)
    @test [length(part.S[1].local_index) for part in pm.parts] == [9, 0, 0, 0]
    @test [length(part.S[2].local_index) for part in pm.parts] == [0, 0, 1, 2]

    steps = 2000
    excitatory, inhibitory = partitioned_input!(pm, excitation; steps), partitioned_input!(independent(build(), 4), inhibition; steps)
    targets(input) = findall(>(0), vec(sum(input; dims = 2)))
    @test targets(excitatory) == 1:9
    @test targets(inhibitory) == [130, 200]
    # mean count 2 per entry of the list and step, SE sqrt(mean / steps)
    @test abs(mean(inhibitory[130, :]) - 2) < TOLERANCE * sqrt(2 / steps)
    @test abs(mean(inhibitory[200, :]) - 4) < TOLERANCE * sqrt(4 / steps)

    # the noise of a current stimulus reaches the listed neurons, each with its own base current
    E = IF(; N = 256, name = "E")
    base = Float32.(1:256)
    param = CurrentNoise(; I_base = base, I_dist = PSM.Normal(0.0, 0.0), α = zeros(Float32, 256))
    pm = independent(network([E], [], [CurrentStimulus(E; param, neurons = [250, 3, 70])]), 4)
    expected = zeros(256)
    expected[[250, 3, 70]] = [250, 3, 70]
    @test partitioned_input!(pm, current; steps = 1)[:, 1] == expected
end

# ---- common draws ----------------------------------------------------------------------------------------------------------------

# Layer onto four groups of 64 neurons with the same incoming weights; another population and the same neurons receive private noise.
function repeated_layer_network(; seed = 1)
    Random.seed!(seed)
    E, I = IF(; N = 256, name = "E"), IF(; N = 256, name = "I")
    block = Float32.(rand(64, 200) .< 0.2)
    layer = PoissonStimulusLayer(E, :ge; conn = repeat(block, 4), param = PoissonLayer(50Hz, N = 200))
    return network([E, I], [], [poisson_noise(I), layer, current_noise(I), poisson_noise(E, :gi)])
end

same_layer_input(pm) = (input = partitioned_input!(pm, excitation); any(>(0), input) && allequal(input[r, :] for r in pm.slices[1]))

@testset "the spikes of a layer are common to the partitions" begin
    @test same_layer_input(independent(repeated_layer_network(), 4))
    # negative control: a layer drawn from another stream in one partition is detected
    pm = independent(repeated_layer_network(), 4)
    Random.seed!(pm.parts[3].rng, 99)
    @test !same_layer_input(pm)
end

# rate with a random walk: its draws are common, all neurons follow the same rate
function random_walk(t, variables)
    variables[:rate] = clamp(variables[:rate] + 0.05f0 * randn(Float32), 0.5f0, 4.0f0)
    push!(variables[:trace], variables[:rate])
    return variables[:rate]
end
walking_poisson(p; kwargs...) = PoissonStimulus(p, :ge; kwargs...,
    param = PoissonVariable(; variables = Dict{Symbol,Any}(:rate => 2.0f0, :trace => Float32[]), rate = random_walk))

@testset "private noise does not consume the common stream" begin
    # the common stream ends where that of the layers alone does, in every partition, also when a partition has no target neuron
    layers(E, I) = poisson_layers(E, I, :ge)
    mixed(E, I) = [poisson_noise(E), layers(E, I)[1], current_noise(I), poisson_noise(E; neurons = collect(1:9)), layers(E, I)[2]]
    build(stimuli) = (net = ei_network(; stimuli); Random.seed!(3); net)
    alone = run_partitions!(build(layers), 3).parts[1].rng
    pm = run_partitions!(build(mixed), 3; streams = :independent)
    @test all(part.rng == alone for part in pm.parts)

    # a rate function that draws takes the same values in every partition
    pm = run_partitions!(build((E, I) -> [walking_poisson(E; neurons = collect(1:9)), layers(E, I)...]), 3; streams = :independent)
    traces = [part.S[1].param.variables[:trace] for part in pm.parts]
    @test length(traces[1]) == 1000 && allequal(traces) && std(traces[1]) > 0
    @test allequal(part.rng for part in pm.parts)
end

@testset "without private noise the results equal the serial run" begin
    rewired(EE) = [MetaPlasticity(RandomTurnover(τ = 7.0f0, threshold = 0.2f0, μ = 1.0f0), EE)]
    build() = ei_network(; ltp = STDPGerstner(), meta = rewired)
    A = run_serial!(build(); plastic = true)
    expected = copy(Random.default_rng())
    for nparts in (1, 3)
        B = build()
        pm = run_partitions!(B, nparts; plastic = true, streams = :independent)
        @test isempty(differences(A, B, pm))
        gather!(pm)
        @test copy(Random.default_rng()) == expected              # the stream of the serial run
    end
end

# ---- reproducibility -------------------------------------------------------------------------------------------------------------

all_inputs(E, I) = [poisson_noise(E; rate = 1kHz), poisson_layers(E, I, :ge)..., current_noise(I), walking_poisson(I)]
function noisy_network(; seed = 1, kwargs...)
    net = ei_network(; stimuli = all_inputs, kwargs...)
    Random.seed!(seed)
    return net
end
turnover_rule(EE) = [MetaPlasticity(RandomTurnover(τ = 7.0f0, threshold = 0.2f0, μ = 1.0f0), EE)]

# spikes of the network and membrane potentials of its first population
function activity(nparts; seed = 1, build = noisy_network, streams = :independent, kwargs...)
    net = build(; seed)
    pm = run_partitions!(net, nparts; streams, kwargs...)
    return (; spikes = [fire_events(p) for p in net.P], v = reduce(vcat, [part.P[1].v for part in pm.parts]))
end

@testset "reproducible for a seed and a number of partitions" begin
    first_run = activity(3)
    @test !isempty(first_run.spikes[1][1])
    @test activity(3) == first_run
    @test activity(3; workers = 1) == first_run
    @test activity(3; chunks = [30.0f0, 50.0f0, 20.0f0]) == first_run
    @test activity(3; seed = 2).v != first_run.v
    @test activity(2).v != first_run.v
    @test activity(3; streams = :replay).v != first_run.v

    rewired(; seed) = noisy_network(; seed, ltp = STDPGerstner(), meta = turnover_rule)
    plastic_run = activity(3; build = rewired, plastic = true)
    @test activity(3; build = rewired, plastic = true, chunks = [40.0f0, 60.0f0]) == plastic_run

    block = activity(3; exchange = :block, chunks = [96.0f0])
    @test activity(3; exchange = :block, chunks = [36.0f0, 60.0f0]) == block
    @test block == activity(3; chunks = [96.0f0])                 # the exchange mode does not change the noise
end

@testset "`seed` of a run sets the common and the private streams" begin
    run(pm; kwargs...) = (sim!(pm, 20.0f0; workers = 1, kwargs...); reduce(vcat, [part.P[1].v for part in pm.parts]))
    seeded = run(independent(noisy_network(; seed = 7), 3))
    @test run(independent(noisy_network(; seed = 1), 3); seed = 7) == seeded
    @test run(independent(noisy_network(; seed = 1), 3)) != seeded
end

@testset "the stream of the caller is left alone" begin
    net = noisy_network()
    before = copy(Random.default_rng())
    pm = independent(net, 2)
    @test copy(Random.default_rng()) == before
    sim!(pm, 10.0f0; workers = 1)
    @test copy(Random.default_rng()) == before
end

# ---- continuation ----------------------------------------------------------------------------------------------------------------

@testset "gather!" begin
    # state written back; the caller continues on a new stream, the same for the same history
    function gathered()
        net = noisy_network()
        pm = run_partitions!(net, 3; streams = :independent)
        gather!(pm)
        return net, pm, copy(Random.default_rng())
    end
    net, pm, stream = gathered()
    @test isempty(population_differences(net, pm))
    @test net.S[end].param.variables[:trace] == pm.parts[2].S[end].param.variables[:trace]
    @test last(gathered()) == stream
    @test stream != pm.parts[1].rng

    # Only private noise: the common stream has not moved, but a model partitioned again after `gather!` receives new noise. 256 neurons
    # x 400 steps, tolerance 0.0125.
    net = driven_population(E -> [poisson_noise(E)])
    before = partitioned_input!(independent(net, 4), excitation)
    pm = independent(net, 4)
    sim!(pm, 40.0f0; workers = 1)                                 # 400 steps: the noise `before`
    gather!(pm)
    after = partitioned_input!(independent(net, 4), excitation)
    @test uncorrelated(before, after)
end

# ---- cost ------------------------------------------------------------------------------------------------------------------------

@testset "the stimulus phase allocates nothing: $streams" for streams in (:replay, :independent)
    phase_bytes(part, dtr) = (PSM._run_stimuli!(part, dtr); @allocated PSM._run_stimuli!(part, dtr))
    for stimuli in (E -> [poisson_noise(E)], E -> [poisson_noise(E; rate = 30kHz)], E -> [current_noise(E)],
                    E -> [Stimulus(PoissonLayer(50Hz, N = 200), E, :ge; conn = (p = 0.2, μ = 1.0))],
                    E -> [poisson_noise(E), current_noise(E), poisson_noise(E, :gi)])
        net = driven_population(stimuli)
        pm = partition(net.P, net.C, net.S, 2; dt = PDT, streams)
        @test phase_bytes(pm.parts[2], Ref(PDT)) == 0
    end
end

@testset "the stream after `gather!` depends on the private streams of all partitions" begin
    streams = map(0:2) do k
        Random.seed!(1)
        E = IF(; N = 128, name = "E")
        net = network([E], [], [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 2kHz, μ = 1.0f0))])
        pm = partition(net..., 2; dt = PDT, streams = :independent)
        sim!(pm, 1.0f0; workers = 1)
        k > 0 && rand(last(only(pm.parts[k].noise)))                           # one more number from the stream of partition k
        gather!(pm)
        copy(Random.default_rng())
    end
    @test allunique(streams)
end

@testset "a rate that is not finite is an error, as in the serial run: $rate, $streams" for rate in (NaN, Inf), streams in (:replay, :independent)
    variable(E) = [PoissonStimulus(E, :ge; param = PoissonVariable(; rate = (t, v) -> t > 0.5 ? rate : 1.0, variables = Dict{Symbol,Any}()), name = "input")]
    net = driven_population(variable)
    @test_throws r"input.*rate"s sim!(net.P, net.C, net.S; dt = PDT, duration = 1.0f0)
    net = driven_population(variable)
    pm = partition(net.P, net.C, net.S, 2; dt = PDT, streams)
    @test_throws r"input.*rate"s sim!(pm, 1.0f0; workers = 1)
    @test_throws ArgumentError PSM._add_poisson_input!(zeros(Float32, 4), 1.0f0, Float64(rate), Xoshiro(1))
end
