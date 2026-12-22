#=
Random populations with `streams = :independent`: every partition draws the numbers of its own neurons; draws common to the neurons stay common.

Inputs    networks with random populations, for fixed seeds.
Outputs   tests of the statistics of the spikes, of the streams, of the common draws, and of the reproducibility.

Statistical tests as in `independent_streams.jl`: fixed seeds, tolerance of 4 standard errors (SE) of the estimate, whose SE is given at each test.
=#
@isdefined(test_exact) || include("helpers.jl")

const SE_TOLERANCE = 4
const STEPS = 4000

alone(source; N = 256, seed = 1) = (net = network([source(N)]); Random.seed!(seed); net)
independent_parts(net, nparts = 4; kwargs...) = partition(net..., nparts; dt = PDT, streams = :independent, kwargs...)

# Spikes (neurons x steps) of the first population, in the numbers of the whole population: only the update of the populations runs.
function spikes_of!(pm; steps = STEPS)
    spikes = zeros(Bool, Int(pm.pops[1].N), steps)
    for t in 1:steps, (part, r) in zip(pm.parts, pm.slices[1])
        PSM._step_populations!(part, Ref(PDT), part.time, false)
        spikes[r, t] = part.P[1].fire
    end
    return spikes
end

# Correlation of paired samples, each less the mean of its neuron (the rates of two neurons may be related); SE = 1 / sqrt(number of pairs) for
# independent samples.
centered(x) = vec(x .- mean(x; dims = 2))
is_uncorrelated(a, b) = abs(cor(centered(a), centered(b))) < SE_TOLERANCE / sqrt(length(a))

# ---- statistics ----------------------------------------------------------------------------------------------------------------

@testset "neurons of different partitions are uncorrelated: $name" for name in (:sparse, :dense, :dense_rates, :private_rates),
                                                                               owners in (nothing, random_owners)
    net = alone(SOURCES[name])
    pm = independent_parts(net; assignment = owners === nothing ? nothing : [owners(256, 4)])
    spikes = spikes_of!(pm)
    @test any(spikes)
    n = minimum(length, pm.slices[1])
    slices = [r[1:n] for r in pm.slices[1]]
    for a in 1:4, b in 1:(a-1)
        # neuron k of partition a against neuron k of partition b, in the same step and one step later
        @test is_uncorrelated(spikes[slices[a], :], spikes[slices[b], :])
        @test is_uncorrelated(spikes[slices[a], 2:end], spikes[slices[b], 1:end-1])
    end
end

@testset "negative control: the same stream in two partitions" begin
    pm = independent_parts(alone(SOURCES.sparse))
    copy!(last(pm.parts[2].population_noise[1]), last(pm.parts[1].population_noise[1]))
    spikes = spikes_of!(pm)
    @test !is_uncorrelated(spikes[pm.slices[1][1], :], spikes[pm.slices[1][2], :])
end

@testset "rate of every quarter of the population: $name" for (name, rate) in (
        (:sparse, i -> 0.03), (:dense, i -> 0.5), (:sparse_rates, i -> 0.06 * (i - 1) / 255), (:dense_rates, i -> 0.001 + 0.399 * (i - 1) / 255))
    # Bernoulli draws with probability p_i per step: the SE of the mean count over n neurons is sqrt(sum p_i (1 - p_i) / steps) / n
    for owners in (nothing, random_owners)
        pm = independent_parts(alone(SOURCES[name]); assignment = owners === nothing ? nothing : [owners(256, 4)])
        spikes = spikes_of!(pm)
        for quarter in (1:64, 65:128, 129:192, 193:256)
            p = rate.(quarter) .* PDT
            SE = sqrt(sum(p .* (1 .- p)) / STEPS) / 64
            @test abs(mean(spikes[quarter, :]) - mean(p)) < SE_TOLERANCE * SE
        end
    end
end

@testset "rate of the populations with a moving rate" begin
    # The spikes given the probabilities of the step are independent: the SE follows from the mean probability. `pspike` is that of the slices.
    pm = independent_parts(alone(SOURCES.private_rates))
    counts, expected, variance = 0, 0.0, 0.0
    for _ in 1:STEPS, part in pm.parts
        PSM._step_populations!(part, Ref(PDT), part.time, false)
        p = Float64.(part.P[1].pspike)
        counts += count(part.P[1].fire)
        expected += sum(p)
        variance += sum(p .* (1 .- p))
    end
    @test abs(counts - expected) < SE_TOLERANCE * sqrt(variance)
end

# ---- streams -------------------------------------------------------------------------------------------------------------------

private_input(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 1kHz)), poisson_layers(E, I, :ge)...,
                       PoissonStimulus(I, :ge; param = PoissonFixed(rate = 1kHz))]
random_network(sources...; seed = 1, kwargs...) = source_network(sources...; seed, stimuli = private_input, kwargs...)

@testset "one stream per partition, stimulus and population" begin
    pm = independent_parts(random_network(SOURCES.sparse, SOURCES.dense_rates, SOURCES.common_rate, SOURCES.private_rates), 3)
    @test all(part -> first.(part.noise) == [1, 4] && first.(part.population_noise) == [1, 4, 6], pm.parts)
    words = UInt64[]
    streams = [last(entry) for part in pm.parts for entry in (part.noise..., part.population_noise...)]
    for stream in (streams..., pm.parts[1].rng)
        rng = copy(stream)
        append!(words, [rand(rng, UInt64) for _ in 1:10_000])
    end
    @test allunique(words)

    # the seeds of the stimuli do not depend on the populations: words of the common stream, partition, position of the stimulus
    for part in pm.parts, (position, stream) in part.noise
        common = pm.parts[1].rng
        seed = UInt64[common.s0, common.s1, common.s2, common.s3, part.id, position]
        @test stream == Random.seed!(copy(stream), seed)
    end
end

@testset "common draws are those of the serial run" begin
    # nothing private in the model: replicas, layers and turnover are on the common stream
    rule(EE) = [MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0), EE)]
    build() = source_network(SOURCES.common_rate; stimuli = (E, I) -> poisson_layers(E, I, :ge), meta = rule)
    A = run_serial!(build(); plastic = true)
    expected = copy(Random.default_rng())
    for owners in (nothing, random_owners)
        B = build()
        pm = run_partitions!(B, 3; plastic = true, streams = :independent, assignment = assign(B, 3, owners))
        @test isempty(differences(A, B, pm))
        gather!(pm)
        @test copy(Random.default_rng()) == expected
    end
end

@testset "private draws do not advance the common stream" begin
    layers(E, I) = poisson_layers(E, I, :ge)
    streams_after(sources...) = [part.rng for part in run_partitions!((net = source_network(sources...; stimuli = layers); Random.seed!(5); net), 3;
                                                                      streams = :independent).parts]
    with, without = streams_after(SOURCES.sparse, SOURCES.dense, SOURCES.private_rates), streams_after(SOURCES.sparse)
    @test allequal(with) && with == without
    # the draws of a common population do, equally in all partitions
    common = streams_after(SOURCES.sparse, SOURCES.common_rate)
    @test allequal(common) && common != without
end

# ---- reproducibility ----------------------------------------------------------------------------------------------------------

function activity(nparts; seed = 1, streams = :independent, kwargs...)
    net = random_network(SOURCES.sparse, SOURCES.dense_rates, SOURCES.common_rate, SOURCES.private_rates; seed)
    run_partitions!(net, nparts; streams, kwargs...)
    return [fire_events(p) for p in net.P]
end

@testset "reproducible for a seed and a number of partitions" begin
    first_run = activity(3)
    @test all(events -> !isempty(first(events)), first_run)
    @test activity(3; workers = 1) == first_run
    @test activity(3; chunks = [30.0f0, 50.0f0, 20.0f0]) == first_run
    @test activity(3; seed = 2) != first_run && activity(2) != first_run && activity(3; streams = :replay) != first_run
    @test activity(3; exchange = :block, chunks = [96.0f0]) == activity(3; chunks = [96.0f0])
    # one partition is the serial run
    @test activity(1) == activity(1; streams = :replay)
end

@testset "`seed` of a run sets the streams of the populations" begin
    events(net, pm; kwargs...) = (sim!(pm, 20.0f0; workers = 1, kwargs...); fire_events(net.P[1]))
    build(seed) = (net = source_network(SOURCES.sparse); Random.seed!(seed); (net, independent_parts(net, 3)))
    seeded = events(build(7)...)
    @test events(build(1)...; seed = 7) == seeded != events(build(1)...)
end

@testset "gather! continues on new numbers" begin
    # only private draws: the common stream has not moved
    function gathered(duration)
        net = alone(SOURCES.dense)
        gather!(run_partitions!(net, 4; streams = :independent, chunks = [duration]))
        return copy(Random.default_rng())
    end
    stream = gathered(20.0f0)
    @test gathered(20.0f0) == stream
    # the new stream depends on the state of the private ones: another past, another future
    @test gathered(20.1f0) != stream
    net = alone(SOURCES.dense)
    pm = independent_parts(net)
    @test stream != pm.parts[1].rng
    before = spikes_of!(pm; steps = 1000)
    copy!(Random.default_rng(), PSM._stream_after(pm.parts))
    after = spikes_of!(independent_parts(net); steps = 1000)
    @test is_uncorrelated(before, after)
end

@testset "partitions in different regimes are gathered as one population" begin
    # the rates of the last neurons are above the threshold of the dense regime, those of the first ones below it
    source(N) = PoissonPopulation(; N, name = "P", param = PoissonParameter(vcat(fill(20Hz, N ÷ 2), fill(500Hz, N - N ÷ 2))))
    net = alone(source)
    pm = run_partitions!(net, 2; streams = :independent)
    @test [part.P[1].spikes.fed for part in pm.parts] == [true, false]
    gather!(pm)
    P = net.P[1]
    @test !P.spikes.fed && P.fire == reduce(vcat, [part.P[1].fire for part in pm.parts])
    run_serial!(net; chunks = [1.0f0], time = Time(100.0f0))
    @test !P.spikes.fed && count(P.fire) > 0
end
