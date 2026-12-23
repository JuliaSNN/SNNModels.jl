#=
`BalancedStimulus` in partitions: Poisson input whose excitatory rate follows a random process, one per neuron or one for all (`same_input = true`).

Inputs    networks with balanced stimuli on point neurons, dendrites and relays, for fixed seeds.
Outputs   tests: `:replay` equals the serial run bit for bit; `:independent` gives private spikes with the mean, the variance and the correlations of the
          serial run, and one common rate where the stimulus has one.

Tolerances of the statistical tests: 4 standard errors, as in `independent_streams.jl`; the seeds are fixed.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")

balanced(p, targets...; kwargs...) = Stimulus(BalancedParameter(; r0 = 2kHz, β = 3.0, τ = 5ms, w = 0.7, wIE = 1.3, kwargs...), p, targets...)

# ---- the draws of the serial run -----------------------------------------------------------------------------------------------

const BALANCED_CASES = (
    "a rate per neuron" => (E, I) -> [balanced(E, :ge)],
    "one rate" => (E, I) -> [balanced(E, :ge; same_input = true)],
    "constant rate" => (E, I) -> [balanced(E, :ge; β = 0.0, kIE = 0.5)],
    "one target for both kinds" => (E, I) -> [balanced(I, :ge, :ge; wIE = -0.4), balanced(E, :ge)],
    "several stimuli share the stream" => (E, I) -> [
        PoissonStimulus(E, :ge; param = PoissonFixed(rate = 1kHz)), balanced(E, :ge; same_input = true), balanced(I, :ge; kIE = 0.3),
        poisson_layers(E, I, :ge)..., CurrentStimulus(I; param = CurrentNoise(I; I_dist = PSM.Normal(0.0, 50.0)))],
)

# state of the rates, which `gather!` writes back
rate_state(net) = [(s.r, s.noise) for s in net.S if s isa BalancedStimulus]

@testset "partitioned == serial: $name" for (name, stimuli) in BALANCED_CASES
    build(; kwargs...) = ei_network(; stimuli, kwargs...)
    for owners in (nothing, random_owners, descending_owners)
        test_exact(build; owners)
        test_exact(() -> build(; delay = :het, ltp = STDPGerstner()); owners, plastic = true)
    end
    test_exact(build; exchange = :block, chunks = [96.0f0], split = [36.0f0, 60.0f0], counts = (3,))
end

@testset "partitioned == serial: dendrites and relays" begin
    tripod() = (net = tripod_network(); push!(net.S, balanced(net.P[1], :glu, :gaba, :d1), balanced(net.P[1], :glu, :gaba, :s; same_input = true)); net)
    relay() = (net = relay_network(:layer); push!(net.S, balanced(net.P[1], :ge; kIE = 0.1)); net)
    for build in (tripod, relay), owners in (nothing, random_owners)
        test_exact(build; owners)
    end
end

@testset "written back and partitioned again, from $(start / 1000) s, dt = $dt, reset: $reset" for start in (0.0, 2100e3), dt in TIME_STEPS, reset in (false, true)
    build() = ei_network(; stimuli = last(last(BALANCED_CASES)))
    durations = (20.0, 20.0, 15.0)
    restart!(net, clock) = reset && reset_time!((; pop = net.P, syn = net.C, stim = net.S, time = clock))
    A, clock = build(), Time(start; dt)
    for (k, duration) in enumerate(durations)
        k > 1 && restart!(A, clock)
        run_serial!(A; chunks = [duration], dt, time = clock)
    end

    B, clock = build(), Time(start; dt)
    initial = deepcopy(rate_state(B))
    for (k, (duration, nparts, owners)) in enumerate(zip(durations, (3, 2), (random_owners, nothing)))
        k > 1 && restart!(B, clock)
        pm = run_partitions!(B, nparts; chunks = [duration], dt, time = clock, assignment = assign(B, nparts, owners))
        k == 1 && @test rate_state(B) == initial                                 # a run does not modify the original stimulus
        gather!(pm)
    end
    restart!(B, clock)
    run_serial!(B; chunks = [durations[3]], dt, time = clock)
    @test record_differences(A, B) == String[] && A.P[1].v == B.P[1].v
    @test rate_state(A) == rate_state(B) && rate_state(A) != initial
end

@testset "the target of a stimulus was replaced" begin
    net = ei_network(; stimuli = (E, I) -> [balanced(E, :ge)])
    s = net.S[1]
    net.S[1] = BalancedStimulus(; s.param, s.N, ge = copy(s.ge), s.gi, s.r, s.noise, s.targets)
    @test_throws "a target of the stimulus Balanced" partition(net..., 2; dt = PDT)
end

# ---- private streams ------------------------------------------------------------------------------------------------------------

const BALANCED_SEEDS = 1:5
unconnected(seed; N = 512, kwargs...) = begin
    E = IF(; N, name = "E")
    net = network([E], [], [balanced(E, :ge; w = 1.0, wIE = 1.0, kwargs...)])
    Random.seed!(seed)
    net
end

# Input (neurons x steps) of the two targets, without the neuron model.
function balanced_input(phase!, pops; steps = 1000)
    N = sum(p -> Int(p.N), pops)
    input = (glu = zeros(N, steps), gaba = zeros(N, steps))
    for t in 1:steps
        foreach(p -> foreach(x -> fill!(x, 0), p.receptors), pops)
        phase!()
        foreach(k -> input[k][:, t] = reduce(vcat, [p.receptors[k] for p in pops]), keys(input))
    end
    return input
end
serial_balanced(net) = balanced_input(() -> stimulate!(net.S[1], net.S[1].param, Time(), PDT), net.P)
function independent_balanced(net, nparts)
    pm = partition(net..., nparts; dt = PDT, streams = :independent)
    return balanced_input(() -> foreach(part -> PSM._run_stimuli!(part, Ref(PDT)), pm.parts), [part.P[1] for part in pm.parts]), pm
end

# Difference of the means of two samples of independent values, in standard errors.
standard_errors(a, b) = abs(mean(a) - mean(b)) / sqrt(var(a) / length(a) + var(b) / length(b))
per_neuron(f, x) = [f(row) for row in eachrow(x)]
no_correlation(a, b) = abs(cor(vec(a), vec(b))) < 4 / sqrt(length(a))

@testset "independent streams, a rate per neuron" begin
    serial = [serial_balanced(unconnected(seed)) for seed in BALANCED_SEEDS]
    parts = [first(independent_balanced(unconnected(seed), 4)) for seed in BALANCED_SEEDS]
    @test all(serial .!= parts)
    for target in (:glu, :gaba), statistic in (mean, var)
        # one value per neuron: the neurons are independent, the steps of one neuron are not
        a, b = (reduce(vcat, [per_neuron(statistic, x[target]) for x in inputs]) for inputs in (serial, parts))
        @test standard_errors(a, b) < 4
        # the fluctuations of the rate and a wrong rate of 3 % show
        @test standard_errors(a, 1.03 .* a) > 4
    end
    for x in parts, a in 1:4, b in 1:a-1
        slices = [128(k-1)+1:128k for k in 1:4]
        @test no_correlation(x.gaba[slices[a], :], x.gaba[slices[b], :])
        @test no_correlation(x.gaba[slices[a], :], x.glu[slices[b], :])
        # The rates have a time constant of 50 steps, which adds to the error of a correlation of the excitatory input: one value per neuron pair.
        pairs = [cor(x.glu[i, :], x.glu[j, :]) for (i, j) in zip(slices[a], slices[b])]
        @test abs(mean(pairs)) < 4 * std(pairs) / sqrt(length(pairs))
    end
end

@testset "independent streams, one rate for all neurons" begin
    # the rate moves by its whole range: the mean input of a step is that of all the partitions
    kwargs = (; same_input = true, β = 60.0)
    serial = [serial_balanced(unconnected(seed; kwargs...)) for seed in BALANCED_SEEDS]
    runs = [independent_balanced(unconnected(seed; kwargs...), 4) for seed in BALANCED_SEEDS]
    slices = [128(k-1)+1:128k for k in 1:4]
    course(x, neurons) = vec(mean(x.glu[neurons, :]; dims = 1))
    common(x) = [cor(course(x, slices[a]), course(x, slices[b])) for a in 1:4 for b in 1:a-1]
    for (x, (y, pm)) in zip(serial, runs)
        states = [(part.S[1].r, part.S[1].noise) for part in pm.parts]
        @test all(==(states[1]), states) && states[1] != ([2kHz], [0.0f0])
        # the mean input of 128 neurons follows the rate: correlations of 0.31 to 0.82 in these runs
        @test minimum(common(x)) > 0.25 && minimum(common(y)) > 0.25

        # given the rate, the spikes of two partitions are independent
        rest = [y.glu[r, :] .- course(y, r)' for r in slices]
        @test all(no_correlation(rest[a], rest[b]) for a in 1:4 for b in 1:a-1)
        @test all(no_correlation(y.gaba[slices[a], :], y.gaba[slices[b], :]) for a in 1:4 for b in 1:a-1)
        # Poisson spikes at this rate: their variance is their mean
        spread(z) = sum(var(z.glu; dims = 1)) / sum(mean(z.glu; dims = 1))
        @test abs(spread(x) - 1) < 0.02 && abs(spread(y) - 1) < 0.02
    end
    @test standard_errors([mean(common(x)) for x in serial], [mean(common(y)) for (y, _) in runs]) < 4
    # control: with a rate per neuron the same correlations are at most 0.11
    control = [first(independent_balanced(unconnected(seed; β = 60.0), 4)) for seed in BALANCED_SEEDS]
    @test all(x -> maximum(common(x)) < 0.15, control)

    # one value per seed: the rate is the same for all the neurons of a run
    for statistic in (mean, var)
        @test standard_errors([statistic(x.glu) for x in serial], [statistic(y.glu) for (y, _) in runs]) < 4
    end
    @test abs(mean(mean(y.gaba) for (y, _) in runs) - 2 * PDT) < 4 * sqrt(2 * PDT / (512 * 1000 * 5))
end

@testset "the common rate follows the process of the serial stimulus" begin
    for (β, τ, r0) in ((0.0, 50ms, 1kHz), (3.0, 5ms, 2kHz), (40.0, 20ms, 0.5kHz)), dt in TIME_STEPS
        s = unconnected(1; N = 8, β, τ, r0, same_input = true).S[1]
        r, noise = s.r[1:1], s.noise[1:1]
        equal = map(1:2000) do _
            stimulate!(s, s.param, Time(), dt)
            PSM._common_rate!(r, noise, s.param, s.randcache_β[1], dt)            # with the number that the serial stimulus has drawn
            (r[1], noise[1]) === (s.r[1], s.noise[1])
        end
        @test all(equal) && r[1] != Float32(r0)
    end
end

@testset "independent streams: reproducible, and written back" begin
    for same_input in (false, true)
        run(seed; nparts = 3, workers = 1, chunks = [40.0f0]) = begin
            net = ei_network(; seed, stimuli = (E, I) -> [balanced(E, :ge; same_input), poisson_layers(E, I, :ge)...])
            clock = Time()
            net, run_partitions!(net, nparts; workers, chunks, streams = :independent, time = clock), clock
        end
        A, pm, clock = run(1)
        B, _, _ = run(1; workers = available_workers(3), chunks = [15.0f0, 25.0f0])
        @test record_differences(A, B) == String[]
        @test !isempty(record_differences(A, run(1; nparts = 2)[1]))
        gather!(pm)
        s = A.S[1]
        @test s.r[1] != 2kHz && (same_input ? all(==(2.0f0), s.r[2:end]) : length(unique(s.r)) == 300)
        run_serial!(A; chunks = [10.0f0], time = clock)
        @test get_time(clock) ≈ 50
    end
end

@testset "bytes per step" begin
    for (_, stimuli) in BALANCED_CASES, owners in (nothing, random_owners), streams in (:replay, :independent)
        @test partitioned_bytes(ei_network(; stimuli), false; owners, streams) == 0
    end
end
