#=
Random models and random sequences of runs: the partitions give the state of the serial run.

Purpose   the other tests take one feature at a time; here they meet: rules, delays, synapses without entries, turnover, monitors, exchange by blocks, resets, cleared
          records, runs without a step, another time step, waiting spikes, `parallel` and `perturbation!`.
Inputs    seeds. A seed gives a model (`random_model`) and a sequence of operations (`random_sequence`), always the same ones.
Outputs   tests: after every `gather!` and at the end of a serial continuation the whole state (`full_differences`), the clock and the random stream are those of the
          serial run. To look at one case: `compare_sequence(seed; verbose = true)`.

The types of the components are few, so that the time goes into runs and not into compilation. The models whose rounding depends on the slices are left out.
=#
@isdefined(test_exact) || include("helpers.jl")

const SEEDS = 1:150

pick(rng, choices) = choices[rand(rng, eachindex(choices))]
chance(rng, p) = rand(rng) < p

# ---- models ---------------------------------------------------------------------------------------------------------------------------------

# Long-term and short-term rule. The triplet rule does not read one of its traces with this value.
const RULES = ((NoLTP(), NoSTP()), (STDPTriplet(A3_minus = 0.0f0), NoSTP()),
               (STDPGerstner(A_pre = 1.0f-2, A_post = -1.0f-2), MarkramSTPParameterTimestep(τD = 60.0f0, τF = 200.0f0)))

# Weights in the shapes that matter for the slices: a partition may get all of the synapses, or none.
function random_weights(rng, npost, npre, μ)
    shape = pick(rng, (:sparse, :sparse, :sparse, :empty, :one, :last_neuron))
    W = shape === :empty ? PSM.spzeros(Float32, npost, npre) : shape === :one ? PSM.sparse([rand(rng, 1:npost)], [rand(rng, 1:npre)], [1.0f0], npost, npre) :
        shape === :last_neuron ? PSM.sparse(fill(npost, npre), 1:npre, rand(rng, Float32, npre), npost, npre) : PSM.sprand(rng, Float32, npost, npre, 0.15)
    W.nzval .*= Float32(μ)
    return W
end

function random_delay(rng, by_blocks::Bool, has_rules::Bool)
    by_blocks && return pick(rng, (PSM.Distributions.Dirac(1.0f0), PSM.Uniform(0.41f0, 1.6f0)))      # at least 4 steps of 0.1 ms
    has_rules && return pick(rng, (PSM.Distributions.Dirac(1.0f0), PSM.Uniform(0.0f0, 1.6f0), PSM.Uniform(0.5f0, 1.5f0)))
    return pick(rng, (nothing, PSM.Distributions.Dirac(1.0f0), PSM.Uniform(0.0f0, 1.6f0), PSM.Uniform(0.5f0, 1.5f0)))
end

"""
    random_model(seed, by_blocks) -> (; P, C, S)

Populations X (Poisson), E (`IF`) and G (`GLIF` with alpha receptors, a matrix) with random synapses, rules, stimuli and monitors. `by_blocks`: all synapses have a
delay and nothing is refused with `exchange = :block`.
"""
function random_model(seed, by_blocks::Bool)
    rng = Xoshiro(seed)
    Random.seed!(seed)
    sizes = [pick(rng, (12, 13, 31, 33, 64, 100)) for _ in 1:3]
    X = PoissonPopulation(; N = sizes[1], name = "X", param = PoissonParameter(pick(rng, (30Hz, 500Hz))))
    E = IF(; N = sizes[2], name = "E")
    G = GLIF(; N = sizes[3], name = "G", param = GLIFParameter(pick(rng, (1, 3))), synapse = alpha_synapse())

    target(p) = p === E ? (pick(rng, (:ge, :gi)), 3.0) : (pick(rng, (:r1, :r2)), 60.0)
    C = PSM.AbstractConnection[]
    for (k, (pre, post)) in enumerate(((X, E), (E, E), (E, G), (G, E)))
        chance(rng, 0.8) || continue
        field, μ = target(post)
        conn = random_weights(rng, Int(post.N), Int(pre.N), μ)
        LTPParam, STPParam = post === E ? pick(rng, RULES) : first(RULES)
        delay_dist = random_delay(rng, by_blocks, !(LTPParam isa NoLTP))
        push!(C, SpikingSynapse(pre, post, field; conn, delay_dist, LTPParam, STPParam, name = "C$k"))
    end
    if chance(rng, 0.6)                                                          # receptors and delays per synapse
        n = pick(rng, (1, 200))
        delays = by_blocks ? (fill(1.0f0, n), Float32.(rand(rng, 4:12, n) ./ 10)) : (nothing, fill(0.5f0, n), Float32.(rand(rng, 0:9, n) ./ 10))
        push!(C, SpikingSynapse(G, G; i = rand(rng, 1:sizes[3], n), j = rand(rng, 1:sizes[3], n), w = 40 .* randn(rng, Float32, n), receptor = rand(rng, 1:2, n),
                                delaytime = pick(rng, delays), name = "GG"))
    end
    for c in filter(c -> c.name != "GG" && !isempty(c.W), C)
        if chance(rng, 0.2)
            push!(C, SynapseNormalization([c]; param = MultiplicativeNorm(τ = 2ms), name = "norm $(c.name)"))
        elseif !by_blocks && chance(rng, 0.4)
            push!(C, MetaPlasticity(pick(rng, (RandomTurnover(τ = 3.0f0, μ = 1.0f0), ActivityDependentTurnover(τ = 4.0f0, μ = 1.0f0, τpre = 10.0f0, τpost = 10.0f0))), c;
                                    name = "turnover $(c.name)"))
        end
    end

    rate(t, v) = (v[:x] = 0.9 * v[:x] + 0.3; v[:x])
    S = PSM.AbstractStimulus[
        pick(rng, (() -> PoissonStimulus(E, :ge; param = PoissonFixed(rate = 2kHz, μ = 4.0f0), name = "fixed"),
                   () -> PoissonStimulus(E, :ge; param = PoissonVariable(; rate, variables = Dict{Symbol,Any}(:x => 1.0), μ = 4.0f0), name = "variable")))(),
        pick(rng, (() -> PSM.PoissonStimulusLayer(G, :r1; param = PoissonLayer(40Hz; N = 50), conn = random_weights(rng, sizes[3], 50, 300.0), name = "layer"),
                   () -> Stimulus(SpikeTimeParameter(sort(60 .* rand(rng, 300)), rand(rng, 1:50, 300)), G, :r1; conn = random_weights(rng, sizes[3], 50, 300.0), N = 50,
                                  name = "times")))()]

    settings() = (; sr = pick(rng, (1000Hz, 333Hz, 10kHz)), monitor_time = 200ms)
    foreach(p -> monitor!(p, :fire; monitor_rate = 500Hz, monitor_time = 200ms), (X, E, G))
    monitor!(E, [chance(rng, 0.5) ? :v : (:v, [3, 1])]; settings()...)
    monitor!(S[1], [:g]; settings()...)
    for c in C
        c isa SpikingSynapse && c.name != "GG" && !isempty(c.W) && !any(t -> t isa PSM.Turnover && t.synapse === c, C) && monitor!(c, [:W]; settings()...)
    end
    return network([X, E, G], C, S)
end

# ---- sequences of operations -----------------------------------------------------------------------------------------------------------------

"""
    random_sequence(seed, by_blocks) -> Vector of (operation, arguments...)

Operations on a model: `(:serial, plastic, n)` and `(:parallel, plastic, n)` runs of `n` steps, `(:partition, nparts)`, `(:run, plastic, n, merge)` and
`(:perturbed, plastic, n)` runs of the partitions, `(:gather,)`, `(:reset,)` of the model, `(:reset_clock,)`, `(:clear,)` and `(:step, dt)`. A run of the
partitions is always followed by a `:gather` before the model is used.
"""
function random_sequence(seed, by_blocks::Bool)
    rng = Xoshiro(seed + 1000)
    steps() = pick(rng, (0, 8, 60, 100))
    plastic() = by_blocks ? true : chance(rng, 0.75)                             # by blocks a short-term rule asks for one mode in all runs
    sequence = Any[]
    by_blocks || chance(rng, 0.5) && push!(sequence, (:serial, plastic(), steps()))
    for _ in 1:(by_blocks ? 1 : 2)                                                # a model with spikes in flight cannot be split by blocks again
        push!(sequence, (:partition, rand(rng, 2:5)))
        for _ in 1:2
            push!(sequence, (:run, plastic(), steps(), chance(rng, 0.6)))
            chance(rng, 0.25) && append!(sequence, [(:clear,), (:reset,)])        # after a warm-up
            by_blocks || chance(rng, 0.3) && push!(sequence, (:perturbed, plastic(), 30))
            by_blocks || chance(rng, 0.2) && append!(sequence, [(:reset_clock,), (:run, true, 20, true)])   # seen at the next step
            chance(rng, 0.3) && append!(sequence, [(:gather,), (:run, plastic(), 40, false)])       # the partitions go on after a `gather!`
        end
        push!(sequence, (:gather,))
        by_blocks && continue
        chance(rng, 0.4) && append!(sequence, [(:step, 0.2f0), (:partition, 2), (:run, true, 0, true), (:gather,), (:parallel, true, 0), (:step, 0.1f0)])
        chance(rng, 0.5) && push!(sequence, (:parallel, plastic(), 30))
        chance(rng, 0.5) && push!(sequence, (:serial, plastic(), 20))
    end
    return push!(sequence, (:serial, true, 60))
end

const LOWERED = LocalPerturbation((; P, C, t, kwargs...) -> (t > 1 && (P[2].v .-= 0.05f0); nothing))

"""
    compare_sequence(seed; verbose = false) -> (names of what differs, number of spikes)

Make the operations of `seed` on two equal models, on one of them with the serial functions only.
"""
function compare_sequence(seed; verbose = false)
    by_blocks = seed % 4 == 0
    serial, model = random_model(seed, by_blocks), random_model(seed, by_blocks)
    clocks, streams = (Time(; dt = 0.1f0), Time(; dt = 0.1f0)), (Xoshiro(seed), Xoshiro(seed))
    as_model(net, time) = (; pop = net.P, syn = net.C, stim = net.S, time)
    dt, pm = 0.1f0, nothing

    # a run of one of the two models on its own random stream
    function run!(k, net, plastic, n; kwargs...)
        copy!(Random.default_rng(), streams[k])
        (plastic ? train! : sim!)(net.P, net.C, net.S; dt, duration = n * Float64(dt), time = clocks[k], kwargs...)
        copy!(streams[k], Random.default_rng())
    end
    function split(nparts)
        copy!(Random.default_rng(), streams[2])
        has_synapses = any(c -> c isa SpikingSynapse && !isempty(c.W), model.C)
        exchange = by_blocks && has_synapses ? (; exchange = :block, D = 4) : (;)
        return partition(model.P, model.C, model.S, nparts; dt, time = clocks[2], exchange...)
    end

    for (operation, arguments...) in random_sequence(seed, by_blocks)
        verbose && println(operation, " ", arguments)
        if operation === :partition
            pm = split(only(arguments))
        elseif operation === :run || operation === :perturbed
            plastic, n = arguments
            perturbation! = operation === :perturbed ? LOWERED : nothing
            run!(1, serial, plastic, n; perturbation!)
            run_partitioned!(pm, n; plastic, workers = 1, perturbation!, merge = operation === :perturbed || arguments[3])
        elseif operation === :gather
            gather!(pm)
            copy!(streams[2], Random.default_rng())
        elseif operation === :serial
            run!(1, serial, arguments...)
            run!(2, model, arguments...)
        elseif operation === :parallel
            run!(1, serial, arguments...)
            run!(2, model, arguments...; parallel = min(2, Threads.nthreads()))
        elseif operation === :reset
            reset_time!(as_model(serial, clocks[1])); reset_time!(as_model(model, clocks[2]))
        elseif operation === :reset_clock
            foreach(reset_time!, clocks)
        elseif operation === :clear
            foreach(clear_records!, (serial.P, serial.C, serial.S, model.P, model.C, model.S))
        elseif operation === :step
            dt = only(arguments)
        end

        operation in (:gather, :serial, :parallel) || continue
        different = full_differences(serial, model)
        streams[1] == streams[2] || push!(different, "random stream")
        (clocks[1].t, clocks[1].tt) == (clocks[2].t, clocks[2].tt) || push!(different, "clock")
        isempty(different) || return different, 0
    end
    return String[], sum(p -> length(first(fire_events(p))), serial.P)
end

@testset "random models" begin
    active = 0
    for seed in SEEDS
        different, spikes = compare_sequence(seed)
        @test (seed, different) == (seed, String[])
        active += spikes > 0
    end
    @test active > length(SEEDS) ÷ 2                                          # quiet models would agree in any case
end
