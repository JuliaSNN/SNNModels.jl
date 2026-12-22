#=
What the partition runner refuses, with an `ArgumentError` that names the component, and the options of `partition` and of a run.

Inputs    unsupported components, monitors and options.
Outputs   tests of the messages, and of what happens when a worker fails.
=#
@isdefined(test_exact) || include("helpers.jl")

struct UnknownStimulus <: PSM.AbstractStimulus
    name::String
    records::Dict{Symbol,Any}
end
struct UnknownPopulation <: PSM.AbstractPopulation
    name::String
    id::String
    N::Int
end

# message of the `ArgumentError` thrown by `f()`; any other outcome is returned as text that no test expects
refusal(f) = try
    f()
    "no error"
catch e
    e isa ArgumentError ? e.msg : "unexpected $(typeof(e)): $(sprint(showerror, e))"
end
split_network(net, nparts = 2; kwargs...) = partition(net.P, net.C, net.S, nparts; dt = PDT, kwargs...)

@testset "slices" begin
    for N in (1, 7, 16, 75, 300, 1000), nparts in 1:min(N, 9), align in (1, 3, 16, 128)
        slices = PSM._slices(N, nparts, align)
        @test reduce(vcat, slices) == 1:N
        @test length(slices) == nparts && all(!isempty, slices)
    end
    @test all(r -> (first(r) - 1) % 16 == 0, PSM._slices(300, 8, 16))
    @test occursin("cannot be split", refusal(() -> PSM._slices(3, 4)))
    @test occursin("at least 1", refusal(() -> PSM._slices(3, 0)))
end

@testset "slices too short for exact results are announced" begin
    @test_logs (:warn, r"rounding errors") match_mode = :any split_network(ei_network(; N = 160), 8)
    @test_logs split_network(ei_network(; N = 320), 2)
end

@testset "unsupported components are named" begin
    @test occursin("UnknownStimulus", refusal(() -> split_network(network([IF(N = 20)], [], [UnknownStimulus("u", Dict())]))))
    @test occursin("UnknownPopulation", refusal(() -> split_network(network([UnknownPopulation("u", "u", 20)]))))
    E = IF(N = 20)
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.5, μ = 1.0))
    balanced = Stimulus(BalancedParameter(r0 = 1kHz), E, :ge)
    @test occursin("BalancedStimulus", refusal(() -> split_network(network([E], [], [balanced]))))
    activity = MetaPlasticity(ActivityDependentTurnover(τ = 50.0f0), EE)
    @test occursin("ActivityDependentTurnover", refusal(() -> split_network(network([E], [EE, activity]))))
    outside = SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))
    @test occursin("not in the model", refusal(() -> split_network(network([E], [outside]))))
    monitor!(EE, [:W])
    @test occursin("monitors on the connection", refusal(() -> split_network(network([E], [EE]))))
end

@testset "connections of rate units are refused by name" begin
    X, Y, E = Rate(N = 20), Rate(N = 20), IF(N = 20)
    dense = ones(Float32, 20, 20)
    for (connection, reason) in (
            (RateSynapse(X, Y; conn = dense), "reads the rates of all its presynaptic neurons"),
            (RateSpikeSynapse(SigmoidRate(N = 20), E, :ge; conn = dense), "reads the rates of all its presynaptic neurons"),
            (FLSynapse(X, X), "reads the rates of all its presynaptic neurons"),
            (PSM.FLSparseSynapse(X, X; p = 0.5), "reads the rates of all its presynaptic neurons"),
            (PINningSynapse(X, X), "reads the rates of all its presynaptic neurons"),
            (PSM.PINningSparseSynapse(X, X; p = 0.5), "reads the rates of all its presynaptic neurons"),
            (SpikeRateSynapse(E, X; conn = dense), "splits SpikingSynapse only"))
        message = refusal(() -> split_network(network([X, Y, E], [connection])))
        @test occursin(string(nameof(typeof(connection))), message) && occursin(reason, message)
    end
end

@testset "monitors on a rule are refused by name: $name" for (name, key, rule) in (
        ("normalisation (SynapseNormalization)", :W0, EE -> SynapseNormalization([EE]; name = "normalisation", param = MultiplicativeNorm(τ = 20ms))),
        ("AggregateScaling", :Wt, EE -> AggregateScaling(300, [EE];
                                                         param = AggregateScalingParameter(300, 10Hz; τ = 10ms, Wmin = 0.01, Wmax = 5.0))),
        ("turnover (Turnover)", :p_rewire, EE -> MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0), EE; name = "turnover")))
    net = ei_network(; meta = EE -> [rule(EE)])
    @test split_network(net) isa PartitionedModel
    monitor!(net.C[5], [key])
    message = refusal(() -> split_network(net))
    @test occursin("monitors on the connection $name", message)
end

@testset "a component on a population outside the model is named" begin
    inside, outside = IF(N = 64, name = "inside"), IF(N = 64, name = "outside")
    synapse(pre, post) = SpikingSynapse(pre, post, :ge; conn = (p = 0.1, μ = 1.0), name = "EF")
    for (pre, post) in ((outside, inside), (inside, outside))
        @test occursin("EF", refusal(() -> split_network(network([inside], [synapse(pre, post)]))))
    end
    stimulus = PoissonStimulus(outside, :ge; param = PoissonFixed(rate = 1kHz), name = "input")
    @test occursin("input", refusal(() -> split_network(network([inside], [], [stimulus]))))
end

@testset "a common layer declared as private noise is named" begin
    E = IF(N = 64)
    layer = Stimulus(PoissonLayer(10Hz, N = 100), E, :ge; conn = (p = 0.1, μ = 1.0), name = "layer")
    message = refusal(() -> PSM._slice_stimulus(layer, layer.param, E, PSM._slice_population(E, 1:32), 1:32, Xoshiro(1)))
    @test occursin("layer", message) && occursin("CommonDraws", message)
end

@testset "exchange" begin
    undelayed, delayed = ei_network(; delay = :none), ei_network(; delay = 8)
    @test split_network(delayed).exchange === :in_step                       # the default
    @test split_network(delayed; exchange = :block).D == 8
    @test occursin("zero delay", refusal(() -> split_network(undelayed; exchange = :block)))
    @test occursin("exchange must be", refusal(() -> split_network(delayed; exchange = :never)))
    @test occursin("D must be", refusal(() -> split_network(delayed; D = 4)))
    @test occursin("between 1 and the smallest delay", refusal(() -> split_network(delayed; exchange = :block, D = 9)))
    @test min_delay_steps(undelayed.C, PDT) == 0 && min_delay_steps(delayed.C, PDT) == 8
end

@testset "run options" begin
    pm = split_network(ei_network(; delay = 8))
    run(; kwargs...) = refusal(() -> sim!(pm, 1.0f0; workers = 1, pin = false, kwargs...))
    @test occursin("perturbation!", run(; perturbation! = (; kwargs...) -> nothing))
    @test occursin("pbar", run(; pbar = true))
    @test occursin("neurons_per_thread", run(; neurons_per_thread = 64))
    @test occursin("workers", run(; workers = 3))
    many = split_network(ei_network(), Threads.nthreads() + 1)
    @test occursin("Julia threads", refusal(() -> sim!(many, 1.0f0; pin = false)))
    @test occursin("neurons_per_thread", refusal(() -> PSM.with_neurons_per_thread(() -> split_network(ei_network()), 128)))
    block = split_network(ei_network(; delay = 8); exchange = :block)
    @test occursin("multiple of the exchange period", refusal(() -> run_partitioned!(block, 9; workers = 1)))
end

@testset "a failing worker stops the others" begin
    with_threads(3, "error in one of three workers") do
        pm = split_network(ei_network(), 3)
        resize!(pm.parts[2].P[1].v, 3)                                       # breaks the integration of partition 2
        run = Threads.@spawn try
            sim!(pm, 20.0f0; workers = 3, pin = false)
            false
        catch
            true
        end
        @test timedwait(() -> istaskdone(run), 60.0) === :ok
        @test istaskdone(run) && fetch(run)
    end
end

# Cores of a worker that cannot be pinned.
struct FaultyCores <: AbstractVector{Int} end          # has no size: any use of it is an error

@testset "a failure in the set-up of a worker stops the others" begin
    barrier = PSM.PartitionBarrier(2)
    pm = split_network(ei_network(), 2)
    @test_throws MethodError PSM._run_worker!(pm, 1, 1:1, 1, barrier, false, FaultyCores())
    # the other worker then leaves the barrier with an error; without the flag it would wait for ever
    aborted = barrier.aborted.value == 1
    @test aborted
    aborted && @test_throws "another worker failed" PSM.barrier_wait!(barrier)
end
