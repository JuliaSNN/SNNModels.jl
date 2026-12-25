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
struct UnknownTurnover <: TurnoverParam end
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
    @test occursin("turnover rule UnknownTurnover", refusal(() -> split_network(network([E], [EE, MetaPlasticity(UnknownTurnover(), EE)]))))
    outside = SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))
    @test occursin("not in the model", refusal(() -> split_network(network([E], [outside]))))
    monitor!(EE, [:W])
    @test split_network(network([E], [EE])) isa PartitionedModel          # the weights of a connection can be recorded
end

@testset "FORCE connections are refused by name" begin
    X = Rate(N = 20)
    for connection in (FLSynapse(X, X), PSM.FLSparseSynapse(X, X; p = 0.5), PINningSynapse(X, X), PSM.PINningSparseSynapse(X, X; p = 0.5))
        message = refusal(() -> split_network(network([X], [connection])))
        @test occursin("of type $(nameof(typeof(connection))) is not supported: every step sums over all its neurons", message)
        @test occursin("neurons_per_thread", message)
    end
end

@testset "rates and an exchange period" begin
    X, S, E = Rate(N = 20), SigmoidRate(N = 20), IF(N = 20)
    dense = ones(Float32, 20, 20)
    for connection in (RateSynapse(X, X; conn = dense, name = "XX"), RateSpikeSynapse(S, E, :ge; conn = dense, name = "SE"))
        message = refusal(() -> split_network(network([X, S, E], [connection]); exchange = :block))
        @test occursin(connection.name, message) && occursin("rates, which have no delay", message)
    end
    @test occursin("zero delay", refusal(() -> split_network(network([X, E], [SpikeRateSynapse(E, X; conn = dense)]); exchange = :block)))
end

@testset "monitors on a turnover rule are refused by name" begin
    net = ei_network(; meta = EE -> [MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0), EE; name = "turnover")])
    @test split_network(net) isa PartitionedModel
    monitor!(net.C[5], [:p_rewire])
    message = refusal(() -> split_network(net))
    @test occursin("monitors on the connection turnover (Turnover)", message) && occursin("whole synapse", message)
end

@testset "a stimulus with N smaller than its population is refused" begin
    E = IF(N = 100, name = "E")
    proto = Stimulus(BalancedParameter(; r0 = 2kHz, β = 3.0, τ = 5ms, w = 0.7, wIE = 1.3), E, :ge)
    few = PSM.BalancedStimulus(; GT = typeof(proto.ge), GIT = typeof(proto.gi), param = proto.param, name = "few", N = Int32(60), ge = proto.ge, gi = proto.gi,
                               r = proto.r, noise = proto.noise, randcache_β = rand(Float32, 60), targets = proto.targets)
    for streams in (:replay, :independent)
        message = refusal(() -> split_network(network([E], AbstractConnection[], AbstractStimulus[few]); streams))
        @test occursin("few", message) && occursin("N = 60", message) && occursin("100", message)
    end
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
    @test_throws MethodError PSM._run_worker!(pm, 1:1, 1, barrier, false, FaultyCores())
    # the other worker then leaves the barrier with an error; without the flag it would wait for ever
    aborted = barrier.aborted.value == 1
    @test aborted
    aborted && @test_throws "another worker failed or was interrupted" PSM.barrier_wait!(barrier)
end
