# What the partition runner refuses, with an `ArgumentError` that names the component, and what a run must leave unchanged.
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
    for p in (Rate(N = 20), SigmoidRate(N = 20), WilsonCowan(N = 20), Identity(N = 20), PoissonPopulation(N = 20))
        @test occursin(string(nameof(typeof(p))), refusal(() -> split_network(network([p]))))
    end
    # its somas read dendrites of other neurons and it draws its spikes
    @test occursin("HetRec", refusal(() -> split_network(network([PSM.Population(HetRecParameter(); N = 20)]))))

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
