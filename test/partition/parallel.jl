#=
The keyword `parallel` of `sim!`, `train!` and `perturbation_test`: partition, run, `gather!`, or the serial run after a warning.

Inputs    models in every form that the serial functions accept, components that the partitions do not support, and wrong keywords.
Outputs   tests: the model, its clock, its records, the return value and the random stream are those of the serial run; one warning names all that is not
          supported, and the run is the serial one; a wrong keyword and an error during the run are errors.
=#
@isdefined(test_exact) || include("helpers.jl")

# ---- tools ----------------------------------------------------------------------------------------------------------------------

struct ParallelUnknownStimulus <: PSM.AbstractStimulus
    param::PSM.EmptyParam
    name::String
    records::Dict{Symbol,Any}
end
PSM.stimulate!(::ParallelUnknownStimulus, ::PSM.EmptyParam, ::Time, ::Float32) = nothing

const NPARALLEL = available_workers(3)
plastic_network(; kwargs...) = ei_network(; delay = :het, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(), μ_layer = 5.0, kwargs...)
as_model(net) = compose(; E = net.P[1], I = net.P[2], EE = net.C[1], EI = net.C[2], IE = net.C[3], II = net.C[4], inE = net.S[1], inI = net.S[2], silent = true)
as_network(model) = network(PSM._args_model((), model)...)

# Network, clock, value returned and random stream after `run(net; parallel, kwargs...)`, for the serial run and for `parallel = n`.
function compare_runs(build, run; n = NPARALLEL, kwargs...)
    outcomes = map((:off, n)) do parallel
        net = build()
        Random.seed!(3)
        value = run(net; parallel, kwargs...)
        (; net, value, stream = copy(Random.default_rng()), numbers = rand(4))
    end
    A, B = outcomes
    @test full_differences(A.net, B.net) == String[]
    @test (A.stream, A.numbers) == (B.stream, B.numbers)
    return A, B
end

# message of the `ArgumentError` thrown by `f()`
parallel_refusal(f) = try
    f()
    "no error"
catch e
    e isa ArgumentError ? e.msg : "unexpected $(typeof(e)): $(sprint(showerror, e))"
end

if NPARALLEL < 2
    @info "test/partition/parallel.jl: skipped, it needs 2 Julia threads"
    @test_skip "parallel runs"
else

# ---- every form of the two functions -------------------------------------------------------------------------------------------

@testset "vectors, dt = $dt, $f" for dt in TIME_STEPS, f in (sim!, train!)
    for start in (0.0, 2100e3)
        clocks = Time[]
        function run(net; parallel)
            time = Time(start; dt)
            push!(clocks, time)
            # two calls in a row
            f(net.P, net.C, net.S; dt, duration = 20.0f0, time, parallel)
            @test f(net.P, net.C, net.S; dt, duration = 15.0f0, time, parallel) === time
            return get_time(time)
        end
        A, B = compare_runs(plastic_network, run)
        @test A.value == B.value ≈ start + 35
        @test (clocks[1].t, clocks[1].tt) == (clocks[2].t, clocks[2].tt)
        @test !isempty(fire_events(A.net.P[1])[1])
    end
end

@testset "populations alone, and a clock of the function" begin
    build() = network([IF(; N = 100, name = "E", v = Float32.(range(-60, -55; length = 100))), PoissonPopulation(; N = 80, name = "X", param = PoissonParameter(50Hz))])
    A, B = compare_runs((Random.seed!(1); build), (net; parallel) -> get_time(sim!(net.P; duration = 10.0f0, parallel)))
    @test A.value == B.value == 10
    compare_runs((Random.seed!(1); build), (net; parallel) -> get_time(train!(net.P; duration = 10.0f0, parallel)))
end

@testset "models, $name" for (name, form) in (
    "sim!(model, duration)" => (m; kw...) -> sim!(m, 20ms; kw...), "sim!(; model, duration)" => (m; kw...) -> sim!(; model = m, duration = 20ms, kw...),
    "train!(model, duration)" => (m; kw...) -> train!(m, 20ms; dt = 0.1f0, kw...),
    "train!(; model, duration)" => (m; kw...) -> train!(; model = m, duration = 20ms, kw...))

    models = []
    function run(net; parallel)
        model = as_model(net)
        push!(models, model)
        return (form(model; parallel), form(model; parallel))
    end
    A, B = compare_runs(plastic_network, run)
    @test A.value == B.value && last(A.value) == 40
    @test get_time(models[1].time) == get_time(models[2].time) == 40
end

@testset "components added to a model" begin
    function run(net; parallel)
        model = compose(; E = net.P[1], I = net.P[2], silent = true)
        return sim!(net.C..., net.S...; model, duration = 20ms, parallel)
    end
    A, B = compare_runs(plastic_network, run)
    @test A.value == B.value == 20
end

@testset "records: continued, cleared, of a subset, of connections" begin
    function build()
        net = plastic_network()
        monitor!(net.C[1], [:W]; SAMPLE_SIZE...)
        monitor!(net.P[2], [(:v, [3, 1, 40])]; SAMPLE_SIZE...)
        return net
    end
    function run(net; parallel)
        time = Time()
        train!(net.P, net.C, net.S; duration = 10.0f0, time, parallel)
        # a serial run between two parallel ones
        train!(net.P, net.C, net.S; duration = 10.0f0, time)
        train!(net.P, net.C, net.S; duration = 10.0f0, time, parallel)
    end
    A, B = compare_runs(build, run)
    @test spiketimes(A.net.P[1]) == spiketimes(B.net.P[1])
    @test dense_samples(A.net.C[1], :W) == dense_samples(B.net.C[1], :W)
end

# ---- keywords of the serial functions ------------------------------------------------------------------------------------------

@testset "flush_subnormals = $flush" for flush in (true, false)
    # a quiet rate population, whose state decays into the subnormal numbers
    function build()
        X = Rate(N = 64)
        X.x .= range(-1, 1; length = 64)
        X.I .= 0
        return network([X])
    end
    A, B = compare_runs(build, (net; parallel) -> (sim!(net.P; dt = 0.1f0, duration = 300.0f0, flush_subnormals = flush, parallel); nothing); n = 2)
    @test any(issubnormal, A.net.P[1].x) == !flush
    @test A.net.P[1].x == B.net.P[1].x
    @test !get_zero_subnormals()
end

@testset "pbar and a local perturbation!" begin
    function run(net; parallel)
        silence = LocalPerturbation((; P, t, kwargs...) -> (5 < t < 9 && (P[1].v .-= 0.1f0)))
        redirect_stderr(devnull) do
            train!(net.P, net.C, net.S; duration = 20.0f0, pbar = true, perturbation! = silence, parallel)
        end
        return nothing
    end
    compare_runs(plastic_network, run)
end

@testset "exchange = :block for a run of any length" begin
    @test [PSM._longest_divisor(n, 8) for n in (80, 82, 83, 84, 800)] == [8, 2, 1, 7, 8]
    in_blocks(net; parallel, steps) = (sim!(net.P, net.C, net.S; dt = PDT, duration = PSM._duration_of(steps, PDT), parallel, exchange = :block); nothing)
    foreach(steps -> compare_runs(() -> ei_network(; delay = 8), in_blocks; steps), (80, 82, 83, 84))
    # the smallest of random delays is rarely a divisor of the run
    dt, delayed = 0.125f0, () -> ei_network(; delay = :het)
    compare_runs(delayed, (net; parallel) -> (sim!(net.P, net.C, net.S; dt, duration = 100ms, parallel, exchange = :block); nothing))

    # partitions with a fixed period say which one the run needs
    pm = partition(ei_network(; delay = 8)..., 2; dt = PDT, exchange = :block)
    @test occursin("`D = 7` is the longest one", parallel_refusal(() -> run_partitioned!(pm, 84; workers = 1)))
end

@testset "exchange and streams" begin
    build() = ei_network(; delay = 8)
    # without plasticity a run with an exchange period equals the serial one too
    compare_runs(build, (net; parallel, kwargs...) -> (sim!(net.P, net.C, net.S; dt = PDT, duration = Float32(80PDT), parallel, kwargs...); nothing); exchange = :block)
    compare_runs(build, (net; parallel, kwargs...) -> (sim!(net.P, net.C, net.S; dt = PDT, duration = Float32(80PDT), parallel, kwargs...); nothing);
                 exchange = :block, D = 4)

    # independent noise: the results of `partition` with this option
    noisy() = ei_network(; stimuli = (E, I) -> [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 3kHz))])
    A, B = noisy(), noisy()
    Random.seed!(5)
    sim!(A.P, A.C, A.S; dt = PDT, duration = 10.0f0, parallel = NPARALLEL, streams = :independent)
    Random.seed!(5)
    pm = partition(B.P, B.C, B.S, NPARALLEL; dt = PDT, streams = :independent)
    sim!(pm, 10.0f0; pin = false)
    gather!(pm)
    @test full_differences(A, B) == String[]
end

@testset "one partition, no step, and the number of steps" begin
    compare_runs(plastic_network, (net; parallel) -> (sim!(net.P, net.C, net.S; duration = 5.0f0, parallel); nothing); n = 1)
    # any function is accepted: the run is serial
    compare_runs(plastic_network, (net; parallel) -> (sim!(net.P, net.C, net.S; duration = 5.0f0, parallel, perturbation! = (; P, kw...) -> (P[1].v .-= mean(P[1].v))); nothing); n = 1)
    function pause(net; parallel)
        time = Time()
        foreach(duration -> sim!(net.P, net.C, net.S; duration, time, parallel), (5.0f0, 0.0f0, 5.0f0))
        return get_time(time)
    end
    A, B = compare_runs(plastic_network, pause)
    @test A.value == B.value == 10
    # the part of the duration that is shorter than a step is not simulated
    A, B = compare_runs(plastic_network, (net; parallel) -> get_time(sim!(net.P, net.C, net.S; dt = 0.125f0, duration = 5.07f0, parallel)))
    @test A.value == B.value == 5
end

# ---- not supported: one warning, and the serial run ----------------------------------------------------------------------------

# Warnings of `f()`.
function warnings_of(f)
    logger = Test.TestLogger(; min_level = PSM.Logging.Warn)
    PSM.Logging.with_logger(f, logger)
    return [record.message for record in logger.logs]
end

# A run of `net` with `parallel`: one warning that contains `names`, and the serial results.
function test_falls_back(build, names; kwargs...)
    messages = String[]
    function run(net; parallel, kw...)
        warnings = warnings_of(() -> sim!(net.P, net.C, net.S; dt = PDT, duration = 5.0f0, parallel, kw...))
        parallel === :off ? (@test isempty(warnings)) : append!(messages, warnings)
        return nothing
    end
    A, B = compare_runs(build, run; kwargs...)
    @test length(messages) == 1
    @test occursin("single thread", only(messages))
    @testset "$name" for name in names
        @test occursin(name, only(messages))
    end
    return A, B
end

function network_with_everything()
    Random.seed!(1)
    E, X = IF(; N = 100, name = "E"), Rate(; N = 80, name = "X")
    H = PSM.Population(HetRecParameter(); N = 100, name = "somas")
    monitor!(E, :fire; RATE_SIZE...)
    proto = Stimulus(BalancedParameter(; r0 = 2kHz, β = 3.0, τ = 5ms), E, :ge)
    few = PSM.BalancedStimulus(; GT = typeof(proto.ge), GIT = typeof(proto.gi), proto.param, name = "few", N = Int32(60), proto.ge, proto.gi, proto.r, proto.noise,
                               randcache_β = zeros(Float32, 60), proto.targets)
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 0.5), name = "EE")
    monitor!(EE, [:I]; sr = 1kHz)
    return network([E, X, H], [EE, FLSynapse(X, X; name = "force"), PINningSynapse(X, X; name = "pinned")],
                   [few, ParallelUnknownStimulus(PSM.EmptyParam(), "unknown", Dict{Symbol,Any}())])
end

@testset "one warning names all that is not supported" begin
    test_falls_back(network_with_everything, ["HetRec", "force", "pinned", "few", "ParallelUnknownStimulus", "monitor of I", "LocalPerturbation"];
                    perturbation! = (; P, t, kwargs...) -> (t == 1 && (P[1].v .-= mean(P[1].v))))
end

@testset "each of them alone: $name" for (name, components) in (
    "HetRec" => () -> [PSM.Population(HetRecParameter(); N = 100)], "FLSynapse" => () -> (X = Rate(; N = 80); [X, FLSynapse(X, X)]),
    "FLSparseSynapse" => () -> (X = Rate(; N = 80); [X, PSM.FLSparseSynapse(X, X; p = 0.5)]), "PINningSynapse" => () -> (X = Rate(; N = 80); [X, PINningSynapse(X, X)]),
    "PINningSparseSynapse" => () -> (X = Rate(; N = 80); [X, PSM.PINningSparseSynapse(X, X; p = 0.5)]))

    function build()
        Random.seed!(1)
        parts = components()
        return network(filter(x -> x isa PSM.AbstractPopulation, parts), filter(x -> x isa PSM.AbstractConnection, parts))
    end
    test_falls_back(build, [name])
end

@testset "an undeclared perturbation!, and a monitor" begin
    test_falls_back(plastic_network, ["LocalPerturbation"]; perturbation! = (; P, kwargs...) -> (P[1].v .-= mean(P[1].v) / 100))
    recorded() = (net = plastic_network(); monitor!(net.C[1], [:I]; sr = 1kHz); net)
    test_falls_back(recorded, ["monitor of I", "EE"])
end

@testset "two components with one identifier, a common vector" begin
    same_id() = (Random.seed!(1); E = IF(; N = 80, name = "E"); network([E, deepcopy(E)]))
    test_falls_back(same_id, ["same `id`"])
    vector = zeros(Float32, 80)
    common() = (Random.seed!(1); fill!(vector, 0); network([IF(; N = 80, name = "A", I = vector), IF(; N = 80, name = "B", I = vector)]))
    test_falls_back(common, ["the population A", "the population B"])
end

# What only the construction of the partitions, or the state of the model, shows.
@testset "wiring, rules without their synapse, and exchange by blocks" begin
    synapse(E; kwargs...) = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 1.0), name = "EE", kwargs...)
    population() = (Random.seed!(1); IF(; N = 100, name = "E"))
    replaced() = (E = population(); c = synapse(E); c.g = E.receptors.gaba; network([E], [c], [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 2kHz))]))
    test_falls_back(replaced, ["EE", "`g`"])
    outside() = (E = population(); network([E], [SynapseNormalization([synapse(E)]; param = MultiplicativeNorm(τ = 1ms), name = "norm")]))
    test_falls_back(outside, ["norm", "not in the model"])
    test_falls_back(() -> ei_network(; delay = :none), ["EE", "zero delay"]; exchange = :block)
    test_falls_back(() -> ei_network(; meta = EE -> [MetaPlasticity(RandomTurnover(τ = 1.0f0), EE)]), ["RandomTurnover"]; exchange = :block)

    # the second call finds the spikes of the first one in flight
    warnings = String[]
    function twice(net; parallel, kwargs...)
        clock = Time()
        for _ in 1:2
            append!(warnings, warnings_of(() -> sim!(net.P, net.C, net.S; dt = PDT, duration = Float32(80PDT), time = clock, parallel, kwargs...)))
        end
    end
    compare_runs(() -> ei_network(; delay = 8), twice; exchange = :block)
    @test occursin("spikes in flight", only(filter(contains("single thread"), warnings)))
end

@testset "a model without populations" begin
    nobody = network([])
    warnings = warnings_of(() -> @test get_time(sim!(nobody.P, nobody.C, nobody.S; duration = 1.0f0, parallel = 2)) == 1)
    @test occursin("no population", only(warnings))
    @test_throws "no population" partition(nobody.P, nobody.C, nobody.S, 2; dt = PDT)
end

# ---- errors ---------------------------------------------------------------------------------------------------------------------

@testset "wrong keywords are errors, and nothing runs" begin
    build() = ei_network(; delay = 8)
    net, time = build(), Time()
    v, stream = copy(net.P[1].v), copy(Random.default_rng())
    refused(; kwargs...) = parallel_refusal(() -> sim!(net.P, net.C, net.S; dt = PDT, duration = Float32(80PDT), time, kwargs...))

    @test occursin("neurons_per_thread", refused(; parallel = :auto, neurons_per_thread = 128))
    @test occursin("parallel", refused(; parallel = :on)) && occursin("parallel", refused(; parallel = 1.5)) && occursin("parallel", refused(; parallel = true))
    @test occursin("at least 1", refused(; parallel = 0))
    @test occursin("threads", refused(; parallel = Threads.nthreads() + 1))
    @test occursin("neurons_per_thread", refused(; parallel = 2, neurons_per_thread = 64))
    @test occursin("neurons_per_thread", PSM.with_neurons_per_thread(() -> refused(; parallel = 2), 64))
    @test occursin("exchange must be", refused(; parallel = 2, exchange = :never))
    @test occursin("streams must be", refused(; parallel = 2, streams = :none))
    @test occursin("D must be", refused(; parallel = 2, D = 4))
    @test occursin("between 1 and the smallest delay", refused(; parallel = 2, exchange = :block, D = 9))
    @test occursin("multiple of the exchange period", refused(; parallel = 2, exchange = :block, D = 7))
    @test occursin("pbar", refused(; parallel = 2, exchange = :block, pbar = true))
    @test occursin("perturbation!", refused(; parallel = 2, exchange = :block, perturbation! = LocalPerturbation((; kw...) -> nothing)))
    @test occursin("finite", refused(; parallel = 2, duration = Inf32))
    @test get_time(time) == 0 && net.P[1].v == v
    @test stream == Random.default_rng()
    tiny = network([IF(; N = 2)])
    NPARALLEL >= 3 && @test occursin("fewer neurons than partitions (3) in the population(s) $(tiny.P[1].name)", parallel_refusal(() -> sim!(tiny.P; parallel = 3)))

    # a wrong keyword is an error also when the model is not supported
    net = network_with_everything()
    @test occursin("D must be", parallel_refusal(() -> sim!(net.P, net.C, net.S; parallel = 2, D = 4)))
    # `neurons_per_thread = 0` switches the threads of the serial loops off for this run
    net = build()
    PSM.with_neurons_per_thread(() -> sim!(net.P, net.C, net.S; parallel = 2, neurons_per_thread = 0), 64)
end

@testset "an error during the run is an error" begin
    rate(t, v) = t > 3 ? error("my rate") : 1.0
    build() = (E = IF(; N = 100); network([E], [], [PoissonStimulus(E, :ge; param = PoissonVariable(; rate, variables = Dict{Symbol,Any}()))]))
    for parallel in (:off, 2)
        net = build()
        @test_throws "my rate" sim!(net.P, net.C, net.S; duration = 5.0f0, parallel)
    end
    # a function that is declared local and is not
    net = plastic_network()
    @test_throws "population E.v" sim!(net.P, net.C, net.S; duration = 5.0f0, parallel = 2,
                                       perturbation! = LocalPerturbation((; P, t, kw...) -> (t > 2 && (P[1].v .-= mean(P[1].v)))))
end

@testset "after an error the model may be saved" begin
    fail = LocalPerturbation((; t, kw...) -> (t > 2 && error("my message")))
    saved(model) = mktempdir(dir -> save_model(; model, path = dir, name = "after_error", info = (n = 1,)))
    net, time = plastic_network(), Time()
    model = (; pop = net.P, syn = net.C, stim = net.S, time)
    @test_throws "my message" sim!(net.P, net.C, net.S; duration = 5.0f0, time, parallel = 2, perturbation! = fail)
    @test saved(model) isa String

    # partitions of the user that have run before are still ahead of the model
    pm = partition(net.P, net.C, net.S, 2; dt = 0.125f0, time)
    sim!(pm, 1.0f0; pin = false)
    @test_throws "my message" sim!(net.P, net.C, net.S; duration = 5.0f0, time = Time(), parallel = 2, perturbation! = fail)
    @test_throws "gather!" saved(model)
end

# ---- perturbation_test ----------------------------------------------------------------------------------------------------------

@testset "perturbation_test, train = $train" for train in (false, true)
    trigger!(m) = (m.pop.E.v .-= 2.0f0; set_active!(m.stim.inI, false))
    inhibit = LocalPerturbation((; P, t, kwargs...) -> (t > 5 && (P[2].v .-= 0.1f0)))
    results = map((:off, NPARALLEL)) do parallel
        model = as_model(plastic_network())
        Random.seed!(2)
        (train ? train! : sim!)(model, 10ms)
        before = deepcopy(model)
        Random.seed!(3)
        perturbed = perturbation_test(model, 15ms; trigger!, perturbation! = inhibit, train, parallel)
        @test full_differences(as_network(before), as_network(model)) == String[]
        Random.seed!(3)
        @test perturbation_test(model, 15ms; trigger!, perturbation! = inhibit, train, parallel, add_records = "inhibited") === nothing
        (; model, perturbed)
    end
    A, B = results
    @test full_differences(as_network(A.perturbed), as_network(B.perturbed)) == String[]
    @test get_time(A.perturbed.time) == get_time(B.perturbed.time) == 25
    for key in (:v, :fire)
        a, b = (only(perturbation_windows(r.model.pop.E, key, "inhibited")) for r in results)
        @test (a.tstart, a.tend, a.data) == (b.tstart, b.tend, b.data)
    end
end

# ---- cost -----------------------------------------------------------------------------------------------------------------------

@testset "parallel = :off allocates as the serial loop" begin
    net, time = plastic_network(; monitors = Symbol[]), Time()
    loop!() = PSM._run!(PSM._sim_step!, net.P, net.C, net.S, 0.125f0, 1.0f0, time, nothing, false, nothing, true)
    loop() = @allocated loop!()
    off() = @allocated sim!(net.P, net.C, net.S; dt = 0.125f0, duration = 1.0f0, time, parallel = :off)
    loop(); off()
    # the options are passed on, nothing is prepared
    @test minimum(_ -> off(), 1:5) <= minimum(_ -> loop(), 1:5) + 64
end

end # of the tests that need two threads
