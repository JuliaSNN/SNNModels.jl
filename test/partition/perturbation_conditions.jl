#=
`perturbation_tests`: several perturbed copies of one model, each divided among the threads or several at the same time.

Inputs    a plastic network after a baseline, and conditions with a `trigger!`, a `perturbation!`, both or none.
Outputs   tests: every way of using the threads gives the models, the archive and the random stream of the serial one; the model is not changed but for its
          archive; how many copies exist at once; errors name the condition; wrong requests are refused before anything runs.
=#
@isdefined(test_exact) || include("helpers.jl")

# ---- tools ----------------------------------------------------------------------------------------------------------------------

const NTESTS = available_workers(3)

function baseline_model(; monitors = [:v])
    net = ei_network(; delay = :het, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(), μ_layer = 5.0, monitors,
                     stimuli = (E, I) -> [poisson_layers(E, I, :ge; μ = 5.0)..., PoissonStimulus(E, :ge; param = PoissonFixed(rate = 500Hz))])
    model = compose(; E = net.P[1], I = net.P[2], EE = net.C[1], EI = net.C[2], IE = net.C[3], II = net.C[4], inE = net.S[1], inI = net.S[2],
                    private = net.S[3], silent = true)
    Random.seed!(2)
    train!(model, 10ms)
    return model
end
network_of(model) = network(PSM._args_model((), model)...)
model_differences(A, B) = [full_differences(network_of(A), network_of(B)); get_time(A.time) == get_time(B.time) ? String[] : ["clock"]]

inhibit = LocalPerturbation((; P, t, kwargs...) -> (t > 5 && (P[2].v .-= 0.1f0)))
kick!(m) = (m.pop.E.v .-= 2.0f0)
# the draws of the trigger come from the stream of the condition
jitter!(m) = (m.pop.E.v .+= randn(Float32, m.pop.E.N))
const CONDITIONS = (; control = (;), kick = (; trigger! = kick!), inhibited = (; perturbation! = inhibit), both = (; trigger! = jitter!, perturbation! = inhibit),
                    again = (;))

# Message of the exception thrown by `f()`.
message_of(f) = try
    f()
    "no error"
catch e
    sprint(showerror, e)
end
function warnings_of(f)
    logger = Test.TestLogger(; min_level = PSM.Logging.Warn)
    PSM.Logging.with_logger(f, logger)
    return [record.message for record in logger.logs]
end

windows(model, name) = [(w.tstart, w.tend, w.data) for c in [model.pop.E, model.pop.I], key in (:v, :fire) for w in perturbation_windows(c, key, name)]

# (; parallel, distribute) of every way that this session has the threads for
modes() = [(; parallel = :off), (; parallel = 1, distribute = :conditions), (; parallel = 1), (; parallel = :off, distribute = :conditions),
           ((; parallel, distribute) for parallel in 2:NTESTS for distribute in (:network, :conditions))...]

# ---- the same results in every mode --------------------------------------------------------------------------------------------

@testset "models returned, train = $train" for train in (false, true)
    model = baseline_model()
    before = deepcopy(model)
    outcomes = map(modes()) do mode
        Random.seed!(5)
        results = perturbation_tests(model, 15ms, CONDITIONS; train, mode...)
        (; results, stream = Random.getstate(copy(Random.default_rng())), numbers = rand(3))
    end
    reference = first(outcomes)
    @test keys(reference.results) == keys(CONDITIONS)
    @testset "$mode" for (mode, outcome) in zip(modes(), outcomes)
        @test (outcome.stream, outcome.numbers) == (reference.stream, reference.numbers)
        for name in keys(CONDITIONS)
            @test (name, model_differences(reference.results[name], outcome.results[name])) == (name, String[])
        end
    end
    # the original model and its clock are not changed
    @test model_differences(before, model) == String[] && !haskey(model.pop.E.records, :perturbation)

    # the conditions do something, and each has random numbers of its own
    (; control, kick, inhibited, again) = reference.results
    @test !isempty(fire_events(control.pop.E)[1]) && get_time(control.time) == 25
    @test all(other -> !isempty(model_differences(control, other)), (kick, inhibited, again))
    @test train == (control.syn.EE.W != model.syn.EE.W)
end

@testset "a condition alone is a call of perturbation_test" begin
    model = baseline_model()
    Random.seed!(5)
    result = perturbation_tests(model, 15ms, [:both => CONDITIONS.both]; dt = 0.1f0)
    Random.seed!(5)
    stream = only(PSM._streams_of_conditions(1))
    copy!(Random.default_rng(), stream)
    @test model_differences(perturbation_test(model, 15ms; CONDITIONS.both..., dt = 0.1f0), result.both) == String[]
end

@testset "archive" begin
    names = ["z", "a", "50 ms later"]
    conditions = [name => condition for (name, condition) in zip(names, (CONDITIONS.kick, CONDITIONS.both, CONDITIONS.control))]
    archives = map(modes()) do mode
        model = baseline_model()
        untouched = deepcopy(model)
        # a condition that is tested twice has two windows
        for seed in 1:2
            Random.seed!(seed)
            @test perturbation_tests(model, 15ms, conditions; add_records = true, mode...) === nothing
        end
        archived = deepcopy(model)
        clear_perturbation_records!(archived)
        @test model_differences(untouched, archived) == String[]
        model
    end
    reference = first(archives)
    @test all(name -> length(perturbation_windows(reference.pop.E, :v, name)) == 2, names)
    for (mode, model) in zip(modes(), archives), name in names
        @test (mode, name, windows(model, name)) == (mode, name, windows(reference, name))
    end

    # as calls of `perturbation_test`
    model = baseline_model()
    for seed in 1:2
        Random.seed!(seed)
        for ((name, condition), stream) in zip(conditions, PSM._streams_of_conditions(3))
            copy!(Random.default_rng(), stream)
            perturbation_test(model, 15ms; condition..., add_records = name)
        end
    end
    for name in names
        @test windows(model, name) == windows(reference, name)
    end
end

@testset "subnormal numbers, flush_subnormals = $flush" for flush in (true, false)
    X = Rate(N = 64)
    X.x .= range(-1, 1; length = 64)
    X.I .= 0
    model = compose(; X, silent = true)
    seen = zeros(Bool, 5)
    look(k) = (; perturbation! = (; kwargs...) -> (seen[k] = get_zero_subnormals(); yield()))
    for mode in modes()
        fill!(seen, true)
        results = perturbation_tests(model, 300ms, ["$k" => look(k) for k in 1:5]; dt = 0.1f0, flush_subnormals = flush, mode..., distribute = :conditions)
        @test !any(seen)                                    # flushed within the steps only: the function runs in the mode of the caller
        @test all(m -> any(issubnormal, m.pop.X.x) == !flush, results)
        # every thread is as before
        modes_after = fill(true, Threads.nthreads())
        Threads.@threads :static for k in 1:Threads.nthreads()
            modes_after[k] = get_zero_subnormals()
        end
        @test !any(modes_after)
    end
end

@testset "a function with state inside the model is copied with it" begin
    # the function of the stimulus counts its calls in an array that it holds
    counter = [0]
    rate(t, variables) = (counter[1] += 1; 2.0 + counter[1] / 100)
    E = IF(; N = 100, name = "E")
    model = compose(; E, input = PoissonStimulus(E, :ge; param = PoissonVariable(; rate, variables = Dict{Symbol,Any}())), silent = true)
    results = map((:off, NTESTS)) do parallel
        Random.seed!(1)
        perturbation_tests(model, 20ms, ["$k" => (;) for k in 1:5]; parallel, distribute = :conditions)
    end
    @test counter == [0]
    @test all(k -> model_differences(results[1][k], results[2][k]) == String[], 1:5)
end

# ---- how many at once -----------------------------------------------------------------------------------------------------------

if NTESTS >= 2
@testset "as many conditions at once as asked for, and copies" begin
    model = baseline_model(; monitors = Symbol[])
    running, most = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
    # the clock of a copy lives as long as the copy; how many there are when a new one has been made
    clocks, alive, one_by_one = WeakRef[], Int[], ReentrantLock()
    count_copies!(m) = lock(one_by_one) do
        GC.gc()
        push!(clocks, WeakRef(m.time))
        push!(alive, count(clock -> clock.value !== nothing, clocks))
    end
    function count_running(; t, dt, kwargs...)
        t == 0 && Threads.atomic_max!(most, Threads.atomic_add!(running, 1) + 1)
        # the conditions that run at the same time meet here
        t == 0 && timedwait(() -> most[] >= 2, 20.0; pollint = 0.001)
        t > 2 - 1.5dt && Threads.atomic_sub!(running, 1)
    end
    conditions = ["$k" => (; trigger! = count_copies!, perturbation! = count_running) for k in 1:7]
    perturbation_tests(model, 2ms, conditions; parallel = 2, distribute = :conditions, add_records = true)
    @test (most[], length(alive), maximum(alive)) == (2, 7, 2)
    @test length(perturbation_windows(model.pop.E, :fire, "7")) == 1

    # one after the other: one copy, with and without partitions
    for parallel in (:off, 2)
        foreach(empty!, (clocks, alive))
        perturbation_tests(model, 2ms, ["$k" => (; trigger! = count_copies!) for k in 1:4]; parallel, add_records = true)
        @test (parallel, alive) == (parallel, [1, 1, 1, 1])
    end
end

@testset "a condition stays on its thread" begin
    model = baseline_model(; monitors = Symbol[])
    threads = [Int[] for _ in 1:4]
    note(k) = (; perturbation! = (; kwargs...) -> (push!(threads[k], Threads.threadid()); yield()))
    perturbation_tests(model, 5ms, ["$k" => note(k) for k in 1:4]; parallel = 2, distribute = :conditions)
    @test all(allequal, threads) && length(unique(first.(threads))) == 2
end

@testset "one progress bar" begin
    model = baseline_model()
    for distribute in (:network, :conditions)
        results = map((false, true)) do pbar
            Random.seed!(1)
            redirect_stderr(devnull) do
                perturbation_tests(model, 5ms, CONDITIONS; parallel = 2, distribute, pbar)
            end
        end
        @test all(name -> model_differences(results[1][name], results[2][name]) == String[], keys(CONDITIONS))
    end
end

# ---- functions that are not local ----------------------------------------------------------------------------------------------

@testset "a perturbation! that is not declared local" begin
    model = baseline_model()
    whole = (; perturbation! = (; P, kwargs...) -> (P[1].v .-= mean(P[1].v) / 100))
    conditions = (; first = whole, control = (;), inhibited = CONDITIONS.inhibited, second = whole)
    run(; kwargs...) = (Random.seed!(1); perturbation_tests(model, 10ms, conditions; kwargs...))
    reference = run()
    for (distribute, nwarnings) in (:conditions => 0, :network => 1)
        results = nothing
        warnings = warnings_of(() -> (results = run(; parallel = 2, distribute)))
        @test length(warnings) == nwarnings
        @test all(w -> occursin("LocalPerturbation", w) && occursin("\"first\"", w) && occursin("\"second\"", w) && !occursin("\"inhibited\"", w), warnings)
        @test all(name -> model_differences(reference[name], results[name]) == String[], keys(conditions))
    end
end

@testset "a model that the partitions do not support" begin
    model = baseline_model()
    monitor!(model.syn.EE, [:I]; sr = 1kHz)
    run(; kwargs...) = (Random.seed!(1); perturbation_tests(model, 5ms, CONDITIONS; kwargs...))
    reference, results = run(), nothing
    @test occursin("monitor of I", only(warnings_of(() -> (results = run(; parallel = 2)))))
    @test all(name -> model_differences(reference[name], results[name]) == String[], keys(CONDITIONS))
    @test isempty(warnings_of(() -> run(; parallel = 2, distribute = :conditions)))
end
else
    @info "test/partition/perturbation_conditions.jl: tests with several threads skipped, they need 2 Julia threads"
    @test_skip "conditions at the same time"
end

# ---- errors ---------------------------------------------------------------------------------------------------------------------

@testset "an error in a condition, $mode" for mode in modes()
    model = baseline_model()
    late = (; perturbation! = LocalPerturbation((; t, kwargs...) -> (t > 3 && error("my message"))))
    conditions = ["good" => (;), "bad one" => late, "fine" => (;), "worse" => (; trigger! = m -> error("my trigger")), "last" => (;)]
    Random.seed!(1)
    expected = (Random.seed!(1); perturbation_tests(model, 5ms, ["$k" => (;) for k in 1:5]); rand())
    Random.seed!(1)
    text = message_of(() -> perturbation_tests(model, 5ms, conditions; add_records = true, mode...))
    @test occursin("\"bad one\"", text) && occursin("my message", text) && !occursin("my trigger", text)
    @test rand() == expected
    # the conditions before it are archived, the others are not
    archived(name) = length(perturbation_windows(model.pop.E, :v, name))
    @test map(archived, ("good", "bad one", "fine", "worse", "last")) == (1, 0, 0, 0, 0)
    # the model can be used, and saved
    @test mktempdir(dir -> save_model(; model, path = dir, name = "m", info = (n = 1,))) isa String
    @test !get_zero_subnormals()

    e = try
        perturbation_tests(model, 5ms, conditions; mode...)
    catch e
        e
    end
    @test e isa PSM.ConditionError && e.condition == "bad one" && e.cause.ex == ErrorException("my message")
end

@testset "wrong requests are refused before anything runs" begin
    model = baseline_model()
    ran = Threads.Atomic{Int}(0)
    condition = (; trigger! = m -> Threads.atomic_add!(ran, 1))
    stream = copy(Random.default_rng())
    refused(conditions = (; a = condition); kwargs...) = message_of(() -> perturbation_tests(model, 5ms, conditions; kwargs...))

    @test occursin("\"a\"", refused(["a" => condition, "b" => condition, :a => condition])) && occursin("more than once", refused(["a" => condition, "a" => condition]))
    @test occursin("trigger", refused(["a" => condition, "b" => (; trigger = kick!)])) && occursin("\"b\"", refused(["a" => condition, "b" => (; trigger = kick!)]))
    @test occursin("NamedTuple", refused(["a" => kick!])) && occursin("conditions", refused([condition])) && occursin("conditions", refused(Dict("a" => condition)))
    @test occursin("distribute", refused(; distribute = :all))
    @test occursin("not available", refused(; parallel = :auto)) && occursin("at least 1", refused(; parallel = 0))
    for distribute in (:network, :conditions)
        @test occursin("threads", refused(; parallel = Threads.nthreads() + 1, distribute))
        @test occursin("neurons_per_thread", refused(; parallel = 1, neurons_per_thread = 64, distribute))
        @test occursin("neurons_per_thread", PSM.with_neurons_per_thread(() -> refused(; parallel = 1, distribute), 64))
    end
    @test occursin("from_state", refused(; from_state = model)) && occursin("time", refused(; time = Time()))
    NTESTS >= 2 && @test occursin("D must be", refused(; parallel = 2, D = 4))
    @test ran[] == 0 && stream == Random.default_rng()

    @test perturbation_tests(model, 5ms, (;)) == (;)
    @test neurons_per_thread() == 0
end

@testset "neurons_per_thread" begin
    model = baseline_model()
    run(; kwargs...) = (Random.seed!(1); perturbation_tests(model, 5ms, CONDITIONS; kwargs...))
    reference = run()
    threaded = run(; neurons_per_thread = 128)
    # `0` switches the threads of the serial loops off for the call
    switched_off = PSM.with_neurons_per_thread(() -> (r = run(; neurons_per_thread = 0, parallel = NTESTS, distribute = :conditions); @test(neurons_per_thread() == 128); r), 128)
    for results in (threaded, switched_off)
        @test all(name -> model_differences(reference[name], results[name]) == String[], keys(CONDITIONS))
    end
    @test neurons_per_thread() == 0
end
