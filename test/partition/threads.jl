#=
Threads of the partitioned runs: several runs at the same time, interrupts, and pinning.

Inputs    networks run in partitions from several tasks and threaded loops, a run stopped by an exception in the calling task or by the signal of Ctrl-C.
Outputs   tests: every run gives the serial result; an interrupt ends all workers before the exception returns; the cores of a run.
=#
@isdefined(test_exact) || include("helpers.jl")

if Threads.nthreads() < 2
    @info "test/partition/threads.jl: skipped, it needs 2 Julia threads"
    @test_skip "several runs and interrupts"
else

# ---- several runs at the same time ----------------------------------------------------------------------------------------------

busy_network(seed) = ei_network(; seed, delay = :het, ltp = STDPGerstner(), μ_layer = 4.0)
function parallel_run(seed; workers = 2)
    net = busy_network(seed)
    Random.seed!(seed)
    pm = partition(net.P, net.C, net.S, 3; dt = PDT)
    foreach(_ -> train!(pm, 15.0; workers), 1:2)
    gather!(pm)
    return net
end
function serial_run_of(seed)
    net = busy_network(seed)
    Random.seed!(seed)
    return run_serial!(net; plastic = true, chunks = [15.0, 15.0])
end

@testset "runs of different models at the same time" begin
    seeds, workers = 1:6, min(3, Threads.nthreads())
    serial = map(serial_run_of, seeds)
    in_tasks = fetch.([Threads.@spawn(parallel_run(seed; workers)) for seed in seeds])
    in_loop, in_static_loop = Vector{Any}(undef, 6), Vector{Any}(undef, 6)
    Threads.@threads for seed in seeds
        in_loop[seed] = parallel_run(seed)
    end
    Threads.@threads :static for seed in seeds
        in_static_loop[seed] = parallel_run(seed; workers = min(3, Threads.nthreads() ÷ 2 + 1))
    end
    for seed in seeds, nets in (in_tasks, in_loop, in_static_loop)
        @test full_differences(serial[seed], nets[seed]) == String[]
    end
    @test isempty(PSM._BUSY_THREADS)
end

@testset "the keyword parallel in several tasks" begin
    run(seed; kwargs...) = (net = busy_network(seed); Random.seed!(seed); train!(net.P, net.C, net.S; dt = PDT, duration = 15.0, kwargs...); net)
    nets = fetch.([Threads.@spawn(run(seed; parallel = 2)) for seed in 1:4])
    @test all(seed -> full_differences(run(seed), nets[seed]) == String[], 1:4)
end

@testset "a run inside a worker of another one is refused" begin
    inner = network([IF(; N = 64, name = "inner")])
    nested(t, v) = (sim!(inner.P; duration = 1.0f0, parallel = 2); 1.0)
    E = IF(; N = 64)
    pm = partition([E], [], [PoissonStimulus(E, :ge; param = PoissonVariable(; rate = nested, variables = Dict{Symbol,Any}()))], 2; dt = PDT)
    @test_throws "from inside another one" sim!(pm, 1.0)
    @test isempty(PSM._BUSY_THREADS)
end

@testset "one partitioned model in two tasks" begin
    net = busy_network(1)
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    pm.status = :running
    @test_throws "has not ended yet" sim!(pm, 1.0)
    @test_throws "has not ended yet" gather!(pm)
end

# ---- interrupts -----------------------------------------------------------------------------------------------------------------

@testset "an interrupt of the calling task stops the workers, exchange = $exchange" for exchange in (:in_step, :block)
    net = ei_network(; delay = 8, monitors = Symbol[])
    pm = partition(net.P, net.C, net.S, 2; dt = PDT, exchange)
    sim!(pm, 0.8)
    gather!(pm)
    before = deepcopy(net)
    caller = Task(() -> sim!(pm, 1.0f7; workers = 2))                           # hours
    schedule(caller)
    @test timedwait(() -> get_time(pm.parts[1].time) > 10, 60.0) === :ok
    stopped = @elapsed begin
        schedule(caller, InterruptException(); error = true)
        @test timedwait(() -> istaskdone(caller), 30.0) === :ok
    end
    clock = get_time(pm.parts[1].time)
    @test istaskfailed(caller) && caller.exception isa InterruptException && stopped < 5
    sleep(0.2)
    @test get_time(pm.parts[1].time) == clock && isempty(PSM._BUSY_THREADS)      # nobody runs any more
    @test_throws "stopped by an error or an interrupt" sim!(pm, 1.0)
    @test_throws "stopped by an error or an interrupt" gather!(pm)

    # the original model is that of the last `gather!`
    @test get_time(pm.time) ≈ 0.8 && all(f -> getfield(net.P[1], f) == getfield(before.P[1], f), (:v, :fire, :tabs))
    sim!(partition(net.P, net.C, net.S, 2; dt = PDT, time = pm.time), 0.8)
end

@testset "a run in a task of its own that occupies all threads can be stopped, exchange = $exchange" for exchange in (:in_step, :block)
    net = ei_network(; delay = 8, monitors = Symbol[])
    n = Threads.nthreads(:default)
    pm = partition(net.P, net.C, net.S, n; dt = PDT, exchange)
    run = Threads.@spawn sim!(pm, 1.0f7; workers = n, pin = false)
    @test timedwait(() -> get_time(pm.parts[1].time) > 10, 60.0) === :ok
    # other tasks are run too
    others = [Threads.@spawn(k) for k in 1:4]
    @test timedwait(() -> all(istaskdone, others), 30.0) === :ok
    schedule(run, InterruptException(); error = true)
    @test timedwait(() -> istaskdone(run), 30.0) === :ok
    @test istaskfailed(run) && isempty(PSM._BUSY_THREADS)
    # the pauses do not change the mode of the threads
    @test !any(fetch.([Threads.@spawn(get_zero_subnormals()) for _ in 1:8n]))
end

@testset "a worker that ran a long task of the user pauses later" begin
    wait_until_next(run_others) = (pause = PSM.Pause(false); PSM._pause!(pause, run_others); (pause.next - time_ns()) / 1e9)
    wait_until_next(() -> nothing)                       # the first call compiles
    @test 0.05 < minimum(wait_until_next(() -> nothing) for _ in 1:20) <= 0.1      # another program may hold the core during one of them
    @test 2.5 < wait_until_next(() -> sleep(0.3))
end

@testset "a run of the main task goes on after the pauses of its workers, julia -t $threads" for threads in ("2,1", "2,0")
    script = """
    using SNNModels
    E = IF(; N = 500)
    pm = SNNModels.partition([E], [], [Stimulus(PoissonFixed(rate = 3.0f0), E, :ge)], 2; dt = 0.1f0)
    started = time()
    while time() - started < 1; sim!(pm, 1000.0); end
    exit(3)
    """
    command = `$(Base.julia_cmd()) --startup-file=no -t $threads --project=$(Base.active_project()) -e $script`
    process = run(pipeline(ignorestatus(command); stderr = devnull, stdout = devnull); wait = false)
    ended = timedwait(() -> process_exited(process), 240.0) === :ok
    ended || kill(process, Base.SIGKILL)
    @test ended && process.exitcode == 3
end

@testset "a process ends during a run that occupies all threads" begin
    script = """
    using SNNModels
    E = IF(; N = 500)
    pm = SNNModels.partition([E], [], [Stimulus(PoissonFixed(rate = 3.0f0), E, :ge)], 2; dt = 0.1f0)
    Threads.@spawn sim!(pm, 1.0f8)
    while get_time(pm.parts[1].time) < 10; sleep(0.05); end
    exit(3)
    """
    command = `$(Base.julia_cmd()) --startup-file=no -t 2,1 --project=$(Base.active_project()) -e $script`
    process = run(pipeline(ignorestatus(command); stderr = devnull, stdout = devnull); wait = false)
    ended = timedwait(() -> process_exited(process), 240.0) === :ok
    ended || kill(process, Base.SIGKILL)
    @test ended && process.exitcode == 3
end

@testset "a task started by a worker is refused as the worker" begin
    @test_throws "from inside another one" PSM._throw_first_failure(() -> PSM._on_threads(k -> k == 1 && fetch(Threads.@spawn PSM._on_threads(identity, 2)), 2))
end

@testset "an interrupt stops conditions that run at the same time" begin
    E = IF(; N = 64, name = "E")
    model = compose(; E, silent = true)
    steps = Threads.Atomic{Int}(0)
    count!(; kwargs...) = (Threads.atomic_add!(steps, 1); nothing)
    conditions = ["a" => (; perturbation! = count!), "b" => (;)]
    caller = Task(() -> perturbation_tests(model, 1.0f8, conditions; parallel = 2, distribute = :conditions))
    schedule(caller)
    @test timedwait(() -> steps[] > 10, 60.0) === :ok
    schedule(caller, InterruptException(); error = true)
    @test timedwait(() -> istaskdone(caller), 30.0) === :ok
    @test caller.exception isa InterruptException && isempty(PSM._BUSY_THREADS)
end

# The signal itself, in a process of its own. With `-t 2,1` the calling task is on the interactive thread, with `-t 2,0` on one of the threads of the pool.
Sys.isunix() && @testset "Ctrl-C with julia -t $threads" for threads in ("2,1", "2,0")
    script = """
    using SNNModels
    Base.exit_on_sigint(false)
    E = IF(; N = 500)
    pm = SNNModels.partition([E], [], [Stimulus(PoissonFixed(rate = 3.0f0), E, :ge)], 2; dt = 0.1f0)
    sim!(pm, 1.0)
    run(`sh -c "sleep 1; kill -INT \$(getpid())"`; wait = false)
    start = time()
    outcome = try sim!(pm, 1.0f8); "ended" catch e; string(nameof(typeof(e))) end
    clock = get_time(pm.parts[1].time)
    seconds = time() - start
    sleep(0.3)
    print(outcome, " ", seconds < 10, " ", get_time(pm.parts[1].time) == clock, " ", pm.status)
    """
    command = `$(Base.julia_cmd()) --startup-file=no -t $threads --project=$(Base.active_project()) -e $script`
    @test read(pipeline(ignorestatus(command); stderr = devnull), String) == "InterruptException true true failed"
end

# ---- pinning --------------------------------------------------------------------------------------------------------------------

@testset "cores of the workers" begin
    allowed = PSM._cores(PSM._thread_affinity())
    n = length(allowed)
    @test PSM._cores_for_workers(false, 4) == PSM._cores_for_workers(true, 1) == PSM._cores_for_workers(:auto, 1) == Int[]
    if n > 4                                                                     # Linux: the cores can be read
        @test PSM._cores_for_workers(true, 2) == allowed
        @test PSM._cores_for_workers(:auto, 2) == Int[] && PSM._cores_for_workers(:auto, cld(n, 2)) == allowed
    end
    # with fewer cores than threads the workers are counted: two of them may be on threads of the same place
    @test [PSM._core_of_worker(w, [0, 1], place, 4) for (w, place) in ((1, 1), (2, 3))] == [0, 1]
    # with a core for every thread, two runs at the same time are on different ones
    @test [PSM._core_of_worker(1, [4, 5, 6, 7], place, 4) for place in 1:4] == [4, 5, 6, 7]
    # the threads get their own cores back, and the results do not depend on it
    nets = map((true, false, :auto)) do pin
        net = busy_network(1)
        train!(net.P, net.C, net.S; dt = PDT, duration = 10.0, parallel = 2, pin)
        net
    end
    @test full_differences(nets[1], nets[2]) == full_differences(nets[1], nets[3]) == String[]
    @test_throws "pin must be" sim!(nets[1].P; duration = 1.0f0, parallel = 2, pin = :never)
end

@testset "the threads are free again after a pinned run$(fails ? " that failed" : "")" for fails in (false, true)
    number_of_cores() = (n = zeros(Int, Threads.nthreads()); Threads.@threads(:static, for k in eachindex(n); n[k] = length(PSM._cores(PSM._thread_affinity())); end); n)
    before, during, allowed = number_of_cores(), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
    net = busy_network(1)
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    look = LocalPerturbation((; t, kwargs...) -> (during[] = length(PSM._cores(PSM._thread_affinity())); allowed[] = length(PSM._allowed_cores()); fails && t > 0.5 && error("stop"); nothing))
    fails ? (@test_throws "stop" sim!(pm, 2.0; pin = true, perturbation! = look)) : sim!(pm, 2.0; pin = true, perturbation! = look)
    Sys.islinux() && @test during[] == 1 && allowed[] == before[1]            # a task that runs there in a pause still sees all the cores
    @test isempty(PSM._PINNED_THREADS)
    # also not left pinned by an earlier run
    @test number_of_cores() == before && allequal([before; length(PSM._cores(PSM._thread_affinity()))])
end

@testset "more workers than cores are announced" begin
    affinity = PSM._thread_affinity()
    if length(PSM._cores(affinity)) > 1
        one_core = zero(affinity)
        core = first(PSM._cores(affinity))
        one_core[(core>>6)+1] = UInt64(1) << (core & 63)
        # the warning is given for the cores of the calling thread
        try
            PSM._set_thread_affinity!(one_core)
            @test_logs (:warn, r"2 workers, but the process may use only 1 core") PSM._warn_too_few_cores(2)
        finally
            PSM._set_thread_affinity!(affinity)
        end
    end
    @test_logs PSM._warn_too_few_cores(1)
end

end # of the tests that need two threads
