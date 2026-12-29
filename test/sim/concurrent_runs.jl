# Several runs in one process at the same time (tasks): each run keeps its own settings and gives the results of the same run alone.
using SNNModels, Test, Random
@load_units
const _CR = SNNModels

# Recurrent network driven by a constant current: 1024 neurons (8 chunks with neurons_per_thread = 128), delays, optional plasticity
function _cr_network(seed; N = 1024, plastic = false)
    rng = Xoshiro(seed)
    Random.seed!(seed)
    E = IF(N = N, v = -60 .+ 10 .* rand(rng, Float32, N))
    E.I .= 400 .+ 200 .* rand(rng, Float32, N)
    rule = plastic ? (; LTPParam = STDPGerstner()) : (;)
    EE = SpikingSynapse(E, E, :gi; conn = (p = 0.2, μ = 1.0), delay_dist = _CR.Uniform(0.1, 3.0), rule...)
    monitor!(E, :fire)
    return compose(; E, EE, silent = true)
end
_cr_result(m) = (copy(m.pop.E.v), spiketimes(m.pop.E), copy(m.syn.EE.W))

@testset "The settings belong to the run" begin
    default = (neurons_per_thread(), _CR.SYN_MIN_OPS[])
    set_neurons_per_thread!(256)
    try
        # run A stops at its fifth step until run B, with another setting, is over; then the other way round
        a_waits, b_done = Base.Event(), Base.Event()
        seen_a, seen_b, seen_in_task = Int[], Int[], Int[]
        a = Threads.@spawn sim!([IF(N = 1024)]; duration = 1.25, dt = 0.125, neurons_per_thread = 128,
                                perturbation! = (; t, kw...) -> begin
                                    push!(seen_a, neurons_per_thread())
                                    push!(seen_in_task, fetch(Threads.@spawn neurons_per_thread()))
                                    t == 0.5 && (notify(a_waits); wait(b_done))
                                end)
        b = Threads.@spawn begin
            wait(a_waits)
            sim!([IF(N = 1024)]; duration = 1.25, dt = 0.125, neurons_per_thread = 512,
                 perturbation! = (; kw...) -> push!(seen_b, neurons_per_thread()))
            notify(b_done)
        end
        wait(a_waits)
        @test neurons_per_thread() == 256            # the runs do not touch the setting of the others
        wait(b); wait(a)
        @test seen_a == fill(128, 10)
        @test seen_in_task == fill(128, 10)          # tasks started by the run have its setting
        @test seen_b == fill(512, 10)
        @test neurons_per_thread() == 256

        # a run without the keyword keeps the setting it started with
        started, changed, seen = Base.Event(), Base.Event(), Int[]
        run = Threads.@spawn sim!([IF(N = 1024)]; duration = 1.25, dt = 0.125,
                                  perturbation! = (; t, kw...) -> begin
                                      t == 0.5 && (notify(started); wait(changed))
                                      push!(seen, neurons_per_thread())
                                  end)
        wait(started); set_neurons_per_thread!(1024); notify(changed); wait(run)
        @test seen == fill(256, 10)
        @test neurons_per_thread() == 1024

        # an error inside the run, and a setting changed by the run itself
        @test_throws ErrorException sim!([IF(N = 8)]; neurons_per_thread = 128, perturbation! = (; kw...) -> error("stop"))
        @test neurons_per_thread() == 1024
        sim!([IF(N = 8)]; neurons_per_thread = 128, perturbation! = (; kw...) -> set_neurons_per_thread!(512))
        @test neurons_per_thread() == 1024
        @test with_neurons_per_thread(() -> (set_neurons_per_thread!(128); neurons_per_thread()), 512) == 128
        @test neurons_per_thread() == 1024
    finally
        set_neurons_per_thread!(default[1])
    end
    @test (neurons_per_thread(), _CR.SYN_MIN_OPS[]) == default
end

@testset "The threading tuner does not change the settings of other runs" begin
    model = compose(; E = IF(N = 1024), silent = true)
    before = (neurons_per_thread(), _CR.SYN_MIN_OPS[])
    tuner = Threads.@spawn _CR.set_optimal_neurons_per_thread!(model; steps = 20, repeats = 2, warmup = 20, set = false, verbose = false)
    seen = Set{Tuple{Int,Int}}()
    while !istaskdone(tuner)
        push!(seen, (neurons_per_thread(), _CR.SYN_MIN_OPS[]))
        yield()
    end
    fetch(tuner)
    @test seen == Set([before])
end

@testset "Subnormal mode: each run has its own, no thread keeps it" begin
    modes() = [fetch(Threads.@spawn (sleep(0.001); get_zero_subnormals())) for _ in 1:8Threads.nthreads()]
    @test !any(modes())
    # a population whose update records the mode of the thread of each chunk
    chunk_modes = (flush, npt) -> with_neurons_per_thread(npt) do
        seen = zeros(Bool, 8)
        _CR.with_flush_subnormals(flush) do
            foreach_chunk_c((c, rng) -> (seen[c] = get_zero_subnormals()), 1024)
        end
        nchunks = Threads.nthreads() == 1 || npt == 0 ? 1 : 8
        seen[1:nchunks]
    end
    for npt in (0, 128)
        @test all(chunk_modes(true, npt)) && !any(chunk_modes(false, npt))
        @test !get_zero_subnormals()
    end
    # runs that overlap: the end of one does not switch the mode of the other off, nor leave it on
    x = Float32(1e-37)
    waiting, ended = Base.Event(), Base.Event()
    Q, R = Rate(N = 1024), Rate(N = 1024)
    for p in (Q, R)
        p.x .= x
    end
    a = Threads.@spawn sim!([Q]; duration = 100.0, dt = 0.1, neurons_per_thread = 128,
                            perturbation! = (; t, kw...) -> t == 1.0 && (notify(waiting); wait(ended)))
    b = Threads.@spawn (wait(waiting); sim!([R]; duration = 1.0, dt = 0.1, neurons_per_thread = 128); notify(ended))
    wait(b); wait(a)
    @test count(issubnormal, Q.x) == 0
    @test !any(modes())
end

@testset "Different models at the same time give the results of the models alone" begin
    old_ops = _CR.SYN_MIN_OPS[]
    _CR.SYN_MIN_OPS[] = 0                             # thread the small networks too
    try
        for (run!, plastic) in ((sim!, false), (train!, true))
            durations = (4ms, 8ms, 16ms, 30ms)
            alone = map(k -> (m = _cr_network(k; plastic); run!(m, durations[k]); _cr_result(m)), 1:4)
            @test all(r -> sum(length, r[2]) > 100, alone)
            different = 0
            for sweep in 1:20
                settings = isodd(sweep) ? (128, 128, 128, 128) : (128, 256, 512, 0)
                models = [_cr_network(k; plastic) for k in 1:4]
                tasks = [Threads.@spawn(run!(models[k], durations[k]; neurons_per_thread = settings[mod1(k + sweep ÷ 2, 4)])) for k in 1:4]
                foreach(wait, tasks)
                different += count(k -> _cr_result(models[k]) != alone[k], 1:4)
            end
            @test different == 0
        end
    finally
        _CR.SYN_MIN_OPS[] = old_ops
    end
    @test neurons_per_thread() == 0
end

@testset "Reading the settings does not allocate" begin
    read_many(n) = (total = 0; for _ in 1:n; total += _CR._BPC[] + _CR.SYN_MIN_OPS[]; end; total)
    measure() = (read_many(1); @allocated read_many(1000))
    @test measure() == 0
    @test with_neurons_per_thread(measure, 128) == 0
end

@testset "A partitioned run keeps its loops serial when the setting of the session changes, $nparts partition(s)" for nparts in (1, 2)
    network() = [IF(N = 1024, v = Float32.(range(-60, -50; length = 1024)))]
    alone = network()
    sim!(alone; duration = 1.25, dt = 0.125)
    P = network()
    pm = _CR.partition(P, _CR.AbstractConnection[], _CR.AbstractStimulus[], nparts; dt = 0.125)
    started, changed, seen = Base.Event(), Base.Event(), Int[]
    look = LocalPerturbation((; t, kw...) -> begin
        t == 0.5 && (notify(started); wait(changed))
        t == 0.75 && set_neurons_per_thread!(256)                # by the run itself: no effect
        push!(seen, neurons_per_thread())
        nothing
    end)
    try
        run = Threads.@spawn sim!(pm, 1.25; workers = 1, perturbation! = look)
        wait(started)
        set_neurons_per_thread!(128)
        notify(changed)
        wait(run)
        @test length(seen) >= 10 && all(iszero, seen)
        @test neurons_per_thread() == 128                        # that of the session
    finally
        set_neurons_per_thread!(0)
    end
    gather!(pm)
    @test P[1].v == alone[1].v
end

@testset "Threaded loops inside Threads.@threads :static: serial, with the same results" begin
    model() = (m = _cr_network(1); sim!(m, 8ms; neurons_per_thread = 128); _cr_result(m))
    alone = model()
    results = Vector{Any}(nothing, Threads.nthreads())
    loop = Threads.@spawn begin
        Threads.@threads :static for k in eachindex(results)
            results[k] = model()
        end
    end
    @test timedwait(() -> istaskdone(loop), 120.0) === :ok
    @test all(==(alone), results)
end

# In a process of its own: whether the loops wait for ever depends on the threaded loops that have run before.
@testset "Threaded loops in a task that is bound to a thread: serial, with the same results" begin
    script = """
    using SNNModels, Random
    @load_units
    function run()
        Random.seed!(1)
        E = IF(N = 6000)
        layer = Stimulus(PoissonLayer(10Hz; N = 1000), E, :ge; conn = (p = 0.1, μ = 2.0))
        sim!([E], [EmptySynapse()], [layer]; duration = 200ms, dt = 0.125f0, neurons_per_thread = 512)
        return copy(E.v)
    end
    alone = run()
    for tid in Threads.threadpooltids(:default)
        task = Task(run)
        task.sticky = true
        ccall(:jl_set_task_tid, Cint, (Any, Cint), task, tid - 1)
        schedule(task)
        ended = timedwait(() -> istaskdone(task), 60.0) === :ok
        print(ended && fetch(task) == alone ? "equal " : ended ? "different " : "waits ")
        ended || (flush(stdout); ccall(:_exit, Cvoid, (Cint,), 0))
    end
    """
    command = `$(Base.julia_cmd()) --startup-file=no -t 3 --project=$(Base.active_project()) -e $script`
    @test read(pipeline(ignorestatus(command); stderr = devnull), String) == "equal equal equal "
end
