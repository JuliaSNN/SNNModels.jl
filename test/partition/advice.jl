#=
`advise(model)` and `parallel = :auto`.

Inputs    small networks, invented machines and invented durations; the machine of the test for the measurements.
Outputs   tests: the model and the random stream do not change; the conclusions follow from the durations and from the machine (too few threads, too many, too few
          cores, a second node); the reasons are named; a run with `parallel = :auto` or an advice gives the results of the serial run.
The measured durations are not tested, only that they exist.
=#
@isdefined(test_exact) || include("helpers.jl")

# ---- tools ----------------------------------------------------------------------------------------------------------------------

place(; threads = 4, cores = threads, host = "node1") = PSM.ProcessPlace(host, threads, collect(1:cores), cores)
machine(places...; node_cores = 40, launched = 0, exchange_us = NaN) = PSM.Machine([places...], node_cores, 2, nothing, launched, "", exchange_us)

# The advice for a network with invented durations: `ms[p]` with `p` partitions, `ms[1]` the serial run.
function invented_advice(ms::Dict, m; net = ei_network(; delay = 8), loops = nothing, together = PSM.Timing[], plastic = false,
                         independent = nothing, repeated_ms = 0.0)
    network = (; net.P, net.C, net.S, time = Time())
    choice = PSM._examine_choice(network, PDT, :replay, m.node_cores)
    choice = (; choice..., counts = collect(2:m.node_cores))
    timings = [PSM.Timing(p == 1 ? :serial : :partitions, p, 1, ms[p], true) for p in sort!(collect(keys(ms)))]
    loops === nothing || push!(timings, PSM.Timing(:neurons_per_thread, first(m.places).threads, 1, loops, true))
    others = independent === nothing ? nothing :
             (; choice, timings = [PSM.Timing(:partitions, p, 1, independent[p], true, :independent) for p in sort!(collect(keys(independent)))])
    study = (; network, streams = :replay, choice, trial = PSM.Trial(PDT, plastic, 8, 80), timings, steps_per_second = 1000 / Float64(PDT), independent = others,
             repeated_ms)
    return PSM._conclude(study, together, m)
end
says(advice, text) = any(message -> occursin(text, message), advice.messages)
report(advice) = sprint(show, MIME("text/plain"), advice)

# Time of a large network, close to the reference curve.
scaling(serial, counts) = Dict(p => PSM._predicted_ms(serial, p, 1000 / PDT, :block, 1.0) for p in counts)

# ---- the machine ----------------------------------------------------------------------------------------------------------------

@testset "threads and cores of this process" begin
    m = PSM._describe_machine(PSM.OneProcess())
    here = only(m.places)
    @test here.threads == Threads.nthreads(:default) && here.host == gethostname()
    @test 1 <= here.physical <= length(here.cores) && m.node_cores >= 1 && m.sockets >= 1
    @test isnan(m.exchange_us)
end

@testset "environment of SLURM and of the launcher" begin
    withenv("SLURM_JOB_ID" => "12", "SLURM_JOB_NUM_NODES" => "2", "SLURM_CPUS_PER_TASK" => "20", "SLURM_NTASKS" => nothing) do
        @test PSM._slurm_job() == (; job = 12, nodes = 2, cpus_per_task = 20, tasks = 1)
    end
    withenv(() -> (@test PSM._slurm_job() === nothing), "SLURM_JOB_ID" => nothing)
    withenv(() -> (@test PSM._launched_processes() == 3), "OMPI_COMM_WORLD_SIZE" => "3", "PMI_SIZE" => nothing)
    withenv(() -> (@test PSM._launched_processes() == 0), "OMPI_COMM_WORLD_SIZE" => nothing, "PMI_SIZE" => nothing)
end

@testset "processes that share cores" begin
    separate = (PSM.ProcessPlace("a", 2, [0, 1], 2), PSM.ProcessPlace("a", 2, [2, 3], 2))
    shared = (PSM.ProcessPlace("a", 2, [0, 1], 2), PSM.ProcessPlace("a", 2, [0, 1], 2))
    @test isempty(PSM._crowded_hosts(machine(separate...)))
    @test PSM._crowded_hosts(machine(shared...)) == ["a"]
    @test isempty(PSM._crowded_hosts(machine(place(), place(; host = "node2"))))
end

# ---- what the model allows ------------------------------------------------------------------------------------------------------

@testset "exchange mode" begin
    examine(net; limit = 8) = PSM._examine_choice((; net.P, net.C, net.S, time = Time()), PDT, :replay, limit)
    delayed = examine(ei_network(; delay = 8))
    @test (delayed.exchange, delayed.D) == (:block, 8) && isempty(delayed.no_block) && isempty(delayed.refused)
    undelayed = examine(ei_network(; delay = :none))
    @test undelayed.exchange === :in_step && occursin("zero delay", only(undelayed.no_block))
    # a model that has run has spikes in flight
    net = ei_network(; delay = 8)
    run_serial!(net)
    @test examine(net).exchange === :in_step
    # slices of at least 32 neurons
    counts = examine(ei_network(; delay = 8); limit = 40).counts
    smallest = minimum(p -> p.N, ei_network(; delay = 8).P)
    @test all(p -> p * 32 <= smallest, counts)
    @test occursin("fewer than two", only(examine(network([IF(; N = 1)])).refused))
end

# ---- conclusions ----------------------------------------------------------------------------------------------------------------

@testset "fewest threads within 10 % of the fastest" begin
    timing(p, ms) = PSM.Timing(:partitions, p, 1, ms, true)
    @test PSM._fewest([timing(1, 100.0), timing(2, 55.0), timing(4, 52.0)]).threads == 2
    @test PSM._fewest([timing(1, 100.0), timing(2, 60.0), timing(4, 52.0)]).threads == 4
end

@testset "too few threads" begin
    advice = invented_advice(scaling(10_000.0, (1, 2, 4)), machine(place(; threads = 4)))
    @test advice.parallel == 4 && advice.threads > 4
    @test says(advice, "4 threads are too few") && says(advice, "-t $(advice.threads)") && says(advice, "--cpus-per-task=$(advice.threads)")
    @test any(t -> !t.measured, advice.timings) && occursin("predicted", report(advice))
    # the process has the cores already
    advice = invented_advice(scaling(10_000.0, (1, 2, 4)), machine(place(; threads = 4, cores = 40)))
    @test says(advice, "too few") && !says(advice, "--cpus-per-task")
    # one thread: nothing but the serial time is known
    advice = invented_advice(scaling(10_000.0, 1), machine(place(; threads = 1)))
    @test advice.parallel == 1 && advice.threads > 1 && says(advice, "1 thread is too few")
end

@testset "too many threads" begin
    advice = invented_advice(Dict(1 => 28.0, 2 => 20.0, 4 => 20.5), machine(place(; threads = 4)))
    @test advice.parallel == advice.threads == 2
    @test says(advice, "4 threads are more than this model needs: 2 threads are enough")
    advice = invented_advice(Dict(1 => 28.0, 2 => 30.0, 4 => 40.0), machine(place(; threads = 4)))
    @test advice.parallel == 1 && says(advice, "1 thread is enough") && endswith(report(advice), "sim!(model, duration)")
end

@testset "the right number of threads, and more threads than cores" begin
    advice = invented_advice(scaling(10_000.0, (1, 2, 4, 8)), machine(place(; threads = 8); node_cores = 8))
    @test advice.parallel == advice.threads == 8 && says(advice, "8 threads are the right number")
    advice = invented_advice(scaling(10_000.0, (1, 2, 4)), machine(place(; threads = 8, cores = 4); node_cores = 4))
    @test says(advice, "only 4 core(s)") && !says(advice, "right number")
end

@testset "threaded loops" begin
    advice = invented_advice(Dict(1 => 100.0, 2 => 90.0, 4 => 80.0), machine(place(; threads = 4); node_cores = 4); loops = 40.0)
    @test advice.neurons_per_thread > 0 && advice.parallel == 1 && says(advice, "threaded loops")
    @test occursin("neurons_per_thread", last(split(report(advice), '\n')))
    @test invented_advice(Dict(1 => 100.0, 2 => 90.0, 4 => 42.0), machine(place(; threads = 4)); loops = 40.0).neurons_per_thread == 0
end

@testset "the noise of the whole network in every partition" begin
    # both kinds of streams are measured
    independent = scaling(10_000.0, (2, 4))
    replay = Dict(1 => 10_000.0, (p => independent[p] + 6000.0 * (1 - 1 / p) for p in (2, 4))...)
    parts(ms, streams) = [PSM.Timing(:partitions, p, 1, ms[p], true, streams) for p in (2, 4)]
    @test PSM._repeated_ms(parts(replay, :replay), parts(independent, :independent)) ≈ 6000
    @test PSM._repeated_ms([], []) == 0
    advice = invented_advice(replay, machine(place(; threads = 4)); independent, repeated_ms = 6000.0)
    @test says(advice, "random input limits") && says(advice, "with `streams = :replay`") && says(advice, "(with `streams = :independent`)")
    @test says(advice, "`parallel = 4, exchange = :block, streams = :independent`")
    @test occursin("4 partitions, streams = :independent", report(advice)) && advice.streams === :replay
    # one thread: the predictions contain the repeated noise
    advice = invented_advice(Dict(1 => 10_000.0), machine(place(; threads = 1)); independent = Dict{Int,Float64}(), repeated_ms = 6000.0)
    @test all(t -> t.ms > 6000 * (1 - 1 / t.threads), filter(t -> t.streams === :replay, advice.timings)) && says(advice, "random input limits")
    # a scaling that looks perfect with few threads is not continued to many
    @test PSM._model_factor(100.0, [PSM.Timing(:partitions, 2, 1, 49.0, true)], 8000, :block) == PSM._SMALLEST_FACTOR
    # noise that costs nothing is not mentioned
    advice = invented_advice(scaling(10_000.0, (1, 2, 4)), machine(place(; threads = 4)); independent)
    @test !says(advice, "random input") && !says(advice, "streams")
end

@testset "a second node" begin
    all_cores = (; threads = 40)
    slow = invented_advice(scaling(40_000.0, (1, 2, 4, 8, 16, 32, 40)), machine(place(; all_cores...)))
    @test says(slow, "second node is worth a try")
    fast = invented_advice(scaling(800.0, (1, 2, 4, 8, 16, 32, 40)), machine(place(; all_cores...)); net = ei_network(; delay = :none))
    @test says(fast, "would make it slower") || says(fast, "MPI is not needed")
    @test says(invented_advice(Dict(1 => 28.0, 2 => 20.0, 4 => 20.5), machine(place())), "MPI is not needed")
    @test says(invented_advice(Dict(1 => 28.0, 2 => 20.0, 4 => 20.5), machine(place(); launched = 4)), "started in 4 MPI processes")
end

@testset "several processes" begin
    two = (place(; threads = 4), place(; threads = 4, host = "node2"))
    together(ms) = [PSM.Timing(:partitions, 8, 2, ms, true)]
    durations = scaling(10_000.0, (1, 2, 4))
    good = invented_advice(durations, machine(two...; exchange_us = 20.0); together = together(durations[4] / 1.8))
    @test says(good, "2 processes are worth it") && occursin("8 partitions in 2 processes", report(good)) && occursin("process 2: node2", report(good))
    bad = invented_advice(durations, machine(two...; exchange_us = 5000.0); together = together(durations[4]))
    @test says(bad, "not worth it") && says(bad, "5.0 ms")
    @test says(invented_advice(durations, machine(two...; exchange_us = 20.0)), "cannot be run in 2 processes")
    # compared with the fastest run in one process, not with the one of the fewest threads
    near = invented_advice(Dict(1 => 400.0, 2 => 215.0, 4 => 200.0), machine(two...; exchange_us = 20.0); together = together(192.0))
    @test near.parallel == 2 && says(near, "not worth it") && says(near, "200.0 ms with 4 threads")
end

# ---- the function ---------------------------------------------------------------------------------------------------------------

@testset "advise: $name" for (name, build, plastic) in (
    "delays, plasticity" => (() -> ei_network(; delay = 8, ltp = STDPGerstner()), true),
    "no delay" => (() -> ei_network(; delay = :none), false),
    "a model that has run" => (() -> run_serial!(ei_network(; delay = 8)), false)) .|> (x -> (x.first, x.second...))

    net, reference = (Random.seed!(1); build()), (Random.seed!(1); build())
    Random.seed!(5)
    stream = copy(Random.default_rng())
    advice = advise(net.P, net.C, net.S; dt = PDT, plastic, seconds = 0.05)
    @test full_differences(reference, net) == String[]
    @test stream == Random.default_rng()
    @test first(advice.timings).mode === :serial && all(t -> t.ms > 0, advice.timings)
    @test 1 <= advice.parallel <= Threads.nthreads() && !isempty(advice.messages)
    @test advice.neurons == sum(p -> p.N, net.P) && advice.synapses == sum(c -> length(c.W), net.C)
    @test occursin("Advice", report(advice)) && !occursin('\n', sprint(show, advice))
    Threads.nthreads() == 1 || @test any(t -> t.mode === :partitions && t.measured, advice.timings)
end

struct AdviceUnknownStimulus <: PSM.AbstractStimulus
    param::PSM.EmptyParam
    name::String
    records::Dict{Symbol,Any}
end
PSM.stimulate!(::AdviceUnknownStimulus, ::PSM.EmptyParam, ::Time, ::Float32) = nothing

@testset "a model that cannot be partitioned" begin
    net = ei_network(; delay = 8)
    stimuli = [net.S; AdviceUnknownStimulus(PSM.EmptyParam(), "strange", Dict{Symbol,Any}())]
    advice = advise(net.P, net.C, stimuli; dt = PDT, seconds = 0.05)
    @test !isempty(advice.refused) && advice.parallel == 1 && !any(t -> t.mode === :partitions, advice.timings)
    @test occursin("not possible", report(advice)) && says(advice, "cannot be divided among MPI processes")
end

@testset "wrong arguments" begin
    net = ei_network(; delay = 8)
    @test_throws "seconds" advise(net.P, net.C, net.S; dt = PDT, seconds = 0)
    @test_throws "streams" advise(net.P, net.C, net.S; dt = PDT, streams = :none)
    @test_throws "process 1 gives the model" advise(nothing)
end

# ---- runs that follow an advice -------------------------------------------------------------------------------------------------

# An advice for `n` partitions, or for the threaded loops.
function advice_for(net; parallel = 1, exchange = :block, streams = :replay, neurons_per_thread = 0)
    m = PSM._describe_machine(PSM.OneProcess())
    return PSM.ModelAdvice(parallel, exchange, 8, streams, neurons_per_thread, parallel, String[], String[], String[], PSM.Timing[], m, 0, 0, 0.0, Float64(PDT), false)
end

# Results of the serial run, for two runs in a row of `steps` steps.
function test_follows(parallel_of; steps = (160, 77), kwargs...)
    A, B = map((false, true)) do follows
        Random.seed!(1)
        net = ei_network(; delay = 8, ltp = STDPGerstner())
        Random.seed!(3)
        time = Time()
        for n in steps
            train!(net.P, net.C, net.S; dt = PDT, duration = PSM._duration_of(n, PDT), time, parallel = follows ? parallel_of(net) : :off, kwargs...)
        end
        (; net, stream = copy(Random.default_rng()))
    end
    @test full_differences(A.net, B.net) == String[]
    @test A.stream == B.stream
end

if Threads.nthreads() < 2
    @info "test/partition/advice.jl: runs with an advice skipped, they need 2 Julia threads"
    @test_skip "runs with an advice"
else
    @testset "parallel = advice" begin
        test_follows(net -> advice_for(net; parallel = 2))
        test_follows(net -> advice_for(net; parallel = 2); exchange = :in_step)
        test_follows(net -> advice_for(net; neurons_per_thread = 128))
        test_follows(net -> advice_for(net; parallel = 1))
        # the streams of the advice are used
        spikes(; kwargs...) = (Random.seed!(1); net = ei_network(; delay = 8); Random.seed!(3);
                               sim!(net.P, net.C, net.S; dt = PDT, duration = 20ms, time = Time(), exchange = :in_step, kwargs...); net)
        @test full_differences(spikes(; parallel = 2, streams = :independent),
                               spikes(; parallel = advice_for(nothing; parallel = 2, streams = :independent))) == String[]
        test_follows(net -> advice_for(net; parallel = 2); perturbation! = LocalPerturbation((; kw...) -> nothing))
    end

    @testset "parallel = :auto, a short run is serial" begin
        test_follows(net -> :auto)
    end

    @testset "period of a run" begin
        net = ei_network(; delay = 8)
        network_ = (; net.P, net.C, net.S, time = Time())
        @test [PSM._longest_period(network_, PDT, n, :replay) for n in (80, 81, 82, 84, 83)] == [8, 3, 2, 7, 1]
    end

    @testset "the advice is kept with the clock" begin
        net, time = ei_network(; delay = 8), Time()
        kept, trained = advice_for(net; parallel = 2), advice_for(net; parallel = 1)
        question(plastic) = (Float64(PDT), plastic, :replay, Threads.nthreads(:default))
        network_ = (; net.P, net.C, net.S, time)
        keep(advice) = PSM.KeptAdvice(PSM._parts_of(network_), 1e-3, advice)
        PSM._KEPT_ADVICE[time] = Dict{Any,PSM.KeptAdvice}(question(false) => keep(kept), question(true) => keep(trained))
        ask(network, plastic, nsteps; dt = PDT) = PSM._automatic_advice(network, dt, plastic, nsteps, :replay)
        @test ask(network_, false, 10^6) === kept && ask(network_, true, 10^6) === trained && ask(network_, false, 10^6) === kept
        @test ask(network_, true, 1; dt = 0.05f0) === nothing                           # another question, and a short run
        # the clock goes on with another model
        larger = (; P = [net.P; IF(; N = 1, name = "one")], net.C, net.S, time)
        @test ask(larger, false, 1) === nothing

        # the duration of a step is measured once
        network_ = (; network_..., time = Time())
        @test ask(network_, false, 1000) === nothing
        per_step = PSM._KEPT_ADVICE[network_.time][question(false)].per_step
        @test per_step > 0 && ask(network_, false, 1200) === nothing && PSM._KEPT_ADVICE[network_.time][question(false)].per_step === per_step
    end

    @testset "a period D with an advice" begin
        advised(net) = advice_for(net; parallel = 2)
        for D in (1, 4, 8)
            test_follows(advised; D, steps = (160,))
        end
        test_follows(advised; D = 4, exchange = :block, steps = (160,))
        test_follows(advised; D = 1, exchange = :in_step)
        net = ei_network(; delay = 8)
        run(; steps = 160, parallel = advised(net), kwargs...) = train!(net.P, net.C, net.S; dt = PDT, duration = PSM._duration_of(steps, PDT), parallel, kwargs...)
        for parallel in (advised(net), :auto)
            @test_throws "which must be a multiple of the period" run(; D = 7, parallel)
            @test_throws "between 1 and the smallest delay" run(; D = 9, parallel)
            @test_throws "D must be" run(; D = 4, exchange = :in_step, parallel)
            @test_throws "does not support `pbar`" run(; D = 4, pbar = true, parallel)
        end
    end

    @testset "advise inside a threaded loop" begin
        nets = [ei_network(; delay = 8) for _ in 1:Threads.nthreads()]
        advices = Vector{Any}(nothing, length(nets))
        loop = Threads.@spawn begin
            Threads.@threads :static for k in eachindex(nets)
                k == 2 && (advices[k] = advise(nets[k].P, nets[k].C, nets[k].S; dt = PDT, seconds = 0.05))
            end
        end
        @test timedwait(() -> istaskdone(loop), 300.0) === :ok
        @test advices[2] isa PSM.ModelAdvice && !any(t -> t.mode === :neurons_per_thread, advices[2].timings)
    end
end
