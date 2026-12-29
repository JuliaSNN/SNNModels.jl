#=
Partitions in several MPI processes against the serial run. The program of every process; `launch.jl` starts it. Only process 1 builds the networks.

Inputs    the number of threads and processes given by the launcher; the argument `exact` (default), `between`, `rules`, `advice`, `failure` or `refusals`.
Outputs   the exit code: 0 if every comparison of every process holds. Process 1 prints a line per network.
=#
using MPI
include("../helpers.jl")
const TRANSPORT = mpi_transport()
const RANK, NRANKS = MPI.Comm_rank(MPI.COMM_WORLD), MPI.Comm_size(MPI.COMM_WORLD)
const IS_FIRST = RANK == 0
const failures = String[]

# The partitions of this process of the network `net`, which is `nothing` in all processes but the first.
partition_net(net, nparts; kwargs...) = net === nothing ? partition(nothing, nparts; dt = PDT, transport = TRANSPORT, kwargs...) :
                                        partition(net.P, net.C, net.S, nparts; dt = PDT, transport = TRANSPORT, kwargs...)
on_first(build) = IS_FIRST ? build() : nothing
workers_of(pm) = min(length(pm.parts), Threads.nthreads())

report(name, found) = (isempty(found) || push!(failures, "process $(RANK + 1), $name: $(first(found, 5))"); nothing)

normalised(EE) = [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))]
const NETWORKS = (
    # name, builder, plastic, exchange, options
    ("common delay", () -> ei_network(; delay = 8), false, :block, (;)),
    ("common delay, shorter period", () -> ei_network(; delay = 8), false, :block, (; D = 4)),
    ("one delay per synapse", () -> ei_network(; delay = :het), false, :block, (; D = 4)),
    ("STDP, STP, iSTDP, normalisation", () -> ei_network(; delay = :het, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(), meta = normalised),
        true, :block, (; D = 4)),
    ("STDP, common delay", () -> ei_network(; delay = 8, ltp = STDPGerstner()), true, :block, (;)),
    ("in step, no delay", () -> ei_network(; delay = :none), false, :in_step, (;)),
    ("in step, STDP", () -> ei_network(; delay = 8, ltp = STDPGerstner(), meta = normalised), true, :in_step, (;)),
    ("in step, Tripod", tripod_network, false, :in_step, (;)),
    ("random sources", () -> source_network(SOURCES.sparse, SOURCES.dense_rates), true, :block, (;)),
    ("strong input: long messages", () -> ei_network(; delay = 8, μ_layer = 40.0), false, :block, (;)),
)

# Every plasticity rule: (long-term, short-term rule of E -> E, long-term rule of I -> E), as in `arrival_plasticity.jl`.
const HET_STP = MarkramSTPParameterHet(τD = collect(range(50.0f0, 200.0f0; length = 300)), τF = fill(400.0f0, 300), U = collect(range(0.1f0, 0.6f0; length = 300)))
const EVENT_STP, STEP_STP = MarkramSTPParameterEvent(τD = 60.0f0, τF = 200.0f0), MarkramSTPParameterTimestep(τD = 60.0f0, τF = 200.0f0)
const VOLTAGE = (; A_LTP = 1.0f-3, A_LTD = 1.0f-3, θ_LTP = -60.0f0)
const RULES = [
    "STDPGerstner" => (STDPGerstner(A_pre = 1.0f-2, A_post = -1.0f-2), EVENT_STP, iSTDPRate(η = 0.1f0)),
    "STDPConfavreux2025" => (STDPConfavreux2025(κ = -1.0f0), STEP_STP, NoLTP()),
    "STDPWeightDependent" => (STDPWeightDependent(η = 1.0f-2), HET_STP, NoLTP()),
    "STDPAntiSymmetric" => (STDPAntiSymmetric(A_x = 1.0f0, A_y = 1.0f0), NoSTP(), iSTDPPotential(η = 0.01f0, v0 = -55.0f0, τy = 20.0f0)),
    "STDPSymmetric" => (STDPSymmetric(A_x = 1.0f0, A_y = 1.0f0), EVENT_STP, NoLTP()),
    "STDPTriplet" => (STDPTriplet(A3_minus = 1.0f-2), STEP_STP, NoLTP()),
    "STDPTriplet, nearest" => (STDPTriplet(A3_minus = 0.0f0, nearest = true), HET_STP, NoLTP()),
    "STDPMexicanHat" => (STDPMexicanHat(A = 1.0f-2), NoSTP(), NoLTP()),
    "vSTDPDenseParameter" => (vSTDPDenseParameter(; VOLTAGE...), EVENT_STP, NoLTP()),
    "vSTDPDenseParameter, delayed potential" => (vSTDPDenseParameter(; VOLTAGE..., delay_uv = 0.7f0), NoSTP(), NoLTP()),
    "vSTDPParameter" => (vSTDPParameter(; VOLTAGE...), EVENT_STP, NoLTP()),
    "Markram, events" => (NoLTP(), EVENT_STP, NoLTP()),
    "Markram, time steps" => (NoLTP(), STEP_STP, NoLTP()),
]

# With `:block` and one delay per synapse the partitions know the short-term state of the last period only after `gather!`.
late(names) = filter(name -> !occursin("STPVars", name), names)

# A run of all processes: two chunks, then the records, the state, the weights and the gathered model, in process 1.
function compare(name, build, plastic, exchange, options, nparts, owners)
    chunks = [40.0f0, 60.0f0]
    # the serial runs first: a new network restarts the random stream that the gathered model continues
    A, longer = on_first(() -> run_serial!(build(); chunks, plastic)), on_first(() -> run_serial!(build(); chunks = [chunks; 20.0f0], plastic))
    B, clock = on_first(build), Time{Float32}()
    of_model = IS_FIRST ? (; time = clock, assignment = assign(B, nparts, owners)) : (;)
    pm = partition_net(B, nparts; exchange, of_model..., options...)
    IS_FIRST || (pm.pops === pm.parts[1].P && pm.conns === pm.parts[1].C) || push!(failures, "$name: process $(RANK + 1) holds components of the model")
    foreach(duration -> (plastic ? train! : sim!)(pm, duration; workers = workers_of(pm)), chunks)

    whole = PSM._in_one_process(pm)
    weights = [k => merged_weights(pm, k) for (k, c) in enumerate(pm.conns) if c isa SpikingSynapse]
    if IS_FIRST
        isempty(fire_events(A.P[1])[1]) && push!(failures, "$name: no spike")
        found = differences(A, B, whole)
        report("$name, $nparts partitions", exchange === :block ? late(found) : found)
        report("$name, $nparts partitions, weights", [k for (k, W) in weights if !same(PSM.plasticity_value(A.C[k], :W), W)])
    elseif whole !== nothing || any(!isnothing ∘ last, weights)
        push!(failures, "$name: process $(RANK + 1) has received the model")
    end

    # the gathered model goes on as the serial one
    gather!(pm)
    if IS_FIRST
        report("$name, $nparts partitions, gathered", full_differences(A, B))
        run_serial!(B; chunks = [20.0f0], plastic, time = clock)
        report("$name, $nparts partitions, continuation", full_differences(longer, B))
    end
    return pm
end

# What process 1 does to the model between two runs reaches the partitions of all: a reset of the clock, cleared records, spikes that are merged later, `gather!` and a
# further run of the same partitions; and a run of the model alone makes them out of date everywhere.
function between_runs()
    build() = ei_network(; delay = 8, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), μ_layer = 4.0)
    model(net, time) = (; pop = net.P, syn = net.C, stim = net.S, time)
    clear!(net) = foreach(clear_records!, net.P)
    for clears in (false, true), resets in (false, true)
        name = "between runs: clear $clears, reset $resets"
        change!(net, time) = (clears && clear!(net); resets && reset_time!(model(net, time)))
        A = on_first() do
            net, time = build(), Time{Float32}()
            run_serial!(net; chunks = [40.0f0], plastic = true, time)
            change!(net, time)
            run_serial!(net; chunks = [40.0f0, 20.0f0], plastic = true, time)
        end
        B, clock = on_first(build), Time{Float32}()
        pm = partition_net(B, NRANKS + 1; exchange = :block, (IS_FIRST ? (; time = clock) : (;))...)
        train!(pm, 40.0f0; workers = workers_of(pm), merge = false)
        IS_FIRST && change!(B, clock)
        train!(pm, 40.0f0; workers = workers_of(pm))
        gather!(pm)
        train!(pm, 20.0f0; workers = workers_of(pm), merge = false)
        merge_records!(pm)
        gather!(pm)
        IS_FIRST && report(name, full_differences(A, B))

        IS_FIRST && run_serial!(B; chunks = [1.0f0], time = clock)
        refused(() -> sim!(pm, 8PDT; workers = workers_of(pm))) || push!(failures, "$name: process $(RANK + 1) accepted partitions that are out of date")
        refused(() -> gather!(pm)) || push!(failures, "$name: process $(RANK + 1) gathered partitions that are out of date")
    end
    return nothing
end

function exact()
    for (name, build, plastic, exchange, options) in NETWORKS, (nparts, owners) in ((max(2, NRANKS), nothing), (2NRANKS + 1, random_exact_owners))
        pm = compare(name, build, plastic, exchange, options, nparts, owners)
        IS_FIRST && println("  $name: $nparts partitions, ", pm.processes.wire.nexchanges, " exchanges, ", pm.processes.wire.nenlarged, " enlarged")
    end

    # private streams: the results depend on the number of partitions, not on that of the processes or threads
    function build()
        net = ei_network(; delay = 8)
        push!(net.S, PoissonStimulus(net.P[1], :ge; param = PoissonFixed(rate = 4kHz, μ = 2.0f0)))
        return net
    end
    A, B = on_first(build), on_first(build)
    Random.seed!(7)
    IS_FIRST && run_partitions!(A, 8; workers = 1, exchange = :block, streams = :independent)
    Random.seed!(7)
    many = partition_net(B, 8; exchange = :block, streams = :independent)
    sim!(many, 100.0f0; workers = workers_of(many))
    IS_FIRST && report("independent streams", record_differences(A, B))
    return nothing
end

function rules()
    for (name, (ltp, stp, ltpI)) in RULES, (delay, options) in ((:het, (; D = 4)), (8, (;)))
        build = () -> ei_network(; delay, ltp, stp, ltpI, μ_layer = 4.0)
        # the rule acts: the weights or the efficacies of a serial run change, so that the comparison can fail
        if IS_FIRST
            start, stop = build().C[1], run_serial!(build(); chunks = [100.0f0], plastic = true).C[1]
            PSM.plasticity_value(stop, :W) == start.W && stop.ρ == start.ρ && push!(failures, "$name: nothing has changed")
        end
        compare("$name, delay $delay", build, true, :block, options, 2NRANKS, random_exact_owners)
        IS_FIRST && println("  $name, delay $delay")
    end
    return nothing
end

function refused(f)
    try
        f()
        return false
    catch e
        return e isa ArgumentError
    end
end

function refusals()
    build = () -> ei_network(; delay = 8)
    start(net; kwargs...) = partition_net(net, NRANKS; exchange = :block, kwargs...)
    # each in every process, also where the reason is that of another one
    check(f, what) = refused(f) || push!(failures, "process $(RANK + 1): $what was accepted")
    check(() -> start(build()), "a model in every process")
    check(() -> start(nothing), "no model")
    check(() -> partition_net(on_first(build), NRANKS - 1), "a process without partition")
    check(() -> start(on_first(mixed_network); exchange = :in_step), "a connection of rates")
    check(() -> start(on_first(() -> ei_network(; delay = :none))), "a synapse without delay")
    check(() -> start(on_first(build); D = 1 + RANK), "another option in every process")
    pm = start(on_first(build))
    check(() -> sim!(pm, 8PDT; pbar = true), "a progress bar")
    check(() -> sim!(pm, 8PDT * (1 + RANK)), "another duration in every process")
    check(() -> sim!(pm, 3PDT), "a run that is not a whole number of periods")
    return nothing
end

# Every process gets the same advice, the model stays as it was, and a run of all processes is measured with both kinds of random streams.
function advice()
    # with noise of its own for each neuron: only then the two kinds of random streams differ
    build = () -> ei_network(; delay = 8, ltp = STDPGerstner(), stimuli = (E, I) -> [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 3kHz))])
    net = on_first(() -> (Random.seed!(1); build()))
    options = (; dt = PDT, plastic = true, seconds = 0.05, transport = TRANSPORT)
    advice = IS_FIRST ? advise(net.P, net.C, net.S; options...) : advise(nothing; options...)
    check(holds, what) = holds || push!(failures, "process $(RANK + 1): $what")
    IS_FIRST && check(full_differences((Random.seed!(1); build()), net) == String[], "the model has changed")
    texts = MPI.Allgather(hash(sprint(show, MIME("text/plain"), advice)), MPI.COMM_WORLD)
    check(allequal(texts), "another advice in every process")
    together = filter(t -> t.processes == NRANKS, advice.timings)
    check([t.streams for t in together] == [:replay, :independent] && all(t -> t.ms > 0, together), "the processes together were not measured")
    check(length(advice.machine.places) == NRANKS && advice.machine.exchange_us > 0, "the processes are not described")
    check(count(m -> occursin("The $NRANKS processes are", m), advice.messages) == 2, "no verdict on the processes")
    return nothing
end

# One process fails in the middle of a run: the launcher must return an error, and no process may hang.
failing_rate(t, variables) = t > 5 && RANK == NRANKS - 1 ? error("fails on purpose") : 1kHz
function failure()
    build = () -> ei_network(; delay = 8, stimuli = (E, I) -> [PoissonStimulus(E, :ge; param = PoissonVariable(; rate = failing_rate, variables = Dict{Symbol,Any}()))])
    pm = partition_net(on_first(build), 2NRANKS; exchange = :block)
    sim!(pm, 40PDT; workers = min(2, Threads.nthreads()))
    println("process $(RANK + 1): the time before the failure has run")
    sim!(pm, 80PDT; workers = min(2, Threads.nthreads()))
    println("process $(RANK + 1): the run went on after the failure of another one")
end

mode = isempty(ARGS) ? "exact" : ARGS[1]
mode == "exact" ? exact() : mode == "between" ? between_runs() : mode == "rules" ? rules() : mode == "advice" ? advice() : mode == "refusals" ? refusals() : failure()
total = MPI.Allreduce(length(failures), +, MPI.COMM_WORLD)
foreach(println, failures)
flush(stdout)
MPI.Barrier(MPI.COMM_WORLD)
RANK == 0 && println(total == 0 ? "OK" : "FAILED: $total", " $mode, $NRANKS processes, $(Threads.nthreads()) threads")
MPI.Finalize()
exit(total == 0 ? 0 : 1)
