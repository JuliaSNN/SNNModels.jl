#=
Partitions in several MPI processes against the serial run. The program of every process; `launch.jl` starts it.

Inputs    the number of threads and processes given by the launcher; the argument `exact` (default), `rules`, `failure` or `refusals`.
Outputs   the exit code: 0 if every comparison of every process holds. Process 1 prints a line per network.
=#
using MPI
include("../helpers.jl")
const TRANSPORT = mpi_transport()
const RANK, NRANKS = MPI.Comm_rank(MPI.COMM_WORLD), MPI.Comm_size(MPI.COMM_WORLD)
const failures = String[]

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

# without the work arrays and the caches
rule_state(c) = [getfield(getfield(c, group), f) for group in (:LTPVars, :STPVars) for f in fieldnames(typeof(getfield(c, group)))
                 if !(f in (:Wcur, :cache, :decay)) && getfield(getfield(c, group), f) isa AbstractArray{<:Number}]
rule_state_differences(A, B) = [a.name for (a, b) in zip(A.C, B.C) if a isa SpikingSynapse && !all(splat(same), zip(rule_state(a), rule_state(b)))]

# A run of all processes: two chunks, then the records, the state, the weights and the gathered model, in every process.
function compare(name, build, plastic, exchange, options, nparts, owners)
    chunks = [40.0f0, 60.0f0]
    # the serial runs first: a new network restarts the random stream that the gathered model continues
    A, longer = run_serial!(build(); chunks, plastic), run_serial!(build(); chunks = [chunks; 20.0f0], plastic)
    B, clock = build(), Time{Float32}()
    pm = partition(B.P, B.C, B.S, nparts; dt = PDT, time = clock, exchange, transport = TRANSPORT, assignment = assign(B, nparts, owners), options...)
    workers = min(length(pm.parts), Threads.nthreads())
    foreach(duration -> (plastic ? train! : sim!)(pm, duration; workers), chunks)
    isempty(fire_events(A.P[1])[1]) && push!(failures, "$name: no spike")
    whole = PSM._in_one_process(pm)
    found = differences(A, B, whole)
    report("$name, $nparts partitions", exchange === :block ? late(found) : found)
    weights = [k for (k, c) in enumerate(A.C) if c isa SpikingSynapse && !same(PSM.plasticity_value(c, :W), merged_weights(pm, k))]
    report("$name, $nparts partitions, weights", weights)

    # the gathered model goes on as the serial one, in every process
    gather!(pm)
    report("$name, $nparts partitions, gathered", [serial_differences(A, B); rule_state_differences(A, B)])
    run_serial!(B; chunks = [20.0f0], plastic, time = clock)
    report("$name, $nparts partitions, continuation", [serial_differences(longer, B); rule_state_differences(longer, B)])
    return pm
end

function exact()
    for (name, build, plastic, exchange, options) in NETWORKS, (nparts, owners) in ((max(2, NRANKS), nothing), (2NRANKS + 1, random_exact_owners))
        pm = compare(name, build, plastic, exchange, options, nparts, owners)
        RANK == 0 && println("  $name: $nparts partitions, ", pm.processes.wire.nexchanges, " exchanges, ", pm.processes.wire.nenlarged, " enlarged")
    end

    # private streams: the results depend on the number of partitions, not on that of the processes or threads
    A, B = ei_network(; delay = 8), ei_network(; delay = 8)
    foreach(net -> push!(net.S, PoissonStimulus(net.P[1], :ge; param = PoissonFixed(rate = 4kHz, μ = 2.0f0))), (A, B))
    Random.seed!(7)
    one = run_partitions!(A, 8; workers = 1, exchange = :block, streams = :independent)
    Random.seed!(7)
    many = partition(B.P, B.C, B.S, 8; dt = PDT, exchange = :block, streams = :independent, transport = TRANSPORT)
    sim!(many, 100.0f0; workers = min(length(many.parts), Threads.nthreads()))
    report("independent streams", record_differences(A, B))
    return nothing
end

function rules()
    for (name, (ltp, stp, ltpI)) in RULES, (delay, options) in ((:het, (; D = 4)), (8, (;)))
        build = () -> ei_network(; delay, ltp, stp, ltpI, μ_layer = 4.0)
        # the rule acts: the weights or the efficacies of a serial run change, so that the comparison can fail
        start, stop = build().C[1], run_serial!(build(); chunks = [100.0f0], plastic = true).C[1]
        PSM.plasticity_value(stop, :W) == start.W && stop.ρ == start.ρ && push!(failures, "$name: nothing has changed")
        compare("$name, delay $delay", build, true, :block, options, 2NRANKS, random_exact_owners)
        RANK == 0 && println("  $name, delay $delay")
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
    start(net; kwargs...) = partition(net.P, net.C, net.S, NRANKS; dt = PDT, exchange = :block, transport = TRANSPORT, kwargs...)
    refused(() -> start(ei_network(; delay = 8, seed = 1 + RANK))) || push!(failures, "another model in every process was accepted")
    refused(() -> (net = build(); partition(net.P, net.C, net.S, NRANKS - 1; dt = PDT, transport = TRANSPORT))) || push!(failures, "a process without partition")
    refused(() -> start(mixed_network(); exchange = :in_step)) || push!(failures, "rates were accepted")
    pm = start(build())
    refused(() -> sim!(pm, 8PDT; pbar = true)) || push!(failures, "a progress bar was accepted")
    return nothing
end

# One process fails in the middle of a run: the launcher must return an error, and no process may hang.
failing_rate(t, variables) = t > 5 && RANK == NRANKS - 1 ? error("fails on purpose") : 1kHz
function failure()
    net = ei_network(; delay = 8, stimuli = (E, I) -> [PoissonStimulus(E, :ge; param = PoissonVariable(; rate = failing_rate, variables = Dict{Symbol,Any}()))])
    pm = partition(net.P, net.C, net.S, 2NRANKS; dt = PDT, exchange = :block, transport = TRANSPORT)
    sim!(pm, 40PDT; workers = min(2, Threads.nthreads()))
    println("process $(RANK + 1): the time before the failure has run")
    sim!(pm, 80PDT; workers = min(2, Threads.nthreads()))
    println("process $(RANK + 1): the run went on after the failure of another one")
end

mode = isempty(ARGS) ? "exact" : ARGS[1]
mode == "exact" ? exact() : mode == "rules" ? rules() : mode == "refusals" ? refusals() : failure()
total = MPI.Allreduce(length(failures), +, MPI.COMM_WORLD)
foreach(println, failures)
flush(stdout)
MPI.Barrier(MPI.COMM_WORLD)
RANK == 0 && println(total == 0 ? "OK" : "FAILED: $total", " $mode, $NRANKS processes, $(Threads.nthreads()) threads")
MPI.Finalize()
exit(total == 0 ? 0 : 1)
