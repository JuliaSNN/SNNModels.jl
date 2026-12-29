#=
Which threads, processes and exchange mode for a model.

Purpose   `advise` says how to run a model and why, and whether Julia and the job have been given what the model can use. `parallel = :auto` of `sim!` and `train!`
          follows it.
Inputs    a model, the time step, with or without plasticity.
Outputs   `ModelAdvice`, `advise`, `_automatic_advice`. The text is in `report.jl`.

The exchange mode follows from rules: `:block` wherever the model allows it. The number of threads is measured on copies of the model (`timings.jl`).
=#

"""
    ModelAdvice

Result of [`advise`](@ref); printed, it is a report. To follow it in a run: `sim!(model, duration; parallel = advice)`.

- `parallel`: partitions (threads) to use with the threads that Julia has now; 1 for the serial loop.
- `exchange`, `D`: exchange mode, and its period in steps. `streams`: the random numbers of the partitions, as given to `advise`.
- `neurons_per_thread`: 0, or the chunk size if the threaded loops are faster than partitions (then `parallel = 1`).
- `threads`: number of threads that suits the model on this node, also if Julia has fewer or more.
- `messages`: what to do, one sentence each.
- `refused`: why the model cannot be partitioned; `no_block`: why it cannot use `exchange = :block`.
- `timings`: the measured and predicted durations (`SNNModels.Timing`).
- `machine`: what the program may use (`SNNModels.Machine`).
- `neurons`, `synapses`, `smallest_delay` (ms, `NaN` without synapses), `dt`, `plastic`: the model.
"""
struct ModelAdvice
    parallel::Int
    exchange::Symbol
    D::Int
    streams::Symbol
    neurons_per_thread::Int
    threads::Int
    messages::Vector{String}
    refused::Vector{String}
    no_block::Vector{String}
    timings::Vector{Timing}
    machine::Machine
    neurons::Int
    synapses::Int
    smallest_delay::Float64
    dt::Float64
    plastic::Bool
end

const _WORTH_IT = 1.1             # more threads are advised only if fewer take 10 % longer
const _WORTH_A_RESTART = 1.15     # ... and more threads than Julia has, only if the present ones take 15 % longer than predicted for them
const _CHUNK = 512                # `neurons_per_thread` of the comparison

"""
    advise(model; dt = 0.125ms, plastic = false, seconds = 2, transport = nothing) -> ModelAdvice
    advise(P, C, S; time, kwargs...) -> ModelAdvice

Say how to run `model`: how many threads, which exchange mode, and whether several MPI processes are worth it. The result is printed as a report, which also
compares the threads that Julia has, the cores that the process may use, the SLURM job and the MPI processes with what the model can use.

The model and the random stream are not changed: `advise` runs copies of the model, from its present state. It needs the memory of about three more models. A network
that has not run yet is measured in its initial transient: if its activity is very different later, call `advise` after a first run.

# What is measured and what is not
- With the threads that Julia has: the serial run and 2, 4, 8, ... partitions, all over the same steps, and the threaded loops of `neurons_per_thread`.
- With more threads than Julia has: predicted, from a curve fitted to runs on one kind of processor and adjusted to the measurements of this model. The report marks
  these numbers. Start Julia with the advised number of threads and call `advise` again to measure them.
- With `streams = :independent`, if the model has noise of its own for each neuron (such as a `PoissonStimulus`): the same numbers of partitions. The default `:replay`
  repeats the noise of the whole network in every partition, which can cost more than the partitions save; the report says if it does.
- A second node: an estimate, unless the program runs in several processes (see `transport`).

The advice is the smallest number of threads that is at most 10 % slower than the fastest. Numbers of partitions that could change the rounding of the results
(slices of fewer than 32 neurons, see [`partition`](@ref)) are not advised.

# Keywords
- `dt`: time step of the runs. `plastic = true` for `train!`.
- `seconds = 2`: wall time of the serial measurement; the others are shorter. Longer is more precise. The first call also compiles.
- `streams = :replay`: random numbers of the partitions, as in [`partition`](@ref). The advice is for this choice; with `:replay`, `:independent` is compared with it.
- `transport = mpi_transport()`: with several MPI processes, all of them call `advise`, process 1 with the model and the others with `nothing`. An exchange between the
  processes and a run with all of them are then measured too, and every process gets the same advice.

# Example
```julia
advice = advise(model; plastic = true)
train!(model, 100s; parallel = advice)
```
"""
function advise end

function advise(model::NamedTuple; kwargs...)
    P, C, S = _args_model((), model)
    return _advise((; P, C, S, model.time); kwargs...)
end
advise(P::AbstractVector, C::AbstractVector = [EmptySynapse()], S::AbstractVector = [EmptyStimulus()]; time::Time = Time{_model_float(P)}(), kwargs...) =
    _advise((; P, C, S, time); kwargs...)
advise(::Nothing; kwargs...) = _advise(nothing; kwargs...)

function _advise(network; dt = 0.125ms, plastic::Bool = false, seconds::Real = 2, streams::Symbol = :replay, transport = nothing,
                 compare_streams::Bool = true)
    transport = something(transport, OneProcess())
    seconds > 0 || throw(ArgumentError("advise: seconds must be positive, got $seconds"))
    _check_streams(streams)
    _in_agreement(transport, (; dt = Float64(dt), plastic, seconds = Float64(seconds), streams)) do
        (network === nothing) == (_process(transport) != 1) || throw(ArgumentError(
            "advise: process 1 gives the model, the others give `nothing`, and all of them the `transport`"))
        network === nothing || _check_state_is_whole(network.time, "advise")
    end
    return _or_abort(transport) do
        with_neurons_per_thread(0) do
            machine = _describe_machine(transport)
            study = network === nothing ? nothing : _study(network, float_type(network.time)(dt), plastic, seconds, streams, machine; compare_streams)
            together = _time_all_processes(network, study, machine, transport)
            advice = study === nothing ? nothing : _conclude(study, together, machine)
            return _broadcast_object(transport, advice)::ModelAdvice
        end
    end
end

# ---- what the model allows ------------------------------------------------------------------------------------------------------------------

# Whether a model can be split, and how it can exchange. `counts`: the numbers of partitions up to `limit` that keep the rounding of the serial run.
function _examine_choice(network, dt, streams::Symbol, limit::Int)
    (; P, C, S, time) = network
    cannot(reasons) = (; refused = reasons, no_block = String[], exchange = :in_step, D = 1, counts = Int[])
    any(p -> p.N < 2, P) && return cannot(["a population has fewer than two neurons"])

    function examine(exchange)
        refusals = Refusals()
        plan = _plan_partition(P, C, S, _aligned_slices(P, 2, 16); dt, exchange, D = :auto, streams, time, refusals)
        return plan === nothing ? 0 : plan.D, _without_name.(refusals.messages)
    end
    _, refused = examine(:in_step)
    isempty(refused) || return cannot(refused)
    D, no_block = examine(:block)

    keeps_rounding(n) = all(p -> p.N >= n && all(r -> _is_exact_slice(r, p.N), _slices(Int(p.N), n, 16)), P)
    counts = filter(keeps_rounding, 2:limit)
    return isempty(no_block) ? (; refused, no_block, exchange = :block, D, counts) : (; refused, no_block, exchange = :in_step, D = 1, counts)
end

# A message of `partition` without the name of the function.
_without_name(message) = replace(message, r"^(partition|run_partitioned!): " => "")

# The keyword `D` of `partition` for a choice.
_period_option(choice) = choice.exchange === :block ? choice.D : :auto

# ---- measurements ---------------------------------------------------------------------------------------------------------------------------

_round_up(n, D::Int) = cld(max(ceil(Int, n), 1), D) * D

# 2, 4, 8, ... and the largest, of the numbers of partitions `counts` (ascending).
_some_of(counts) = filter(p -> ispow2(p) || p == last(counts), counts)

function _study(network, dt, plastic::Bool, seconds, streams::Symbol, machine::Machine; compare_streams::Bool = true)
    usable = _usable(first(machine.places))
    limit = max(machine.node_cores, usable)
    choice = _examine_choice(network, dt, streams, limit)
    steps_per_second = 1000 / Float64(dt)

    # a first short run gives the length of the others
    start = _round_up(steps_per_second / 100, choice.D)
    per_step = _wall_of_loop(network, Trial(dt, plastic, start, start)) / start
    trial = Trial(dt, plastic, 2start, _round_up(clamp(seconds / per_step, start, 1e7), choice.D))

    time_with(kind, choice, p) = _time_partitions(network, trial, p; choice.exchange, D = _period_option(choice), streams = kind)
    time_all(kind, choice) = [time_with(kind, choice, p) for p in _some_of(filter(<=(usable), choice.counts))]
    timings = [_time_serial(network, trial); time_all(streams, choice)]
    usable > 1 && _has_threaded_loops(network) && push!(timings, _time_threaded_loops(network, trial, _CHUNK))

    independent, repeated_ms = nothing, 0.0
    if compare_streams && streams === :replay && isempty(choice.refused) && _has_private_noise(network)
        other = _examine_choice(network, dt, :independent, limit)
        if isempty(other.refused) && !isempty(other.counts)
            independent = (; choice = other, timings = time_all(:independent, other))
            repeated_ms = isempty(independent.timings) ?
                          _repeated_ms_on_one_thread(time_with(:replay, choice, 2), time_with(:independent, other, 2)) :
                          _repeated_ms(filter(t -> t.mode === :partitions, timings), independent.timings)
        end
    end
    return (; network, streams, choice, trial, timings, steps_per_second, independent, repeated_ms)
end

# Whether `neurons_per_thread` changes anything here: a population of more than one chunk, and a task that may start threaded loops.
_has_threaded_loops(network) = _may_use_threaded_loops() && any(p -> nchunks(p.N, _bpc_value(_CHUNK)) > 1, network.P)

_repeated_ms_on_one_thread(replay::Timing, independent::Timing) = max(0.0, replay.ms - independent.ms)

# Collective. All processes of the transport together, one partition per thread, with every kind of streams of the study; empty for one process, or if the model
# cannot be run so.
function _time_all_processes(network, study, machine::Machine, transport::PartitionTransport)
    _nprocesses(transport) == 1 && return Timing[]
    nparts = length(machine.places) * minimum(_usable, machine.places)
    request = _broadcast_object(transport, study === nothing ? nothing : _request_for_all(study, nparts))
    request === nothing && return Timing[]
    return [_time_partitions(network, request.trial, nparts; request.exchange, request.D, streams, transport) for streams in request.kinds]
end

function _request_for_all(study, nparts::Int)
    (; choice, trial, network) = study
    isempty(choice.refused) && all(p -> p.N >= nparts, network.P) || return nothing
    any(c -> c isa RateReader || partition_layout(c).sends isa SendsReduction, network.C) && return nothing      # see `_check_can_be_sent`
    kinds = study.independent === nothing ? [study.streams] : [study.streams, :independent]
    return (; trial, choice.exchange, D = _period_option(choice), kinds)
end

# ---- conclusions ----------------------------------------------------------------------------------------------------------------------------

# The fewest threads that take at most 10 % longer than the fastest.
function _fewest(timings)
    fastest = minimum(t -> t.ms, timings)
    return argmin(t -> t.threads, filter(t -> t.ms <= _WORTH_IT * fastest, timings))
end

# The best run with one kind of streams: `now` with the threads that Julia has, `best` with up to as many as the node has cores; and the predictions.
function _choose(serial::Timing, parts, loops, choice, usable::Int, predict)
    now = _fewest([serial; parts])
    !isempty(loops) && now.ms > _WORTH_IT * only(loops).ms && (now = only(loops))
    predicted = predict.(_some_of(filter(>(usable), choice.counts)))
    best = _fewest([now; predicted])
    best.measured || now.ms > _WORTH_A_RESTART * best.ms || (best = now)
    return (; now, best, predicted)
end

function _conclude(study, together, machine::Machine)
    (; network, streams, choice, trial, timings, steps_per_second, independent, repeated_ms) = study
    usable = _usable(first(machine.places))
    serial = first(timings)
    parts = filter(t -> t.mode === :partitions, timings)
    loops = filter(t -> t.mode === :neurons_per_thread, timings)

    # the curve has no repeated noise: it is adjusted to the runs with `:independent` if there are any
    factor = _model_factor(serial.ms, independent === nothing ? parts : independent.timings, steps_per_second, choice.exchange)
    predict(kind) = p -> Timing(:partitions, p, 1, _predicted_ms(serial.ms, p, steps_per_second, choice.exchange, factor) +
                                                   (kind === :replay ? repeated_ms * (1 - 1 / p) : 0.0), false, kind)
    chosen = _choose(serial, parts, loops, choice, usable, predict(streams))
    other = independent === nothing ? nothing : _choose(serial, independent.timings, loops, independent.choice, usable, predict(:independent))
    noise_limits = other !== nothing && _WORTH_A_RESTART * other.best.ms < chosen.best.ms

    all_timings = [timings; chosen.predicted]
    other === nothing || append!(all_timings, independent.timings, other.predicted)
    append!(all_timings, together)

    condition = noise_limits ? " with `streams = :replay`" : ""
    messages = [noise_limits ? [_noise_message(chosen.best, other.best, other.now, independent.choice.exchange)] : String[]
                _thread_messages(chosen.now, chosen.best, timings, machine, condition)
                _process_messages(study, chosen, noise_limits ? other : nothing, together, machine)
                _limit_messages(network.P, choice, machine)]
    smallest = min_delay_steps(network.C, trial.dt)
    now, uses_loops = chosen.now, chosen.now.mode === :neurons_per_thread
    return ModelAdvice(uses_loops ? 1 : now.threads, choice.exchange, choice.D, streams, uses_loops ? _CHUNK : 0, chosen.best.threads, messages, choice.refused,
                       choice.no_block, all_timings, machine, sum(p -> Int(p.N), network.P), sum(c -> hasproperty(c, :W) ? length(c.W) : 0, network.C; init = 0),
                       smallest == typemax(Int) ? NaN : smallest * Float64(trial.dt), Float64(trial.dt), trial.plastic)
end

# ---- `parallel = :auto` ---------------------------------------------------------------------------------------------------------------------

const _WORTH_MEASURING = 10.0     # s: the partitions of a shorter run cost more, to compile and to measure, than they save

# What is known of a model is kept with its clock, so that a simulation in many calls is measured once: for every question (time step, plasticity, streams, threads) the
# `parts` of the model for which it was asked, the duration of a step (s), and the advice, `nothing` as long as no run was worth a measurement.
struct KeptAdvice
    parts::Vector{Tuple{String,Int}}
    per_step::Float64
    advice::Union{Nothing,ModelAdvice}
end
const _KEPT_ADVICE = WeakKeyDict{Time,Dict{Any,KeptAdvice}}()

# The populations with their sizes, and the synapses: the clock may go on with another model (`compose(...; time)`).
_parts_of(network) = [[(p.id, Int(p.N)) for p in network.P]; [(c.id, length(c.fireI)) for c in network.C if c isa SpikingSynapse]]

"""
    _automatic_advice(network, dt, plastic, nsteps, streams) -> Union{Nothing,ModelAdvice}

The advice for a run of `nsteps` steps; `nothing` if the run should be serial without a measurement: one thread, or a short run.
"""
function _automatic_advice(network, dt, plastic::Bool, nsteps::Int, streams::Symbol)
    Threads.nthreads(:default) == 1 && return nothing
    question = (Float64(dt), plastic, streams, Threads.nthreads(:default))
    answers, parts = get!(() -> Dict{Any,KeptAdvice}(), _KEPT_ADVICE, network.time), _parts_of(network)
    kept = get(answers, question, nothing)
    kept !== nothing && kept.parts != parts && (kept = nothing)
    kept === nothing || kept.advice === nothing || return kept.advice

    first_steps = _round_up(10 / Float64(dt), 1)
    nsteps > 4first_steps || return nothing
    per_step = kept === nothing ? _wall_of_loop(network, Trial(dt, plastic, first_steps, first_steps)) / first_steps : kept.per_step
    answers[question] = KeptAdvice(parts, per_step, nothing)
    nsteps * per_step > _WORTH_MEASURING || return nothing
    advice = _advise(network; dt, plastic, streams, compare_streams = false, seconds = clamp(0.02 * nsteps * per_step, 0.2, 2.0))
    answers[question] = KeptAdvice(parts, per_step, advice)
    @info "parallel = :auto uses $(_how(advice)). `advise(model)` gives the reasons." threads_of_Julia = Threads.nthreads(:default) advised_threads = advice.threads
    return advice
end
