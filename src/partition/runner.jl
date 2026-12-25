#=
Simulation loop of a partitioned model: one task per worker, each running one or more partitions.

Inputs    a `PartitionedModel`, the duration or number of steps of the run, and the options of `run_partitioned!`.
Outputs   `run_partitioned!`, `sim!`, `train!`: they advance the partitions and the clock, and return the wall time of the loop.
=#

# ---- one step of one partition --------------------------------------------------------------------------------------------------
# Every component runs behind a function barrier: the vectors of a partition have abstract element types (see `_run!`). The barrier takes
# the component and its parameter, both read outside: a parameter field of abstract type read behind the barrier would be copied at every step.

function _step_population!(p::AbstractPopulation, param, dtr, T, plastic::Bool)
    dt = _step_dt(p, dtr[])
    plastic && update_traces!(p, param, dt, T)
    integrate!(p, param, dt)
    _publish_spikes!(p)
    plastic && plasticity!(p, param, dt, T)
    return nothing
end

_step_connection!(@nospecialize(c), dtr, T, plastic::Bool) =
    plastic ? _train_component!(c, getfield(c, :param), dtr, T) : _sim_component!(c, getfield(c, :param), dtr, T)

# The stimuli draw from the task-local stream: it is replaced by the common stream of the partition. Private streams are in the stimuli.
function _run_stimuli!(part::Partition, dtr)
    isempty(part.S) && return nothing
    copy!(Random.default_rng(), part.rng)
    for s in part.S
        _sim_component!(s, getfield(s, :param), dtr, part.time)
    end
    copy!(part.rng, Random.default_rng())
    return nothing
end

function _step_populations!(part::Partition, dtr, T, plastic::Bool)
    isempty(part.random) && isempty(part.unchecked_draws) || return _step_drawing_populations!(part, dtr, T, plastic)
    for (p, param) in zip(part.P, part.params)
        _step_population!(p, param, dtr, T, plastic)
    end
    return nothing
end

# The same, in a model with populations that draw random numbers (`random_populations.jl`), or that do not say whether they do: for these the random
# stream is compared before and after the update.
function _step_drawing_populations!(part::Partition, dtr, T, plastic::Bool)
    for (i, p) in enumerate(part.P)
        update = isempty(part.random) ? nothing : part.random[i]
        if update !== nothing
            _step_random_population!(update, p, part.params[i], part.rng, dtr, T, plastic)
            continue
        end
        checked = i in part.unchecked_draws
        checked && copy!(part.stream, Random.default_rng())
        _step_population!(p, part.params[i], dtr, T, plastic)
        checked && !_same_stream(part.stream) && _refuse_draws(p)
    end
    return nothing
end

# Phase A: clock, stimuli, populations; the spikes go to step `k` of outbox buffer `b`.
function _phase_a!(part::Partition, pm::PartitionedModel, b::Int, k::Int, dtr, plastic::Bool)
    T = part.time
    get_time(T) > 0 || _record_partition!(part, T, true)      # the sample at time 0, before the first step
    update_time!(T, dtr[])

    _run_stimuli!(part, dtr)
    _step_populations!(part, dtr, T, plastic)
    for (source, outboxes) in zip(pm.sources, pm.outboxes)
        _post_population_spikes!(part.P[source], outboxes[part.id], b, k)
    end
    for (source, writer) in part.writers
        _post_values!(part.P[source], writer, b, plastic)
    end
    _record_partition!(part, T)
    return nothing
end

# Phase B: the connections, in the order of the model. The proxies hold the presynaptic spikes.
function _phase_b!(part::Partition, dtr, plastic::Bool)
    for c in part.C
        _step_connection!(c, dtr, part.time, plastic)
    end
    _retire_all_spikes!(part.P)
    return nothing
end

# Phase B of a step with a turnover event: all partitions run connection `k` before any runs a turnover at a later position, since the
# rewiring needs the state of the whole synapse at that point of the step.
function _phase_b_with_turnover!(pm::PartitionedModel, mine, barrier::PartitionBarrier, dtr)
    for k in eachindex(pm.conns)
        i = findfirst(t -> t.connection == k, pm.turnovers)
        if i !== nothing && _is_event(pm.turnovers[i], pm.parts[first(mine)].time)
            _run_turnover!(pm.turnovers[i], pm.parts, mine, barrier, pm.dt)
        else
            for p in mine
                _step_connection!(pm.parts[p].C[k], dtr, pm.parts[p].time, true)
            end
        end
    end
    for p in mine
        _retire_all_spikes!(pm.parts[p].P)
    end
    return nothing
end

function _feed_proxies!(part::Partition, pm::PartitionedModel, b::Int, k::Int)
    for (proxy, outboxes, in_order) in zip(part.proxies, pm.outboxes, pm.in_order)
        _feed_proxy!(proxy, outboxes, b, k)
        in_order || _sort_proxy!(proxy, outboxes, b, k, part.merging)
    end
    return nothing
end

# Rates of whole populations at this step, and the weights that the partitions have updated in the last one.
function _receive_values!(part::Partition, b::Int, plastic::Bool)
    for reader in part.readers
        _read_values!(reader, b, plastic)
    end
    plastic && foreach(_take_weights!, part.learning)
    return nothing
end

# Weight updates that sum over the neurons of all partitions (`LocalRateSynapse`): each partition updates some presynaptic neurons, when all of them have
# transmitted with the weights of this step.
function _update_all_columns!(pm::PartitionedModel, mine, barrier::PartitionBarrier, dtr)
    barrier_wait!(barrier)
    for p in mine, c in pm.parts[p].learning
        _update_columns!(c, getfield(c, :param), dtr, pm.parts[p].time)
    end
    return nothing
end

# The weights of a connection that learns are the whole of them, which the partitions have updated together (`_update_all_columns!`): they are recorded after
# the partitions have all finished, by the worker of the first one. Every worker decides from the clock of its own partition, since the others may have
# started the next step, and from the monitors of the first partition, which holds them; without a monitor of the weights, or at a step that is not
# sampled, nobody waits.
function _record_learned_weights!(pm::PartitionedModel, mine, barrier::PartitionBarrier, plastic::Bool)
    part = pm.parts[first(mine)]
    _weights_sampled(first(pm.parts).learning, part.time) || return nothing
    plastic && barrier_wait!(barrier)
    1 in mine && foreach(c -> _record_in_step!(c.columns, part.time, _step_start(part.time)), part.learning)
    return nothing
end

# ---- loops of a worker ----------------------------------------------------------------------------------------------------------
# `mine`: positions in `pm.parts` of the partitions of the worker. The outbox buffers alternate, so a buffer is never written while it is read.

function _loop_in_step!(pm::PartitionedModel, mine, nsteps::Int, barrier::PartitionBarrier, plastic::Bool, progress = nothing,
                        calls = nothing)
    dtr = Ref(pm.dt)
    reporting = progress !== nothing && 1 in mine           # the worker of the first partition shows the bar
    for step in pm.nblocks .+ (1:nsteps)
        b = (step & 1) + 1
        calls === nothing || _perturb_partitions!(calls, pm, mine, barrier, step - pm.nblocks - 1)
        for p in mine
            _phase_a!(pm.parts[p], pm, b, 1, dtr, plastic)
            progress === nothing || _count_fires!(progress, pm.parts[p], b)
        end
        barrier_wait!(barrier)
        _meet_processes!(pm, mine, barrier, b)
        reporting && _report_step!(progress, pm, b)
        for p in mine
            _feed_proxies!(pm.parts[p], pm, b, 1)
            _receive_values!(pm.parts[p], b, plastic)
        end
        clock = pm.parts[first(mine)].time              # equal in all partitions
        if plastic && any(turnover -> _is_event(turnover, clock), pm.turnovers)
            _phase_b_with_turnover!(pm, mine, barrier, dtr)
        else
            for p in mine
                _phase_b!(pm.parts[p], dtr, plastic)
            end
        end
        plastic && !isempty(first(pm.parts).learning) && _update_all_columns!(pm, mine, barrier, dtr)
        isempty(first(pm.parts).learning) || _record_learned_weights!(pm, mine, barrier, plastic)
    end
    return nothing
end

function _loop_block!(pm::PartitionedModel, mine, nsteps::Int, barrier::PartitionBarrier, plastic::Bool)
    dtr = Ref(pm.dt)
    for block in pm.nblocks .+ (1:(nsteps÷pm.D))
        b = (block & 1) + 1                  # written in this block
        previous = 3 - b                     # read in this block; empty in the first one
        for p in mine, k in 1:pm.D
            part = pm.parts[p]
            block > 1 ? _feed_proxies!(part, pm, previous, k) : foreach(_clear_proxy!, part.proxies)
            _phase_a!(part, pm, b, k, dtr, plastic)
            _phase_b!(part, dtr, plastic)
        end
        barrier_wait!(barrier)
        _meet_processes!(pm, mine, barrier, b)
    end
    return nothing
end

# All workers of this process have written the buffer `b`: the first one exchanges it with the other processes while the others wait.
function _meet_processes!(pm::PartitionedModel, mine, barrier::PartitionBarrier, b::Int)
    _nprocesses(pm) == 1 && return nothing
    1 in mine && _exchange_outboxes!(pm.processes, pm.outboxes, b, pm.D)
    barrier_wait!(barrier)
    return nothing
end

# Body of worker `w`: thread settings around the loop. `cores` is empty when the threads are not pinned.
function _run_worker!(pm::PartitionedModel, w::Int, mine, nsteps::Int, barrier::PartitionBarrier, plastic::Bool, cores, progress = nothing,
                      calls = nothing, flush::Bool = true)
    affinity, subnormals = _CpuMask(), get_zero_subnormals()
    try
        # every failure, also of the settings, must release the workers that wait at the barrier
        affinity = _pin_worker!(w, cores)
        set_zero_subnormals(flush)           # as in `sim!` and `train!`
        if pm.exchange === :in_step
            _loop_in_step!(pm, mine, nsteps, barrier, plastic, progress, calls)
        else
            _loop_block!(pm, mine, nsteps, barrier, plastic)
        end
    catch
        abort_barrier!(barrier)
        rethrow()
    finally
        set_zero_subnormals(subnormals)
        _set_thread_affinity!(affinity)      # no-op if the thread was not pinned
    end
    return nothing
end

# ---- entry points ---------------------------------------------------------------------------------------------------------------

function _check_request(pm::PartitionedModel, nsteps, plastic, workers, perturbation!, pbar, npt)
    perturbation! === nothing || pm.nparts == 1 || _check_perturbation_request(pm, perturbation!)
    pbar && pm.nparts > 1 && pm.exchange === :block && throw(ArgumentError(
        "run_partitioned!: `pbar` is not supported with exchange = :block: the partitions meet every D = $(pm.D) steps, so the spikes of a single step are " *
        "not at one place to be counted (the bar shows the rate of the last step before every step). Use exchange = :in_step, or run without the bar"))
    (npt === nothing || npt == 0) && neurons_per_thread() == 0 || throw(ArgumentError(
        "run_partitioned!: neurons_per_thread must be 0 (the partitions replace the threaded loops)"))
    nsteps % pm.D == 0 || throw(ArgumentError("run_partitioned!: nsteps = $nsteps must be a multiple of the exchange period D = $(pm.D)"))
    pm.nparts == 1 || _check_clock(pm)
    _check_emission_rules_kept(pm, plastic)
    1 <= workers <= length(pm.parts) || throw(ArgumentError(
        "run_partitioned!: workers = $workers must be between 1 and the number of partitions $(length(pm.parts))" * (_nprocesses(pm) == 1 ? "" : " of this process")))
    _nprocesses(pm) == 1 || (perturbation! === nothing && !pbar) || throw(ArgumentError(
        "run_partitioned!: `perturbation!` and `pbar` are not supported with several processes"))
    Threads.nthreads() >= workers || throw(ArgumentError(
        "run_partitioned!: $workers workers need as many Julia threads (have $(Threads.nthreads()))"))
    return nothing
end

function _check_perturbation_request(pm::PartitionedModel, perturbation!)
    _is_local(perturbation!) || throw(ArgumentError(
        "run_partitioned!: with $(pm.nparts) partitions `perturbation!` must be declared local: every partition calls it with its own neurons only. If the " *
        "function treats every neuron and synapse by itself, pass `LocalPerturbation(f)`. Otherwise use one partition, where it gets the whole model as in " *
        "`sim!`, or run in pieces: `sim!(pm, t1)`, `gather!(pm)`, change the model, `partition` again and `sim!` the rest"))
    pm.exchange === :in_step || throw(ArgumentError(
        "run_partitioned!: `perturbation!` is not supported with exchange = :block: the partitions read the spikes D = $(pm.D) steps after their emission, " *
        "so that a weight changed at one step would act on spikes emitted before it. Use exchange = :in_step"))
    _check_replica_monitors(pm.pops, pm.layouts, pm.streams)
    return nothing
end

_is_local(perturbation!) = perturbation! isa LocalPerturbation

"""
    sim!(pm::PartitionedModel, duration; kwargs...)
    train!(pm::PartitionedModel, duration; kwargs...)
    run_partitioned!(pm, nsteps; plastic = false, workers = length(pm.parts), pin = true, merge = true, seed = nothing, flush_subnormals = true)

Run a partitioned model for `duration` (ms), without (`sim!`) or with (`train!`, `plastic = true`) plasticity. Returns the wall time of
the simulation loop in seconds. A run continues where the previous one stopped. A model with one partition is run by the serial loop.

# The clock between two runs
`reset_time!(model)`, or `reset_time!(T)` for the clock `T` given to `partition`, resets the partitions too: the next run gives the results of a serial
simulation that was reset at the same point. The stored spike times of the plasticity rules and the records are shifted, the spike list of a
`SpikeTimeStimulus` starts again, and the periodic rules act one period later. Any other change of the clock is an `ArgumentError` at the start of the
next run: a time written by hand, a serial run of the model, or a run of another partitioned model made from it. To go on at another time call `gather!`,
set the clock, and call `partition` again.

An exception during the loop (e.g. in the rate function of a stimulus) is fatal, as in the serial loop: the partitions stop at different
points of a step, and neither they nor the records of the run can be used any more. Discard the partitioned model; with one partition
the original model too, since the run modifies it.

# Keywords
- `workers = length(pm.parts)`: number of threads of this process, by default one per partition; with fewer workers than partitions, a worker runs several partitions.
- `pin = true`: pin every worker to one core during the run (Linux, more than one worker or process). `partition` builds every partition on the core of its worker, so
  that its memory is on the same socket; this holds for the default number of workers. The processes of a node take different cores, those to which
  the launcher has bound them or, without binding, one after the other.
- `merge = true`: append the recorded spikes to the records of the original populations at the end. With `false` they stay in the
  partitions until [`merge_records!`](@ref) or the end of a later run; the other recorded variables are written in place in both cases.
  `clear_records!` on the original populations also discards the spikes that are not merged yet.
- `pbar = false`: show the progress bar of the serial simulation, with the running firing rates of the populations that record `:fire` and the time of the model. The
  first worker shows it; the others only count the spikes of their slices. Not supported with `exchange = :block`.
- `perturbation!`: function called before every step as `perturbation!(; P, C, S, t, dt, start_time)`, see [`sim!`](@ref). With several partitions each one
  calls it with its own neurons, so that it must be declared [`LocalPerturbation`](@ref), and `exchange` must be `:in_step` (`ArgumentError` otherwise). A
  function that needs the whole model can be used with one partition, or between two runs with `gather!`, the change and `partition`.
- `flush_subnormals = true`: flush subnormal results to zero during the run, as [`sim!`](@ref).
- `seed`: re-seed the random stream of the model, and the private streams of `streams = :independent` with it, as `Random.seed!(seed)`
  before `partition` does.
"""
function run_partitioned!(pm::PartitionedModel, nsteps::Integer; plastic::Bool = false, workers::Integer = length(pm.parts), pin::Bool = true,
                          merge::Bool = true, seed = nothing, duration = _elapsed(nsteps, _time_grid(pm.dt)...), perturbation! = nothing, pbar::Bool = false,
                          neurons_per_thread = nothing, flush_subnormals::Bool = true)
    _check_request(pm, nsteps, plastic, workers, perturbation!, pbar, neurons_per_thread)
    seed === nothing || foreach(part -> _seed_streams!(part, Int(seed)), pm.parts)

    # the stimuli run on the streams of the partitions: the stream of the caller is put back at the end
    caller_rng = copy(Random.default_rng())
    try
        pm.nparts == 1 && return _run_unsplit!(pm, Int(nsteps), duration, plastic, pbar, perturbation!, flush_subnormals)
        return _run_split!(pm, Int(nsteps), duration, Int(workers), plastic, pin, merge, pbar, perturbation!, flush_subnormals)
    catch e
        # the other processes wait in a collective call, or will
        _nprocesses(pm) == 1 || _abort_processes(pm.processes.transport, e, catch_backtrace())
        rethrow()
    finally
        copy!(Random.default_rng(), caller_rng)
    end
end

# Serial loop on the original model, with the stream of the partitioned model. Returns the wall time of the loop.
function _run_unsplit!(pm::PartitionedModel, nsteps::Int, duration, plastic::Bool, pbar::Bool, perturbation!, flush::Bool)
    whole = only(pm.parts)
    (; P, C, S, time, rng) = whole
    grid = _time_grid(pm.dt)
    _check_run(time, nsteps, grid...)
    _check_float32_times(S, grid[1])
    _allocate_records!(P, C, S, pm.dt, duration)

    copy!(Random.default_rng(), rng)
    start = time_ns()
    loop! = pbar ? _run_pbar! : _run_loop!
    with_flush_subnormals(flush) do
        loop!(plastic ? _train_step! : _sim_step!, P, C, S, pm.dt, Ref(pm.dt), nsteps, grid, time, perturbation!, get_time(time))
    end
    elapsed = (time_ns() - start) * 1e-9
    foreach(_check_sums, P)
    copy!(rng, Random.default_rng())
    return elapsed
end

function _run_split!(pm::PartitionedModel, nsteps::Int, duration, workers::Int, plastic::Bool, pin::Bool, merge::Bool, pbar::Bool, perturbation!,
                     flush::Bool)
    # the limits of the clock and of the times given in Float32, as in the serial simulation
    grid = _time_grid(pm.dt)
    _check_run(pm.time, nsteps, grid...)
    _check_float32_times(pm.stims, grid[1])

    calls = _perturbation_calls(pm, perturbation!)         # calls the function on copies: the partitions have not changed if it is refused
    calls === nothing || (pm.is_perturbed = true)
    _start_clock!(pm)
    _open_records!(pm, nsteps, duration)
    _mark_older_than_partitions!(pm.pops)                  # the original model is not changed by the run: `save_model` refuses it until `gather!`
    pm.interrupted = true
    progress = pbar ? _start_progress(pm, nsteps) : nothing
    elapsed = _run_workers!(pm, nsteps, workers, plastic, pin, progress, calls, flush)
    calls === nothing || _check_original(calls)
    foreach(_check_sent_vectors, pm.parts)               # before the run is closed: the model stays marked as interrupted
    _close_records!(pm)
    plastic && foreach(part -> foreach(_take_weights!, part.learning), pm.parts)

    pm.nblocks += nsteps ÷ pm.D
    nsteps > 0 && (pm.emission_rules = [_follows_emissions(c, plastic) for c in pm.parts[1].C])
    update_time!(pm.time, pm.parts[1].time)
    merge && merge_records!(pm)
    pm.interrupted = false
    foreach(part -> foreach(_check_sums, part.P), pm.parts)
    foreach(_check_parameters_kept, pm.parts)
    _check_common_values(pm)
    return elapsed
end

# The parameter of a population is read once per run (`_read_parameters!`), by the serial loop at every step: another one put in its place was not seen.
function _check_parameters_kept(part::Partition)
    replaced = [p for (p, param) in zip(part.P, part.params) if getfield(p, :param) !== param]
    append!(replaced, [r.population for r in part.random if r isa Replica && getfield(r.population, :param) !== r.param])
    isempty(replaced) || error(
        "partition: the update of the $(_describe(first(replaced))) puts another parameter in its field `param`, which the partition runner reads once per " *
        "run: change the parameter in place, or keep the value in a field of the population. The results are not those of the serial simulation: discard them")
    return nothing
end

# The values inferred to be common to all neurons (user populations and rules) must be equal in all partitions.
function _check_common_values(pm::PartitionedModel)
    for (i, (pop, layout)) in enumerate(zip(pm.pops, pm.layouts))
        _check_common_values([part.P[i] for part in pm.parts], layout, _describe(pop))
    end
    for (k, (c, layout)) in enumerate(zip(pm.conns, pm.conn_layouts))
        c isa SpikingSynapse && _check_common_values([part.C[k] for part in pm.parts], layout, "synapse $(c.name)")
    end
    return nothing
end

function _seed_streams!(part::Partition, seed::Int)
    Random.seed!(part.rng, seed)
    _seed_private_streams!(part.noise, part.rng, part.id)
    _seed_private_streams!(part.population_noise, part.rng, part.id, _population_seed)
    return nothing
end

# Run the loop on `workers` threads; returns its wall time in seconds.
function _run_workers!(pm::PartitionedModel, nsteps::Int, workers::Int, plastic::Bool, pin::Bool, progress = nothing, calls = nothing,
                       flush::Bool = true)
    barrier = PartitionBarrier(workers)
    assignment = _assign_partitions(length(pm.parts), workers)
    cores = _worker_cores(pm.processes, workers, pin)
    foreach(_read_parameters!, pm.parts)
    subnormals = flush || get_zero_subnormals()          # without the keyword the workers compute as the calling thread
    _nprocesses(pm) == 1 || _synchronise(pm.processes.transport)
    start = time_ns()
    if workers == 1
        _run_worker!(pm, 1, assignment[1], nsteps, barrier, plastic, cores, progress, calls, subnormals)
    else
        _throw_first_failure() do
            _on_threads(w -> _run_worker!(pm, w, assignment[w], nsteps, barrier, plastic, cores, progress, calls, subnormals), workers)
        end
    end
    return (time_ns() - start) * 1e-9
end

# Run `f`; of the failures of several workers, throw the exception that stopped the others, as the serial loop does. The traces of all of them are shown as its cause.
function _throw_first_failure(f)
    try
        f()
    catch e
        failures = e isa CompositeException ? e.exceptions : Any[e]
        causes = [failure isa TaskFailedException ? failure.task.exception : failure for failure in failures]
        k = findfirst(cause -> !(cause isa WorkerAborted), causes)
        throw(causes[something(k, 1)])
    end
    return nothing
end

# Number of steps of the serial loop for the same arguments.
_number_of_steps(dt, duration) = _step_count(duration, first(_time_grid(dt)))

sim!(pm::PartitionedModel, duration::Real; kwargs...) =
    run_partitioned!(pm, _number_of_steps(pm.dt, duration); duration, kwargs...)
train!(pm::PartitionedModel, duration::Real; kwargs...) =
    run_partitioned!(pm, _number_of_steps(pm.dt, duration); plastic = true, duration, kwargs...)
