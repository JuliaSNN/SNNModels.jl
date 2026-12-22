#=
Simulation loop of a partitioned model: one task per worker, each running one or more partitions.
=#

# ---- one step of one partition --------------------------------------------------------------------------------------------------
# Every component runs behind a function barrier: the vectors of a partition have abstract element types (see `_run!`).

function _step_population!(p::AbstractPopulation, param, dtr, T, plastic::Bool)
    dt = _step_dt(p, dtr[])
    plastic && update_traces!(p, param, dt, T)
    integrate!(p, param, dt)
    _publish_spikes!(p)
    plastic && plasticity!(p, param, dt, T)
    return nothing
end

_step_connection!(c, dtr, T, plastic::Bool) =
    plastic ? _train_component!(c, getfield(c, :param), dtr, T) : _sim_component!(c, getfield(c, :param), dtr, T)

# Phase A: clock, stimuli, populations; the spikes go to step `k` of outbox buffer `b`.
function _phase_a!(part::Partition, pm::PartitionedModel, b::Int, k::Int, dtr, plastic::Bool)
    T = part.time
    record_zero!(part.P, part.C, part.S, T)
    update_time!(T, dtr[])

    # the stimuli draw from the task-local stream: it is replaced by the private stream of the partition
    if !isempty(part.S)
        copy!(Random.default_rng(), part.rng)
        for s in part.S
            _sim_component!(s, getfield(s, :param), dtr, T)
        end
        copy!(part.rng, Random.default_rng())
    end

    for p in part.P
        _step_population!(p, getfield(p, :param), dtr, T, plastic)
    end
    for (source, outboxes) in zip(pm.sources, pm.outboxes)
        _post_population_spikes!(part.P[source], outboxes[part.id], b, k)
    end
    for p in part.P
        record!(p, T)
        nothing                       # keeps the value of `record!` from being boxed
    end
    return nothing
end

# Phase B: the connections, in the order of the model. The proxies hold the presynaptic spikes.
function _phase_b!(part::Partition, dtr, plastic::Bool)
    copy!(Random.default_rng(), part.rng_local)
    for c in part.C
        _step_connection!(c, dtr, part.time, plastic)
    end
    copy!(part.rng_local, Random.default_rng())
    _retire_all_spikes!(part.P)
    return nothing
end

function _feed_proxies!(part::Partition, pm::PartitionedModel, b::Int, k::Int)
    for (proxy, outboxes) in zip(part.proxies, pm.outboxes)
        _feed_proxy!(proxy, outboxes, b, k)
    end
    return nothing
end

# ---- loops of a worker ----------------------------------------------------------------------------------------------------------
# `mine`: indices of the partitions of the worker. The outbox buffers alternate, so a buffer is never written while it is read.

function _loop_in_step!(pm::PartitionedModel, mine, nsteps::Int, barrier::PartitionBarrier, plastic::Bool)
    dtr = Ref(pm.dt)
    for step in pm.nblocks .+ (1:nsteps)
        b = (step & 1) + 1
        for p in mine
            _phase_a!(pm.parts[p], pm, b, 1, dtr, plastic)
        end
        barrier_wait!(barrier)
        for p in mine
            _feed_proxies!(pm.parts[p], pm, b, 1)
            _phase_b!(pm.parts[p], dtr, plastic)
        end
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
    end
    return nothing
end

# Body of worker `w`: thread settings around the loop. `cores` is empty when the threads are not pinned.
function _run_worker!(pm::PartitionedModel, w::Int, mine, nsteps::Int, barrier::PartitionBarrier, plastic::Bool, cores)
    affinity = _pin_worker!(w, cores)
    subnormals = get_zero_subnormals()
    set_zero_subnormals(true)                # as in `sim!` and `train!`
    try
        loop! = pm.exchange === :in_step ? _loop_in_step! : _loop_block!
        loop!(pm, mine, nsteps, barrier, plastic)
    catch
        abort_barrier!(barrier)
        rethrow()
    finally
        set_zero_subnormals(subnormals)
        isempty(cores) || _set_thread_affinity!(affinity)
    end
    return nothing
end

# Contiguous, balanced assignment of the partitions to the workers.
_assign_partitions(nparts::Int, workers::Int) = [(div(nparts * (w - 1), workers)+1):div(nparts * w, workers) for w in 1:workers]

# ---- entry points ---------------------------------------------------------------------------------------------------------------

function _check_run(pm::PartitionedModel, nsteps, workers, perturbation!, pbar, npt)
    perturbation! === nothing || throw(ArgumentError(
        "run_partitioned!: `perturbation!` is not supported (it needs the whole model at every step); run in chunks and change the model between chunks"))
    pbar && throw(ArgumentError("run_partitioned!: `pbar` is not supported"))
    (npt === nothing || npt == 0) && neurons_per_thread() == 0 || throw(ArgumentError(
        "run_partitioned!: neurons_per_thread must be 0 (the partitions replace the threaded loops)"))
    nsteps % pm.D == 0 || throw(ArgumentError("run_partitioned!: nsteps = $nsteps must be a multiple of the exchange period D = $(pm.D)"))
    1 <= workers <= pm.nparts || throw(ArgumentError(
        "run_partitioned!: workers = $workers must be between 1 and the number of partitions $(pm.nparts)"))
    Threads.nthreads() >= workers || throw(ArgumentError(
        "run_partitioned!: $workers workers need as many Julia threads (have $(Threads.nthreads()))"))
    return nothing
end

"""
    sim!(pm::PartitionedModel, duration; kwargs...)
    train!(pm::PartitionedModel, duration; kwargs...)
    run_partitioned!(pm, nsteps; plastic = false, workers = pm.nparts, pin = true, merge = true, seed = nothing)

Run a partitioned model for `duration` (ms), without (`sim!`) or with (`train!`, `plastic = true`) plasticity. Returns the wall time of
the simulation loop in seconds. A run continues where the previous one stopped.

# Keywords
- `workers = pm.nparts`: number of threads; with fewer workers than partitions, a worker runs several partitions.
- `pin = true`: pin every worker to one core during the run (Linux, more than one worker).
- `merge = true`: move the records into the original populations at the end (see [`merge_records!`](@ref)).
- `seed`: re-seed the random stream of all partitions.
"""
function run_partitioned!(pm::PartitionedModel, nsteps::Integer; plastic::Bool = false, workers::Integer = pm.nparts, pin::Bool = true,
                          merge::Bool = true, seed = nothing, duration = nsteps * pm.dt, perturbation! = nothing, pbar::Bool = false,
                          neurons_per_thread = nothing)
    _check_run(pm, nsteps, workers, perturbation!, pbar, neurons_per_thread)
    seed === nothing || foreach(part -> Random.seed!(part.rng, Int(seed)), pm.parts)
    for part in pm.parts
        _allocate_records!(part.P, part.C, part.S, Float32(pm.dt), Float32(duration))
    end

    barrier = PartitionBarrier(workers)
    assignment = _assign_partitions(pm.nparts, Int(workers))
    cores = pin && workers > 1 ? _cores(_thread_affinity()) : Int[]
    start = time_ns()
    if workers == 1
        _run_worker!(pm, 1, assignment[1], Int(nsteps), barrier, plastic, cores)
    else
        Threads.@threads :static for w in 1:workers
            _run_worker!(pm, w, assignment[w], Int(nsteps), barrier, plastic, cores)
        end
    end
    elapsed = (time_ns() - start) * 1e-9

    pm.nblocks += nsteps ÷ pm.D
    update_time!(pm.time, pm.parts[1].time)
    merge && merge_records!(pm)
    return elapsed
end

sim!(pm::PartitionedModel, duration::Real; kwargs...) = run_partitioned!(pm, round(Int, duration / pm.dt); duration, kwargs...)
train!(pm::PartitionedModel, duration::Real; kwargs...) =
    run_partitioned!(pm, round(Int, duration / pm.dt); plastic = true, duration, kwargs...)
