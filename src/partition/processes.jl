#=
One model, several processes: process 1 holds the model, all of them its partitions.

Purpose   the memory of the whole model is needed in one process only. Process 1 plans the split, cuts the partitions a few at a time and sends them to their
          processes; at the end of a run it receives their records, and in `gather!` their state.
Inputs    the model in process 1, `nothing` in the others.
Outputs   `_partition_in_processes`; `_holds_model`; `_in_agreement` (checks), `_or_abort`; `_share_clock!`.

In the other processes `pm.pops`, `pm.conns` and `pm.stims` are the components of their first partition: they have the types, names and identifiers of those of the
model, and nothing is written into them. What a run needs from the records of the model is sent at its start (`_open_records!`).

Between the runs the processes meet in collective calls, in the same order in all of them. A check that fails in one process, e.g. that of the model in process 1, must
therefore be an error in all: `_in_agreement`. Any other error ends all processes: `_or_abort`.
=#

# Whether this process holds the original components.
_holds_model(transport::PartitionTransport) = _process(transport) == 1
_holds_model(pm::PartitionedModel) = _holds_model(pm.processes.transport)

"""
    _in_agreement(check, transport, options = nothing)

Call `check()` in every process, and throw in all of them the exception of the first process in which it fails. The `options` must be equal in all processes.
"""
function _in_agreement(check, transport::PartitionTransport, options = nothing)
    _nprocesses(transport) == 1 && return (check(); nothing)
    failure = try
        check()
        nothing
    catch e
        e
    end
    answers = _allgather_objects(transport, (failure, options))
    k = findfirst(((failure, _),) -> failure !== nothing, answers)
    k === nothing || throw(answers[k][1])
    differing = findall(((_, others),) -> !isequal(others, last(first(answers))), answers)
    isempty(differing) || throw(ArgumentError(
        "the arguments of process(es) $differing differ from those of process 1: every process must make the same call"))
    return nothing
end

# `f()`; an error ends all processes, since the others wait in a collective call that would never return, or will.
function _or_abort(f, transport::PartitionTransport)
    try
        return f()
    catch e
        _nprocesses(transport) == 1 || _abort_processes(transport, e, catch_backtrace())
        rethrow()
    end
end

# The clock of the model, which the user may have reset in process 1, and its count of runs, in every process.
function _share_clock!(pm::PartitionedModel)
    _nprocesses(pm) == 1 && return nothing
    clock = _broadcast_object(pm.processes.transport, pm.time)
    _holds_model(pm) && return nothing
    for f in fieldnames(typeof(clock))
        x = getfield(clock, f)
        x isa AbstractArray ? copyto!(getfield(pm.time, f), x) : setfield!(pm.time, f, x)
    end
    return nothing
end

# ---- construction ----------------------------------------------------------------------------------------------------------------

"""
    _partition_in_processes(make_plan, transport, nparts, options) -> PartitionedModel

The partitions of this process. `make_plan()` returns the plan (`_plan_partition`) in process 1, and is only a check in the others.
"""
function _partition_in_processes(make_plan, transport::PartitionTransport, nparts::Int, options)
    plan = nothing
    _in_agreement(transport, options) do
        ProcessGroup(transport, nparts)                                 # refuses fewer partitions than processes
        plan = make_plan()
        _holds_model(transport) && _check_can_be_sent(plan)
    end
    return _holds_model(transport) ? _split_model(plan, transport) : _or_abort(() -> _receive_model(transport), transport)
end

_refuse_model() = throw(ArgumentError(
    "partition: with several processes only process 1 holds the model: build it there, and give `nothing` in its place in the others, e.g. " *
    "`model = MPI.Comm_rank(MPI.COMM_WORLD) == 0 ? build() : nothing`"))
_refuse_nothing() = throw(ArgumentError("partition: process 1 has to hold the model, got `nothing`"))

# The other processes. The `assignment`, if given, is read in process 1.
function partition(::Nothing, nparts::Integer; dt, exchange::Symbol = :in_step, D = :auto, streams::Symbol = :replay, align::Integer = 16, assignment = nothing,
                   transport::PartitionTransport = OneProcess())
    _nprocesses(transport) == 1 && _refuse_nothing()
    options = _shared_options(nparts, dt, exchange, D, streams, align)
    return _partition_in_processes(() -> _holds_model(transport) && _refuse_nothing(), transport, Int(nparts), options)
end

# The arguments of `partition` that must be the same in all processes.
_shared_options(nparts, dt, exchange, D, streams, align) = (; nparts = Int(nparts), dt = Float64(dt), exchange, D, streams, align = Int(align))

# What the processes cannot exchange in a step.
function _check_can_be_sent(plan)
    isempty(plan.boards) || throw(ArgumentError(
        "partition: connections that read rates are not supported with several processes: the rates of all partitions are needed in every step. Use one process"))
    turnovers = unique(nameof(typeof(c.param)) for c in plan.conns if partition_layout(c).sends isa SendsReduction)
    isempty(turnovers) || throw(ArgumentError(
        "partition: $(join(turnovers, ", ")) moves synapses between partitions: not supported with several processes. Use one process"))
    return nothing
end

# Process 1: cut and send the partitions of the others, as many at a time as there are threads; not more, since they are in memory next to the model.
function _send_partitions(build, group::ProcessGroup)
    for q in 2:_nprocesses(group), batch in Iterators.partition(group.owned[q], Threads.nthreads())
        messages = _build_on_workers(p -> _to_bytes(build(p)), batch, Int[])
        foreach(message -> _send_bytes(group.transport, message, q), messages)
    end
    return nothing
end

# The other processes: what all partitions have in common (`_split_model`), then their own.
function _receive_model(transport::PartitionTransport)
    common = _broadcast_object(transport, nothing)
    group = ProcessGroup(transport, common.nparts, length(common.sources), common.D)
    cores = _worker_cores(group, _building_workers(group.own), :auto)
    messages = [_receive_bytes(transport, 1) for _ in group.own]
    # the memory of a partition is allocated, and first written, by its worker
    parts = _build_on_workers(p -> _from_bytes(messages[p-first(group.own)+1]), group.own, cores)
    (; P, C, S) = first(parts)
    return _partitioned_model(common, group, parts, WholeTurnover[], P, C, S)
end
