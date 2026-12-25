#=
Partitions in several processes: threads exchange their spikes inside a process, processes through a transport (MPI, `ext/SNNModelsMPIExt.jl`).

Purpose   every process runs the same program, builds the same model, and keeps the partitions of one contiguous range. The outboxes of all partitions exist
          in every process: those of the other processes are filled by the exchange, so the partitions read them as if they were next to them.
Inputs    the outboxes of the partitions of this process, at the end of every period (`:block`) or in the middle of every step (`:in_step`).
Outputs   `mpi_transport`; `ProcessGroup`; `_exchange_outboxes!` (spikes); `_from_all_partitions` (objects, between the runs); `_worker_cores` (pinning).

One thread, the first worker, calls the transport, between two barriers of the threads. A failure in a run ends all processes, since the others wait in a
collective call that would never return.

A transport `<: PartitionTransport` has the methods `_nprocesses`, `_process` (1-based), `_allgather!`, `_allgatherv!`, `_allgather_bytes`, `_synchronise` and
`_abort_processes`. `OneProcess` is that of a model in a single process, and none of the last five is called for it.
=#
using Serialization: serialize, deserialize

abstract type PartitionTransport end

struct OneProcess <: PartitionTransport end
_nprocesses(::OneProcess) = 1
_process(::OneProcess) = 1

function _allgather! end                 # (transport, received, sent, n): `n` words of every process
function _allgatherv! end                # (transport, received, sent, n, lengths): `lengths[q]` words of process `q`, `n` of this one
function _allgather_bytes end            # (transport, bytes) -> the bytes of every process
function _synchronise end                # (transport): return when all processes have called it
function _abort_processes end            # (transport, exception, trace): print the exception and end all processes

"""
    mpi_transport(comm = MPI.COMM_WORLD)

Transport of a model whose partitions are in several MPI processes: `partition(model, nparts; dt, exchange = :block, transport = mpi_transport())`.
It needs the package `MPI` (`using MPI`), and initialises MPI if the program has not done it. See "Several processes" in [`partition`](@ref).
"""
function mpi_transport end

# Buffers of the exchange. `sent[1]` is the number of words that follow; `received` holds `capacity` words per process.
mutable struct SpikeWire
    sent::Vector{Int32}
    received::Vector{Int32}
    whole::Vector{Int32}                 # the messages of a period in which one of them exceeds the capacity
    lengths::Vector{Int32}
    capacity::Int
    time_ns::Int                         # time spent in the exchanges, the wait for the slowest process included
    nexchanges::Int
    nenlarged::Int
end
SpikeWire(capacity::Int, nprocesses::Int) =
    SpikeWire(zeros(Int32, capacity), zeros(Int32, capacity * nprocesses), Int32[], zeros(Int32, nprocesses), capacity, 0, 0, 0)

"""
    ProcessGroup(transport, nparts)

The processes that share the partitions of a model: `owned[q]` are the partitions of process `q`, a contiguous range, and `own` those of this one.
"""
struct ProcessGroup
    transport::PartitionTransport
    owned::Vector{UnitRange{Int}}
    own::UnitRange{Int}
    wire::SpikeWire
end

function ProcessGroup(transport::PartitionTransport, nparts::Int, nsources::Int = 0, D::Int = 1)
    n = _nprocesses(transport)
    nparts >= n || throw(ArgumentError("partition: $nparts partition(s) for $n processes: every process needs at least one"))
    owned = _assign_partitions(nparts, n)
    header = 1 + nsources * D * maximum(length, owned)                  # the message of a period without spikes
    return ProcessGroup(transport, owned, owned[_process(transport)], SpikeWire(n == 1 ? 0 : nextpow(2, 2header), n))
end

_nprocesses(group::ProcessGroup) = length(group.owned)

# Contiguous, balanced assignment of the partitions to the processes, and of those of a process to its workers.
_assign_partitions(nparts::Int, workers::Int) = [(div(nparts * (w - 1), workers)+1):div(nparts * w, workers) for w in 1:workers]

# ---- exchange of the spikes ------------------------------------------------------------------------------------------------------
# Message of a process: for each source population, for each of its partitions, the number of spikes of the `D` steps, then the neurons.

function _pack!(sent::Vector{Int32}, outboxes, own, b::Int, D::Int)
    n = 1
    for sources in outboxes, p in own
        n += D + Int(sources[p].last[b][D+1])
    end
    length(sent) < n && resize!(sent, n)
    @inbounds sent[1] = n - 1

    pos = 1
    @inbounds for sources in outboxes, p in own
        ids, last = sources[p].ids[b], sources[p].last[b]
        for k in 1:D
            sent[pos+k] = last[k+1] - last[k]
        end
        copyto!(sent, pos + D + 1, ids, 1, Int(last[D+1]))
        pos += D + Int(last[D+1])
    end
    return n
end

# `start`: words before the message in `received`.
function _unpack!(outboxes, received::Vector{Int32}, start::Int, partitions, b::Int, D::Int)
    pos = start + 1
    @inbounds for sources in outboxes, p in partitions
        ids, last = sources[p].ids[b], sources[p].last[b]
        for k in 1:D
            last[k+1] = last[k] + received[pos+k]
        end
        copyto!(ids, 1, received, pos + D + 1, Int(last[D+1]))
        pos += D + Int(last[D+1])
    end
    return nothing
end

"""
    _exchange_outboxes!(group, outboxes, b, D)

Send the buffer `b` of the outboxes of this process, and fill that of the outboxes of all others. Called by one thread of every process.

All processes send `capacity` words in one collective call; the length of each message is in its first word. If a message is longer, all processes see it, send the
whole messages in a second call and enlarge the capacity, so that the second call is rare. Two calls in every period (lengths, then messages) would double the
latency, which is most of the cost of short messages.
"""
function _exchange_outboxes!(group::ProcessGroup, outboxes, b::Int, D::Int)
    (; transport, owned, own, wire) = group
    start_time = time_ns()
    n = _pack!(wire.sent, outboxes, own, b, D)
    length(wire.sent) < wire.capacity && resize!(wire.sent, wire.capacity)
    _allgather!(transport, wire.received, wire.sent, wire.capacity)

    capacity, received = wire.capacity, wire.received
    longest = 0
    for q in eachindex(owned)
        wire.lengths[q] = received[(q-1)*capacity+1] + 1
        longest = max(longest, Int(wire.lengths[q]))
    end
    enlarged = longest > capacity
    if enlarged
        resize!(wire.whole, sum(Int, wire.lengths))
        _allgatherv!(transport, wire.whole, wire.sent, n, wire.lengths)
        received = wire.whole
        wire.capacity = nextpow(2, longest)
        wire.received = zeros(Int32, wire.capacity * length(owned))
        wire.nenlarged += 1
    end

    start = 0
    for (q, partitions) in enumerate(owned)
        partitions == own || _unpack!(outboxes, received, start, partitions, b, D)
        start += enlarged ? Int(wire.lengths[q]) : capacity
    end
    wire.nexchanges += 1
    wire.time_ns += time_ns() - start_time
    return nothing
end

# ---- objects, between the runs ---------------------------------------------------------------------------------------------------

# The object `x` of every process, in their order; that of this process is `x` itself.
function _allgather_objects(transport::PartitionTransport, x)
    _nprocesses(transport) == 1 && return Any[x]
    buffer = IOBuffer()
    serialize(buffer, x)
    messages = _allgather_bytes(transport, take!(buffer))
    return Any[q == _process(transport) ? x : deserialize(IOBuffer(message)) for (q, message) in enumerate(messages)]
end

# ---- checks ----------------------------------------------------------------------------------------------------------------------

function _check_processes(transport::PartitionTransport, plan)
    _nprocesses(transport) == 1 && return nothing
    isempty(plan.boards) || throw(ArgumentError(
        "partition: connections that read rates are not supported with several processes: the rates of all partitions are needed in every step. Use one process"))
    turnovers = unique(nameof(typeof(c.param)) for c in plan.conns if partition_layout(c).sends isa SendsReduction)
    isempty(turnovers) || throw(ArgumentError(
        "partition: $(join(turnovers, ", ")) moves synapses between partitions: not supported with several processes. Use one process"))

    digests = _allgather_objects(transport, _model_digest(plan))
    differing = findall(!=(first(digests)), digests)
    isempty(differing) || throw(ArgumentError(
        "partition: the model, the options or the random stream of process(es) $differing differ from those of process 1. Every process must build the same " *
        "model with the same arguments: call `Random.seed!` with the same seed in all of them before the model is built"))
    return nothing
end

# Number that differs between two models with other connections, sizes, options or random stream.
function _model_digest(plan)
    (; pops, conns, stims, slices, dt, exchange, D, streams, time) = plan
    arrays(x) = Any[getfield(x, f) for f in (:colptr, :I, :W) if hasfield(typeof(x), f)]
    return hash((dt, exchange, D, streams, get_time(time), _stream_words(copy(Random.default_rng())), [Int(p.N) for p in pops],
                 map(arrays, conns), map(arrays, stims), [[(length(r), first(r), last(r)) for r in lists] for lists in slices]))
end

# ---- cores of the workers --------------------------------------------------------------------------------------------------------

# Cores for the workers of this process, which other processes of the node must not use too. `neighbours`: (host, cores, workers) of every process, `me` this one.
function _cores_beside(neighbours, me::Int)
    host, cores, workers = neighbours[me]
    here = [q for q in eachindex(neighbours) if neighbours[q][1] == host]
    others = filter(!=(me), here)
    all(q -> isdisjoint(neighbours[q][2], cores), others) && return cores       # the launcher has bound every process to cores of its own
    if all(q -> neighbours[q][2] == cores, others)
        before = sum(q -> neighbours[q][3], filter(<(me), here); init = 0)
        total = sum(q -> neighbours[q][3], here)
        total <= length(cores) && return cores[(before+1):(before+workers)]
    end
    return nothing
end

function _worker_cores(group::ProcessGroup, workers::Int, pin)
    _nprocesses(group) == 1 && return _cores_for_workers(pin, workers)
    pin === false && return Int[]
    cores = _cores(_thread_affinity())
    neighbours = _allgather_objects(group.transport, (gethostname(), cores, workers))
    chosen = _cores_beside(neighbours, _process(group.transport))
    chosen === nothing || return chosen
    @warn "run_partitioned!: the workers are not pinned: the processes of $(gethostname()) share cores, and there are not enough for one per worker" maxlog = 1
    return Int[]
end
