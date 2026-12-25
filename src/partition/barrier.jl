#=
The spin barrier between the workers of a partitioned run, and their pinning to cores.

Inputs    the number of workers; for the pinning, the cores that the process may use.
Outputs   `PartitionBarrier`, `barrier_wait!`, `abort_barrier!`; `_pin_worker!` and `_set_thread_affinity!`.
=#
using Base.Threads: @atomic

# ---- barrier (sense-reversing) --------------------------------------------------------------------------------------------------

# One counter per cache line: workers that spin on one counter are not disturbed by writes to another.
mutable struct PaddedCounter
    @atomic value::Int
    padding::NTuple{14,Int}
end
PaddedCounter() = PaddedCounter(0, ntuple(_ -> 0, 14))

"""
    PartitionBarrier(n)

Meeting point of `n` workers. `arrived` counts the workers of the current round, `round` changes when the last one arrives, and
`aborted` is set when a worker has failed or the run is interrupted: the workers then leave with an error at their next meeting.
"""
struct PartitionBarrier
    arrived::PaddedCounter
    round::PaddedCounter
    aborted::PaddedCounter
    n::Int
end
PartitionBarrier(n::Integer) = PartitionBarrier(PaddedCounter(), PaddedCounter(), PaddedCounter(), Int(n))

# Thrown at the barrier when another worker has failed, or the run was interrupted.
struct WorkerAborted <: Exception end
Base.showerror(io::IO, ::WorkerAborted) = print(io, "partition runner: another worker failed or was interrupted, run aborted")

abort_barrier!(b::PartitionBarrier) = (@atomic :release b.aborted.value = 1; nothing)

"""
    barrier_wait!(b::PartitionBarrier)

Return when all `b.n` workers have called it; no-op for one worker. Throws `WorkerAborted` once `abort_barrier!` has been called.
"""
@inline function barrier_wait!(b::PartitionBarrier)
    b.n == 1 && return nothing
    (@atomic :acquire b.aborted.value) != 0 && throw(WorkerAborted())
    round = @atomic :acquire b.round.value

    if (@atomic :acquire_release b.arrived.value += 1) == b.n
        # last worker: reset the counter first, then release the others
        @atomic :monotonic b.arrived.value = 0
        @atomic :release b.round.value = round + 1
    else
        while (@atomic :acquire b.round.value) == round
            (@atomic :acquire b.aborted.value) != 0 && throw(WorkerAborted())
            GC.safepoint()                   # a waiting worker must not block a garbage collection
            ccall(:jl_cpu_pause, Cvoid, ())
        end
    end
    return nothing
end

# ---- pinning (Linux only; elsewhere the functions do nothing) -------------------------------------------------------------------

const _CpuMask = Vector{UInt64}          # bit c of the mask = core c, up to 1024 cores

# Affinity mask of the calling OS thread; empty if it cannot be read.
function _thread_affinity()
    Sys.islinux() || return _CpuMask()
    mask = zeros(UInt64, 16)
    status = ccall(:sched_getaffinity, Cint, (Cint, Csize_t, Ptr{UInt64}), 0, sizeof(mask), mask)
    return status == 0 ? mask : _CpuMask()
end

function _set_thread_affinity!(mask::_CpuMask)
    (Sys.islinux() && !isempty(mask)) || return nothing
    ccall(:sched_setaffinity, Cint, (Cint, Csize_t, Ptr{UInt64}), 0, sizeof(mask), mask)
    return nothing
end

# Cores of a mask (0-based), in ascending order.
_cores(mask::_CpuMask) = [c for c in 0:(64*length(mask)-1) if (mask[(c>>6)+1] >> (c & 63)) & 1 == 1]

# Pin the calling OS thread to the core of `cores` at the place `k`, that of the thread in its pool: the threads of one process are on different cores.
# Returns its previous mask, for `_set_thread_affinity!`. Without cores the thread is left as it is and the mask is empty.
function _pin_worker!(k::Int, cores::AbstractVector{Int})
    isempty(cores) && return _CpuMask()
    previous = _thread_affinity()
    core = cores[mod1(k, length(cores))]
    mask = zeros(UInt64, 16)
    mask[(core>>6)+1] = UInt64(1) << (core & 63)
    _set_thread_affinity!(mask)
    return previous
end

"""
    _cores_for_workers(pin, workers) -> Vector{Int}

Cores to which the workers of a run are pinned; empty if they are not. `pin = :auto` pins them if they are at least half as many as the cores that the process
may use: every process counts its cores from the first one, so that two processes with few workers each would be pinned to the same cores.
"""
function _cores_for_workers(pin, workers::Int)
    (pin === false || workers == 1) && return Int[]
    cores = _cores(_thread_affinity())
    return pin === true || 2workers >= length(cores) ? cores : Int[]
end

_check_pin(pin) = pin isa Bool || pin === :auto || throw(ArgumentError("pin must be true, false or :auto, got $(repr(pin))"))

# Workers that share a core wait for one another until the system takes the core from the one that waits: some milliseconds per meeting.
function _warn_too_few_cores(workers::Int)
    cores = length(_cores(_thread_affinity()))
    0 < cores < workers && @warn "A partitioned run has $workers workers, but the process may use only $cores core(s): it will be very slow, each step takes " *
        "milliseconds. Use fewer workers, or give the process more cores (`--cpus-per-task` in SLURM, `taskset`)." maxlog = 1
    return nothing
end
