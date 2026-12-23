#=
Threads of the workers of a partitioned run, the spin barrier between them, and their pinning to cores.

Inputs    the number of workers; for the pinning, the cores that the process may use.
Outputs   `_on_threads`; `PartitionBarrier`, `barrier_wait!`, `abort_barrier!`; `_pin_worker!` and `_set_thread_affinity!`.
=#
using Base.Threads: @atomic

# ---- threads --------------------------------------------------------------------------------------------------------------------

"""
    _on_threads(f, n)

Call `f(k)` for `k` in `1:n` at the same time, each on a thread that it does not leave. An idle thread keeps its last task, and a task what its function holds: `f`
is let go at the end, so that the model of a finished run can be freed.
"""
function _on_threads(f, n::Int)
    held = Ref{Any}(f)
    try
        Threads.@threads :static for k in 1:n
            held[](k)
        end
    finally
        held[] = nothing
    end
    return nothing
end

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
`aborted` is set by a worker that failed, so that the others leave with an error instead of waiting for ever.
"""
struct PartitionBarrier
    arrived::PaddedCounter
    round::PaddedCounter
    aborted::PaddedCounter
    n::Int
end
PartitionBarrier(n::Integer) = PartitionBarrier(PaddedCounter(), PaddedCounter(), PaddedCounter(), Int(n))

# Thrown at the barrier when another worker has failed.
struct WorkerAborted <: Exception end
Base.showerror(io::IO, ::WorkerAborted) = print(io, "partition runner: another worker failed, run aborted")

abort_barrier!(b::PartitionBarrier) = (@atomic :release b.aborted.value = 1; nothing)

"""
    barrier_wait!(b::PartitionBarrier)

Return when all `b.n` workers have called it; no-op for one worker.
"""
@inline function barrier_wait!(b::PartitionBarrier)
    b.n == 1 && return nothing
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

# Pin the calling OS thread to the `worker`-th core of `cores`; returns its previous mask, for `_set_thread_affinity!`. Without cores the
# thread is left as it is and the mask is empty.
function _pin_worker!(worker::Int, cores::AbstractVector{Int})
    isempty(cores) && return _CpuMask()
    previous = _thread_affinity()
    core = cores[mod1(worker, length(cores))]
    mask = zeros(UInt64, 16)
    mask[(core>>6)+1] = UInt64(1) << (core & 63)
    _set_thread_affinity!(mask)
    return previous
end
