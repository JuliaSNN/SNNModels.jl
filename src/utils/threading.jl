# Chunked thread parallelism of the population updates.
#
# A population of N neurons is split in batches of BATCH = 128 neurons (512 bytes of Float32: no false sharing at chunk
# boundaries); a chunk is `bpc` batches (`neurons_per_thread / 128`, 0 = threading off), with at most MAX_CHUNKS chunks.
# The chunking depends on N and the setting only, never on the number of threads, and per-neuron updates have no
# reduction, so results are bit-identical for every setting and thread count. With one thread, threading off or a
# single chunk, the plain serial loop runs and `@batch` is never called.
using Polyester: @batch
using Base.ScopedValues: ScopedValue, with

const MAX_CHUNKS = 8
const BATCH = 128                           # neurons per batch

# ---------------------------------------------------------------------------------------------------------------------------------
# Settings
#
# There is one default pair of settings for the session, and one pair for every run (`_with_run_settings`) or block
# (`with_neurons_per_thread`), which the tasks started inside inherit. Runs at the same time in several tasks do not see each other's.

"""
    ThreadSettings(batches_per_chunk, syn_min_ops)

Threading settings of a run: 128-neuron batches per chunk (0 = threading off, see [`neurons_per_thread`](@ref)) and the synaptic
operations per step from which a synapse is threaded (`SNNModels.SYN_MIN_OPS`). With `serial = true` threading is off and stays off: `set_neurons_per_thread!` has no
effect.
"""
mutable struct ThreadSettings
    batches_per_chunk::Int
    syn_min_ops::Int
    const serial::Bool
end
ThreadSettings(batches_per_chunk, syn_min_ops) = ThreadSettings(batches_per_chunk, syn_min_ops, false)

# Settings of the session, and those of the enclosing run or block for the tasks started inside it
const _THREAD_SETTINGS = ScopedValue(ThreadSettings(0, 3000))

# The settings in force. The task of the run finds them in its own storage: they are read several times per component and step, and
# the lookup of a scoped value is slower and allocates.
@inline function _thread_settings()
    own = get(task_local_storage(), :SNNModels_thread_settings, nothing)
    return own === nothing ? _THREAD_SETTINGS[] : own::ThreadSettings
end

# `x[]` and `x[] = n` read and set one field of the settings in force
struct CurrentSetting{field} end
@inline Base.getindex(::CurrentSetting{field}) where {field} = getfield(_thread_settings(), field)
@inline Base.setindex!(::CurrentSetting{field}, n) where {field} = setfield!(_thread_settings(), field, Int(n))
@inline Base.setindex!(::CurrentSetting{:batches_per_chunk}, n) = (s = _thread_settings(); s.serial || (s.batches_per_chunk = Int(n)); n)

const _BPC = CurrentSetting{:batches_per_chunk}()

# Synaptic operations per step (spikes x fan-out, plus `ops0` from the caller) below which a synapse runs on the calling
# thread, where the fork costs more than it saves; same result either way. `0` forces the fork, `typemax(Int)` keeps all serial.
# The default was chosen on whole networks, where the synapses are not in the cache of one core: with 4 threads it gives the
# plastic networks their gain and no measured network loses more than about 4 %. The best value depends on the network;
# `set_optimal_neurons_per_thread!` times candidates and sets it.
const SYN_MIN_OPS = CurrentSetting{:syn_min_ops}()

# Whether this task may start a threaded loop. The threads of Polyester are tasks, one per Julia thread: a task that does not leave its thread, and is not on the
# first one, waits for ever for the one that shares its thread. This is the case inside `Threads.@threads :static` and in a worker of a partitioned run.
_may_use_threaded_loops() = ccall(:jl_in_threaded_region, Cint, ()) == 0 && !(current_task().sticky && Threads.threadid() != 1)

# Run `f()` with its own copy of the settings in force, with `neurons_per_thread = n` (`nothing`: the present value). `serial`: without threaded loops, whatever `f` sets.
function _with_run_settings(f::F, n = nothing; serial::Bool = !_may_use_threaded_loops()) where {F}
    batches = _bpc_value(n)                          # also checks `n`
    serial |= _thread_settings().serial
    settings = ThreadSettings(serial ? 0 : batches, SYN_MIN_OPS[], serial)
    return with(_THREAD_SETTINGS => settings) do
        task_local_storage(f, :SNNModels_thread_settings, settings)
    end
end

# neurons_per_thread -> batches per chunk (0 = off)
_bpc_value(x::Integer) = x < 0 ? throw(ArgumentError("neurons_per_thread must be >= 0 (0 or Inf = off)")) :
                         (x == 0 ? 0 : max(1, round(Int, x / BATCH)))
_bpc_value(x::AbstractFloat) = isnan(x) ? throw(ArgumentError("neurons_per_thread is NaN")) :
                               ((isinf(x) || x <= 0) ? 0 : max(1, round(Int, x / BATCH)))
_bpc_value(::Nothing) = _BPC[]

"""
    neurons_per_thread() -> Int

Neurons per chunk of the threaded updates, rounded to whole 128-neuron batches (default 0: threading off). At most 8 chunks per
population; see `foreach_chunk`. Change it with [`set_neurons_per_thread!`](@ref) or [`with_neurons_per_thread`](@ref).

`sim!` and `train!` accept it as a keyword for the duration of the run. A run reads the setting at its start and keeps it: runs at the
same time in other tasks, or `set_neurons_per_thread!` called outside the run, do not change it. A run inside `Threads.@threads :static`, or in another task that is bound
to a thread, uses no threaded loops: the results are the same. """
neurons_per_thread() = _BPC[] * BATCH

"""
    set_neurons_per_thread!(n) -> Int

Set [`neurons_per_thread`](@ref) for the runs that start from now on, and return the value in use: `n` rounded to whole 128-neuron
batches (`500` sets 512); `0` or `Inf` switches threading off. Called inside a run (by `perturbation!`) or inside
[`with_neurons_per_thread`](@ref), it holds until the end of that run or block.
"""
function set_neurons_per_thread!(n)
    _BPC[] = _bpc_value(n)
    return neurons_per_thread()
end

"""
    with_neurons_per_thread(f, n)

Run `f()` with `neurons_per_thread = n` in this task and the tasks that `f` starts; other tasks and the code after it keep their
setting (`n = nothing`: unchanged).
"""
with_neurons_per_thread(f::F, n) where {F} = n === nothing ? f() : _with_run_settings(f, n)

# batches per chunk actually used for N neurons: the setting, raised so that at most MAX_CHUNKS chunks cover the population
@inline _bpc_eff(N::Integer, bpc::Integer) = max(bpc, cld(cld(Int(N), BATCH), MAX_CHUNKS))

"""
    nchunks(N, bpc) -> Int

Number of chunks of a population of `N` neurons for `bpc` batches (of 128 neurons) per chunk (`bpc <= 0`: 1).
"""
@inline nchunks(N::Integer, bpc::Integer) = bpc <= 0 ? 1 : clamp(cld(cld(Int(N), BATCH), _bpc_eff(N, bpc)), 1, MAX_CHUNKS)

"""
    chunk_range(N, bpc, c) -> UnitRange{Int}

Neurons of chunk `c`: whole batches, boundaries multiples of 128; the chunks `1:nchunks(N, bpc)` cover `1:N` exactly once.
"""
@inline function chunk_range(N::Integer, bpc::Integer, c::Integer)
    w = _bpc_eff(N, bpc) * BATCH
    return ((c - 1) * w + 1):min(Int(N), c * w)
end

"""
    foreach_chunk(f, N, bpc = batches per chunk setting)

Call `f(range)` for every chunk range of `1:N` (see `nchunks`, `chunk_range`), in parallel on the Polyester
workers when there is more than one chunk and more than one Julia thread; otherwise `f(1:N)` once on the calling thread.
`f` must write only the entries of its own range and must not allocate. The chunks are computed in the subnormal mode of the calling
thread (see `with_flush_subnormals`). Typical use:

    foreach_chunk(p.N) do rng
        @inbounds @simd for i in rng
            ...
        end
    end
"""
@inline function foreach_chunk(f::F, N::Integer, bpc::Integer = _BPC[]) where {F}
    nc = nchunks(N, bpc)
    if nc == 1 || Threads.nthreads() == 1
        f(1:Int(N))
    else
        n = Int(N)
        if get_zero_subnormals()
            set_zero_subnormals(false)       # not while this thread waits for the chunks: see subnormals.jl
            @batch for c in 1:nc
                _flushed_chunk(f, chunk_range(n, bpc, c))
            end
            set_zero_subnormals(true)
        else
            @batch for c in 1:nc
                f(chunk_range(n, bpc, c))
            end
        end
    end
    return nothing
end

"""
    foreach_chunk_c(f, N, bpc = batches per chunk setting)

Like `foreach_chunk`, but `f(c, range)` also gets the chunk index `c` (1-based), for per-chunk scratch memory or tables.
On the serial path `f(1, 1:N)` is called once.
"""
@inline function foreach_chunk_c(f::F, N::Integer, bpc::Integer = _BPC[]) where {F}
    nc = nchunks(N, bpc)
    if nc == 1 || Threads.nthreads() == 1
        f(1, 1:Int(N))
    else
        n = Int(N)
        if get_zero_subnormals()
            set_zero_subnormals(false)       # not while this thread waits for the chunks: see subnormals.jl
            @batch for c in 1:nc
                _flushed_chunk(f, c, chunk_range(n, bpc, c))
            end
            set_zero_subnormals(true)
        else
            @batch for c in 1:nc
                f(c, chunk_range(n, bpc, c))
            end
        end
    end
    return nothing
end

# floats between the scratch slots of two chunks: 128 bytes, so no cache line is shared whatever the alignment
const SCRATCH_STRIDE = 32

"""
    @chunks N [bpc] rng body

Macro form of `foreach_chunk`: `@chunks p.N r begin ... end` runs the block once per chunk with `r` bound to
the range of the chunk (`@chunks N bpc r body` with an explicit number of batches per chunk).
"""
macro chunks(N, rng, body)
    return :(foreach_chunk($(esc(N))) do $(esc(rng)); $(esc(body)); end)
end
macro chunks(N, bpc, rng, body)
    return :(foreach_chunk($(esc(N)), $(esc(bpc))) do $(esc(rng)); $(esc(body)); end)
end

# Synaptic-current stage of the multicompartment populations: the chunk method where the synapse model has one (see `_chunk_synapse`).
# The other models only get here with the whole range (the populations call the serial stages for them).
@inline function _synaptic_current!(p, synapse, synvars, v, syncurr, rng::UnitRange{Int})
    if _chunk_synapse(synapse)
        synaptic_current!(p, synapse, synvars, v, syncurr, rng)
    else
        synaptic_current!(p, synapse, synvars, v, syncurr)
    end
end

# ---------------------------------------------------------------------------------------------------------------------------------
# Spiking synapses: partition by postsynaptic range
#
# The chunks of a synapse are those of its postsynaptic population: chunk `c` adds to `g[chunk_range(Npost, bpc, c)]` (and the
# delay-buffer rows and weights of the synapses ending there). The CSC entries of a column are sorted by postsynaptic index, so
# those of chunk `c` are the contiguous range `ptr[c, j] : ptr[c+1, j] - 1` (`ChunkPtr`). The spike list is built before the
# fork; every chunk visits the spikes in the same order, so each target gets its additions in serial order (bit-identical).
"""
    ChunkPtr()

Cache of the sub-row pointers of a sparse synapse (`SpikingSynapse.chunkptr`): `ptr[c, j] : ptr[c+1, j] - 1` are the entries
of presynaptic column `j` whose postsynaptic neuron lies in chunk `c`. Built on first use (`chunk_ptr!`), rebuilt when
`colptr`, `I`, `Npost` or the chunking change; `invalidate_chunk_ptr!` forces a rebuild (`update_sparse_matrix!` calls it).
`builds` counts the (re)builds, `buildtime` is the duration (s) of the last one.

It also holds the step gate of a plastic synapse (`gate_step!`): `ops_mean` is the running mean of its operations per step,
`threaded` the side all its kernels take. Not part of the saved state:
`upgrade_typemap` loads a `ChunkPtr` empty.
"""
mutable struct ChunkPtr
    ptr::Matrix{Int32}
    nc::Int
    w::Int
    Npost::Int
    colptr::Any
    I::Any
    nnz::Int
    sorted::Bool
    builds::Int
    buildtime::Float64
    ops_mean::Float64
    threaded::Bool
end
ChunkPtr() = ChunkPtr(zeros(Int32, 0, 0), 0, 0, 0, nothing, nothing, -1, true, 0, 0.0, 0.0, false)

"""
    invalidate_chunk_ptr!(cp::ChunkPtr)

Mark the table of `cp` as outdated, so that the next `chunk_ptr!` builds it again. Needed after a change of the synapses in place.
"""
invalidate_chunk_ptr!(cp::ChunkPtr) = (cp.nnz = -1; nothing)

function _build_chunk_ptr!(cp::ChunkPtr, colptr, I, Npost::Int, nc::Int, w::Int)
    Npre = length(colptr) - 1
    ptr = size(cp.ptr) == (nc + 1, Npre) ? cp.ptr : Matrix{Int32}(undef, nc + 1, Npre)
    sorted = true
    @inbounds for j in 1:Npre
        lo = Int(colptr[j])
        hi = Int(colptr[j+1]) - 1
        for s in (lo+1):hi
            sorted &= I[s-1] < I[s]
        end
        ptr[1, j] = lo
        s = lo
        for c in 2:nc
            bound = (c - 1) * w                 # post <= bound belongs to a chunk before c: first entry with I > bound
            a = s
            b = hi + 1
            while a < b
                m = (a + b) >>> 1
                if I[m] > bound
                    b = m
                else
                    a = m + 1
                end
            end
            s = a
            ptr[c, j] = s
        end
        ptr[nc+1, j] = hi + 1
    end
    cp.ptr = ptr; cp.nc = nc; cp.w = w; cp.Npost = Npost; cp.colptr = colptr; cp.I = I; cp.nnz = length(I); cp.sorted = sorted
    return cp
end

"""
    chunk_ptr!(cp::ChunkPtr, colptr, I, Npost, bpc) -> Matrix{Int32}

The sub-row pointer table for `Npost` postsynaptic neurons and `bpc` batches per chunk, (re)built if needed.
Not thread-safe: call before the fork. If `cp.sorted` is false (unsorted columns) the connection must run serially.
"""
function chunk_ptr!(cp::ChunkPtr, colptr, I, Npost::Int, bpc::Int)
    nc = nchunks(Npost, bpc)
    w = _bpc_eff(Npost, bpc) * BATCH
    if !(cp.nnz == length(I) && cp.colptr === colptr && cp.I === I && cp.nc == nc && cp.w == w && cp.Npost == Npost)
        t0 = time_ns()
        _build_chunk_ptr!(cp, colptr, I, Npost, nc, w)
        cp.buildtime = (time_ns() - t0) * 1e-9
        cp.builds += 1
    end
    return cp.ptr
end

@inline function _spike_ops(spikes, ptr_)
    n = 0
    @inbounds for j in spikes
        n += Int(ptr_[j+1]) - Int(ptr_[j])
    end
    return n
end

# `nothing` (run serially) or the sub-row pointer table of the synapse `cp` for this step: threading on, more than one chunk of the
# postsynaptic population, and enough synaptic operations (spikes x fan-out, `ops0` more from the caller)
@inline function _syn_chunk_ptr(cp::ChunkPtr, Npost::Int, colptr, I, spikes, ops0::Int = 0)
    (Threads.nthreads() == 1 || nchunks(Npost, _BPC[]) == 1) && return nothing
    (ops0 + _spike_ops(spikes, colptr) < SYN_MIN_OPS[]) && return nothing
    ptr = chunk_ptr!(cp, colptr, I, Npost, _BPC[])
    return cp.sorted ? ptr : nothing
end

# ---------------------------------------------------------------------------------------------------------------------------------
# One gate per plastic synapse
#
# The kernels of a plastic synapse (delivery, STDP, STP) read and write the same weights. If some run threaded and some serial, the
# weights written by one core are read by the others, which costs more than either side alone (measured: adex_stdp, 10 000 neurons,
# 8 threads: both serial 251 ms per simulated second, both threaded 236, delivery threaded and STDP serial 289). So the side is decided
# once per step and per synapse, by `gate_step!` from `prepare_spikes!`, and every kernel of the step reads it (`_plastic_chunk_ptr`).
#
# The decision uses a running mean of the operations per step (window `GATE_WINDOW` steps) with a band `GATE_BAND` around
# `SYN_MIN_OPS[]`: it switches to threaded at a mean of `(1 + band) * SYN_MIN_OPS` and back below `(1 - band) * SYN_MIN_OPS`, so it
# does not flip from step to step when the activity fluctuates around the threshold. It depends on the spikes only, never on time.

const GATE_WINDOW = 32                      # steps of the running mean
const GATE_BAND = 0.25                      # relative half-width of the hysteresis band

"""
    gate_step!(cp::ChunkPtr, ops::Int) -> Bool

Update the running mean of the operations per step of a plastic synapse with the `ops` of this step and decide the side of the
step (`cp.threaded`, also returned). `SYN_MIN_OPS[] = 0` gives threaded and `typemax(Int)` serial, whatever the activity.
"""
@inline function gate_step!(cp::ChunkPtr, ops::Int)
    cp.ops_mean += (ops - cp.ops_mean) * (1 / GATE_WINDOW)      # starts at 0: the first steps (initial transient) do not thread
    thr = Float64(SYN_MIN_OPS[])
    cp.threaded = cp.threaded ? !(cp.ops_mean < thr * (1 - GATE_BAND)) : cp.ops_mean >= thr * (1 + GATE_BAND)
    return cp.threaded
end

# the gate of a synapse that runs serially (one thread, one chunk, or threading off): closed, mean restarted when threading resumes
@inline function gate_serial!(cp::ChunkPtr)
    cp.threaded = false
    cp.ops_mean = 0.0
    return false
end

# `nothing` (serial) or the sub-row pointer table of a plastic synapse for this step: the decision of `gate_step!`
@inline function _plastic_chunk_ptr(cp::ChunkPtr, Npost::Int, colptr, I)
    cp.threaded || return nothing
    ptr = chunk_ptr!(cp, colptr, I, Npost, _BPC[])
    return cp.sorted ? ptr : nothing
end

# ---------------------------------------------------------------------------------------------------------------------------------
# Passes over all synapses: partition by presynaptic column
#
# A pass that touches every synapse once, with per-column state (the vSTDP rebase), is split into `nc` blocks of contiguous columns
# with about `nnz / nc` synapses each. The boundaries depend on `colptr` and `nc` only; each synapse and column belongs to one block.

# Number of column blocks of a pass over the `nnz` synapses of `ncol` columns: the chunks of `ncol` neurons for the
# neurons_per_thread setting, 1 (serial) with one thread or below SYN_MIN_OPS synapses.
@inline _col_nchunks(ncol::Int, nnz::Int) =
    (Threads.nthreads() == 1 || nnz < SYN_MIN_OPS[]) ? 1 : nchunks(ncol, _BPC[])

# Columns of block `c` of `nc`: from the first column with at least `(c - 1) * nnz ÷ nc` synapses before it up to the
# column before the start of block `c + 1`; the last block ends at the last column (trailing empty columns included).
@inline function _col_chunk(colptr, nc::Int, c::Int)
    ncol = length(colptr) - 1
    nnz = Int(colptr[end]) - Int(colptr[1])
    lo = c == 1 ? 1 : searchsortedfirst(colptr, Int(colptr[1]) + (c - 1) * nnz ÷ nc)
    hi = c == nc ? ncol : searchsortedfirst(colptr, Int(colptr[1]) + c * nnz ÷ nc) - 1
    return lo:hi
end

export ChunkPtr, chunk_ptr!, invalidate_chunk_ptr!

export neurons_per_thread, set_neurons_per_thread!, with_neurons_per_thread, foreach_chunk, foreach_chunk_c, @chunks
