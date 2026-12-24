#=
Multi-receptor SpikingSynapse: one connection object per (presynaptic, postsynaptic) pair that carries every receptor of the target.

Purpose: a network imported from an edge list (e.g. SONATA) has, for each pair of populations, edges that end on several
receptors of the target and have their own delays. One object per receptor would multiply the per-object cost of every step; here
one object holds all of them, and synapse `s` adds its weight to receptor `receptor[s]` of neuron `I[s]`.

Inputs: the edge list (post index, pre index, weight, receptor index, delay in ms) or a sparse weight matrix with a receptor vector;
the populations (the target must store its receptors as one matrix, see `receptor_matrix`).
Outputs: a `SpikingSynapse` whose `param` is a `SpikingSynapseReceptorParameter` and whose `g` is the receptor matrix of the target.

Layout: `W`, `I` are in CSC order of the presynaptic neuron (within a column by postsynaptic index, equal pairs in input order);
`param.receptor` has the order of `W`.
=#

# ---------------------------------------------------------------------------------------------------------------------------------
# Parameter

@doc raw"""
    SpikingSynapseReceptorParameter

Parameter of a multi-receptor `SpikingSynapse` (not exported; built by the constructors with an edge list or with `receptor`).

# Fields
- `nrec::Int`: number of receptors of the target (rows of the receptor matrix).
- `receptor::Vector{UInt8 or UInt16}`: receptor index (1 to `nrec`) of every synapse, in the order of `W`.
- `delaytime::Vector{FT}`: delay of every synapse (ms) in the order of `W`; empty without delays.
- `dt::FT`: the step the delay tables were built for (`NaN` before the first `forward!`).
- `dsteps::Vector{Int32}`: delay of every synapse in steps, rounded up (as for [`SpikingSynapseDelayParameter`](@ref)).
- `dconst::Int`: the common delay in steps, or `-1` when the synapses have several distinct delays.
- `nslots::Int`: `max(dsteps) + 1`, the number of slots of the delay queues.
- `spike_ring::Vector{Vector{Int32}}`: with one common delay, the spike lists of the last `nslots` steps.
- `pending::Vector{Vector{Vector{Int32}}}`: with several delays, `pending[c][slot]` holds the synapses emitted and due at the step of ring slot `slot - 1`
  whose target lies in chunk `c` of the target population, in emission order (one chunk without threading).
- `pos::Int`: ring slot (0-based) of the current step.
- `acc::Matrix{FT}`: scratch matrix of the size of the receptor matrix, zero between steps (several delays).
- `groups::ChunkPtr`: cached sub-row pointers of the columns for the chunked kernels.
"""
mutable struct SpikingSynapseReceptorParameter{RT<:Unsigned,FT<:AbstractFloat} <: AbstractSpikingSynapseParameter
    nrec::Int
    receptor::Vector{RT}
    delaytime::Vector{FT}
    dt::FT
    dsteps::Vector{Int32}
    dconst::Int
    nslots::Int
    spike_ring::SpikeRing
    pending::Vector{Vector{Vector{Int32}}}
    pos::Int
    acc::Matrix{FT}
    groups::ChunkPtr
end

function SpikingSynapseReceptorParameter(nrec::Integer, receptor::Vector{RT}, delaytime::Vector{FT}) where {RT<:Unsigned,FT<:AbstractFloat}
    return SpikingSynapseReceptorParameter{RT,FT}(
        nrec, receptor, delaytime, FT(NaN), Int32[], -1, 1, Vector{Int32}[], Vector{Vector{Int32}}[], 0, zeros(FT, 0, 0), ChunkPtr())
end

# smallest unsigned type that holds the receptor indices
_receptor_type(n::Integer) = n <= typemax(UInt8) ? UInt8 : n <= typemax(UInt16) ? UInt16 :
    throw(ArgumentError("a multi-receptor synapse supports at most $(typemax(UInt16)) receptors, the target has $n"))

# ---------------------------------------------------------------------------------------------------------------------------------
# Construction

@doc raw"""
    SpikingSynapse(pre, post; i, j, w, receptor, delaytime = nothing, name = "SpikingSynapse")
    SpikingSynapse(pre, post, sym, comp = nothing; conn::SparseMatrixCSC, receptor, delay_dist = nothing, name = "SpikingSynapse")

Multi-receptor synapse: one connection from `pre` to `post` in which every synapse has its own receptor and its own delay.
Synapse ``s`` adds ``w_s`` to the receptor `receptor[s]` of the postsynaptic neuron `i[s]` when the presynaptic neuron `j[s]` fires
(after its delay), so all receptors of the target are served by one object. The target must store its receptors as one matrix
(`receptor_matrix(post)`, e.g. a population with `AlphaCurrentSynapse`); receptor `k` is row `k` of that matrix, the buffer named `:rk`.

# Edge-list form
- `i`, `j`: postsynaptic and presynaptic indices of the synapses (integer vectors of the same length, ranges `1:post.N`, `1:pre.N`).
- `w`: weights, in the units of the target buffers (pA for `AlphaCurrentSynapse`); signed.
- `receptor`: receptor index (1 to the number of receptors of the target) of every synapse; an integer applies to all.
- `delaytime`: delays (ms), one per synapse, or `nothing` (no delay). Each delay is rounded up to whole steps, `ceil(delay / dt)` up to the rounding error of `Float32`, at the first
  `forward!` and whenever `dt` changes, so a delay given as `steps * dt` gives back `steps`; a spike emitted at step `t` arrives at step `t + steps`.
  Change the delays later with [`set_delays!`](@ref).

The synapses are stored as given: pairs `(i, j)` that appear several times stay separate synapses (each with its own weight, receptor and delay)
and autapses are kept. The synapses are reordered into the CSC order of `W` (by presynaptic neuron, then postsynaptic neuron, equal pairs in input order);
`c.param.receptor` and `c.param.delaytime` follow that order.

# Sparse-matrix form
`conn` is a `SparseMatrixCSC` of size `post.N x pre.N` (its stored entries are the synapses, in CSC order) and `receptor` an integer or a vector with
one entry per stored entry; `delay_dist` draws one delay per synapse (negative draws are set to 0, with a warning that gives their fraction).
Autapses are not removed.

# Delivery
Without delays the weights are added to the receptor matrix in the step in which the presynaptic neuron fires. With one common delay the
spike list emitted `d` steps ago is delivered. With several delays, a spiking neuron queues the index of each of its synapses in the slot of its
arrival step, and the queue of the current step is delivered: a step costs the number of emitted plus arriving synapses and no pass over the
receptor matrix (see `SpikingSynapseReceptorParameter`). The increments arriving in one step are summed per (receptor, neuron) in the order of
the single-receptor per-synapse delay path (older emissions first, then spike order, then synapse order) and then added to the target: the result
equals that of one single-receptor `SpikingSynapse` per receptor, bit for bit. With threading (`set_neurons_per_thread!`) the delivery is
partitioned by postsynaptic range as for the other synapses and gives the same bits. The queues grow with the number of synapses in flight: a step
allocates only when more are in flight than in any earlier step.

# Limits
No plasticity: `LTPParam` and `STPParam` are not accepted, and `with_plasticity` with a rule is an `ArgumentError`. `update_sparse_matrix!` is not supported.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
syn = SNN.AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0])
E = SNN.GLIF(N = 20, param = SNN.GLIFParameter(1), synapse = syn)
P = SNN.Poisson(N = 10, param = SNN.PoissonParameter(10Hz))
# three synapses from presynaptic neuron 1: receptors 1 and 3 on neuron 5 (two separate synapses), receptor 2 on neuron 7, delays 1, 4 and 8 steps
dt = 0.25
c = SNN.SpikingSynapse(P, E; i = [5, 5, 7], j = [1, 1, 1], w = [10.0, -4.0, 6.0], receptor = [1, 3, 2],
                       delaytime = [1, 4, 8] .* dt)
```
"""
function SpikingSynapse(
    pre::AbstractPopulation,
    post::AbstractPopulation;
    i::AbstractVector{<:Integer},
    j::AbstractVector{<:Integer},
    w::AbstractVector{<:Real},
    receptor::Union{Integer,AbstractVector{<:Integer}},
    delaytime::Union{Nothing,AbstractVector{<:Real}} = nothing,
    name::String = "SpikingSynapse",
)
    M = receptor_matrix(post)
    isnothing(M) && throw(ArgumentError(
        "the multi-receptor SpikingSynapse needs a target that stores its receptors as one matrix (`receptor_matrix`); " *
        "$(nameof(typeof(post))) with $(nameof(typeof(hasproperty(post, :synapse) ? post.synapse : nothing))) does not"))
    FT = eltype(M)
    nrec = size(M, 1)
    n = length(i)
    receptor = receptor isa Integer ? fill(receptor, n) : receptor
    length(j) == n && length(w) == n && length(receptor) == n || throw(ArgumentError(
        "i, j, w and receptor must have the same length (got $n, $(length(j)), $(length(w)), $(length(receptor)))"))
    isnothing(delaytime) || length(delaytime) == n || throw(ArgumentError(
        "delaytime has $(length(delaytime)) entries for $n synapses"))
    Npre, Npost = input_N(pre), output_N(post)
    (n == 0 || (1 <= minimum(i) && maximum(i) <= Npost)) || throw(ArgumentError(
        "postsynaptic index out of range 1:$Npost (found $(minimum(i)) to $(maximum(i)))"))
    (n == 0 || (1 <= minimum(j) && maximum(j) <= Npre)) || throw(ArgumentError(
        "presynaptic index out of range 1:$Npre (found $(minimum(j)) to $(maximum(j)))"))
    (n == 0 || (1 <= minimum(receptor) && maximum(receptor) <= nrec)) || throw(ArgumentError(
        "receptor index out of range 1:$nrec (the target has $nrec receptors; found $(minimum(receptor)) to $(maximum(receptor)))"))
    isnothing(delaytime) || _check_delay_values(delaytime)
    RT = _receptor_type(nrec)
    _check_int32_count(Npost, "number of postsynaptic neurons")
    _check_int32_count(n, "number of synapses of one connection")

    _check_weights(w)

    # CSC order: by presynaptic neuron, then postsynaptic neuron; a stable sort keeps equal pairs in input order
    perm = sortperm(Int64.(j) .* Int64(Npost) .+ Int64.(i); alg = MergeSort)
    I = Int32.(i[perm])
    W = FT.(w[perm])
    rec = RT.(receptor[perm])
    _check_polarity_receptors(post, rec, W)
    delays = isnothing(delaytime) ? FT[] : FT.(delaytime[perm])
    colptr = _colptr_from_counts(j, Npre)
    rowptr = _rowptr_int32(I, Npost)

    targets = Dict{Symbol,Any}(:fire => pre.id, :post => post.id, :pre => pre.id, :type => :SpikingSynapse)
    _, v_post = synaptic_target(targets, post, first(keys(post.receptors)), nothing)
    targets[:sym] = :receptors      # the whole receptor matrix

    param = SpikingSynapseReceptorParameter(nrec, rec, delays)
    fireI, fireJ = post.fire, pre.fire
    return SpikingSynapse(;
        VFT = Vector{FT},
        GT = typeof(M),
        ρ = FT[],
        param,
        g = M,
        targets,
        @symdict(rowptr, colptr, I, W, fireI, fireJ, v_post)...,
        J = Int32[],
        index = Int32[],
        name,
        pre_spikes = spike_index(pre),
        post_spikes = spike_index(post),
    )
end

# column pointers (Int32) of the presynaptic indices `j` in 1:Npre
function _colptr_from_counts(j::AbstractVector{<:Integer}, Npre::Integer)
    colptr = zeros(Int32, Npre + 1)
    for x in j
        colptr[x+1] += 1
    end
    colptr[1] = 1
    for c in 1:Npre
        colptr[c+1] += colptr[c]
    end
    return colptr
end

# `SpikingSynapse(pre, post, sym; conn = sparse matrix, receptor, ...)`: the stored entries of `conn` are the synapses
function _receptor_synapse_from_matrix(pre, post, conn, receptor, delay_dist, name)
    conn isa SparseArrays.SparseMatrixCSC || throw(ArgumentError(
        "with `receptor`, `conn` must be a SparseMatrixCSC whose stored entries are the synapses (got $(typeof(conn)))"))
    size(conn) == (output_N(post), input_N(pre)) || throw(ArgumentError(
        "conn has size $(size(conn)), expected ($(output_N(post)), $(input_N(pre)))"))
    i, j, w = SparseArrays.findnz(conn)
    delaytime = isnothing(delay_dist) ? nothing : _non_negative_delays(rand(delay_dist, length(w)))
    return SpikingSynapse(pre, post; i, j, w, receptor, delaytime, name)
end

# ---------------------------------------------------------------------------------------------------------------------------------
# Delay tables

function _set_delays!(c, param::SpikingSynapseReceptorParameter, delays)
    isempty(param.delaytime) && !isempty(c.W) && throw(ArgumentError(
        "this multi-receptor synapse was built without transmission delays: build it with `delaytime` or `delay_dist`"))
    param.delaytime = _new_delays(c, delays)
    param.dt = NaN             # the tables are computed at the next `forward!`
    return c
end

# (Re)compute the delays in steps for the step `dt` and empty the delay queues (increments in flight are dropped, as in the other delay paths);
# a no-op while `dt` is unchanged.
function _receptor_tables!(c::SpikingSynapse, param::SpikingSynapseReceptorParameter, dt::AbstractFloat)
    FT = eltype(param.delaytime)
    param.dt == FT(dt) && return nothing
    nsyn = length(param.delaytime)
    resize!(param.dsteps, nsyn)
    for s in 1:nsyn
        param.dsteps[s] = _delay_in_steps(param.delaytime[s], FT(dt))
    end
    lo, hi = nsyn == 0 ? (0, 0) : extrema(param.dsteps)
    param.dconst = lo == hi ? Int(lo) : -1
    param.nslots = Int(hi) + 1
    # one common delay: ring of spike lists; else the queues of synapses due, created by `_pending_layout!`
    resize!(param.spike_ring, param.dconst >= 0 ? param.nslots : 0)
    for k in eachindex(param.spike_ring)
        param.spike_ring[k] = Int32[]
    end
    param.pending = Vector{Vector{Int32}}[]
    param.dconst < 0 && size(param.acc) != size(c.g) && (param.acc = zeros(FT, size(c.g)...))
    param.pos = 0
    invalidate_chunk_ptr!(param.groups)
    param.dt = FT(dt)
    return nothing
end

# One queue per (chunk of the target, ring slot). A change of the chunking (`set_neurons_per_thread!`) moves the synapses in flight to the new chunks;
# the order of the synapses of one target is kept (a target belongs to one chunk, whose queue keeps the emission order).
# `w`: targets per chunk; the width of the present queues is that of the table of the last step (`param.groups.w`, built after them).
function _pending_layout!(param::SpikingSynapseReceptorParameter, I, nc::Int, w::Int)
    pend, nslots = param.pending, param.nslots
    same_chunks = length(pend) == nc && (nc == 1 || param.groups.w == w)
    same_chunks && length(pend[1]) == nslots && return nothing
    new = [[Int32[] for _ in 1:nslots] for _ in 1:nc]
    for old in pend, slot in eachindex(old), s in old[slot]
        ch = nc == 1 ? 1 : (Int(I[s]) - 1) ÷ w + 1
        push!(new[ch][slot], s)
    end
    param.pending = new
    return nothing
end

# Sub-row table of the columns of `W` for the chunks of the target, or `nothing` (one chunk, or serial run): see `_group_chunk_table!`.
@inline function _receptor_table(cp::ChunkPtr, colptr, I, Npost::Int, ops::Int)
    (Threads.nthreads() == 1 || nchunks(Npost, _BPC[]) == 1) && return nothing
    ops < SYN_MIN_OPS[] && return nothing
    return _group_chunk_table!(cp, colptr, I, Npost, _BPC[])
end

# `ptr[c, j] : ptr[c+1, j] - 1` are the entries of column `j` whose target lies in chunk `c` (the columns of `W` are sorted by target, with repeats)
function _group_chunk_table!(cp::ChunkPtr, colptr, I, Npost::Int, bpc::Int)
    nc = nchunks(Npost, bpc)
    w = _bpc_eff(Npost, bpc) * BATCH
    (cp.nnz == length(I) && cp.colptr === colptr && cp.I === I && cp.nc == nc && cp.w == w && cp.Npost == Npost) && return cp.ptr
    ng = length(colptr) - 1
    tab = size(cp.ptr) == (nc + 1, ng) ? cp.ptr : Matrix{Int32}(undef, nc + 1, ng)
    @inbounds for g in 1:ng
        lo, hi = Int(colptr[g]), Int(colptr[g+1]) - 1
        tab[1, g] = lo
        s = lo
        for c in 2:nc
            bound = (c - 1) * w                 # first entry of the column whose target is beyond chunk c - 1
            a, b = s, hi + 1
            while a < b
                m = (a + b) >>> 1
                if I[m] > bound
                    b = m
                else
                    a = m + 1
                end
            end
            s = a
            tab[c, g] = s
        end
        tab[nc+1, g] = hi + 1
    end
    cp.ptr = tab; cp.nc = nc; cp.w = w; cp.Npost = Npost; cp.colptr = colptr; cp.I = I; cp.nnz = length(I); cp.sorted = true
    return tab
end

# ---------------------------------------------------------------------------------------------------------------------------------
# Kernels

# synapse entries of column `j`: all of them (`tab === nothing`) or those of chunk `ch`
@inline _grange(colptr, ::Nothing, ch, j) = @inbounds Int(colptr[j]):(Int(colptr[j+1]) - 1)
@inline _grange(colptr, tab::Matrix{Int32}, ch, j) = @inbounds Int(tab[ch, j]):(Int(tab[ch+1, j]) - 1)
# position of synapse `s` in the receptor matrix: receptor `rec[s]` of neuron `I[s]` (receptors of one neuron adjacent)
@inline _ridx(I, rec, n, s) = @inbounds (Int(I[s]) - 1) * n + Int(rec[s])

# add the weights of the synapses of the presynaptic neurons in `list` to `g`, in the order of the list and of the columns
@inline function _scatter_list!(g, W, I, rec, n, colptr, list, tab, ch)
    @inbounds for j in list
        for s in _grange(colptr, tab, ch, Int(j))
            g[_ridx(I, rec, n, s)] += W[s]
        end
    end
    return nothing
end

# The threaded branches are separate functions: a closure in the same body as the serial branch would make the serial one allocate.
function _receptor_scatter!(g, W, I, rec, n, colptr, tab, list, Npost)
    if tab === nothing
        _scatter_list!(g, W, I, rec, n, colptr, list, nothing, 1)
    else
        _receptor_scatter_chunks!(g, W, I, rec, n, colptr, tab, list, Npost)
    end
    return nothing
end

@noinline function _receptor_scatter_chunks!(g, W, I, rec, n, colptr, tab, list, Npost)
    foreach_chunk_c(Npost) do ch, rng
        _scatter_list!(g, W, I, rec, n, colptr, list, tab, ch)
    end
    return nothing
end

# Several delays, chunk `ch`: queue the synapses of the spiking columns in the slot of their arrival, then deliver the queue of this step.
# The sums of the arrivals are built in `acc` in queue order (older emissions first, then spike order, then synapse order: the order of the
# buffer of the per-synapse single-receptor path), then added to `g` and cleared.
@inline function _pending_chunk!(g, acc, W, I, rec, n, colptr, dsteps, queues, spikes, pos, nslots, tab, ch)
    @inbounds begin
        for j in spikes
            for s in _grange(colptr, tab, ch, Int(j))
                slot = pos + Int(dsteps[s])
                slot >= nslots && (slot -= nslots)
                push!(queues[slot+1], Int32(s))
            end
        end
        due = queues[pos+1]
        for s in due
            acc[_ridx(I, rec, n, s)] += W[s]
        end
        for s in due
            idx = _ridx(I, rec, n, s)
            g[idx] += acc[idx]
            acc[idx] = zero(eltype(acc))
        end
        empty!(due)
    end
    return nothing
end

function _receptor_pending!(g, acc, W, I, rec, n, colptr, dsteps, pending, spikes, pos, nslots, tab, parallel::Bool, Npost)
    nc = length(pending)
    if nc == 1
        _pending_chunk!(g, acc, W, I, rec, n, colptr, dsteps, pending[1], spikes, pos, nslots, nothing, 1)
    elseif parallel
        _receptor_pending_chunks!(g, acc, W, I, rec, n, colptr, dsteps, pending, spikes, pos, nslots, tab, Npost)
    else
        for ch in 1:nc
            _pending_chunk!(g, acc, W, I, rec, n, colptr, dsteps, pending[ch], spikes, pos, nslots, tab, ch)
        end
    end
    return nothing
end

@noinline function _receptor_pending_chunks!(g, acc, W, I, rec, n, colptr, dsteps, pending, spikes, pos, nslots, tab, Npost)
    foreach_chunk_c(Npost) do ch, rng
        _pending_chunk!(g, acc, W, I, rec, n, colptr, dsteps, pending[ch], spikes, pos, nslots, tab, ch)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------------------------------------------
# forward!

@doc raw"""
    forward!(c::SpikingSynapse, param::SpikingSynapseReceptorParameter, dt, T)

Multi-receptor transmission: add ``W_s`` to receptor `param.receptor[s]` of neuron `I[s]` for every synapse of a presynaptic neuron that fired
(after the delay of the synapse, if any); see `SpikingSynapse` (multi-receptor form).
"""
function forward!(c::SpikingSynapse, param::SpikingSynapseReceptorParameter, dt::AbstractFloat, T::Time)
    @unpack colptr, I, W, g = c
    Npost = length(c.fireI)
    n = param.nrec
    spikes = presynaptic_spikes(c)
    if isempty(param.delaytime)
        tab = _receptor_table(param.groups, colptr, I, Npost, _spike_ops(spikes, colptr))
        return _receptor_scatter!(g, W, I, param.receptor, n, colptr, tab, spikes, Npost)
    end
    _receptor_tables!(c, param, dt)
    pos, nslots = param.pos, param.nslots
    if param.dconst >= 0
        # one common delay: the spike list emitted `dconst` steps ago is delivered now, directly into `g`
        ring = param.spike_ring
        cur = ring[pos+1]
        resize!(cur, length(spikes))
        copyto!(cur, spikes)
        arriving = ring[(pos >= param.dconst ? pos - param.dconst : pos - param.dconst + nslots) + 1]
        tab = _receptor_table(param.groups, colptr, I, Npost, _spike_ops(arriving, colptr))
        _receptor_scatter!(g, W, I, param.receptor, n, colptr, tab, arriving, Npost)
    else
        # several delays: queues of synapses due, one per chunk of the target
        nc = nchunks(Npost, _BPC[])
        _pending_layout!(param, I, nc, _bpc_eff(Npost, _BPC[]) * BATCH)
        # synaptic operations per step: each synapse is queued, summed and delivered (three passes), arriving ones per step = emitted ones
        ops = 3 * length(spikes) * (length(W) ÷ max(length(colptr) - 1, 1))
        parallel = nc > 1 && Threads.nthreads() > 1 && ops >= SYN_MIN_OPS[]
        tab = nc == 1 ? nothing : _group_chunk_table!(param.groups, colptr, I, Npost, _BPC[])
        _receptor_pending!(g, param.acc, W, I, param.receptor, n, colptr, param.dsteps, param.pending, spikes, pos, nslots, tab, parallel, Npost)
    end
    param.pos = pos + 1 == nslots ? 0 : pos + 1
    return nothing
end

# ---------------------------------------------------------------------------------------------------------------------------------
# Guards of the operations that do not know the receptor and delay tables

_check_rewirable(c) = nothing

# connections without the row pointers that a change of the synapses needs
const _FixedConnection = Union{RateSynapse,SpikeRateSynapse,RateSpikeSynapse,FLSparseSynapse,PINningSparseSynapse,FLSynapse,PINningSynapse}
_check_rewirable(c::_FixedConnection) = throw(ArgumentError(
    "the synapses of a $(nameof(typeof(c))) are fixed at construction: build a new one with the weights you need"))

_check_rewirable(c::SpikingSynapse) = c.param isa SpikingSynapseReceptorParameter && throw(ArgumentError(
    "update_sparse_matrix! is not supported for a multi-receptor SpikingSynapse (its receptor and delay tables follow the synapse order)"))

_check_plasticity_allowed(c) = nothing
function _check_plasticity_allowed(c::SpikingSynapse, LTP, STP)
    _check_rules_with_delays(c.param, isnothing(LTP) ? c.LTPParam : LTP, isnothing(STP) ? c.STPParam : STP)
    c.param isa SpikingSynapseReceptorParameter || return nothing
    ltp = !(isnothing(LTP) || LTP isa NoLTP)
    stp = !(isnothing(STP) || STP isa NoSTP)
    (ltp || stp) && throw(ArgumentError("a multi-receptor SpikingSynapse does not support plasticity"))
    return nothing
end
