#=
Multi-receptor SpikingSynapse: one connection object per (presynaptic, postsynaptic) pair that carries every receptor of the target.

Purpose: a network imported from an edge list (e.g. SONATA) has, for each pair of populations, edges that end on several receptor
ports of the target and have their own delays. One object per receptor would multiply the per-object cost of every step; here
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
- `dt::FT`: the step the delivery tables were built for (`NaN` before the first `forward!`).
- `dvals::Vector{Int32}`: the distinct delays in steps, `max(0, ceil(delay / dt - 1e-4))`, ascending.
- `gptr::Vector{Int32}`, `gperm::Vector{Int32}`: with more than one distinct delay, the synapses grouped by (presynaptic neuron `j`, delay index `k`):
  group `(j - 1) * length(dvals) + k` holds the synapse indices `gperm[gptr[g]:gptr[g+1]-1]`, in the order of `W`. Empty with one distinct delay
  (the groups are then the columns of `W`).
- `spike_ring::Vector{Vector{Int32}}`, `pos::Int`: the spike lists of the last `max(dvals) + 1` steps; `pos` is the slot of the current step.
- `acc::Matrix{FT}`: scratch matrix of the size of the receptor matrix, zero between steps (more than one distinct delay).
- `groups::ChunkPtr`: cached sub-row pointers of the groups for the threaded delivery.
"""
mutable struct SpikingSynapseReceptorParameter{RT<:Unsigned,FT<:AbstractFloat} <: AbstractSpikingSynapseParameter
    nrec::Int
    receptor::Vector{RT}
    delaytime::Vector{FT}
    dt::FT
    dvals::Vector{Int32}
    gptr::Vector{Int32}
    gperm::Vector{Int32}
    spike_ring::SpikeRing
    pos::Int
    acc::Matrix{FT}
    groups::ChunkPtr
end

function SpikingSynapseReceptorParameter(nrec::Integer, receptor::Vector{RT}, delaytime::Vector{FT}) where {RT<:Unsigned,FT<:AbstractFloat}
    return SpikingSynapseReceptorParameter{RT,FT}(
        nrec, receptor, delaytime, FT(NaN), Int32[], Int32[], Int32[], Vector{Int32}[], 0, zeros(FT, 0, 0), ChunkPtr())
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
- `delaytime`: delays (ms), one per synapse, or `nothing` (no delay). Each delay is rounded up to whole steps, `ceil(delay / dt - 1e-4)`, at the first
  `forward!` and whenever `dt` changes, so a delay given as `steps * dt` gives back `steps`; a spike emitted at step `t` arrives at step `t + steps`.

The synapses are stored as given: pairs `(i, j)` that appear several times stay separate synapses (each with its own weight, receptor and delay)
and autapses are kept. The synapses are reordered into the CSC order of `W` (by presynaptic neuron, then postsynaptic neuron, equal pairs in input order);
`c.param.receptor` and `c.param.delaytime` follow that order.

# Sparse-matrix form
`conn` is a `SparseMatrixCSC` of size `post.N x pre.N` (its stored entries are the synapses, in CSC order) and `receptor` an integer or a vector with
one entry per stored entry; `delay_dist` draws one delay per synapse. Autapses are not removed.

# Delivery
Without delays the weights are added to the receptor matrix in the step in which the presynaptic neuron fires. With delays, the spike lists of the
last `max delay + 1` steps are kept and the list emitted `d` steps ago is delivered through the synapses of delay `d`, so a step costs the number of
arriving synapses plus one check per distinct delay (see `SpikingSynapseReceptorParameter`). The increments arriving in one step are summed per
(receptor, neuron) in the order of the single-receptor per-synapse delay path (older emissions first, then spike order, then synapse order) and then
added to the target: the result equals that of one single-receptor `SpikingSynapse` per receptor, bit for bit. With threading
(`set_neurons_per_thread!`) the delivery is partitioned by postsynaptic range as for the other synapses and gives the same bits.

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
    isnothing(delaytime) || all(>=(0), delaytime) || throw(ArgumentError("delays must be non-negative"))
    RT = _receptor_type(nrec)

    # CSC order: by presynaptic neuron, then postsynaptic neuron; a stable sort keeps equal pairs in input order
    perm = sortperm(Int64.(j) .* Int64(Npost) .+ Int64.(i); alg = MergeSort)
    I = Int32.(i[perm])
    W = FT.(w[perm])
    rec = RT.(receptor[perm])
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
    delaytime = isnothing(delay_dist) ? nothing : rand(delay_dist, length(w))
    return SpikingSynapse(pre, post; i, j, w, receptor, delaytime, name)
end

# ---------------------------------------------------------------------------------------------------------------------------------
# Delivery tables

# (Re)build the delay steps and the groups of the synapses by (presynaptic neuron, delay) for the step `dt`; a no-op while `dt` is unchanged.
# The spike ring is emptied (spikes in flight are dropped, as in the other delay paths).
function _receptor_tables!(c::SpikingSynapse, param::SpikingSynapseReceptorParameter, dt::AbstractFloat)
    FT = eltype(param.delaytime)
    param.dt == FT(dt) && return nothing
    delaytime, colptr = param.delaytime, c.colptr
    nsyn = length(delaytime)

    # delay in steps of every synapse; the tolerance absorbs the rounding of the quotient (steps * dt) / dt
    steps = Vector{Int32}(undef, nsyn)
    for s in 1:nsyn
        steps[s] = max(0, ceil(Int32, delaytime[s] / FT(dt) - FT(1e-4)))
    end
    dvals = sort!(unique(steps))
    param.dvals = isempty(dvals) ? Int32[0] : dvals     # an object without synapses has nothing to deliver
    ND = length(param.dvals)

    if ND == 1
        param.gptr = Int32[]
        param.gperm = Int32[]
    else
        # counting sort of the synapses by (j, delay index); the CSC order is kept inside a group (stable)
        kof = zeros(Int32, Int(last(dvals)) + 1)        # delay in steps -> delay index
        for (k, d) in enumerate(dvals)
            kof[d+1] = k
        end
        Npre = length(colptr) - 1
        gptr = zeros(Int32, Npre * ND + 1)
        for j in 1:Npre, s in colptr[j]:(colptr[j+1]-1)
            gptr[(j-1)*ND+kof[steps[s]+1]+1] += 1
        end
        gptr[1] = 1
        for g in 1:(Npre*ND)
            gptr[g+1] += gptr[g]
        end
        fill_at = copy(gptr)
        gperm = Vector{Int32}(undef, nsyn)
        for j in 1:Npre, s in colptr[j]:(colptr[j+1]-1)
            g = (j - 1) * ND + kof[steps[s]+1]
            gperm[fill_at[g]] = s
            fill_at[g] += 1
        end
        param.gptr, param.gperm = gptr, gperm
        size(param.acc) == size(c.g) || (param.acc = zeros(FT, size(c.g)...))
    end

    # empty ring of `max delay + 1` spike lists
    nslots = Int(last(param.dvals)) + 1
    resize!(param.spike_ring, nslots)
    for k in 1:nslots
        param.spike_ring[k] = Int32[]
    end
    param.pos = 0
    invalidate_chunk_ptr!(param.groups)
    param.dt = FT(dt)
    return nothing
end

# Group pointers of the threaded delivery: the sub-row table of the groups for the chunks of the target, or `nothing` (serial) with one thread,
# one chunk, or fewer than `SYN_MIN_OPS` synaptic operations. The synapses of a group have non-decreasing postsynaptic index.
@inline function _receptor_table(cp::ChunkPtr, gptr, perm, I, Npost::Int, ops::Int)
    (Threads.nthreads() == 1 || nchunks(Npost, _BPC[]) == 1) && return nothing
    ops < SYN_MIN_OPS[] && return nothing
    return _group_chunk_table!(cp, gptr, perm, I, Npost, _BPC[])
end

# `ptr[c, g] : ptr[c+1, g] - 1` are the entries of group `g` (positions in `perm`, or in `I` when `perm === nothing`) whose target lies in chunk `c`
function _group_chunk_table!(cp::ChunkPtr, gptr, perm, I, Npost::Int, bpc::Int)
    nc = nchunks(Npost, bpc)
    w = _bpc_eff(Npost, bpc) * BATCH
    (cp.nnz == length(I) && cp.colptr === gptr && cp.I === I && cp.nc == nc && cp.w == w && cp.Npost == Npost) && return cp.ptr
    ng = length(gptr) - 1
    tab = size(cp.ptr) == (nc + 1, ng) ? cp.ptr : Matrix{Int32}(undef, nc + 1, ng)
    @inbounds for g in 1:ng
        lo, hi = Int(gptr[g]), Int(gptr[g+1]) - 1
        tab[1, g] = lo
        s = lo
        for c in 2:nc
            bound = (c - 1) * w                 # first entry of the group whose target is beyond chunk c - 1
            a, b = s, hi + 1
            while a < b
                m = (a + b) >>> 1
                if I[_sidx(perm, m)] > bound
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
    cp.ptr = tab; cp.nc = nc; cp.w = w; cp.Npost = Npost; cp.colptr = gptr; cp.I = I; cp.nnz = length(I); cp.sorted = true
    return tab
end

# ---------------------------------------------------------------------------------------------------------------------------------
# Kernels

@inline _sidx(::Nothing, q) = q
@inline _sidx(perm::AbstractVector, q) = @inbounds Int(perm[q])
# synapse entries of group `gi`: all of them (`tab === nothing`) or those of chunk `ch`
@inline _grange(gptr, ::Nothing, ch, gi) = @inbounds Int(gptr[gi]):(Int(gptr[gi+1]) - 1)
@inline _grange(gptr, tab::Matrix{Int32}, ch, gi) = @inbounds Int(tab[ch, gi]):(Int(tab[ch+1, gi]) - 1)
# position of synapse `s` in the receptor matrix: receptor `rec[s]` of neuron `I[s]` (receptors of one neuron adjacent)
@inline _ridx(I, rec, n, s) = @inbounds (Int(I[s]) - 1) * n + Int(rec[s])

# add the weights of the synapses of delay group `k` (of `ND`) of the presynaptic neurons in `list` to `dest`
@inline function _scatter_list!(dest, W, I, rec, n, gptr, perm, ND, k, list, tab, ch)
    @inbounds for j in list
        gi = (Int(j) - 1) * ND + k
        for q in _grange(gptr, tab, ch, gi)
            s = _sidx(perm, q)
            dest[_ridx(I, rec, n, s)] += W[s]
        end
    end
    return nothing
end

# move the sums of `acc` into `g` for the entries touched by the synapses of the same groups and zero them
@inline function _flush_list!(g, acc, I, rec, n, gptr, perm, ND, k, list, tab, ch)
    @inbounds for j in list
        gi = (Int(j) - 1) * ND + k
        for q in _grange(gptr, tab, ch, gi)
            idx = _ridx(I, rec, n, _sidx(perm, q))
            g[idx] += acc[idx]
            acc[idx] = zero(eltype(acc))
        end
    end
    return nothing
end

@inline _ring_list(ring, pos, nslots, d) = @inbounds ring[(pos >= d ? pos - d : pos - d + nslots) + 1]

# work of one chunk (or of the whole target, `tab === nothing`, `ch = 1`) for the arrivals of this step
@inline function _receptor_arrivals!(g, acc, W, I, rec, n, gptr, perm, dvals, ring, pos, nslots, tab, ch)
    ND = length(dvals)
    if ND == 1
        # one delay: increments added to the target one by one, as the single-receptor constant-delay path
        _scatter_list!(g, W, I, rec, n, gptr, perm, 1, 1, _ring_list(ring, pos, nslots, Int(dvals[1])), tab, ch)
    else
        # older emissions first (descending delay), as the buffer of the per-synapse path; then the sums go to the target
        @inbounds for k in ND:-1:1
            _scatter_list!(acc, W, I, rec, n, gptr, perm, ND, k, _ring_list(ring, pos, nslots, Int(dvals[k])), tab, ch)
        end
        @inbounds for k in ND:-1:1
            _flush_list!(g, acc, I, rec, n, gptr, perm, ND, k, _ring_list(ring, pos, nslots, Int(dvals[k])), tab, ch)
        end
    end
    return nothing
end

# The threaded branches are separate functions: a closure in the same body as the serial branch would make the serial one allocate.
function _receptor_deliver!(g, acc, W, I, rec, n, gptr, perm, dvals, ring, pos, nslots, tab, Npost)
    if tab === nothing
        _receptor_arrivals!(g, acc, W, I, rec, n, gptr, perm, dvals, ring, pos, nslots, nothing, 1)
    else
        _receptor_deliver_chunks!(g, acc, W, I, rec, n, gptr, perm, dvals, ring, pos, nslots, tab, Npost)
    end
    return nothing
end

@noinline function _receptor_deliver_chunks!(g, acc, W, I, rec, n, gptr, perm, dvals, ring, pos, nslots, tab, Npost)
    foreach_chunk_c(Npost) do ch, rng
        _receptor_arrivals!(g, acc, W, I, rec, n, gptr, perm, dvals, ring, pos, nslots, tab, ch)
    end
    return nothing
end

function _receptor_nodelay!(g, W, I, rec, n, colptr, tab, spikes, Npost)
    if tab === nothing
        _scatter_list!(g, W, I, rec, n, colptr, nothing, 1, 1, spikes, nothing, 1)
    else
        _receptor_nodelay_chunks!(g, W, I, rec, n, colptr, tab, spikes, Npost)
    end
    return nothing
end

@noinline function _receptor_nodelay_chunks!(g, W, I, rec, n, colptr, tab, spikes, Npost)
    foreach_chunk_c(Npost) do ch, rng
        _scatter_list!(g, W, I, rec, n, colptr, nothing, 1, 1, spikes, tab, ch)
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
    nsyn = length(W)
    if isempty(param.delaytime)
        ops = _spike_ops(spikes, colptr)
        tab = _receptor_table(param.groups, colptr, nothing, I, Npost, ops)
        return _receptor_nodelay!(g, W, I, param.receptor, n, colptr, tab, spikes, Npost)
    end
    _receptor_tables!(c, param, dt)
    ring = param.spike_ring
    nslots = length(ring)
    pos = param.pos
    # this step's spikes enter the ring first: a delay of 0 steps delivers them now
    cur = ring[pos+1]
    resize!(cur, length(spikes))
    copyto!(cur, spikes)
    # one delay: the groups are the columns of `W`; else the (neuron, delay) groups. Two calls keep the types of `gptr`, `perm` stable.
    if length(param.dvals) == 1
        _receptor_delayed!(c, param, colptr, nothing, spikes, ring, pos, nslots, Npost)
    else
        _receptor_delayed!(c, param, param.gptr, param.gperm, spikes, ring, pos, nslots, Npost)
    end
    param.pos = pos + 1 == nslots ? 0 : pos + 1
    return nothing
end

# threading gate and delivery of the arrivals of this step through the groups `gptr` (and the permutation `perm`)
function _receptor_delayed!(c, param, gptr, perm, spikes, ring, pos, nslots, Npost)
    colptr = c.colptr
    # arriving synapses per step on average = emitted per step: spikes x mean fan-out
    ops = length(spikes) * (length(c.W) ÷ max(length(colptr) - 1, 1))
    tab = _receptor_table(param.groups, gptr, perm, c.I, Npost, ops)
    _receptor_deliver!(c.g, param.acc, c.W, c.I, param.receptor, param.nrec, gptr, perm, param.dvals, ring, pos, nslots, tab, Npost)
    return nothing
end

# ---------------------------------------------------------------------------------------------------------------------------------
# Guards of the operations that do not know the receptor and delay tables

_check_rewirable(c) = nothing
_check_rewirable(c::SpikingSynapse) = c.param isa SpikingSynapseReceptorParameter && throw(ArgumentError(
    "update_sparse_matrix! is not supported for a multi-receptor SpikingSynapse (its receptor and delay tables follow the synapse order)"))

_check_plasticity_allowed(c) = nothing
function _check_plasticity_allowed(c::SpikingSynapse, LTP, STP)
    c.param isa SpikingSynapseReceptorParameter || return nothing
    ltp = !(isnothing(LTP) || LTP isa NoLTP)
    stp = !(isnothing(STP) || STP isa NoSTP)
    (ltp || stp) && throw(ArgumentError("a multi-receptor SpikingSynapse does not support plasticity"))
    return nothing
end
