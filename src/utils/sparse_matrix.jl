"""
    connect!(c, j, i, μ = randn(Float32))

Set the weight of the synapse from presynaptic neuron `j` to postsynaptic neuron `i` of the
sparse connection `c` to `μ`, creating the synapse if it does not exist, and rebuild the
sparse storage with `update_sparse_matrix!(c, W)`.

The per-synapse arrays are kept consistent (see `update_sparse_matrix!`): existing synapses keep
their short-term efficacy `ρ` and delay, a new synapse gets `ρ = 1` and the mean delay. A synapse of weight 0 is
stored like any other.
"""
function connect!(c, j, i, μ = randn(Float32))
    _check_rewirable(c)
    W = matrix(c)
    W[i, j] = 1                               # makes the entry (an assignment of 0 would not) ...
    entry = findfirst(==(i), view(rowvals(W), nzrange(W, j)))
    nonzeros(W)[nzrange(W, j)[entry]] = μ     # ... and this sets it
    update_sparse_matrix!(c, W)
    return nothing
end

"""
    matrix(c::AbstractConnection)
    matrix(c::AbstractConnection, sym::Symbol)

Return the weights of the sparse connection `c` as a `SparseMatrixCSC` of size
`N_post x N_pre` (rows: postsynaptic, columns: presynaptic). With `sym`, the matrix holds
the per-synapse field `sym` of `c` instead of `W` (e.g. `:ρ`).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 50); I = SNN.IF(N = 20)
EI = SNN.SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 2.0))
W = SNN.matrix(EI)          # 20 x 50
size(W)
```
"""
function matrix(c::C) where {C<:AbstractConnection}
    return sparse(c.I, _presyn_index(c), _current_W(c), _n_postsynaptic(c), length(c.colptr) - 1)
end

# connections with a dense weight matrix
matrix(c::Union{FLSynapse,PINningSynapse}) = sparse(c.W)

# number of postsynaptic neurons (the connections without row pointers have the vector `g` of the target)
_n_postsynaptic(c) = length(c.rowptr) - 1
_n_postsynaptic(c::_FixedConnection) = length(c.g)

# the weights as of the last step: through the accessor for the sparse synapses (a rule may defer the update of `W`)
_current_W(c::AbstractSparseSynapse) = plasticity_value(c, :W)
_current_W(c) = c.W


function matrix(c::C, sym::Symbol) where {C<:AbstractConnection}
    return sparse(c.I, _presyn_index(c), _synapse_values(c, sym), _n_postsynaptic(c), length(c.colptr) - 1)
end

# per-synapse values of the field `sym` (the efficacy of a SpikingSynapse through `efficacy`: `ρ` may not be stored)
_synapse_values(c, sym::Symbol) = getfield(c, sym)
_synapse_values(c::SpikingSynapse, sym::Symbol) = sym === :ρ ? efficacy(c) : getfield(c, sym)

"""
    matrix_record(c::AbstractConnection, sym::Symbol, time::Number)
    matrix_record(c::AbstractConnection, sym::Symbol, time::AbstractVector)

Rebuild the `N_post x N_pre` sparse matrix of the recorded per-synapse variable `sym`
(e.g. `:W`, recorded with `monitor!(c, [:W])`) at time `time` (ms), interpolating the
record (`record(c, sym, range = true)`). For a vector of times, the matrices are
concatenated along the third dimension. `time` must lie within the recorded range
(asserted). The sparsity pattern is the current one of `c`.
"""
function matrix_record(c::C, sym::Symbol, time::Number) where {C<:AbstractConnection}
    W, r = record(c, sym, range = true)
    time = _ms64(time)
    @assert time <= r[end] && time >= r[1] "Time $time not in recorded range $(r[1]):$(r[end])"
    return matrix(c, W, time)
end

function matrix_record(c::C, sym::Symbol, time::AbstractVector) where {C<:AbstractConnection}
    W, r = record(c, sym, range = true)
    time = _recorded_interval(time, r)
    @assert all(time .<= r[end] .&& time .>= r[1]) "Time $time not in recorded range $(r[1]):$(r[end])"
    return [matrix(c, W, t) for t in time] |> x -> cat(x..., dims = 3)
end


"""
    matrix(c::AbstractConnection, W, time::Number)
    matrix(c::AbstractConnection, W, time::AbstractVector)

Sparse `N_post x N_pre` matrix of the interpolated record `W` (callable as
`W(synapses, time)`) at `time`; for a vector of times, a 3-dimensional array. Used by
`matrix_record`.
"""
function matrix(c::C, W::AbstractArray, time::Number) where {C<:AbstractConnection}
    return sparse(c.I, _presyn_index(c), W(axes(W, 1), time), _n_postsynaptic(c), length(c.colptr) - 1)
end

function matrix(c::C, W::AbstractArray, time::AbstractVector) where {C<:AbstractConnection}
    J = _presyn_index(c)
    return [
        sparse(c.I, J, W(axes(W, 1), t), _n_postsynaptic(c), length(c.colptr) - 1) for
        t in time
    ] |> x -> cat(x..., dims = 3)
end

"""
    update_weights!(c::AbstractConnection, j, i, w)
    update_weights!(c::AbstractConnection, js::Vector, is::Vector, w::Real)

Set to `w` the weight of the existing synapse from presynaptic `j` to postsynaptic `i`
(first form), or of every existing synapse from any `j in js` to any `i in is` (second
form; `js` and `is` are indices or Boolean masks of the two populations). Synapses that do not exist are not created (see `connect!`).
"""
function update_weights!(c::C, j, i, w) where {C<:AbstractConnection}
    _check_weights(w)
    sync_weights!(c)   # a pending (deferred) update must not be added to the new value
    @unpack colptr, I, W = c
    for s = colptr[j]:(colptr[j+1]-1)
        if I[s] == i
            W[s] = w
            break
        end
    end
end

function update_weights!(
    c::C,
    js::Vector,
    is::Vector,
    w::Real,
) where {C<:AbstractConnection}
    _check_weights(w)
    js, is = _pre_ids(c, js), _post_ids(c, is)
    sync_weights!(c)
    @unpack colptr, I, W = c
    for j in js
        for s = colptr[j]:(colptr[j+1]-1)
            if I[s] ∈ is
                W[s] = w
            end
        end
    end
end


# Neurons of the two sides of a connection selected by the user (see `_neuron_ids`)
_pre_ids(c, js) = _neuron_ids(js, length(c.colptr) - 1, "presynaptic neurons of $(c.name)")
_post_ids(c, is) = _neuron_ids(is, length(c.rowptr) - 1, "postsynaptic neurons of $(c.name)")

##

"""
    presynaptic_idxs(c::AbstractConnection, i::Int)

Range of positions, in the row-major (transposed) ordering, of the synapses onto
postsynaptic neuron `i`: `c.rowptr[i]:(c.rowptr[i+1]-1)`. These are not indices into
`c.W`: the corresponding synapses are `c.index[presynaptic_idxs(c, i)]` (CSC positions),
e.g. `c.W[c.index[presynaptic_idxs(c, i)]]` are the input weights of `i`.
"""
function presynaptic_idxs(c::C, i::Int) where {C<:AbstractConnection}
    ensure_transpose!(c)   # the caller indexes `c.index` with the result
    @unpack rowptr, index, J, W = c
    rowptr[i]:(rowptr[i+1]-1)
end

"""
    presynaptic(c::AbstractConnection)
    presynaptic(c::AbstractConnection, i::Int)
    presynaptic(c::AbstractConnection, is::AbstractVector)

Presynaptic neuron indices of the connection `c`: for every postsynaptic neuron (first
form, a vector of vectors), for neuron `i` (second form) or for each neuron in `is` (third
form; indices or a Boolean mask of the postsynaptic population).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 50); I = SNN.IF(N = 20)
EI = SNN.SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 2.0))
SNN.SNNModels.presynaptic(EI, 1)     # inputs of I neuron 1
SNN.SNNModels.postsynaptic(EI, 1)    # targets of E neuron 1
```
"""
function presynaptic(c::C) where {C<:AbstractConnection}
    ensure_transpose!(c)
    @unpack rowptr, index, J, W = c
    [J[index[rowptr[i]:(rowptr[i+1]-1)]] for i = 1:(length(rowptr)-1)]
end

function presynaptic(c::C, i::Int) where {C<:AbstractConnection}
    ensure_transpose!(c)
    @unpack rowptr, index, J, W = c
    J[index[rowptr[i]:(rowptr[i+1]-1)]]
end

function presynaptic(c::C, is::AbstractVector) where {C<:AbstractConnection}
    ensure_transpose!(c)
    @unpack rowptr, index, J, W = c
    presyn = Vector{Vector{Int}}()
    for i in _post_ids(c, is)
        push!(presyn, J[index[rowptr[i]:(rowptr[i+1]-1)]])
    end
    return presyn
end

##

"""
    postsynaptic_idxs(c::AbstractConnection, j::Int)

Range of CSC positions of the synapses of presynaptic neuron `j`:
`c.colptr[j]:(c.colptr[j+1]-1)`. These index `c.W`, `c.I` and the other per-synapse arrays
directly.
"""
function postsynaptic_idxs(c::C, j::Int) where {C<:AbstractConnection}
    @unpack colptr, I, index = c
    colptr[j]:(colptr[j+1]-1)
end

"""
    postsynaptic(c::AbstractConnection)
    postsynaptic(c::AbstractConnection, j::Int)
    postsynaptic(c::AbstractConnection, js::AbstractVector)

Postsynaptic neuron indices of the connection `c`: for every presynaptic neuron (first
form), for neuron `j`, or for each neuron in `js` (indices or a Boolean mask of the presynaptic population).
"""
function postsynaptic(c::C) where {C<:AbstractConnection}
    @unpack colptr, I, index = c
    [I[colptr[j]:(colptr[j+1]-1)] for j = 1:(length(colptr)-1)]
end

function postsynaptic(c::C, j::Int) where {C<:AbstractConnection}
    @unpack colptr, I, index = c
    I[colptr[j]:(colptr[j+1]-1)]
end

function postsynaptic(c::C, js::AbstractVector) where {C<:AbstractConnection}
    @unpack colptr, I, index = c
    postsyn = Vector{Vector{Int}}()
    for j in _pre_ids(c, js)
        push!(postsyn, I[colptr[j]:(colptr[j+1]-1)])
    end
    return postsyn
end


"""
    indices(c::AbstractConnection, js::AbstractVector, is::AbstractVector)

CSC positions (indices into `c.W`) of all existing synapses from presynaptic neurons in
`js` to postsynaptic neurons in `is` (indices, or Boolean masks of the two populations).
"""
function indices(c::C, js::AbstractVector, is::AbstractVector) where {C<:AbstractConnection}
    @unpack colptr, I, W = c
    indices = Int[]
    js, is = _pre_ids(c, js), _post_ids(c, is)
    for j in js
        for s = colptr[j]:(colptr[j+1]-1)
            if I[s] ∈ is
                push!(indices, s)
            end
        end
    end
    return indices
end

"""
    set_plasticity!(synapse::AbstractConnection, bool::Bool)
    has_plasticity(synapse::AbstractConnection)

Switch / read the plasticity of a connection. For a sparse synapse with plasticity variables
(`SpikingSynapse`) `set_plasticity!` sets the `active` flag of both `LTPVars` and `STPVars`
(as `set_LTP!` and `set_STP!`), and `has_plasticity` returns whether a long-term or
short-term rule is present and active. For other connections the `active` field of
`param` is used if it exists; otherwise `set_plasticity!` is a no-op and `has_plasticity`
returns `false`.
"""
function set_plasticity!(synapse::AbstractConnection, bool::Bool)
    if hasfield(typeof(synapse), :LTPVars)
        synapse.LTPVars.active .= bool
        synapse.STPVars.active .= bool
    elseif hasfield(typeof(synapse.param), :active)
        synapse.param.active[1] = bool
    end
    return nothing
end
"""
    has_plasticity(synapse::AbstractConnection)

Whether the connection has an active plasticity rule (see `set_plasticity!`).
"""
function has_plasticity(synapse::AbstractConnection)
    if hasfield(typeof(synapse), :LTPVars)
        ltp = !(synapse.LTPParam isa NoLTP) && Bool(synapse.LTPVars.active[1])
        stp = !(synapse.STPParam isa NoSTP) && Bool(synapse.STPVars.active[1])
        return ltp || stp
    elseif hasfield(typeof(synapse.param), :active)
        return Bool(synapse.param.active[1])
    end
    return false
end
# """function dsparse


# function gamma_for_mean(μ::Float64, kmin::Int=1; γ_max::Float64=5.0)
#     # Define the function to find the root of
#     f(γ) = zeta(γ - 1, kmin) / zeta(γ, kmin) - μ

#     # Find γ in the range (2, γ_max] where the mean is finite
#     if μ == Inf
#         return 2.0  # Mean is infinite for γ ≤ 2
#     else
#         result = find_zero(f, 3.0001)
#         return result
#     end
# end

"""
    sparse_matrix(Npre, Npost; p | ρ, μ = 1, σ = 0, dist = :Normal, sign = nothing, rule = :Fixed, γ, kmin)

Random connectivity matrix of size `Npost x Npre` (rows: postsynaptic, columns:
presynaptic) as a `SparseMatrixCSC{FT,Int}` (keyword `FT = Float32`), built directly in CSC form in
O(nnz + Npre + Npost) time and memory.

Exactly one of `p` and `ρ` (connection probability / density, in [0, 1]) must be given.
Unknown keywords are ignored with a warning; `w` is not used (pass a matrix as `conn` instead).

# Connectivity rules (`rule`)
- `:Fixed` / `:FixedIn` (default): every postsynaptic neuron receives exactly
  `K = Npre - round(Int, (1 - ρ) * Npre)` inputs, sampled without replacement.
- `:FixedOut`: every presynaptic neuron projects to exactly
  `K = Npost - round(Int, (1 - ρ) * Npost)` targets, sampled without replacement.
- `:Bernoulli`: every pair is connected independently with probability `ρ`. Sampled by
  geometric skipping over the column-major index space (O(nnz) random draws).
- `:PowerLaw`: the out-degree of each presynaptic neuron is
  `round(Int, min(rand(Pareto(γ, kmin)), Npost - 1))`; targets sampled without replacement.

# Weights
One draw per connection from a two-parameter `Distributions` type `dist` or its `Symbol` (default `:Normal`), with Float32
parameters. Weights are in the units of the target variable (e.g. nS). All weights have the same sign:

- `:LogNormal`: `μ` and `σ` are the mean and the standard deviation of the logarithm of the weight. The median weight is `exp(μ)`, so an
  ordinary negative `μ` gives positive weights with a median below 1. Weights are positive; `sign = -1` makes them negative.
- Any other `dist`: draws from `dist(|μ|, σ)`; draws `<= 0` are not synapses and are removed, so with `σ > 0` the realised degrees can be
  lower than `K`. A negative `μ` makes all weights negative (with a warning), and so does `sign = -1` with a positive `μ`.

Autapses are not removed here; `SpikingSynapse` removes them when `pre == post`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
w = SNN.SNNModels.sparse_matrix(100, 40; p = 0.1, μ = 2.0, σ = 0.5, rule = :Bernoulli)
size(w)   # (40, 100): Npost x Npre
```

A generator that draws a dense matrix (another random stream, same statistics) is available as
`SNNModels.sparse_matrix_dense_legacy`.
"""
function sparse_matrix(
    Npre,
    Npost;
    w = nothing,
    dist = :Normal,
    μ = 1,
    σ = 0,
    sign = nothing,
    ρ = nothing,
    p = nothing,
    rule = :Fixed,
    γ = -1,
    kmin = -1,
    FT::Type{<:AbstractFloat} = Float32,
    kwargs...,
)
    isempty(kwargs) || @warn "sparse_matrix: unknown connectivity keyword(s) $(collect(keys(kwargs))) ignored"
    isnothing(w) || @warn "sparse_matrix: the keyword `w` is not used; pass a matrix as `conn` instead"
    @assert (isnothing(p) || isnothing(ρ)) && !(isnothing(p) && isnothing(ρ)) "Specify either p or ρ"
    ρ = isnothing(ρ) ? p : ρ
    @assert ρ >= 0 && ρ <= 1 "ρ must be in [0, 1]"
    _check_weights((μ, σ))
    @debug "Constructing sparse matrix with $rule rule, $dist distribution, μ=$μ, σ=$σ, ρ=$ρ"
    my_dist = dist isa Symbol ? getfield(Distributions, dist) : dist
    syn_sign, μ = _weight_sign(my_dist, μ, sign)
    Npre, Npost = Int(Npre), Int(Npost)

    # 1. Sparsity pattern (column pointers and sorted row indices).
    if rule == :FixedOut
        K = Npost - round(Int, (1 - ρ) * Npost)
        colptr, rowval = _fixed_out_pattern(Npost, Npre, j -> K)
    elseif rule == :FixedIn || rule == :Fixed
        K = Npre - round(Int, (1 - ρ) * Npre)
        colptr, rowval = _fixed_in_pattern(Npost, Npre, K)
    elseif rule == :Bernoulli
        colptr, rowval = _bernoulli_pattern(Npost, Npre, Float64(ρ))
    elseif rule == :PowerLaw
        if Npre > 0
            @assert γ > 0 "For PowerLaw connection rule, γ must be defined and positive"
            @assert kmin > 0 "For PowerLaw connection rule, kmin must be defined and positive"
        end
        # limited before the rounding: a heavy tail gives draws above the largest integer
        degrees = [round(Int, min(rand(Distributions.Pareto(γ, kmin)), Npost - 1)) for _ = 1:Npre]
        colptr, rowval = _fixed_out_pattern(Npost, Npre, j -> degrees[j])
    else
        throw(ArgumentError("Unknown connection mode: $rule; use :Fixed or :Bernoulli"))
    end

    # 2. One Float32 weight per connection; non-positive draws are not synapses.
    nzval = Vector{FT}(undef, length(rowval))
    rand!(my_dist(FT(μ), FT(σ)), nzval)
    w = SparseMatrixCSC{FT,Int}(Npost, Npre, colptr, rowval, nzval)
    _filter_csc!(w, (i, j, v) -> v > 0)
    syn_sign == -1 && (nonzeros(w) .*= -1)
    return w
end

# Sign of all weights, and the first parameter of the distribution of their absolute value. The parameter `μ` of a log-normal distribution is
# the mean of the logarithm and says nothing about the sign; for the other distributions the sign is that of `μ`.
_sign_from_mean(dist) = true
_sign_from_mean(::Type{<:Distributions.LogNormal}) = false

function _weight_sign(dist, μ, sign)
    negative_mean = _sign_from_mean(dist) && μ < 0 && !(μ ≈ 0)
    if sign === nothing
        negative_mean && @warn "You are using negative synaptic weights "
        return negative_mean ? (-1, abs(μ)) : (1, μ)
    end
    sign in (-1, 1) || throw(ArgumentError("the `sign` of the weights must be 1 or -1, got $sign"))
    negative_mean && throw(ArgumentError("the sign of the weights is given twice: μ = $μ and sign = $sign"))
    return Int(sign), μ
end

# Bernoulli(p) pattern by geometric skipping. Entries are visited in column-major order of
# the flattened index space 1:Npost*Npre; the gap to the next connected entry is the
# number of failures before a success, Geometric(p) = floor(log(U) / log(1 - p)) with
# U ~ Uniform(0, 1]. Cost O(nnz), rows come out sorted within each column.
function _bernoulli_pattern(Npost::Int, Npre::Int, p::Float64)
    L = Npost * Npre
    colptr = zeros(Int, Npre + 1)
    rowval = Int[]
    (p <= 0 || L == 0) && (colptr .= 1; return colptr, rowval)
    sizehint!(rowval, ceil(Int, L * p + 5 * sqrt(L * p) + 16))
    logq = log1p(-p)                   # -Inf for p == 1: every gap is 0
    pos = 0                            # last connected linear index (0 = none yet)
    @inbounds while true
        gap = floor(log(1.0 - rand()) / logq)
        gap >= L - pos && break        # compared in Float64: no Int overflow on huge gaps
        pos += Int(gap) + 1
        col = (pos - 1) ÷ Npost + 1
        push!(rowval, pos - (col - 1) * Npost)
        colptr[col+1] += 1             # column counts, turned into pointers below
    end
    colptr[1] = 1
    cumsum!(colptr, colptr)
    return colptr, rowval
end

# Fixed in-degree K: each postsynaptic row i draws K distinct presynaptic columns. The
# (row, column) pairs are scattered into CSC by a counting sort on the column; rows are
# visited in increasing order, so they come out sorted within each column.
function _fixed_in_pattern(Npost::Int, Npre::Int, K::Int)
    K = clamp(K, 0, Npre)
    cols = Vector{Int}(undef, Npost * K)
    perm = collect(1:Npre)
    for i = 1:Npost
        _sample_distinct!(view(cols, ((i-1)*K+1):(i*K)), perm)
    end
    colptr = zeros(Int, Npre + 1)
    @inbounds for j in cols
        colptr[j+1] += 1
    end
    colptr[1] = 1
    cumsum!(colptr, colptr)
    next = colptr[1:Npre]              # write cursor per column
    rowval = Vector{Int}(undef, length(cols))
    @inbounds for i = 1:Npost, s = ((i-1)*K+1):(i*K)
        j = cols[s]
        rowval[next[j]] = i
        next[j] += 1
    end
    return colptr, rowval
end

# Fixed out-degree degree(j) per presynaptic column j: distinct rows sampled without
# replacement, sorted, written column by column.
function _fixed_out_pattern(Npost::Int, Npre::Int, degree::F) where {F}
    colptr = Vector{Int}(undef, Npre + 1)
    colptr[1] = 1
    for j = 1:Npre
        colptr[j+1] = colptr[j] + clamp(degree(j), 0, Npost)
    end
    rowval = Vector{Int}(undef, colptr[end] - 1)
    perm = collect(1:Npost)
    for j = 1:Npre
        r = view(rowval, colptr[j]:(colptr[j+1]-1))
        _sample_distinct!(r, perm)
        sort!(r)
    end
    return colptr, rowval
end

# Fill `out` with length(out) distinct elements of `perm`, uniformly at random, by a
# partial Fisher-Yates shuffle: O(length(out)) work, no allocation. `perm` is any
# permutation of the population and stays one, so it is reused across calls.
function _sample_distinct!(out::AbstractVector{Int}, perm::Vector{Int})
    n = length(perm)
    @inbounds for t in eachindex(out)
        k = t - first(eachindex(out)) + 1
        r = rand(k:n)
        perm[k], perm[r] = perm[r], perm[k]
        out[t] = perm[k]
    end
    return out
end

# Keep only the stored entries (i, j, v) of a CSC matrix for which keep(i, j, v) is true,
# compacting in place (structural removal: no explicit zeros are left, nothing densified).
function _filter_csc!(A::SparseMatrixCSC, keep::F) where {F}
    colptr, rowval, nzval = A.colptr, A.rowval, A.nzval
    k = 1
    @inbounds for j = 1:size(A, 2)
        start, stop = colptr[j], colptr[j+1] - 1   # read before colptr[j] is overwritten
        colptr[j] = k
        for s = start:stop
            if keep(rowval[s], j, nzval[s])
                rowval[k] = rowval[s]
                nzval[k] = nzval[s]
                k += 1
            end
        end
    end
    colptr[end] = k
    resize!(rowval, k - 1)
    resize!(nzval, k - 1)
    return A
end

"""
    remove_autapses!(w::SparseMatrixCSC)

Structurally remove the diagonal (self-connections) of a square connectivity matrix,
without densifying it.
"""
remove_autapses!(w::SparseMatrixCSC) = _filter_csc!(w, (i, j, v) -> i != j)

# Previous generator: draws a dense Npost x Npre Float64 matrix and zeroes entries.
# O(Npre * Npost) memory and time (80 GB at 1e5 neurons). Not exported; kept only so
# that the tests can compare the statistics of `sparse_matrix` against it.
function sparse_matrix_dense_legacy(
    Npre,
    Npost;
    w = nothing,
    dist = :Normal,
    μ = 1,
    σ = 0,
    sign = nothing,
    ρ = nothing,
    p = nothing,
    rule = :Fixed,
    γ = -1,
    kmin = -1,
    FT::Type{<:AbstractFloat} = Float32,
    kwargs...,
)
    isempty(kwargs) || @warn "sparse_matrix: unknown connectivity keyword(s) $(collect(keys(kwargs))) ignored"
    isnothing(w) || @warn "sparse_matrix: the keyword `w` is not used; pass a matrix as `conn` instead"
    @assert (isnothing(p) || isnothing(ρ)) && !(isnothing(p) && isnothing(ρ)) "Specify either p or ρ"
    ρ = isnothing(ρ) ? p : ρ
    @assert ρ >= 0 && ρ <= 1 "ρ must be in [0, 1]"
    @debug "Constructing sparse matrix with $rule rule, $dist distribution, μ=$μ, σ=$σ, ρ=$ρ"
    my_dist = dist isa Symbol ? getfield(Distributions, dist) : dist
    syn_sign, μ = _weight_sign(my_dist, μ, sign)

    w = rand(my_dist(μ, σ), Npost, Npre) # Construct a random dense matrix with dimensions post.N x pre.N
    if rule == :FixedOut
        # Set to zero a fraction (1-ρ)*Npost of the weights in each column
        for pre = 1:Npre
            targets =
                ρ > 0 ? sample(1:Npost, round(Int, (1-ρ)*Npost); replace = false) : 1:Npost
            w[targets, pre] .= 0
        end
    elseif rule == :FixedIn || rule == :Fixed
        for post = 1:Npost
            pres = ρ > 0 ? sample(1:Npre, round(Int, (1-ρ)*Npre); replace = false) : 1:Npre
            w[post, pres] .= 0
        end
    elseif rule == :Bernoulli
        # Set to zero each weight with probability (1-ρ)
        w[[n for n in eachindex(w[:]) if rand() < 1-ρ]] .= 0
    elseif rule == :PowerLaw
        for pre = 1:Npre
            @assert γ > 0 "For PowerLaw connection rule, γ must be defined and positive"
            @assert kmin > 0 "For PowerLaw connection rule, kmin must be defined and positive"
            n = round(Int, min(rand(Distributions.Pareto(γ, kmin)), Npost - 1))
            targets = sample(1:Npost, Npost-n; replace = false)
            w[targets, pre] .= 0
        end
        # do nothing
    else
        throw(ArgumentError("Unknown connection mode: $rule; use :Fixed or :Bernoulli"))
    end
    w[w .<= 0] .= 0 # no negative weights
    w = sparse(w)
    @assert size(w) == (Npost, Npre) "The size of the synaptic weight is not correct: $(size(w)) != ($Npost, $Npre)"
    # Synaptic data are always Float32. The random draw above is left in the
    # element type implied by (μ, σ) so that seeded networks are bit-identical to
    # earlier versions; the conversion happens here, at the constructor boundary.
    return _float32_sparse(w .* syn_sign)
end

# Convert any sparse/dense connectivity matrix to SparseMatrixCSC{Float32}.
_float32_sparse(w) = _float_sparse(w, Float32)
_float_sparse(w::SparseMatrixCSC, ::Type{FT}) where {FT} = SparseMatrixCSC{FT,Int}(_check_weights(w))
_float_sparse(w::AbstractMatrix, ::Type{FT}) where {FT} = SparseMatrixCSC{FT,Int}(sparse(FT.(_check_weights(w))))

# one NaN weight makes the potential of its target NaN at the first spike, and then that of the whole network
_check_weights(w::SparseMatrixCSC) = (_check_weights(nonzeros(w)); w)
function _check_weights(w)
    any(isnan, w) && throw(ArgumentError("a synaptic weight is NaN"))
    return w
end


"""
    sparse_matrix(Npre, Npost, conn::NamedTuple, FT = Float32)
    sparse_matrix(Npre, Npost, conn::AbstractMatrix, FT = Float32)

Connectivity of a connection constructor: a `NamedTuple` is splatted into the keyword form
of `sparse_matrix`; a matrix (dense or sparse, any element type, size `Npost x Npre`,
asserted) is converted to `SparseMatrixCSC{FT,Int}` as is (stored zeros of a sparse
input are kept, explicit zeros of a dense input are dropped).
"""
sparse_matrix(Npre, Npost, conn::NamedTuple, ::Type{FT} = Float32) where {FT<:AbstractFloat} = sparse_matrix(Npre, Npost; conn..., FT)

function sparse_matrix(Npre, Npost, conn::AbstractMatrix, ::Type{FT} = Float32) where {FT<:AbstractFloat}
    w = conn
    @assert size(w) == (Npost, Npre) "The size of the synaptic weight is not correct: $(size(w)) != ($Npost, $Npre)"
    return _float_sparse(w, FT)
end


"""
    update_sparse_matrix!(c::AbstractConnection, W::SparseMatrixCSC)
    update_sparse_matrix!(c::AbstractConnection)

Rebuild the double sparse storage of `c` (`rowptr`, `colptr`, `I`, `J`, `index`, `W`). The
first form replaces it with the matrix `W` (same size, asserted; the number of synapses may
change). The second form rebuilds it from the current `c.I`, presynaptic indices, `c.W` (used after
`synaptic_turnover!` has changed postsynaptic indices), keeping the size of the matrix
(`length(c.rowptr) - 1` postsynaptic, `length(c.colptr) - 1` presynaptic neurons).

The per-synapse arrays are resized and reordered with the synapses: the short-term efficacy
`ρ` and, for delayed synapses, the delays `param.delaytime`. In the first form a synapse
`(i, j)` that already existed keeps its values and a new synapse gets `ρ = 1` and the mean
delay (0 if there was no synapse; the common delay of a synapse that has one is kept, even without connections);
in the second form every stored synapse keeps its values (its CSC position may change).
The plasticity variables are per neuron and are not affected, except the presynaptic traces of a synapse with a long-term rule and one delay per pair, which
are per synapse and move with it (0 for a new synapse). Spikes in flight arrive through the new connectivity, except those of a synapse with one delay per pair,
no rule and constant weights (see `SpikingSynapseDelayParameter`), which arrive where and as they were sent.
If the time step changes while spikes are in flight, before or after the rewiring, they
follow the rule for a new `dt` of the same docstring. For a `SpikingSynapse`, an efficacy `ρ` that is not stored stays not stored, `J`/`index` are rebuilt only if they were present or a
rule needs them. A synapse with one delay per pair keeps one per pair, even if all of them are now equal.

An `ArgumentError` is thrown for a connection whose synapses are fixed at construction (the rate connections, the FORCE-type connections
and the multi-receptor `SpikingSynapse`) and if a weight is `NaN`.
"""
function update_sparse_matrix!(c::S, W::SparseMatrixCSC) where {S<:AbstractConnection}
    _check_rewirable(c)
    _check_traces_can_move(c)
    _check_weights(W)
    sync_weights!(c)   # per-synapse deferred state (vSTDPParameter snapshots) is not reordered: materialise it first
    old_I, old_J = copy(c.I), (has_transpose(c) ? copy(c.J) : _presyn_index(c))
    colptr, I, V = _csc_int32(W)
    rowptr = _rowptr_int32(I, size(W, 1))
    J = _column_index(colptr)
    @assert length(rowptr) == length(c.rowptr) "Rowptr length mismatch"
    @assert length(colptr) == length(c.colptr) "Colptr length mismatch"

    # position of every new synapse in the old storage (0 = new synapse)
    old_pos = Dict{Tuple{Int,Int},Int}()
    for s in eachindex(old_I)
        old_pos[(Int(old_I[s]), Int(old_J[s]))] = s
    end
    perm = [get(old_pos, (Int(I[s]), Int(J[s])), 0) for s in eachindex(I)]

    _set_sparse_storage!(c, rowptr, colptr, I, J, V)
    _remap_synapse_state!(c, perm, length(old_I))
    return nothing
end

function update_sparse_matrix!(c::S) where {S<:AbstractConnection}
    _check_rewirable(c)
    _check_traces_can_move(c)
    sync_weights!(c)
    _columns_unchanged(c) && return _sort_columns!(c)
    Npost, Npre = length(c.rowptr) - 1, length(c.colptr) - 1
    # CSC order: by presynaptic neuron, then postsynaptic neuron
    old_J = _presyn_index(c)
    perm = sortperm(collect(zip(old_J, c.I)))
    A = sparse(c.I[perm], old_J[perm], c.W[perm], Npost, Npre)
    @assert nnz(A) == length(c.W) "duplicate synapses after rewiring"
    colptr, I, V = _csc_int32(A)
    _set_sparse_storage!(c, _rowptr_int32(I, Npost), colptr, I, _column_index(colptr), V)
    _remap_synapse_state!(c, perm)
    return nothing
end

# Whether every synapse is still in the column of its presynaptic neuron. Without stored `J` the columns define the presynaptic neuron.
_columns_unchanged(c) = !has_transpose(c) || _is_column_index(c.J, c.colptr)
function _is_column_index(J, colptr)
    @inbounds for j in 1:(length(colptr)-1), s in colptr[j]:(colptr[j+1]-1)
        J[s] == j || return false
    end
    return true
end

"""
    _sort_columns!(c)

`update_sparse_matrix!(c)` for synapses that have changed postsynaptic neuron only: the columns keep their bounds and are sorted one by one,
in place. The temporary memory is that of the longest column.
"""
function _sort_columns!(c)
    colptr, I = c.colptr, c.I
    longest = maximum(j -> Int(colptr[j+1] - colptr[j]), 1:(length(colptr)-1); init = 0)
    order, entries = Vector{Int}(undef, longest), similar(I, longest)
    values = similar(c.W, longest)

    # per-synapse arrays that move with the synapses (see `_remap_synapse_state!`)
    delays = hasfield(typeof(c), :param) && hasfield(typeof(c.param), :delaytime) ? c.param.delaytime : nothing
    ρ = hasfield(typeof(c), :ρ) ? c.ρ : nothing
    traces = _traces_per_synapse(c)
    trace_values = map(x -> similar(x, longest), traces)       # in the precision of each trace, which may be higher than that of `W`
    for j in 1:(length(colptr)-1)
        rows = Int(colptr[j]):(Int(colptr[j+1])-1)
        _is_sorted_column(I, rows) && continue
        perm = _column_order!(order, I, rows)
        _permute_column!(I, rows, perm, entries)
        _permute_column!(c.W, rows, perm, values)
        _permute_column!(ρ, rows, perm, values)
        _permute_column!(delays, rows, perm, values)
        foreach((x, scratch) -> _permute_column!(x, rows, perm, scratch), traces, trace_values)
        @assert _is_sorted_column(I, rows) "duplicate synapses after rewiring"
    end

    _rebuild_row_tables!(c)
    if delays !== nothing
        _forget_delay_steps!(c.param)         # they and the ring buffer are rebuilt at the next forward!
        invalidate_arrivals!(c)
    end
    return nothing
end

# Tables that follow from `c.colptr` and `c.I`, in place: `rowptr`, `J` and `index` (if `c` has them or a rule needs them), and the chunks.
function _rebuild_row_tables!(c)
    (; colptr, I) = c
    _count_rows!(c.rowptr, I)
    if has_transpose(c) || needs_transpose(c)
        n = length(I)
        _column_index!(resize!(c.J, n), colptr)
        _transpose_index!(resize!(c.index, n), colptr, I, c.rowptr)
    end
    hasfield(typeof(c), :chunkptr) && invalidate_chunk_ptr!(c.chunkptr)
    return nothing
end

# strictly increasing: sorted and without a repeated synapse
_is_sorted_column(I, rows) = @inbounds all(s -> I[s-1] < I[s], (first(rows)+1):last(rows))

# Offsets of the entries of the column `rows` in ascending order of `I`.
function _column_order!(order::Vector{Int}, I, rows)
    perm = view(order, 1:length(rows))
    perm .= 1:length(rows)
    offset = first(rows) - 1
    return sort!(perm; by = k -> @inbounds(I[offset+k]), alg = QuickSort)
end

_permute_column!(::Nothing, rows, perm, scratch) = nothing
function _permute_column!(x::AbstractVector, rows, perm, scratch)
    length(x) >= last(rows) && length(x) > 1 || return nothing      # not stored, or one value for all synapses
    offset = first(rows) - 1
    @inbounds for k in eachindex(perm)
        scratch[k] = x[offset+perm[k]]
    end
    @inbounds for k in eachindex(perm)
        x[offset+k] = scratch[k]
    end
    return nothing
end

# Write a rebuilt storage into `c` (same arrays, resized). The transposed `J`/`index` are rebuilt if `c` had them or a rule
# of `c` needs them, else left empty (SpikingSynapse; other connections always have them).
function _set_sparse_storage!(c, rowptr, colptr, I, J, V)
    n = length(I)
    keepT = has_transpose(c) || needs_transpose(c)
    resize!(c.I, n)
    resize!(c.W, n)
    @inbounds @simd for i in eachindex(I)
        c.I[i] = I[i]
        c.W[i] = V[i]
    end
    if keepT
        resize!(c.J, n)
        @inbounds @simd for i in eachindex(J)
            c.J[i] = J[i]
        end
        _transpose_index!(resize!(c.index, n), colptr, I, rowptr)
    else   # new empty vectors: `resize!` would keep the memory
        c.J = similar(c.J, 0)
        c.index = similar(c.index, 0)
    end
    c.colptr = colptr
    c.rowptr = rowptr
    return c
end

_stores_efficacy(c) = true
_stores_efficacy(c::SpikingSynapse) = !(c.STPParam isa NoSTP)

# Reorder / resize the per-synapse arrays of `c` after a rebuild of its sparse storage:
# `perm[s]` is the old position of the synapse now stored at `s` (0 for a new synapse); `nold` synapses before.
function _remap_synapse_state!(c, perm::AbstractVector{<:Integer}, nold::Integer = length(perm))
    hasfield(typeof(c), :chunkptr) && invalidate_chunk_ptr!(c.chunkptr)   # the sub-row pointers of the threaded forward!/plasticity
    # ρ is reordered only if stored (a SpikingSynapse without short-term rule keeps it empty); a short-term rule always has it
    if hasfield(typeof(c), :ρ) && (length(c.ρ) > 0 || _stores_efficacy(c))
        old = copy(c.ρ)
        resize!(c.ρ, length(perm))
        for s in eachindex(perm)
            c.ρ[s] = perm[s] > 0 ? old[perm[s]] : 1.0f0
        end
    end
    if hasfield(typeof(c), :param) && hasfield(typeof(c.param), :delaytime)
        _remap_delays!(c.param, perm, nold)
        _forget_delay_steps!(c.param)   # they and the ring buffer are rebuilt at the next forward!
        invalidate_arrivals!(c)
    end
    for x in _used_traces_per_synapse(c)
        old = copy(x)
        resize!(x, length(perm))
        for s in eachindex(perm)
            x[s] = perm[s] > 0 ? old[perm[s]] : zero(eltype(x))
        end
    end
    hasfield(typeof(c), :LTPVars) && _fit_deferred_state!(c.LTPVars, length(perm))
    return c
end

# Delays after a rewiring; a new synapse gets the common delay or, with one delay per pair, the mean of the `nold` old ones (0 if there were none).
# One value for all synapses stays one value, also when no synapse is left, and one per pair stays one per pair, also when all are equal: the state of the synapse
# (traces, short-term state, spikes in flight) is not the same in the two cases, see `_has_pair_delays`.
function _remap_delays!(param, perm, nold)
    _has_pair_delays(param) || return nothing
    delays, old = param.delaytime, param.delaytime[1:nold]
    # their increments in flight still arrive
    any(!iszero, param.buffer) && _remember_removed_delays!(param, old[setdiff(1:nold, perm)])
    new_delay = isempty(old) ? 0.0f0 : allequal(old) ? old[1] : Float32(sum(old) / length(old))
    resize!(delays, length(perm))
    for s in eachindex(perm)
        delays[s] = perm[s] > 0 ? old[perm[s]] : new_delay
    end
    _mark_pair_delays!(delays)
    return nothing
end

# A single value would be read as common to all synapses: the delay of a single synapse is stored twice, the second entry belongs to no synapse.
_mark_pair_delays!(delays) = (length(delays) == 1 && push!(delays, delays[1]); delays)


"""
    dsparse(A::SparseMatrixCSC) -> (rowptr, colptr, I, J, index, V)

Double sparse representation of the `N_post x N_pre` matrix `A`, used by all sparse
connections:
- `colptr`, `I` (row indices = postsynaptic neurons), `V` (values): the CSC arrays of `A`,
  ordered by presynaptic neuron;
- `J`: the column (presynaptic neuron) of every stored entry;
- `rowptr`: column pointers of `sparse(A')`, i.e. row pointers of `A`;
- `index`: map from row-major position to CSC position, so that
  `V[index[rowptr[i]:(rowptr[i+1]-1)]]` are the entries of row `i`.

The returned arrays alias the internal arrays of `A` (`colptr`, `I`, `V`).
"""
function dsparse(A)
    # them in a special data structure leads to savings in space and execution time, compared to dense arrays.
    At = sparse(A') # Transposes the input sparse matrix A and stores it as At.
    colptr = A.colptr # Retrieves the column pointer array from matrix A
    rowptr = At.colptr # Retrieves the column pointer array from the transposed matrix At
    I = rowvals(A) # Retrieves the row indices of non-zero elements from matrix A
    V = nonzeros(A) # Retrieves the values of non-zero elements from matrix A
    J = zero(I) # Initializes an array J of the same size as I filled with zeros.
    index = zeros(Int, size(I)) # Initializes an array index of the same size as I filled with zeros.


    for j = 1:(length(colptr)-1) # Starts a loop iterating through the columns of the matrix.
        J[colptr[j]:(colptr[j+1]-1)] .= j # Assigns column indices to J for each element in the column range.
    end
    coldown = zeros(eltype(index), length(colptr) - 1) # Initializes an array coldown with a specific type and size.
    for i = 1:(length(rowptr)-1) # Iterates through the rows of the transposed matrix At.
        for st = rowptr[i]:(rowptr[i+1]-1) # Iterates through the range of elements in the current row.
            j = At.rowval[st] # Retrieves the column index from the transposed matrix At.
            index[st] = colptr[j] + coldown[j] # Computes an index for the index array.
            coldown[j] += 1 # Updates coldown for indexing.
        end
    end
    # Test.@test At.nzval == A.nzval[index]
    rowptr, colptr, I, J, index, V # Returns the modified rowptr, colptr, I, J, index, and V arrays.
end

# Int32 storage of a SpikingSynapse without the temporaries of `dsparse`: (colptr, I, W = nonzeros(w)) (`W` aliases `w`).
function _csc_int32(w::SparseMatrixCSC)
    _check_int32_count(size(w, 1), "number of postsynaptic neurons")
    _check_int32_count(SparseArrays.nnz(w), "number of synapses of one connection")
    return Vector{Int32}(w.colptr), Vector{Int32}(rowvals(w)), nonzeros(w)
end

# row pointers (`rowptr` of `dsparse`) of an `Npost x Npre` matrix with row indices `I`: one counting pass
function _rowptr_int32(I::AbstractVector{<:Integer}, Npost::Integer)
    return _count_rows!(Vector{Int32}(undef, Npost + 1), I)
end
function _count_rows!(rowptr::AbstractVector{T}, I) where {T<:Integer}
    fill!(rowptr, zero(T))
    @inbounds for i in I
        rowptr[i+1] += one(T)
    end
    rowptr[1] = one(T)
    return cumsum!(rowptr, rowptr)
end

# presynaptic index (`J` of `dsparse`) of every stored synapse, from the column pointers
function _column_index!(J::AbstractVector{<:Integer}, colptr::AbstractVector{<:Integer})
    @inbounds for j = 1:(length(colptr)-1)
        for s = colptr[j]:(colptr[j+1]-1)
            J[s] = j
        end
    end
    return J
end
_column_index(colptr::AbstractVector{<:Integer}) = _column_index!(Vector{Int32}(undef, colptr[end] - 1), colptr)

# map from row-major position to CSC position (`index` of `dsparse`): the columns are visited in order, so the entries of
# row `i` get the slots `rowptr[i]:(rowptr[i+1]-1)` by increasing presynaptic index, as in `sparse(A')`
function _transpose_index!(index::AbstractVector{<:Integer}, colptr, I, rowptr)
    next = rowptr[1:(end-1)]
    @inbounds for j = 1:(length(colptr)-1)
        for s = colptr[j]:(colptr[j+1]-1)
            i = I[s]
            index[next[i]] = s
            next[i] += 1
        end
    end
    return index
end

"""
    ensure_transpose!(c::AbstractConnection)
    has_transpose(c::AbstractConnection)

Build the transposed index arrays `c.J`, `c.index` if missing (only a `SpikingSynapse` can lack them, see its
docstring) and return `c`; `has_transpose` tells whether they are present. Call it before reading them in user code.
"""
ensure_transpose!(c::AbstractConnection) = c
has_transpose(c::AbstractConnection) = true

# presynaptic index of every synapse without building it in `c` (a temporary for a SpikingSynapse without transpose)
_presyn_index(c) = has_transpose(c) ? c.J : _column_index(c.colptr)
_presyn_index(c::_FixedConnection) = _column_index(c.colptr)

export dsparse,
    matrix,
    matrix_record,
    extract_items,
    sparse_matrix,
    indices,
    update_weights!,
    presynaptic,
    postsynaptic,
    connect!,
    set_plasticity!,
    has_plasticity,
    update_sparse_matrix!,
    presynaptic_idxs,
    postsynaptic_idxs,
    synaptic_turnover!
