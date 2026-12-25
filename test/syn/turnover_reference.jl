#=
The structural rewiring (`synaptic_turnover!`, `update_sparse_matrix!(c)`) against a direct implementation of its definition.

Purpose   the package keeps no set of candidates per neuron and sorts the columns in place; the reference below builds the candidates as
          sets, and the whole matrix again. Both must make the same random draws and give the same synapses.
Inputs    random networks: sizes, densities, sampling weights of the user, delays, stored efficacies.
Outputs   tests: equality of every array and of the random stream after an event; bounded memory of an event.
=#
using Test, Random
using SNNModels
@load_units
const _TR = SNNModels

# ---- reference ------------------------------------------------------------------------------------------------------------------

# One set of candidate targets per presynaptic neuron, weighted before any draw.
function reference_turnover!(C; p_rewire, p_new, μ, p_values)
    all_post = Set(1:length(C.fireI))
    contacted = _TR.postsynaptic(C)
    candidates = map(eachindex(contacted)) do pre
        free = collect(setdiff(all_post, contacted[pre]))
        (free, _TR.Weights([p_new(post, pre) for post in free]))
    end

    synapses, targets = Int[], Int[]
    for pre in eachindex(contacted)
        selected = [s for s in _TR.postsynaptic_idxs(C, pre) if !(p_values[s] > p_rewire)]
        free, weights = candidates[pre]
        n = min(length(selected), count(>(0), weights))
        n == 0 && continue
        # not enough free targets: the synapses with the lowest values move, in their order
        n < length(selected) && (selected = sort(selected; by = s -> p_values[s])[1:n])
        append!(synapses, selected)
        append!(targets, _TR.sample(free, weights, n; replace = false))
    end

    weight_distribution = _TR.truncated(_TR.Normal(μ, sqrt(μ)), 0, Inf)
    for (s, post) in zip(synapses, targets)
        C.I[s] = post
        C.W[s] = rand(weight_distribution)
        length(C.ρ) == length(C.W) && (C.ρ[s] = 1.0f0)
    end
    return reference_rebuild!(C)
end

# The whole matrix is sorted and built again from (row, column, value).
function reference_rebuild!(C)
    Npost, Npre = length(C.rowptr) - 1, length(C.colptr) - 1
    J = _TR._column_index(C.colptr)
    perm = sortperm(collect(zip(J, C.I)))
    A = _TR.sparse(C.I[perm], J[perm], C.W[perm], Npost, Npre)
    @assert _TR.nnz(A) == length(C.W)
    colptr, I, W = _TR._csc_int32(A)
    _TR._set_sparse_storage!(C, _TR._rowptr_int32(I, Npost), colptr, I, _TR._column_index(colptr), W)
    _TR._remap_synapse_state!(C, perm)
    return C
end

# ---- networks -------------------------------------------------------------------------------------------------------------------

# Synapse of random density; `delay`: `:none`, `:common`, or `:het` (few values, so that a rewiring may leave a single one).
function random_synapse(rng; Npre, Npost, density, delay, stored, FT = Float32)
    Random.seed!(rand(rng, 1:10^6))
    pre, post = IF(; N = Npre, VFT = Vector{FT}), IF(; N = Npost, VFT = Vector{FT})
    conn = FT.(rand(rng, Npost, Npre) .* (rand(rng, Npost, Npre) .< density))
    delay_dist = delay === :none ? nothing : _TR.Distributions.Dirac(1.0)
    c = SpikingSynapse(pre, post, :ge; conn, delay_dist)
    delay === :het && (c.param.delaytime = FT.(rand(rng, 1:2, length(c.W))))
    stored && (_TR.materialize_efficacy!(c) .= rand(rng, FT, length(c.W)))
    return c
end

arrays(c) = (; c.I, c.colptr, c.rowptr, c.J, c.index, c.W, c.ρ,
             delaytime = c.param isa _TR.SpikingSynapseDelayParameter ? c.param.delaytime : nothing)

# Names of the arrays that differ after the same event in the package and in the reference, and whether the streams differ.
function event_differences(c; p_rewire, p_new, μ = 1.0, seed = 1)
    ours, reference = deepcopy(c), deepcopy(c)
    p_values = rand(Xoshiro(seed), Float32, length(c.W))
    Random.seed!(seed)
    synaptic_turnover!(ours; p_rewire, p_new, μ, p_values = copy(p_values))
    after = copy(Random.default_rng())
    Random.seed!(seed)
    reference_turnover!(reference; p_rewire, p_new, μ, p_values)
    out = [name for name in keys(arrays(c)) if arrays(ours)[name] != arrays(reference)[name]]
    after == copy(Random.default_rng()) || push!(out, :stream)
    return out, ours
end

# ---- tests ----------------------------------------------------------------------------------------------------------------------

@testset "an event equals the reference" begin
    table32 = rand(Xoshiro(1), Float32, 200, 200)
    sampling = (
        "uniform" => (post, pre) -> 1.0,
        "Float32 table" => (post, pre) -> table32[post, pre],
        "few targets" => (post, pre) -> table32[post, pre] * (post % 7 == 0),
        "values of several types" => (post, pre) -> isodd(post) ? 1 : table32[post, pre],
        "no target" => (post, pre) -> 0.0,
    )
    rng = Xoshiro(2)
    moved = 0
    for (name, p_new) in sampling, trial in 1:60
        Npre, Npost = rand(rng, 1:90), rand(rng, [1:90; 150; 200])
        density = rand(rng, (0.0, 0.02, 0.1, 0.5, 0.95, 1.0))
        c = random_synapse(rng; Npre, Npost, density, delay = rand(rng, (:none, :common, :het)), stored = rand(rng, Bool),
                           FT = rand(rng, (Float32, Float64)))
        rand(rng, Bool) && _TR.ensure_transpose!(c)
        out, ours = event_differences(c; p_rewire = rand(rng, (0.0, 0.1, 0.5, 1.0)), p_new, seed = trial)
        @test (name, trial, out) == (name, trial, Symbol[])
        moved += ours.I != c.I
    end
    @test moved > 100
end

@testset "one synapse per neuron, several events" begin
    c = SpikingSynapse(IF(N = 50), IF(N = 50), :ge; conn = _TR.sparse(1:50, reverse(1:50), ones(Float32, 50), 50, 50),
                       delay_dist = _TR.Distributions.Dirac(1.0))
    c.param.delaytime = Float32.(1:50)
    for event in 1:20
        out, c = event_differences(c; p_rewire = 0.3, p_new = (post, pre) -> 1.0, seed = event)
        @test isempty(out)
        @test length(c.W) == 50 && all(==(1), diff(c.colptr))
    end
end

@testset "a connection whose presynaptic index has changed is rebuilt as a whole" begin
    build() = (Random.seed!(4); c = SpikingSynapse(IF(N = 30), IF(N = 40), :ge; conn = (p = 0.2, μ = 1.0)); _TR.ensure_transpose!(c); c)
    a, b = build(), build()
    for c in (a, b)
        c.J .= reverse(c.J)                    # the synapses are no longer in the column of their neuron
        c.I .= reverse(c.I)
    end
    _TR.update_sparse_matrix!(a)
    @test _TR.matrix(a) == _TR.sparse(b.I, b.J, b.W, 40, 30)
end

@testset "memory of an event" begin
    # proportional to the neurons and to the synapses that move, not to all the synapses nor to pairs of neurons
    event(c, p_values) = @allocated synaptic_turnover!(c; p_rewire = 0.1, p_values)
    for N in (300, 1200)
        c = SpikingSynapse(IF(; N), IF(; N), :ge; conn = (p = 0.1, μ = 1.0))
        p_values = rand(Float32, length(c.W))
        event(c, p_values)
        n_moved = count(<=(0.1), p_values)
        bytes = event(c, p_values)
        @test bytes < 500 * N + 40 * n_moved
    end
end
