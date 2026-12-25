#=
Structural turnover: which synapses move, how many, and where
=============================================================

Purpose: an event of `ActivityDependentTurnover` moves `round(fraction * number of synapses)` synapses, those with the lowest co-activity;
synapses with the same co-activity are chosen at random. No event creates an autapse in a synapse built without them.

Inputs: random connections with given activity traces.
Outputs: test results.
=#
using SNNModels
using Test
using Random
using Statistics
using LinearAlgebra
using Distributions: Normal, pdf, cdf
@load_units

# one event on `syn` with the traces `pre`, `post`; returns the moved synapses and the co-activity of all synapses before the event
function one_event(syn, fraction, pre, post; μ = 1.0f0)
    rule = MetaPlasticity(ActivityDependentTurnover(; τ = 1.0f0, fraction, μ, τpre = 1.0f6, τpost = 1.0f6), syn)
    rule.pre .= pre
    rule.post .= post
    before = matrix(syn) .!= 0
    activity = [pre[j] * post[i] for i in eachindex(post), j in eachindex(pre)]
    T = Time()
    foreach(_ -> SNNModels.update_time!(T, 0.125f0), 1:8)       # τ = 1 ms is 8 steps
    SNNModels.plasticity!(rule, rule.param, 0.125f0, T)
    after = matrix(syn) .!= 0
    return before .& .!after, before, after, activity
end

connection(N = 100; p = 0.2) = SpikingSynapse(IF(; N), IF(; N), :ge; conn = (; p, μ = 1.0))

@testset "Number of moved synapses: fraction = $fraction" for fraction in (0.0, 0.001, 0.1, 0.33, 0.5)
    Random.seed!(1)
    for silent in (0, 50, 100)                                    # all co-activities different, half of the neurons silent, all silent
        syn = connection()
        pre, post = rand(Float32, 100) .+ 0.1f0, rand(Float32, 100) .+ 0.1f0
        pre[1:silent] .= 0
        post[1:silent] .= 0
        expected = round(Int, fraction * length(syn.W))
        moved, before, after, activity = one_event(syn, fraction, pre, post)
        @test sum(moved) == expected
        @test sum(before) == sum(after)
        @test sum(before, dims = 1) == sum(after, dims = 1)       # a synapse keeps its presynaptic neuron
        # no synapse that stays has a lower co-activity than one that moved
        expected > 0 && @test maximum(activity[moved]) <= minimum(activity[before .& .!moved])
    end
end

@testset "Synapses with the same co-activity are chosen at random" begin
    Random.seed!(2)
    # all silent: every presynaptic neuron and every target loses its share. Weak test of uniformity over the storage order.
    counts = zeros(Int, 10)
    for _ in 1:200
        syn = connection()
        moved, before, = one_event(syn, 0.1, zeros(Float32, 100), zeros(Float32, 100))
        for index in findall(moved)
            counts[(index[2]-1)÷10+1] += 1                        # presynaptic neurons in groups of 10
        end
    end
    @test sum(counts) == 200 * 200
    @test sum(abs2, counts .- 4000) / 4000 < 35                   # chi square with 9 degrees of freedom, p < 1e-4

    # drawn from the random stream of the model: same seed, same synapses
    draw(seed) = (Random.seed!(7); syn = connection(); Random.seed!(seed); one_event(syn, 0.1, zeros(Float32, 100), zeros(Float32, 100))[1])
    @test draw(3) == draw(3) != draw(4)
end

@testset "Few free targets: only the free ones are taken, the least active synapses move" begin
    Random.seed!(3)
    syn = connection(20; p = 0.9)                                 # 18 of 20 targets taken on average
    pre, post = ones(Float32, 20), Float32.(1:20)
    moved, before, after, activity = one_event(syn, 0.5, pre, post)
    free = 20 .- vec(sum(before, dims = 1))
    @test all(vec(sum(moved, dims = 1)) .<= free) && sum(moved) > 0
    @test sum(before) == sum(after)
    for j in 1:20
        m, stay = moved[:, j], before[:, j] .& .!moved[:, j]
        any(m) && any(stay) && @test maximum(activity[m, j]) <= minimum(activity[stay, j])
    end
end

autapses(c) = count(!=(0), diag(Matrix(matrix(c))))

@testset "No autapse in a recurrent synapse: $(nameof(typeof(rule)))" for rule in
    (RandomTurnover(τ = 10.0f0, threshold = 0.3f0), ActivityDependentTurnover(τ = 10.0f0, fraction = 0.3f0))
    Random.seed!(4)
    E = IF(N = 100)
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 2.0))
    n = length(EE.W)
    TO = MetaPlasticity(rule, EE)
    train!(compose(; E, EE, TO, silent = true); duration = 500ms)
    @test autapses(EE) == 0 && length(EE.W) == n

    # two populations of the same size: neuron i of one may contact neuron i of the other
    I = IF(N = 100)
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 2.0))
    TO = MetaPlasticity(rule, EI)
    train!(compose(; E, I, EI, TO, silent = true); duration = 500ms)
    @test 5 < autapses(EI) < 40                                   # 20 expected
end

@testset "synaptic_turnover! on a recurrent synapse" begin
    Random.seed!(5)
    E = IF(N = 50)
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.3, μ = 2.0))
    foreach(_ -> synaptic_turnover!(EE; p_rewire = 0.5), 1:20)
    @test autapses(EE) == 0
end

@testset "Interval between events" begin
    for rule in (RandomTurnover, ActivityDependentTurnover)
        @test_throws "pass `rate` or `τ`" rule()
        for wrong in ((; rate = 0), (; rate = -2.0), (; τ = 0.0), (; τ = -5.0), (; τ = Inf), (; τ = NaN), (; rate = 0.0, τ = 10.0))
            @test_throws ArgumentError rule(; wrong...)
        end
        @test rule(rate = 0.1f0).τ ≈ 10 && rule(τ = 20.0f0).τ == 20
    end
    @test_throws ArgumentError RandomTurnover(τ = 10.0f0, threshold = 1.5f0)
    @test_throws ArgumentError ActivityDependentTurnover(τ = 10.0f0, fraction = -0.1f0)
end

@testset "Multi-receptor synapse: refused, nothing is changed" begin
    E = GLIF(N = 20, param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0]))
    c = SpikingSynapse(Identity(N = 5), E; i = [1, 2, 3, 4], j = [1, 2, 3, 3], w = ones(4), receptor = [1, 2, 1, 2])
    before = deepcopy((c.I, c.W, c.colptr, c.rowptr))
    @test_throws ArgumentError synaptic_turnover!(c; p_rewire = 1.0)
    @test_throws ArgumentError MetaPlasticity(RandomTurnover(τ = 10.0f0), c)
    @test (c.I, c.W, c.colptr, c.rowptr) == before
end

@testset "Empty synapse: nothing happens" begin
    A, B = IF(N = 5), IF(N = 5)
    for rule in (RandomTurnover(τ = 1.0f0), ActivityDependentTurnover(τ = 1.0f0))
        AB = SpikingSynapse(A, B, :ge; conn = (p = 0.0, μ = 1.0))
        @test isempty(AB.W)
        TO = MetaPlasticity(rule, AB)
        train!(compose(; A, B, AB, TO, silent = true); duration = 5ms)
        @test isempty(AB.W)
    end
end

@testset "New weights stay within the bounds of the long-term rule" begin
    Random.seed!(8)
    A, B = IF(N = 200), IF(N = 200)
    for LTPParam in (STDPGerstner(Wmin = 0.5f0, Wmax = 2.0f0), vSTDPParameter(Wmin = 0.5f0, Wmax = 2.0f0), iSTDPRate(Wmin = 0.5f0, Wmax = 2.0f0))
        AB = SpikingSynapse(A, B, :ge; conn = (p = 0.2, μ = 1.0), LTPParam)
        synaptic_turnover!(AB; p_rewire = 1.0, μ = 1.0)
        n, W = length(AB.W), AB.W
        @test extrema(W) |> ((lo, hi),) -> 0.5 <= lo < 0.51 && 1.99 < hi <= 2
        # N(1, 1) truncated to [0.5, 2]: mean 1 + (φ(-0.5) - φ(1)) / (Φ(1) - Φ(-0.5)), not a pile-up at the bounds
        d = Normal()
        @test abs(mean(W) - (1 + (pdf(d, -0.5) - pdf(d, 1)) / (cdf(d, 1) - cdf(d, -0.5)))) < 5 * std(W) / sqrt(n)
        @test count(==(2), W) <= 1
    end
    # a rule for negative weights: the new weights would all be outside
    AB = SpikingSynapse(A, B, :ge; conn = (p = 0.2, μ = 1.0), LTPParam = STDPGerstner(Wmin = -2.0f0, Wmax = 0.0f0))
    @test_throws ArgumentError MetaPlasticity(RandomTurnover(τ = 10.0f0), AB)
end

@testset "Mean of the new weights, μ = $μ" for μ in (0.1, 1.0, 3.0)
    # N(μ, sqrt(μ)) truncated at 0 has the mean μ + s φ(s) / Φ(s), with s = sqrt(μ)
    Random.seed!(6)
    s = sqrt(μ)
    expected = μ + s * pdf(Normal(), s) / cdf(Normal(), s)
    syn = connection(300)
    synaptic_turnover!(syn; p_rewire = 1.0, μ)
    @test abs(mean(syn.W) - expected) < 5 * std(syn.W) / sqrt(length(syn.W))
end
true
