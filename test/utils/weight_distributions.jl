#=
Sign and distribution of the initial weights, degrees of the power law, drawn delays
===================================================================================

Purpose: for `:LogNormal`, `μ` is the mean of the logarithm: a negative `μ` gives positive weights below 1. The sign of the weights of the other
distributions is that of `μ`; `sign = -1` gives negative weights for any of them. Heavy tails are limited before the rounding. Negative delays are 0.

Inputs: random connectivity matrices.
Outputs: test results, against the moments of the distributions.
=#
using SNNModels
using Test
using Random
using Statistics
using SparseArrays
using Distributions: LogNormal, Normal
using Logging
@load_units

const generators = (SNNModels.sparse_matrix, SNNModels.sparse_matrix_dense_legacy)
collect_warnings(f) = (logger = TestLogger(min_level = Logging.Warn); out = with_logger(f, logger); (out, [r.message for r in logger.logs]))

@testset "LogNormal weights, $(nameof(generate))" for generate in generators
    Random.seed!(1)
    for dist in (:LogNormal, LogNormal), median_weight in (0.01, 0.5, 1.0, 16.0)
        w, messages = collect_warnings(() -> generate(400, 400; p = 0.2, μ = log(median_weight), σ = 0.5, dist))
        logs = log.(nonzeros(w))
        n = length(logs)
        @test n == 400 * 80 && all(>(0), nonzeros(w)) && isempty(messages)
        @test abs(mean(logs) - log(median_weight)) < 5 * 0.5 / sqrt(n)
        @test abs(std(logs) - 0.5) < 5 * 0.5 / sqrt(2n)
    end
    # inhibitory weights
    w = generate(400, 400; p = 0.2, μ = log(0.5), σ = 0.5, dist = :LogNormal, sign = -1)
    @test all(<(0), nonzeros(w)) && abs(mean(log.(.-nonzeros(w))) - log(0.5)) < 5 * 0.5 / sqrt(nnz(w))
end

@testset "Sign of the other distributions, $(nameof(generate))" for generate in generators
    Random.seed!(2)
    negative, messages = collect_warnings(() -> generate(200, 200; p = 0.2, μ = -2.0, σ = 0.1))
    @test all(<(0), nonzeros(negative)) && abs(mean(nonzeros(negative)) + 2) < 0.01 && length(messages) == 1
    for (sign, expected) in ((1, 2), (-1, -2), (-1.0, -2))
        @test abs(mean(nonzeros(generate(200, 200; p = 0.2, μ = 2.0, σ = 0.1, sign))) - expected) < 0.01
    end
    @test_throws ArgumentError generate(20, 20; p = 0.2, μ = -2.0, sign = 1)       # μ already has a sign
    @test_throws ArgumentError generate(20, 20; p = 0.2, μ = -2.0, sign = -1)
    @test_throws ArgumentError generate(20, 20; p = 0.2, μ = 2.0, sign = 0)
end

@testset "Power law with a heavy tail" begin
    Random.seed!(3)
    Npre, Npost, γ, kmin = 20_000, 100, 0.2, 5
    w = SNNModels.sparse_matrix(Npre, Npost; p = 0.1, rule = :PowerLaw, γ, kmin)
    degrees = vec(sum(w .!= 0, dims = 1))
    @test extrema(degrees) == (kmin, Npost - 1)
    # P(degree = Npost - 1) = P(Pareto > Npost - 1.5) = (kmin / (Npost - 1.5))^γ
    q = (kmin / (Npost - 1.5))^γ
    @test abs(mean(degrees .== Npost - 1) - q) < 5 * sqrt(q * (1 - q) / Npre)
end

@testset "Negative drawn delays are 0, with one warning" begin
    Random.seed!(4)
    A, B = IF(N = 100), IF(N = 100, synapse = AlphaCurrentSynapse())
    weights = sparse(ones(Float32, 100, 100))
    for (sym, extra) in ((:r1, (;)), (:r1, (receptor = 1,)))
        c, messages = collect_warnings(() -> SpikingSynapse(A, B, sym; conn = weights, delay_dist = Normal(1.0, 1.0), extra...))
        delays = c.param.delaytime
        fraction = mean(delays .== 0)
        @test minimum(delays) == 0 && abs(fraction - 0.1587) < 5 * sqrt(0.1587 * 0.8413 / 10_000)     # P(N(1, 1) < 0)
        @test length(messages) == 1 && occursin("delay", only(messages))
        @test occursin("$(round(100 * fraction, digits = 1)) %", only(messages))
        _, messages = collect_warnings(() -> SpikingSynapse(A, B, sym; conn = weights, delay_dist = Normal(5.0, 0.1), extra...))
        @test isempty(messages)
    end
    @test_throws ArgumentError SpikingSynapse(A, B; i = [1, 2], j = [1, 2], w = [1.0, 1.0], receptor = 1, delaytime = [1.0, NaN])
end
true
