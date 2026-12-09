# AlphaCurrentSynapse polarity: declaration (`polarity`, `exc`/`inh`), the sign check of a connection, and the recording of
# `syn_curr_exc` / `syn_curr_inh`.
using Test, Random
using SNNModels
using SNNModels.Logging
@load_units

@testset "AlphaCurrentSynapse polarity" begin
    @testset "declaration" begin
        s = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0], polarity = [:inh, :exc, :exc])
        @test s.polarity == Int8[-1, 1, 1]
        @test AlphaCurrentSynapse(τ = [2.0, 5.0]).polarity == Int8[0, 0]
        s2 = AlphaCurrentSynapse(exc = (names = (:a, :b), τ = [2.0, 3.0]), inh = (names = (:c,), τ = [7.0]))
        @test s2.names == (:a, :b, :c) && s2.polarity == Int8[1, 1, -1] && s2.τ == Float32[2, 3, 7]
        # tables with one row map
        idx = [1, 2, 2, 1]
        s3 = AlphaCurrentSynapse(exc = (names = (:a,), τ = Indexed([2.0; 3.0;;], idx)), inh = (names = (:c, :d), τ = Indexed([5.0 6.0; 7.0 8.0], idx)))
        @test size(s3.τ) == (4, 3) && s3.τ[2, :] == Float32[3, 7, 8] && s3.polarity == Int8[1, -1, -1]
        @test_throws ArgumentError AlphaCurrentSynapse(τ = [2.0, 5.0], polarity = [:exc])
        @test_throws ArgumentError AlphaCurrentSynapse(τ = [2.0], polarity = [:both])
        @test_throws ArgumentError AlphaCurrentSynapse(τ = [2.0], exc = (names = (:a,), τ = [1.0]))
        @test_throws ArgumentError AlphaCurrentSynapse(exc = (names = (:a,), τ = [1.0]), inh = (names = (:b,), τ = Indexed([2.0;;], [1])))
        @test convert_precision(s, Float64).polarity == s.polarity
    end

    @testset "sign check of a connection" begin
        syn = AlphaCurrentSynapse(τ = [2.0, 5.0], polarity = [:exc, :inh])
        E = GLIF(N = 20, synapse = syn)
        P = SNNModels.PoissonPopulation(N = 30, param = SNNModels.PoissonParameter(30Hz))
        msgs(f) = (io = IOBuffer(); with_logger(() -> f(), SimpleLogger(io, Logging.Warn)); String(take!(io)))
        @test occursin("opposite", msgs(() -> SpikingSynapse(P, E, :r1; conn = (μ = -20.0, p = 0.3))))
        @test occursin("opposite", msgs(() -> SpikingSynapse(P, E, :r2; conn = (μ = 20.0, p = 0.3))))
        @test !occursin("opposite", msgs(() -> SpikingSynapse(P, E, :r1; conn = (μ = 20.0, p = 0.3))))
        # no declaration: nothing is checked
        E0 = GLIF(N = 20, synapse = AlphaCurrentSynapse(τ = [2.0, 5.0]))
        @test !occursin("opposite", msgs(() -> SpikingSynapse(P, E0, :r1; conn = (μ = -20.0, p = 0.3))))
    end

    @testset "recording of the split current" begin
        syn = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0], polarity = [:exc, :inh, :exc])
        function network(monitored)
            Random.seed!(3)
            E = GLIF(N = 20, param = GLIFParameter(3), synapse = syn)
            E.I .= 250f0
            P = SNNModels.PoissonPopulation(N = 40, param = SNNModels.PoissonParameter(40Hz))
            c1 = SpikingSynapse(P, E, :r1; conn = (μ = 40.0, p = 0.3))
            c2 = SpikingSynapse(P, E, :r2; conn = (μ = 40.0, p = 0.3))
            c3 = SpikingSynapse(P, E, :r3; conn = (μ = 40.0, p = 0.3))
            model = compose(; E, P, c1, c2, c3, silent = true)
            monitored && monitor!(E, [:syn_curr, :syn_curr_exc, :syn_curr_inh], sr = 1000Hz)
            Random.seed!(4)
            sim!(model, 50ms)
            return E
        end
        E, F = network(true), network(false)
        sc, se, si = (getvariable(E, k) for k in (:syn_curr, :syn_curr_exc, :syn_curr_inh))
        @test size(se) == size(sc) && maximum(abs, se) > 0 && maximum(abs, si) > 0
        @test sc ≈ se .+ si rtol = 1f-4 atol = 0.1f0
        @test isempty(F.synvars.I_exc)
        @test F.v == E.v && F.syn_curr == E.syn_curr
        @test (@allocated integrate!(F, F.param, 0.1f0)) == 0
        # a synapse without declared polarity cannot be split
        G = GLIF(N = 5, synapse = AlphaCurrentSynapse(τ = [2.0, 3.0]))
        @test_throws ArgumentError monitor!(G, [:syn_curr_exc])
    end
end
