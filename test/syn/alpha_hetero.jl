# AlphaCurrentSynapse with per-neuron and per-table-row time constants: the Indexed table and the per-neuron matrix give, neuron by
# neuron and bit for bit, the state of a synapse with the scalar time constants of that neuron; no allocation; chunks; Float64.
using Test, Random
using SNNModels
const _AH = SNNModels

@testset "AlphaCurrentSynapse heterogeneous time constants" verbose = true begin
    nsets, nrec, N = 12, 4, 200

    @testset "Indexed and per-neuron τ equal the scalar synapses ($FT)" for FT in (Float32, Float64)
        taus = FT.(1.0 .+ 9.0 .* rand(Xoshiro(1), nsets, nrec))
        index = sample_rows(Xoshiro(2), nsets, N)
        indexed = AlphaCurrentSynapse(taus, index; VFT = Vector{FT})
        matrix = AlphaCurrentSynapse(VFT = Vector{FT}, τ = Matrix(indexed.τ))
        @test indexed.τ isa Indexed && matrix.τ isa Matrix && eltype(indexed.τ) === FT
        @test indexed.names == (:r1, :r2, :r3, :r4)
        svi, svm = _AH.synaptic_variables(indexed, N, FT), _AH.synaptic_variables(matrix, N, FT)
        # N = 200: the coefficients of the Indexed τ are expanded per neuron; the table layout is tested next
        @test svi.coefs isa _AH.AlphaStoredCoefs && svi.coefs.index === nothing
        svt = _AH.AlphaCurrentSynapseVars(; N, MFT = Matrix{FT}, VFT = Vector{FT}, x = zeros(FT, N, nrec), I = zeros(FT, N, nrec),
            I_mean = zeros(FT, N), coefs = _AH._alpha_coefficients(indexed.τ, N, FT; layout = :table))
        @test svt.coefs.index === indexed.τ.index
        @test svm.coefs isa _AH.AlphaStoredCoefs && svm.coefs.index === nothing
        reci, recm = _AH.synaptic_receptors(indexed, N, FT), _AH.synaptic_receptors(matrix, N, FT)
        groups = [(rows = findall(==(k), index), syn = AlphaCurrentSynapse(VFT = Vector{FT}, τ = vec(taus[k, :]))) for k in 1:nsets if k in index]
        gsv = [_AH.synaptic_variables(g.syn, length(g.rows), FT) for g in groups]
        grec = [_AH.synaptic_receptors(g.syn, length(g.rows), FT) for g in groups]
        P = IF(N = N, VFT = Vector{FT})
        dt = FT(0.1)
        for n in 1:200
            w = FT.(30 .* (rand(Xoshiro(n), N, nrec) .< 0.05) .* (rand(Xoshiro(n + 1000), N, nrec) .- 0.3))
            for k in 1:nrec
                reci[k] .= w[:, k]; recm[k] .= w[:, k]
                for (g, r) in zip(groups, grec)
                    r[k] .= w[g.rows, k]
                end
            end
            _AH.update_synapses!(P, indexed, reci, svi, dt)
            rect = _AH.synaptic_receptors(indexed, N, FT)
            for k in 1:nrec
                rect[k] .= w[:, k]
            end
            _AH.update_synapses!(P, indexed, rect, svt, dt)
            _AH.update_synapses!(P, matrix, recm, svm, dt)
            for (g, sv, r) in zip(groups, gsv, grec)
                _AH.update_synapses!(P, g.syn, r, sv, dt, 1:length(g.rows))
            end
        end
        @test all(svi.I .=== svm.I) && all(svi.x .=== svm.x) && all(svi.I_mean .=== svm.I_mean)
        @test all(svt.I .=== svm.I) && all(svt.x .=== svm.x) && all(svt.I_mean .=== svm.I_mean)
        @test maximum(abs, svi.I) > 0
        for (g, sv) in zip(groups, gsv)
            @test all(svi.I[g.rows, :] .=== sv.I) && all(svi.x[g.rows, :] .=== sv.x) && all(svi.I_mean[g.rows] .=== sv.I_mean)
        end
        # the receptor buffers are cleared
        @test all(iszero, reci.r1) && all(iszero, recm.r4)
    end

    @testset "chunks, allocations, new dt" begin
        taus = 1.0 .+ 9.0 .* rand(Xoshiro(1), nsets, nrec)
        index = sample_rows(Xoshiro(2), nsets, N)
        syn = AlphaCurrentSynapse(taus, index)
        P = IF(N = N)
        a, b = _AH.synaptic_variables(syn, N, Float32), _AH.synaptic_variables(syn, N, Float32)
        ra, rb = _AH.synaptic_receptors(syn, N, Float32), _AH.synaptic_receptors(syn, N, Float32)
        for n in 1:50
            for k in 1:nrec
                ra[k] .= 20 .* (rand(Xoshiro(n + k), N) .< 0.1); rb[k] .= ra[k]
            end
            _AH.update_synapses!(P, syn, ra, a, 0.1f0)
            _AH.update_synapses!(P, syn, rb, b, 0.1f0, 1:70)
            _AH.update_synapses!(P, syn, rb, b, 0.1f0, 71:N)
        end
        @test all(a.I .=== b.I) && all(a.x .=== b.x)
        _AH.update_synapses!(P, syn, ra, a, 0.1f0)
        @test (@allocated _AH.update_synapses!(P, syn, ra, a, 0.1f0)) == 0
        @test (@allocated _AH.update_synapses!(P, syn, ra, a, 0.1f0, 1:50)) == 0
        # a different dt recomputes the coefficients; refresh_coefficients! forces it
        _AH.update_synapses!(P, syn, ra, a, 0.05f0)
        @test a.coefs.dt == Float64(0.05f0)
        refresh_coefficients!(a, syn)
        @test isnan(a.coefs.dt)
        cur = zeros(Float32, N)
        _AH.synaptic_current!(P, syn, a, P.v, cur)
        @test cur == -a.I_mean
    end

    @testset "construction" begin
        @test AlphaCurrentSynapse([[1.0, 2.0], [3.0, 4.0]], [2, 1, 1]).τ[1, :] == Float32[3, 4]
        @test AlphaCurrentSynapse(τ = 3.0).τ == Float32[3]
        c64 = convert_precision(AlphaCurrentSynapse([1.0 2.0; 3.0 4.0], [1, 2, 1]), Float64)
        @test float_type(c64) === Float64 && eltype(c64.τ) === Float64 && c64.τ isa Indexed
        @test_throws ArgumentError AlphaCurrentSynapse([1.0 -2.0], [1, 1])
        @test_throws ArgumentError AlphaCurrentSynapse([1.0 2.0], [1, 2])
        @test_throws ArgumentError AlphaCurrentSynapse(τ = Indexed([1.0, 2.0], [1, 2]))
        @test_throws ArgumentError AlphaCurrentSynapse([1.0 2.0], [1, 1]; names = (:a,))
        # the number of neurons must match the population
        @test_throws ArgumentError _AH.synaptic_variables(AlphaCurrentSynapse([1.0 2.0], [1, 1, 1]), 5, Float32)
        @test_throws ArgumentError _AH.synaptic_variables(AlphaCurrentSynapse(τ = ones(4, 2)), 5, Float32)
        # with an IF population (no GLIF): the synapse works with every generalized IF population
        E = IF(N = 4, synapse = AlphaCurrentSynapse([2.0 8.0; 5.0 10.0], [1, 2, 1, 2]))
        E.receptors.r1[1] = 100f0
        E.receptors.r2[2] = 100f0
        for _ in 1:30
            integrate!(E, E.param, 0.1f0)
        end
        @test E.v[1] != E.v[2] && E.v[1] != E.v[3] + 1000
    end

    @testset "300 rows x 20 receptors (UInt16 map) equal the per-neuron form" begin
        FT = Float32
        rows, nr, n = 300, 20, 1000
        taus = FT.(1.0 .+ 9.0 .* rand(Xoshiro(7), rows, nr))
        index = sample_rows(Xoshiro(8), rows, n)
        @test eltype(Indexed(taus, index).index) === UInt16
        pop(τ) = GLIF(N = n, VFT = Vector{FT}, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(VFT = Vector{FT}, τ = τ))
        A, B = pop(Indexed(taus, index)), pop(Matrix(Indexed(taus, index)))
        for E in (A, B)
            E.I .= 200f0
        end
        for step in 1:200
            w = FT.(10 .* (rand(Xoshiro(step), n, nr) .< 0.02))
            for k in 1:nr
                A.receptors[k] .= w[:, k]
                B.receptors[k] .= w[:, k]
            end
            integrate!(A, A.param, 0.1f0)
            integrate!(B, B.param, 0.1f0)
        end
        @test A.v == B.v && A.synvars.I == B.synvars.I && A.syn_curr == B.syn_curr
        @test all(isfinite, A.synvars.I)
        @test (@allocated integrate!(A, A.param, 0.1f0)) == 0
    end
end
