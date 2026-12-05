# AlphaCurrentSynapse ports (fast and slow alpha per port): construction, equivalence with plain receptors, the three forms of the
# parameters (vectors, per-neuron matrices, Indexed tables) bit for bit, the port matrix, no allocation, chunks.
using Test, Random
using SNNModels
@load_units

@testset "AlphaCurrentSynapse ports" verbose = true begin
    P, N, rows = 4, 200, 12
    FT = Float32
    fast = FT.(1.0 .+ 3.0 .* rand(Xoshiro(1), rows, P))
    slow = FT.(6.0 .+ 6.0 .* rand(Xoshiro(2), rows, P))
    amp = FT.(0.1 .+ 0.8 .* rand(Xoshiro(3), rows, P))
    index = sample_rows(Xoshiro(4), rows, N)

    @testset "construction" begin
        s = AlphaCurrentSynapse(ports = (τ_fast = [2.0, 3.0], τ_slow = [8.0, 9.0], amp_slow = [0.5, 0.25]), polarity = [:exc, :inh])
        @test s.τ == FT[2, 8, 3, 9] && s.amp == FT[0.5, 0.25] && s.names == (:r1, :r2) && s.polarity == Int8[1, -1]
        E = GLIF(N = 10, synapse = s)
        @test size(E.receptors.ports) == (2, 10) && E.receptors.r2 isa SubArray && size(E.synvars.x) == (10, 4)
        E.receptors.r2[3] = 7f0
        @test E.receptors.ports[2, 3] == 7f0
        t = AlphaCurrentSynapse(ports = (τ_fast = Indexed(fast, index), τ_slow = [8.0, 9.0, 10.0, 11.0], amp_slow = Indexed(amp, index)))
        @test size(t.τ) == (N, 2P) && t.τ[5, 2] == 8f0 && t.τ[5, 1] == fast[index[5], 1] && t.amp[5, 3] == amp[index[5], 3]
        @test_throws ArgumentError AlphaCurrentSynapse(ports = (τ_fast = [2.0], τ_slow = [8.0, 9.0], amp_slow = [0.5]))
        @test_throws ArgumentError AlphaCurrentSynapse(ports = (τ_fast = [2.0], τ_slow = [8.0]))
        @test_throws ArgumentError AlphaCurrentSynapse(τ = [2.0], ports = (τ_fast = [2.0], τ_slow = [8.0], amp_slow = [0.5]))
        @test_throws ArgumentError AlphaCurrentSynapse(ports = (τ_fast = [2.0], τ_slow = [8.0], amp_slow = [0.5]), names = (:a, :b))
        @test convert_precision(s, Float64).amp == [0.5, 0.25]
    end

    drive(E, steps; seed = 9) = begin
        E.I .= 120f0
        for n in 1:steps
            w = FT.(30 .* (rand(Xoshiro(seed + n), P, size(E.receptors.ports, 2)) .< 0.04))
            E.receptors.ports .= w
            integrate!(E, E.param, 0.1f0)
        end
        E
    end

    @testset "scalar ports equal plain receptors (up to rounding)" begin
        fa, sl, am = FT[2, 3], FT[8, 9], FT[0.5, 0.25]
        A = GLIF(N = 50, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(ports = (τ_fast = fa, τ_slow = sl, amp_slow = am)))
        B = GLIF(N = 50, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(τ = FT[2, 8, 3, 9]))
        A.I .= B.I .= 120f0
        for n in 1:300
            w = FT.(30 .* (rand(Xoshiro(n), 2, 50) .< 0.05))
            A.receptors.ports .= w
            for k in 1:2
                B.receptors[2k-1] .= w[k, :]
                B.receptors[2k] .= am[k] .* w[k, :]
            end
            integrate!(A, A.param, 0.1f0)
            integrate!(B, B.param, 0.1f0)
        end
        @test A.syn_curr ≈ B.syn_curr rtol = 1f-4
        @test maximum(abs, A.syn_curr) > 1
        @test all(iszero, A.receptors.ports)
    end

    @testset "table, per-neuron and per-row populations are the same, bit for bit" begin
        pop(ports; layout = :auto) = GLIF(N = N, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(; ports))
        table = (τ_fast = Indexed(fast, index), τ_slow = Indexed(slow, index), amp_slow = Indexed(amp, index))
        matrix = (τ_fast = Matrix(table.τ_fast), τ_slow = Matrix(table.τ_slow), amp_slow = Matrix(table.amp_slow))
        A, B = drive(pop(table), 300), drive(pop(matrix), 300)
        @test A.synvars.coefs isa SNNModels.AlphaStoredCoefs
        @test A.v == B.v && A.synvars.I == B.synvars.I && A.syn_curr == B.syn_curr
        # one scalar population per row
        for r in 1:rows
            idx = findall(==(r), index)
            isempty(idx) && continue
            G = GLIF(N = length(idx), param = GLIFParameter(3), synapse = AlphaCurrentSynapse(ports =
                     (τ_fast = fast[r, :], τ_slow = slow[r, :], amp_slow = amp[r, :])))
            G.I .= 120f0
            for n in 1:300
                w = FT.(30 .* (rand(Xoshiro(9 + n), P, N) .< 0.04))
                G.receptors.ports .= w[:, idx]
                integrate!(G, G.param, 0.1f0)
            end
            @test G.synvars.I == A.synvars.I[idx, :] && G.syn_curr == A.syn_curr[idx] && G.v == A.v[idx]
        end
        # table layout (map read per step)
        C = GLIF(N = N, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(; ports = table),
                 synvars = SNNModels.AlphaCurrentSynapseVars(; N, MFT = Matrix{FT}, VFT = Vector{FT}, x = zeros(FT, N, 2P), I = zeros(FT, N, 2P),
                     I_mean = zeros(FT, N), coefs = SNNModels._alpha_coefficients(table.τ_fast isa Indexed ? AlphaCurrentSynapse(; ports = table).τ : nothing, N, FT; layout = :table)))
        drive(C, 300)
        @test C.v == A.v && C.syn_curr == A.syn_curr
    end

    @testset "no allocation, chunks" begin
        E = GLIF(N = N, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(ports = (τ_fast = Indexed(fast, index), τ_slow = Indexed(slow, index), amp_slow = Indexed(amp, index))))
        F = GLIF(N = N, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(ports = (τ_fast = FT[2, 3, 4, 5], τ_slow = FT[8, 9, 10, 11], amp_slow = FT[0.5, 0.3, 0.2, 0.1])))
        for X in (E, F)
            X.I .= 150f0
            integrate!(X, X.param, 0.1f0)
            @test (@allocated integrate!(X, X.param, 0.1f0)) == 0
        end
        G = drive(GLIF(N = N, param = GLIFParameter(3), synapse = E.synapse), 100)
        H = SNNModels.with_neurons_per_thread(64) do
            drive(GLIF(N = N, param = GLIFParameter(3), synapse = E.synapse), 100)
        end
        @test G.v == H.v && G.syn_curr == H.syn_curr
    end
end
