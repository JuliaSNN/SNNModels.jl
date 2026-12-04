# rate_connections.jl — tests of the connections into and out of rate populations.
#
# Purpose
#     `RateSynapse` (rate → rate), `SpikeRateSynapse` (spikes → rate) and `RateSpikeSynapse` (rate → spiking target):
#     explicit weight matrices (`conn`), bit-identity of the default random weights, precision of the target (Float32 and
#     Float64, aliasing of the written vector), the expected increments, and the constructor errors.
# Inputs
#     none (seeded random state in every testset).
# Outputs
#     Test results only.

using SNNModels
using Test
using Random
using SparseArrays
import SNNModels: forward!, integrate!
@load_units

# ── Helpers ───────────────────────────────────────────────────────────────────

# dense `Npost × Npre` matrix rebuilt from the CSC storage of a connection (`colptr`, `I`, `W`)
function _dense_weights(c, Npost)
    Npre = length(c.colptr) - 1
    M = zeros(eltype(c.W), Npost, Npre)
    for j in 1:Npre, s in c.colptr[j]:(c.colptr[j+1]-1)
        M[c.I[s], j] = c.W[s]
    end
    return M
end

# ── T8: explicit weight matrices ──────────────────────────────────────────────

@testset "T8 explicit conn matrix" begin
    Random.seed!(8)
    M = [0.5 -1.0; 0.0 2.0]

    # RateSynapse: the stored matrix is Float32.(M) without the explicit zero
    A, B = Rate(N = 2), Rate(N = 2)
    c = RateSynapse(A, B; conn = M)
    @test length(c.W) == 3
    @test _dense_weights(c, 2) == Float32.(M)

    # one forward! on a zero input adds W r
    A.r .= [0.2f0, 0.4f0]
    B.g .= 0
    forward!(c, c.param, 0.1f0, SNNModels.Time())
    @test B.g ≈ Float32.(M) * A.r

    # SpikeRateSynapse from three spiking units: a spike of j adds W_ij / dt to g_i
    M2 = [0.5 0.0 -1.0; 0.25 2.0 0.0]
    E = Identity(N = 3)
    Q = Rate(N = 2)
    S = SpikeRateSynapse(E, Q; conn = M2)
    @test length(S.W) == 4
    @test _dense_weights(S, 2) == Float32.(M2)
    E.fire .= [true, false, true]
    Q.g .= 0
    dt = 0.1f0
    forward!(S, S.param, dt, SNNModels.Time())
    @test Q.g ≈ Float32.(M2) * Float32.(E.fire) ./ dt
end

# ── T9: constructor errors ────────────────────────────────────────────────────

@testset "T9 conn errors" begin
    Random.seed!(9)
    A, B = Rate(N = 2), Rate(N = 2)
    M = [0.5 -1.0; 0.0 2.0]

    # conn together with the random-weight keywords
    @test_throws ArgumentError RateSynapse(A, B; conn = M, p = 0.5)
    @test_throws ArgumentError RateSynapse(A, B; conn = M, μ = 1.0)
    @test_throws ArgumentError SpikeRateSynapse(Identity(N = 2), B; conn = M, p = 0.5)

    # wrong size (Npost × Npre expected)
    @test_throws DimensionMismatch RateSynapse(A, B; conn = ones(3, 2))
    @test_throws DimensionMismatch SpikeRateSynapse(Identity(N = 2), B; conn = ones(3, 2))

    # neither conn nor a density: unchanged behaviour
    @test_throws ArgumentError RateSynapse(A, A)
    @test_throws ArgumentError SpikeRateSynapse(Identity(N = 2), A)
end

# ── T10: bit-identity of the default random weights ───────────────────────────

@testset "T10 random weights unchanged" begin
    Npre, Npost, μ, p = 7, 5, 1.2, 0.5

    # reference: the formula of SNNModels 2.3.1, copied
    reference() = SparseMatrixCSC{Float32,Int}(μ / √(p * Npre) * sprandn(Npost, Npre, p))

    # RateSynapse (populations built before seeding: their construction draws random numbers)
    A, B = Rate(N = Npre), Rate(N = Npost)
    Random.seed!(3); ref = reference()
    Random.seed!(3); c = RateSynapse(A, B; μ = μ, p = p)
    @test c.W == nonzeros(ref)
    @test c.colptr == Int32.(ref.colptr)
    @test c.I == Int32.(rowvals(ref))
    @test eltype(c.W) === Float32

    # SpikeRateSynapse
    E = Identity(N = Npre)
    Random.seed!(3); ref = reference()
    Random.seed!(3); S = SpikeRateSynapse(E, B; μ = μ, p = p)
    @test S.W == nonzeros(ref)
    @test S.colptr == Int32.(ref.colptr)
    @test S.I == Int32.(rowvals(ref))
end

# ── T11: precision of the target ──────────────────────────────────────────────

@testset "T11 precision of the target" begin
    Random.seed!(11)

    # Float64 Rate network (regression: the connections wrote into a Float32 copy of g)
    A = Rate(N = 4, VFT = Vector{Float64})
    B = Rate(N = 3, VFT = Vector{Float64})
    c = RateSynapse(A, B; μ = 1.0, p = 1.0)
    @test c.g === B.g
    @test c.rI === B.r && c.rJ === A.r
    @test eltype(c.W) === Float64
    @test c.param isa SNNModels.RateSynapseParameter{Float64}
    @test float_type(c) === Float64

    # the coupling is present: after a step, g holds W r
    T = SNNModels.Time{Float64}()
    sim!([A, B], [c], SNNModels.AbstractStimulus[], 0.1, T)
    @test B.g ≈ _dense_weights(c, 3) * A.r
    @test sim!([A, B], [c]; dt = 0.1, duration = 10ms) isa SNNModels.Time
    @test train!([A, B], [c]; dt = 0.1, duration = 10ms) isa SNNModels.Time

    # a user parameter is converted to the precision of the target
    c2 = RateSynapse(A, B; μ = 1.0, p = 1.0, param = SNNModels.RateSynapseParameter(lr = 1e-4))
    @test c2.param isa SNNModels.RateSynapseParameter{Float64}

    # SpikeRateSynapse from a Float64 Identity: aliases g, forward! with a Float64 dt
    E = Identity(N = 2, VFT = Vector{Float64})
    S = SpikeRateSynapse(E, B; conn = fill(0.5, 3, 2))
    @test S.g === B.g
    @test eltype(S.W) === Float64
    E.fire .= true
    B.g .= 0
    forward!(S, S.param, 0.1, T)
    @test B.g ≈ fill(1.0 / 0.1, 3)
    @test train!([E, B], [S]; dt = 0.1, duration = 5ms) isa SNNModels.Time

    # mixed precisions are refused, naming both types
    A32 = Rate(N = 4)
    @test_throws ArgumentError RateSynapse(A32, B; μ = 1.0, p = 1.0)
    @test_throws ArgumentError RateSynapse(A, Rate(N = 3); μ = 1.0, p = 1.0)
    err = try RateSynapse(A32, B; μ = 1.0, p = 1.0) catch e; sprint(showerror, e) end
    @test occursin("Float32", err) && occursin("Float64", err)

    # Float64 SigmoidRate network: aliasing, Float64 weights, simulation
    S64a = SigmoidRate(N = 3, VFT = Vector{Float64})
    S64b = SigmoidRate(N = 2, VFT = Vector{Float64})
    cs = RateSynapse(S64a, S64b; μ = 1.0, p = 1.0)
    @test cs.g === S64b.g
    @test eltype(cs.W) === Float64
    S64a.I .= 5
    @test sim!([S64a, S64b], [cs]; dt = 0.1, duration = 10ms) isa SNNModels.Time
    @test all(isfinite, S64b.x) && any(!iszero, S64b.x)
    @test_throws ArgumentError RateSynapse(SigmoidRate(N = 3), S64b; μ = 1.0, p = 1.0)
end
