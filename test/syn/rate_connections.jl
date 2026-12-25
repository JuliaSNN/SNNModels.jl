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
using LinearAlgebra
import SNNModels: forward!, plasticity!, integrate!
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

# ── RateSpikeSynapse: rate population → spiking target ────────────────────────

using Graphs, MetaGraphs

# a SigmoidRate population held at a fixed rate: x = I is a fixed point of the Euler step, so r stays constant
function _fixed_rate_population(I0; FT = Float32)
    R = SigmoidRate(N = length(I0), VFT = Vector{FT})
    R.I .= I0
    R.x .= I0
    R.r .= SNNModels.sigmoid_rate.(R.x, Ref(R.param))
    return R
end

# ── T12: the per-step increment dt W r ────────────────────────────────────────

@testset "T12 RateSpikeSynapse increment" begin
    Random.seed!(12)
    R = _fixed_rate_population([1.0, 4.0, 7.0])
    E = IF(N = 4)
    M = 0.1 .+ rand(4, 3)

    c = RateSpikeSynapse(R, E, :ge; conn = M)
    @test c.g === E.receptors.glu
    @test c.rJ === R.r
    @test _dense_weights(c, 4) == Float32.(M)
    E.receptors.glu .= 0
    forward!(c, c.param, 0.1f0, SNNModels.Time())
    @test isapprox(E.receptors.glu, 0.1f0 .* (Float32.(M) * R.r); rtol = 1e-6)

    # inhibitory target
    ci = RateSpikeSynapse(R, E, :gi; conn = M)
    @test ci.g === E.receptors.gaba
    E.receptors.gaba .= 0
    forward!(ci, ci.param, 0.1f0, SNNModels.Time())
    @test isapprox(E.receptors.gaba, 0.1f0 .* (Float32.(M) * R.r); rtol = 1e-6)

    # no learning rule
    @test SNNModels.plasticity!(c, c.param, 0.1f0, SNNModels.Time()) === nothing
end

# ── T13: mean conductance through the synapse model of the target ─────────────

@testset "T13 RateSpikeSynapse mean conductance" begin
    Random.seed!(13)
    w, dt = 3.0, 0.1f0

    # SingleExpSynapse: steady state W r τ
    R = _fixed_rate_population([6.0])
    r = Float64(R.r[1])
    E = IF(N = 2, synapse = SingleExpSynapse(τe = 5ms, τi = 10ms))
    ce = RateSpikeSynapse(R, E, :ge; conn = fill(w, 2, 1))
    ci = RateSpikeSynapse(R, E, :gi; conn = fill(w, 2, 1))
    sim!([R, E], [ce, ci]; dt = dt, duration = 300ms)
    @test isapprox(E.synvars.ge, fill(w * r * 5, 2); rtol = 1e-4)
    @test isapprox(E.synvars.gi, fill(w * r * 10, 2); rtol = 1e-4)

    # default DoubleExpSynapse (τre = 1 ms, τde = 6 ms): steady state W r τre τde (the kernel is not normalised)
    R = _fixed_rate_population([6.0])
    E = IF(N = 2)
    ce = RateSpikeSynapse(R, E, :ge; conn = fill(w, 2, 1))
    sim!([R, E], [ce]; dt = dt, duration = 400ms)
    @test isapprox(E.synvars.ge, fill(w * r * 1 * 6, 2); rtol = 1e-4)
end

# ── T14: dendritic target ─────────────────────────────────────────────────────

@testset "T14 RateSpikeSynapse onto a dendrite" begin
    Random.seed!(14)
    R = SigmoidRate(N = 3)
    T = Tripod(N = 2)
    c = RateSpikeSynapse(R, T, :glu, :d1; conn = (p = 1.0, μ = 1.0))
    @test c.g === T.receptors_d1.glu
    @test length(c.W) == 6
    @test sim!([R, T], [c]; dt = 0.1f0, duration = 5ms) isa SNNModels.Time
end

# ── T15: Identity target (dense update) ───────────────────────────────────────

@testset "T15 RateSpikeSynapse onto Identity" begin
    Random.seed!(15)
    R = _fixed_rate_population([6.0, 6.0])
    Id = Identity(N = 5)
    stim = PoissonStimulus(Id, :g; param = PoissonFixed(rate = 1Hz))
    @test SNNModels._list_driven(Id)              # the stimulus alone keeps the sparse update
    c = RateSpikeSynapse(R, Id, :g; conn = fill(1.0, 5, 2))
    @test !SNNModels._list_driven(Id)             # a second writer switches it to the dense update

    # positive input every step: every neuron fires in every step after the first
    T = SNNModels.Time()
    fired = Bool[]
    for _ in 1:20
        sim!([R, Id], [c], SNNModels.AbstractStimulus[stim], 0.1f0, T)
        push!(fired, all(Id.fire))
    end
    @test !fired[1]
    @test all(fired[2:end])
end

# ── T16: constructor errors ───────────────────────────────────────────────────

@testset "T16 RateSpikeSynapse errors" begin
    Random.seed!(16)
    E = IF(N = 2)
    # presynaptic population without a firing rate in kHz
    @test_throws ArgumentError RateSpikeSynapse(Rate(N = 2), E, :ge; conn = ones(2, 2))
    @test_throws ArgumentError RateSpikeSynapse(WilsonCowan(N = 2), E, :ge; conn = ones(2, 2))
    @test_throws ArgumentError RateSpikeSynapse(IF(N = 2), E, :ge; conn = ones(2, 2))
    err = try RateSpikeSynapse(Rate(N = 2), E, :ge; conn = ones(2, 2)) catch e; sprint(showerror, e) end
    @test occursin("needs a SigmoidRate presynaptic population", err)

    # weight matrix of the wrong size
    @test_throws DimensionMismatch RateSpikeSynapse(SigmoidRate(N = 3), E, :ge; conn = ones(3, 2))
end

# ── T17: precision ────────────────────────────────────────────────────────────

@testset "T17 RateSpikeSynapse precision and graph" begin
    Random.seed!(17)
    R64 = SigmoidRate(N = 2, VFT = Vector{Float64})
    E64 = IF(N = 3, VFT = Vector{Float64})
    c = RateSpikeSynapse(R64, E64, :ge; conn = fill(1.0, 3, 2))
    @test eltype(c.W) === Float64
    @test c.g === E64.receptors.glu
    @test float_type(c) === Float64
    @test sim!([R64, E64], [c]; dt = 0.1, duration = 5ms) isa SNNModels.Time

    # mixed precisions
    @test_throws ArgumentError RateSpikeSynapse(SigmoidRate(N = 2), E64, :ge; conn = fill(1.0, 3, 2))
    @test_throws ArgumentError RateSpikeSynapse(R64, IF(N = 3), :ge; conn = fill(1.0, 3, 2))

    # the model graph has an edge of type :RateSpikeSynapse
    R, E = SigmoidRate(N = 2), IF(N = 3)
    rc = RateSpikeSynapse(R, E, :ge; conn = fill(1.0, 3, 2))
    g = graph(compose(; R, E, rc, silent = true))
    @test ne(g) == 1
    e = first(edges(g))
    @test :RateSpikeSynapse in get_prop(g, e, :type)
end

# ── T18 (connections): no allocation in forward! ──────────────────────────────

@testset "T18 RateSpikeSynapse allocations" begin
    Random.seed!(18)
    _alloc_forward(c, param, dt, T) = @allocated forward!(c, param, dt, T)
    for FT in (Float32, Float64)
        R = _fixed_rate_population([2.0, 5.0, 8.0]; FT = FT)
        E = IF(N = 10, VFT = Vector{FT})
        c = RateSpikeSynapse(R, E, :ge; conn = (p = 0.5, μ = 1.0))
        T = SNNModels.Time{FT}()
        _alloc_forward(c, c.param, FT(0.1), T)
        @test _alloc_forward(c, c.param, FT(0.1), T) == 0
    end
end

# ── RateSpikeSynapse onto the receptors of a population that stores them as rows of a matrix ──

# A GLIF population with `AlphaCurrentSynapse` has the receptors `:r1`, `:r2` as views of the rows of one matrix: the connection must
# write into that memory (a private copy of the view would lose the input without a message).
@testset "RateSpikeSynapse onto receptor views" begin
    alpha_population() = GLIF(N = 4, param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0]))
    R = _fixed_rate_population([1.0, 4.0, 7.0])
    M = Float32.(0.1 .+ rand(MersenneTwister(5), 4, 3))
    dt = 0.1f0

    G = alpha_population()
    c = RateSpikeSynapse(R, G, :r2; conn = M)
    @test c.g isa SubArray
    @test Base.mightalias(c.g, G.receptors.r2) && Base.mightalias(c.g, receptor_matrix(G))
    @test !Base.mightalias(c.g, G.receptors.r1)

    # the input arrives: the hand computation dt W r on the receptor, nothing on the other one
    forward!(c, c.param, dt, SNNModels.Time())
    @test isapprox(G.receptors.r2, dt .* (M * R.r); rtol = 1e-6)
    @test all(iszero, G.receptors.r1)

    # equal to a plain-vector target
    E = IF(N = 4)
    forward!(RateSpikeSynapse(R, E, :ge; conn = M), c.param, dt, SNNModels.Time())
    @test G.receptors.r2 == E.receptors.glu

    # in a run, the potential of the population changes
    G = alpha_population()
    monitor!(G, :v)
    c = RateSpikeSynapse(R, G, :r1; conn = 200 .* M)
    sim!(model = compose(; R, G, c, silent = true), duration = 50ms)
    v = record(G, :v)
    @test maximum(v) > minimum(v)

    # no allocation in forward! (measured in a function: a global `c` would allocate on its own)
    alloc_forward(c, dt, T) = @allocated forward!(c, c.param, dt, T)
    T = SNNModels.Time()
    alloc_forward(c, dt, T)
    @test alloc_forward(c, dt, T) == 0
end

# ── FLSparseSynapse: FORCE learning on the stored synapses ─────────────────────

# dense `Npost × Npre` matrix with the entries `values` (one per stored synapse) of the CSC pattern of `c`; zero elsewhere
function _dense_from_values(c, values, Npost)
    M = zeros(Float64, Npost, length(c.colptr) - 1)
    for j in axes(M, 2), s in c.colptr[j]:(c.colptr[j+1]-1)
        M[c.I[s], j] = values[s]
    end
    return M
end

@testset "FLSparseSynapse: transmission and FORCE update against the dense equations" begin
    Random.seed!(61)
    N, α = 15, 2.0
    R = Rate(N = N)
    c = SNNModels.FLSparseSynapse(R, R; μ = 1.5, p = 0.25, α = α)
    dense(values) = _dense_from_values(c, values, N)
    pattern = dense(ones(length(c.W))) .== 1          # the stored synapses
    @test 0 < count(pattern) < N^2

    # initial state: P is α on the stored diagonal entries and zero elsewhere
    W, P = dense(c.W), dense(c.P)
    @test P == α .* (Matrix{Float64}(I, N, N) .* pattern)
    w, u = Float64.(c.w), Float64.(c.u)

    for (step, f) in enumerate((0.3, -0.5, 0.8, 0.1))
        R.r .= rand(Float32, N)
        R.g .= 100                                     # overwritten, not added to
        c.f = f
        r = Float64.(R.r)

        # transmission:  z = wᵀ r,  q = P r,  g = W r + z u   (q and g are recomputed at every step)
        forward!(c, c.param)
        z, q = dot(w, r), P * r
        @test c.z ≈ z rtol = 3e-5
        @test c.q ≈ q rtol = 3e-5
        @test R.g ≈ W * r .+ z .* u rtol = 3e-5

        # RLS update on the stored synapses:  C = 1 / (1 + qᵀ r),  w += C (f - z) q,  P -= C q qᵀ
        plasticity!(c, c.param, 0.1f0, SNNModels.Time())
        C = 1 / (1 + dot(q, r))
        w = w .+ C * (f - z) .* q
        P = P .- C .* (q * q') .* pattern
        @test c.w ≈ w rtol = 3e-5
        @test dense(c.P) ≈ P rtol = 3e-5
        @test W ≈ dense(c.W)                           # the recurrent weights are not plastic
    end
end
