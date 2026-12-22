# rate_precision_regression.jl — regression tests for rate connections onto Float64 rate populations.
#
# Purpose
#     Two bugs of SNNModels 2.3.1, written with the 2.3.1 API only so that the file runs on both versions
#     (on 2.3.1 it reports failures and errors, after the fix it passes):
#       (a) `RateSynapse` and `SpikeRateSynapse` onto a `Rate{Vector{Float64}}` stored a Float32 *copy* of
#           `post.g`, so the input they wrote never reached the population (the coupling was silently lost);
#       (b) `forward!(::SpikeRateSynapse, param, dt, T)` accepted only a Float32 `dt`, so a Float64 step
#           threw a `MethodError`.
# Inputs
#     none (seeded random state in every testset).
# Outputs
#     Test results only.

using SNNModels
using Test
using Random
import SNNModels: forward!, integrate!
@load_units

# ── Helpers ───────────────────────────────────────────────────────────────────

# dense `Npost × Npre` Float64 matrix rebuilt from the CSC storage of a connection (`colptr`, `I`, `W`);
# built here rather than taken from the constructor so that the test does not depend on the `conn` keyword
function _dense_weights64(c, Npost)
    Npre = length(c.colptr) - 1
    M = zeros(Float64, Npost, Npre)
    for j in 1:Npre, s in c.colptr[j]:(c.colptr[j+1]-1)
        M[c.I[s], j] = c.W[s]
    end
    return M
end

# ── (a) RateSynapse onto a Float64 Rate ───────────────────────────────────────

@testset "RateSynapse onto Float64 Rate: aliasing and coupling" begin
    Random.seed!(11)
    A = Rate(N = 3, VFT = Vector{Float64})
    B = Rate(N = 2, VFT = Vector{Float64})

    # p = 1 gives a dense random matrix, so every postsynaptic unit receives input
    c = RateSynapse(A, B; μ = 1.0, p = 1.0)

    # the connection must write into the population's own input vector, not into a copy
    @test c.g === B.g

    # one forward! on a zero input must leave W r in the population's input
    A.r .= [0.2, -0.4, 0.6]
    B.g .= 0
    forward!(c, c.param, 0.1, SNNModels.Time())
    W = _dense_weights64(c, 2)
    expected_g = W * A.r
    @test B.g ≈ expected_g

    # the following Euler step of the population must then see that input: x += dt (-x + g + I)
    dt = 0.1
    x0 = copy(B.x)
    integrate!(B, B.param, dt)
    @test B.x ≈ x0 .+ dt .* (-x0 .+ expected_g .+ B.I)
end

# ── (a) + (b) SpikeRateSynapse onto a Float64 Rate ────────────────────────────

@testset "SpikeRateSynapse onto Float64 Rate: aliasing" begin
    Random.seed!(12)
    # qualified: inside the full test suite Distributions is loaded into Main and also exports `Poisson`
    P = SNNModels.PoissonPopulation(N = 3, param = SNNModels.PoissonParameter(10Hz))
    Q = Rate(N = 2, VFT = Vector{Float64})
    S = SNNModels.SpikeRateSynapse(P, Q; μ = 1.0, p = 1.0)

    # the connection must write into the population's own input vector, not into a copy
    @test S.g === Q.g
end

@testset "SpikeRateSynapse with a Float64 dt: runs and adds W/dt" begin
    Random.seed!(13)
    # qualified: inside the full test suite Distributions is loaded into Main and also exports `Poisson`
    P = SNNModels.PoissonPopulation(N = 3, param = SNNModels.PoissonParameter(10Hz))
    Q = Rate(N = 2, VFT = Vector{Float64})
    S = SNNModels.SpikeRateSynapse(P, Q; μ = 1.0, p = 1.0)

    # spikes of units 1 and 3 in this step
    P.fire .= [true, false, true]
    Q.g .= 0
    dt = 0.1

    # (b): a Float64 step must be accepted; the call is wrapped so that a MethodError is
    # recorded as a test error and the increment check below still runs
    ran = try
        forward!(S, S.param, dt, SNNModels.Time())
        true
    catch err
        @error "forward!(SpikeRateSynapse, …, Float64 dt) threw" exception = err
        false
    end
    @test ran

    # each spike of j adds W_ij / dt to g_i, in the population's own input vector
    W = _dense_weights64(S, 2)
    expected_g = W * Float64.(P.fire) ./ dt
    @test Q.g ≈ expected_g
end
