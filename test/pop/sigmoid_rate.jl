# sigmoid_rate.jl — tests of the `SigmoidRate` population.
#
# Purpose
#     Defaults and parameter checks, the transfer function `sigmoid_rate`, the forward-Euler relaxation and its fixed
#     point, the reset of the input `g`, the dt-independent jump W/τ of a spike delivered by `SpikeRateSynapse`, the mean
#     field of Poisson spike trains, allocations of the step and recording.
# Inputs
#     none (seeded random state in every testset).
# Outputs
#     Test results only.

using SNNModels
using Test
using Random
using Statistics
import SNNModels: forward!, integrate!, sigmoid_rate
@load_units

# ── Helpers ───────────────────────────────────────────────────────────────────

# a SigmoidRate population and its parameter in precision FT
function _sigmoid_population(FT; N = 1, kwargs...)
    param = SigmoidRateParameter(; FT = FT, kwargs...)
    return SigmoidRate(N = N, VFT = Vector{FT}, param = param)
end

# logistic in Float64, the reference of `sigmoid_rate`
_logistic(x, rmax, β, θ) = rmax / (1 + exp(-β * (x - θ)))

# ── T1: defaults and parameter checks ─────────────────────────────────────────

@testset "T1 defaults" begin
    Random.seed!(1)
    R = SigmoidRate()
    @test R.N == 100
    @test R.x == zeros(Float32, 100)
    @test R.g == zeros(Float32, 100) && R.I == zeros(Float32, 100)
    @test isapprox(R.r[1], 0.1 / (1 + exp(4)); rtol = 1e-5)      # r(0) = 1.80 Hz with the defaults
    @test R.param isa SigmoidRateParameter{Float32}
    @test float_type(R) === Float32

    # defaults in library units: τ = 10 ms, rmax = 100 Hz, β = 1, θ = 4
    p = R.param
    @test (p.τ, p.rmax, p.β, p.θ) == (10ms, 100Hz, 1.0f0, 4.0f0)

    # a Float64 population from VFT alone: the parameter follows, with exact decimal defaults
    R64 = SigmoidRate(N = 3, VFT = Vector{Float64})
    @test R64.param isa SigmoidRateParameter{Float64}
    @test R64.param.rmax === 0.1
    @test float_type(R64) === Float64

    # invalid parameters
    @test_throws ArgumentError SigmoidRateParameter(τ = 0)
    @test_throws ArgumentError SigmoidRateParameter(τ = -1)
    @test_throws ArgumentError SigmoidRateParameter(rmax = -1)
    @test_throws ArgumentError SigmoidRateParameter(β = 0)
    @test_throws ArgumentError SigmoidRateParameter(θ = NaN)
    @test_throws ArgumentError SigmoidRateParameter(τ = Inf)

    # one precision per population
    @test_throws ArgumentError SigmoidRate(N = 2, VFT = Vector{Float64}, param = SigmoidRateParameter())
end

# ── T2: transfer function ─────────────────────────────────────────────────────

@testset "T2 sigmoid_rate ($FT)" for (FT, rtol) in ((Float32, 1e-6), (Float64, 1e-12))
    param = SigmoidRateParameter(FT = FT, rmax = 0.08, β = 0.5, θ = 3.0)
    rmax, β, θ = param.rmax, param.β, param.θ

    # exactly half of rmax at the threshold
    @test sigmoid_rate(θ, param) === rmax / 2

    # the logistic at θ ± 2/β (reference in Float64 at the same input value)
    for x in (θ + FT(2) / β, θ - FT(2) / β, θ + FT(7) / β, FT(0))
        @test isapprox(sigmoid_rate(x, param), _logistic(Float64(x), Float64(rmax), Float64(β), Float64(θ)); rtol = rtol)
    end

    # far below threshold: exactly zero, not a subnormal
    low = sigmoid_rate(θ - FT(200) / β, param)
    @test low === zero(FT)
    @test sigmoid_rate(θ + FT(200) / β, param) === rmax
end

# ── T3: relaxation (forward Euler) ────────────────────────────────────────────

@testset "T3 relaxation ($FT)" for (FT, rtol) in ((Float32, 1e-4), (Float64, 1e-12))
    dt, τ, nsteps = 0.1, 10.0, 1000
    I0 = [0.0, 1.0, -2.0]
    x0 = [1.0, 0.0, 0.0]

    R = _sigmoid_population(FT; N = 3, τ = τ)
    R.I .= I0
    R.x .= x0
    for _ in 1:nsteps
        integrate!(R, R.param, FT(dt))
    end

    # discrete solution of forward Euler, and the continuous solution within the Euler error
    discrete = I0 .+ (x0 .- I0) .* (1 - dt / τ)^nsteps
    continuous = I0 .+ (x0 .- I0) .* exp(-nsteps * dt / τ)
    @test isapprox(Float64.(R.x), discrete; rtol = rtol)
    @test maximum(abs.(Float64.(R.x) .- continuous)) < 1e-3
    @test R.r == sigmoid_rate.(R.x, Ref(R.param))
end

# ── T4: fixed point ───────────────────────────────────────────────────────────

@testset "T4 fixed point" begin
    R = _sigmoid_population(Float32; N = 3)
    R.I .= [1.0f0, 4.0f0, 7.0f0]
    R.x .= R.I
    for _ in 1:100
        integrate!(R, R.param, 0.1f0)
    end
    @test R.x == R.I
    @test R.r == sigmoid_rate.(R.I, Ref(R.param))
end

# ── T5: the input g is the input of one step ──────────────────────────────────

@testset "T5 g reset" begin
    Random.seed!(5)
    R = _sigmoid_population(Float32; N = 4)
    R.g .= 1
    integrate!(R, R.param, 0.1f0)
    @test all(iszero, R.g)
    @test R.x ≈ fill(0.1f0 / 10, 4)       # the input was used before the reset

    # recorded :g is zero even with a connection writing into it (populations are recorded after their update)
    A = _sigmoid_population(Float32; N = 4)
    A.I .= 6
    AR = RateSynapse(A, R; conn = fill(2.0, 4, 4))
    monitor!(R, [:g])
    sim!([A, R], [AR]; dt = 0.1f0, duration = 2ms)
    @test all(iszero, getvariable(R, :g))
end

# ── T6: a spike makes x jump by W/τ, independently of dt ──────────────────────

@testset "T6 spike jump W/τ ($FT, dt = $dt)" for FT in (Float32, Float64), dt in (0.125, 0.05)
    E = Identity(N = 1, VFT = Vector{FT})
    Q = _sigmoid_population(FT; N = 1, τ = 10.0)
    S = SpikeRateSynapse(E, Q; conn = fill(0.5, 1, 1))
    E.fire .= true
    forward!(S, S.param, FT(dt), SNNModels.Time{FT}())
    integrate!(Q, Q.param, FT(dt))
    @test isapprox(Q.x[1], 0.05; rtol = 1e-6)
    @test Q.g[1] == 0
end

# ── T7: mean field of Poisson spike trains ────────────────────────────────────

@testset "T7 mean field of spikes" begin
    Random.seed!(7)
    Npre, ν, w, τ = 200, 20Hz, 0.05, 20ms
    P = SNNModels.PoissonPopulation(N = Npre, param = PoissonParameter(ν))
    Q = SigmoidRate(N = 1, param = SigmoidRateParameter(τ = τ))
    S = SpikeRateSynapse(P, Q; conn = fill(w, 1, Npre))
    dt, duration = 0.1f0, 2200ms
    monitor!(Q, [:x]; sr = 10kHz)     # one sample per step
    sim!([P, Q], [S]; dt = dt, duration = duration)

    # discard the first 200 ms (transient of 10 τ), then the mean of x is Σ_j W_j ν_j = 0.2
    x = vec(getvariable(Q, :x))
    nskip = round(Int, 200 / dt)
    # the sample at t = 0 and one per step (22 000 steps: counted in integers, not from a Float32 range that lost the last one)
    @test length(x) == 1 + round(Int, duration / dt)
    @test isapprox(mean(x[(nskip+1):end]), w * Npre * ν; rtol = 0.05)
end

# ── T18: no allocation in the step ────────────────────────────────────────────

@testset "T18 allocations (SigmoidRate, rate connections)" begin
    Random.seed!(18)
    # function barriers: `@allocated` of a call with local arguments (the parameter is passed in, as the simulation loop
    # does: reading the abstractly typed `param` field inside the measured expression would box `dt`)
    _alloc_integrate(p, param, dt) = @allocated integrate!(p, param, dt)
    _alloc_forward(c, param, dt, T) = @allocated forward!(c, param, dt, T)

    for FT in (Float32, Float64)
        R = _sigmoid_population(FT; N = 50)
        R.I .= 3
        E = Identity(N = 20, VFT = Vector{FT})
        E.fire .= true
        RR = RateSynapse(R, R; μ = 1.0, p = 0.5)
        ER = SpikeRateSynapse(E, R; μ = 1.0, p = 0.5)
        T = SNNModels.Time{FT}()
        dt = FT(0.1)

        # warm-up (compilation), then measure
        _alloc_integrate(R, R.param, dt); _alloc_forward(RR, RR.param, dt, T); _alloc_forward(ER, ER.param, dt, T)
        @test _alloc_integrate(R, R.param, dt) == 0
        @test _alloc_forward(RR, RR.param, dt, T) == 0
        @test _alloc_forward(ER, ER.param, dt, T) == 0
    end

    # the whole simulation loop: the bytes of a run do not grow with its length (see sim/allocations.jl)
    _alloc_sim(m, d) = @allocated sim!(m, d)
    R = _sigmoid_population(Float32; N = 50)
    R.I .= 3
    RR = RateSynapse(R, R; μ = 1.0, p = 0.5)
    m = compose(; R, RR, silent = true)
    dt, n1, n2 = 0.125f0, 10, 400
    for _ in 1:2
        sim!(m, n1 * dt); _alloc_sim(m, dt)     # warm-up
    end
    b1 = minimum(_alloc_sim(m, n1 * dt) for _ in 1:3)
    b2 = minimum(_alloc_sim(m, n2 * dt) for _ in 1:3)
    @test (b2 - b1) / (n2 - n1) < 1
end

# ── T19: records ──────────────────────────────────────────────────────────────

@testset "T19 records" begin
    Random.seed!(19)
    R = _sigmoid_population(Float32; N = 5)
    R.I .= [0.0f0, 2.0f0, 4.0f0, 6.0f0, 8.0f0]
    monitor!(R, [:x, :r])
    sim!([R]; dt = 0.1f0, duration = 10ms)
    @test getvariable(R, :r)[:, end] == R.r
    @test getvariable(R, :x)[:, end] == R.x
end
