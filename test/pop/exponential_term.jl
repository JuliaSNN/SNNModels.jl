# The exponential term of the AdEx soma for small and zero slope factors, and the refractory period in steps.
using SNNModels, Test
using SNNModels: refractory_steps, exponential_term, somatic_exp, exp256
@load_units

function _spike_count(p, current, dt, duration)
    getfield(p, hasfield(typeof(p), :Is) ? :Is : :I) .= current
    v = hasfield(typeof(p), :v) ? p.v : p.v_s
    v .= -60
    spikes = 0
    for _ in 1:round(Int, duration / dt)
        integrate!(p, p.param, dt)
        spikes += p.fire[1]
        all(isfinite, v) || return NaN
    end
    return spikes
end
_soma_models(FT, adex; kw...) = (
    AdEx(; N = 1, VFT = Vector{FT}, param = adex, kw...),
    Tripod(; N = 1, VFT = Vector{FT}, adex, param = TripodParameter(ds = [200um, 300um]), kw...),
    BallAndStick(; N = 1, VFT = Vector{FT}, adex, param = BallAndStickParameter(ds = [200um]), kw...),
    Multipod(; N = 1, VFT = Vector{FT}, adex, param = MultipodParameter(ds = [200um, 300um, 150um]), kw...),
    Tripod(; N = 1, VFT = Vector{FT}, adex, param = TripodParameter(ds = [200um, 300um]), scheme = PaperScheme(), Vspike = 0mV, kw...))

@testset "exponential term" begin
    @testset "small slope factors, $FT" for FT in (Float32, Float64)
        for models in zip((_soma_models(FT, AdExParameter(; FT, ΔT)) for ΔT in (0.5, 0.2, 0.05, 0.01, 0))...)
            counts = [_spike_count(p, 2500, FT(0.1), 1000) for p in models]
            @test all(isfinite, counts) && all(>(50), counts)
            @test maximum(counts) - minimum(counts) <= 0.06 * maximum(counts)       # they converge to the sharp threshold
            @test abs(counts[end] - counts[end-1]) <= 1
        end
        @test all(isfinite, _spike_count(p, 10_000, FT(0.125), 200) for p in _soma_models(FT, AdExParameter(; FT, ΔT = 0.02)))
    end

    @testset "ΔT = 0 is an integrate-and-fire neuron with the threshold Vt" begin
        # rheobase I R = Vt - El: 20.6 mV / 0.025 GΩ = 824 pA without adaptation; exact interval τm log((I R)/(I R - 20.6 mV)) + refractory steps
        adex(; kw...) = AdExParameter(; FT = Float64, a = 0, b = 0, kw...)
        spikes(I; ΔT = 0) = _spike_count(AdEx(N = 1, VFT = Vector{Float64}, param = adex(; ΔT)), I, 0.001, 1000)
        @test spikes(815) == 0 && spikes(830) > 0
        interval = 7.025 * log(25 / (25 - 20.6)) + 2 + 0.0
        @test spikes(1000) ≈ 1000 / interval atol = 2
        # a negative value: no exponential term, the neuron fires at 0 mV only
        @test spikes(1000; ΔT = -1) == 0 && spikes(3000; ΔT = -1) > 0
        # per-neuron slope factors
        het = make_heterogeneous(adex(), 3); het.ΔT .= [0, 0.01, -1]
        p = AdEx(N = 3, VFT = Vector{Float64}, param = het, v = fill(-60.0, 3)); p.I .= 1000
        n = zeros(Int, 3)
        for _ in 1:10_000; integrate!(p, p.param, 0.1); n .+= p.fire; end
        @test abs(n[1] - n[2]) <= 1 && n[1] > 50 && n[3] == 0
        # the dendritic models with a negative value: as AdEx, no exponential term
        t = Tripod(N = 1, adex = AdExParameter(ΔT = -1, a = 0, b = 0), param = TripodParameter(ds = soma_only))
        @test _spike_count(t, 1000, 0.1f0, 500) == 0 && all(isfinite, t.v_s)
    end

    @testset "ordinary slope factors: same bits" begin
        for FT in (Float32, Float64)
            @test all(x -> somatic_exp(x) === exp256(x), FT(-300):FT(0.37):FT(64))
            @test isfinite(somatic_exp(FT(1e30))) && somatic_exp(floatmax(FT)) === exp256(FT(64))
            @test exponential_term(FT(2)) === (FT(2), FT(2)) && exponential_term(FT(-2)) === (FT(0), FT(1))
        end
    end
end

@testset "refractory steps" begin
    # one rule for Float32 and Float64 periods and steps: nearest, half to even, computed from the decimal values
    for dt in (0.1, 0.125, 0.05, 0.025, 0.2, 0.01), k in 0:400
        τ = k * dt / 2                      # whole and half steps
        n = iseven(k) ? k ÷ 2 : (isodd(k ÷ 2) ? k ÷ 2 + 1 : k ÷ 2)
        @test refractory_steps(τ, dt) == refractory_steps(Float32(τ), Float32(dt)) == refractory_steps(τ, Float32(dt)) == n
    end
    @test refractory_steps(3.75f0, 0.1f0) == refractory_steps(3.75, 0.1) == 38
    @test refractory_steps(2.0f0, 0.3f0) == 7 && refractory_steps(1.0e5, 0.1f0) == 1_000_000

    # interval between the spikes of a strongly driven neuron, in steps: the refractory period sets it in the same way in both precisions
    function interval(make, FT, dt)
        p = make(FT); p.I .= 1e5
        steps = Int[]
        for k in 1:2000; integrate!(p, p.param, FT(dt)); p.fire[1] && push!(steps, k); end
        return steps[end] - steps[end-1]
    end
    models = (FT -> GLIF(N = 1, VFT = Vector{FT}, param = GLIFParameter(1; FT, t_ref = 3.75)),
              FT -> IF(N = 1, VFT = Vector{FT}, spike = PostSpike(; FT, τabs = 3.75)),
              FT -> AdEx(N = 1, VFT = Vector{FT}, spike = PostSpike(; FT, τabs = 3.75)),
              FT -> ExtendedIF(N = 1, VFT = Vector{FT}, param = ExtendedIFParameter(; FT, τabs = 3.75)))
    for make in models, dt in (0.1, 0.05)
        @test interval(make, Float32, dt) == interval(make, Float64, dt)
    end
    @test interval(models[1], Float32, 0.1) == 39       # 38 refractory steps and the step of the spike
end
