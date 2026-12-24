# Values that a plasticity rule cannot use are an error when the rule or the synapse is built (or at the first step, where the time step is known);
# limits that are valid give the limit of the equations.
using SNNModels
using Test
@load_units

const _RC = SNNModels

@testset "weight bounds and time constants" begin
    for Rule in (STDPGerstner, STDPConfavreux2025, STDPMexicanHat, STDPTriplet, STDPWeightDependent, STDPSymmetric, STDPAntiSymmetric,
                 iSTDPRate, iSTDPPotential, vSTDPParameter, vSTDPDenseParameter)
        @test_throws ArgumentError Rule(Wmin = 5.0, Wmax = 2.0)
        @test_throws ArgumentError Rule(Wmin = NaN)
        @test Rule(Wmin = 2.0, Wmax = 2.0) isa Rule                    # a fixed weight
        @test Rule(Wmin = -Inf, Wmax = Inf) isa Rule
        for τ in filter(f -> startswith(string(f), "τ"), fieldnames(Rule)), value in (0.0, -1.0, NaN)
            @test_throws ArgumentError Rule(; τ => value)
        end
    end
    for Rule in (MarkramSTPParameterEvent, MarkramSTPParameterTimestep)
        @test_throws ArgumentError Rule(τF = 0.0)
        @test_throws ArgumentError Rule(τD = -1.0)
    end
    message = try STDPGerstner(Wmin = 5.0, Wmax = 2.0); "" catch e; e.msg end
    @test occursin("STDPGerstner", message) && occursin("Wmin = 5.0", message)
end

@testset "Euler traces need dt <= τ" begin
    for (rule, ok) in ((STDPMexicanHat(τ = 0.1), false), (STDPMexicanHat(τ = 0.125), true), (STDPSymmetric(τ_x = 0.1), false),
                       (iSTDPRate(τy = 0.1), false), (iSTDPPotential(τy = 0.1), false), (vSTDPParameter(τx = 0.1), false), (STDPGerstner(τpre = 0.01), true))
        pre, post = Identity(N = 1), Identity(N = 1)
        syn = SpikingSynapse(pre, post, :g; conn = ones(1, 1), LTPParam = rule)
        syn.v_post = zeros(Float32, 1)
        post.g[1] = pre.g[1] = 1
        run!() = train!(; model = compose(; pre, post, syn, silent = true), duration = 1ms)
        ok ? (run!(); @test all(isfinite, syn.W)) : @test_throws ArgumentError run!()
    end
end

@testset "MarkramSTPParameterHet: one value per presynaptic neuron" begin
    pre, post = Identity(N = 3), Identity(N = 2)
    build(nU, nF, nD) = SpikingSynapse(pre, post, :g; conn = ones(2, 3),
        STPParam = MarkramSTPParameterHet(U = fill(0.2f0, nU), τF = fill(100f0, nF), τD = fill(100f0, nD)))
    @test build(3, 3, 3) isa SpikingSynapse
    for n in ((2, 3, 3), (3, 1, 3), (3, 3, 4))
        @test_throws ArgumentError build(n...)
    end
    @test_throws ArgumentError MarkramSTPParameterHet(U = fill(0.2f0, 2), τF = Float32[100, 0], τD = fill(100f0, 2))
end

# efficacy of the spikes at the times `times` (ms): the equations of Mongillo, Barak & Tsodyks (2008), with τ = Inf as no relaxation
function _stp_expected(U, τF, τD, times)
    left(Δ, τ) = isinf(τ) ? 1.0 : exp(-Δ / τ)
    u, x, last, ρ = U, 1.0, times[1], Float64[]
    for t in times
        u = U + (u - U) * left(t - last, τF)
        x = 1 + (x - 1) * left(t - last, τD)
        u += U * (1 - u)
        push!(ρ, u * x)
        x -= u * x
        last = t
    end
    return ρ
end

@testset "short-term rules without relaxation: τF = $τF, τD = $τD" for τF in (Inf, 40.0), τD in (Inf, 60.0)
    steps = [3, 50, 51, 400]
    het = MarkramSTPParameterHet(VFT = Vector{Float64}, U = [0.2], τF = [τF], τD = [τD])
    for (rule, rtol) in ((MarkramSTPParameterEvent(; FT = Float64, U = 0.2, τF, τD), 1e-10), (het, 1e-10), (MarkramSTPParameterTimestep(; FT = Float64, U = 0.2, τF, τD), 1e-2))
        pre, post = Identity(N = 1, VFT = Vector{Float64}), Identity(N = 1, VFT = Vector{Float64})
        syn = SpikingSynapse(pre, post, :h; conn = ones(1, 1), STPParam = rule)
        T, received = Time{Float64}(), Float64[]
        for n in 1:400
            pre.g[1] = n in steps
            post.g[1] = 0
            train!([pre, post], [syn], _RC.AbstractStimulus[], 0.1, T)
            n in steps && push!(received, post.g[1])
            n == 2 && @test all(isfinite, plasticity_value(syn, :STPVars, :u, T))
        end
        @test received ≈ _stp_expected(0.2, τF, τD, steps .* 0.1) rtol = rtol
        @test all(isfinite, plasticity_value(syn, :STPVars, :x, T))
    end
end

@testset "vSTDP with dt close to τx: the epoch is shortened" begin
    # relative error of the weight change against the clock-driven rule
    function change(Rule; kw...)
        pre, post = Identity(N = 1, VFT = Vector{Float64}), Identity(N = 1, VFT = Vector{Float64})
        syn = SpikingSynapse(pre, post, :g; conn = ones(1, 1), LTPParam = Rule(; FT = Float64, A_LTD = 0.0, A_LTP = 1e-4, θ_LTP = -55.0, τx = 0.13, kw...))
        syn.v_post = [-50.0]
        T = Time{Float64}()
        for n in 1:200
            pre.g[1] = n % 7 == 0
            train!([pre, post], [syn], _RC.AbstractStimulus[], 0.125, T)
        end
        return plasticity_value(syn, :W)[1] - 1, syn
    end
    dense, _ = change(vSTDPDenseParameter)
    for epoch in (1, 10, 25)
        @test change(vSTDPParameter; epoch)[1] ≈ dense rtol = 1e-4
    end
    # the usual time steps keep the epoch as it is given: 10 τx = 1200 steps
    syn = SpikingSynapse(Identity(N = 1), Identity(N = 1), :g; conn = ones(1, 1), LTPParam = vSTDPParameter())
    _RC._ev_check!(syn, syn.LTPVars, syn.LTPParam, 0.125f0)
    @test syn.LTPVars.cache[8] == 1200
end
