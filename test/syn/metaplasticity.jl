using SNNModels
using Test
using Random
@load_units

@testset "Metaplasticity" begin

    @testset "MultiplicativeNorm / AdditiveNorm — constructors" begin
        mn = MultiplicativeNorm(τ = 100ms)
        @test mn isa MultiplicativeNorm
        @test mn.τ ≈ 100ms

        an = AdditiveNorm(τ = 200ms)
        @test an isa AdditiveNorm
        @test an.τ ≈ 200ms
    end

    @testset "SynapseNormalization — MultiplicativeNorm" begin
        E  = IF(N = 20)
        s1 = SpikingSynapse(E, E, :ge; conn = (p = 0.5f0, μ = 1.0f0))
        s2 = SpikingSynapse(E, E, :ge; conn = (p = 0.3f0, μ = 0.5f0))
        norm = SynapseNormalization([s1, s2]; param = MultiplicativeNorm(τ = 100ms))
        @test norm isa SynapseNormalization
        @test length(norm.W0) == E.N
        @test length(norm.W1) == E.N
        @test norm.targets[:post] == E.id
        @test length(norm.targets[:synapses]) == 2
    end

    @testset "SynapseNormalization — AdditiveNorm" begin
        E  = IF(N = 15)
        s  = SpikingSynapse(E, E, :ge; conn = (p = 0.5f0, μ = 1.0f0))
        norm = SynapseNormalization([s]; param = AdditiveNorm(τ = 200ms))
        @test norm isa SynapseNormalization
        @test length(norm.W0) == E.N
    end

    @testset "SynapseNormalization — rejects different post populations" begin
        E = IF(N = 10)
        I = IF(N = 10)
        s1 = SpikingSynapse(E, E, :ge; conn = (p = 0.5f0, μ = 1.0f0))
        s2 = SpikingSynapse(E, I, :ge; conn = (p = 0.5f0, μ = 1.0f0))
        @test_throws AssertionError SynapseNormalization([s1, s2]; param = MultiplicativeNorm(τ = 100ms))
    end

    @testset "SynapseNormalization — W0 sums initial weights" begin
        E = IF(N = 10)
        I = IF(N = 10)
        # use distinct pre/post to avoid diagonal removal (pre==post zeros autapses)
        s = SpikingSynapse(E, I, :ge; conn = (p = 1.0f0, μ = 1.0f0))
        norm = SynapseNormalization([s]; param = MultiplicativeNorm(τ = 100ms))
        # full connectivity, μ=1 → each post neuron receives N pre connections each of weight 1
        @test all(norm.W0 .≈ E.N)
    end

    @testset "SynapseNormalization — step equals the reference loops" begin
        # Reference: the explicit per-neuron loops of the normalization step (sequential sums).
        function reference_step(syn, W0, additive)
            rowptr, index = syn.rowptr, syn.index
            W = copy(syn.W)
            N = length(rowptr) - 1
            W1 = zeros(Float32, N)
            for i in 1:N, j in rowptr[i]:(rowptr[i+1]-1)
                W1[i] += W[index[j]]
            end
            for i in 1:N
                n = rowptr[i+1] - rowptr[i]
                μ = additive ? (n > 0 ? (W0[i] - W1[i]) / n : 0.0f0) : (W1[i] > 0 ? W0[i] / W1[i] : 1.0f0)
                for j in rowptr[i]:(rowptr[i+1]-1)
                    W[index[j]] = additive ? W[index[j]] + μ : W[index[j]] * μ
                end
            end
            return W
        end
        for param in (MultiplicativeNorm(τ = 20ms), AdditiveNorm(τ = 20ms))
            Random.seed!(11)
            E = IF(N = 200, name = "E")
            EE = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 2.0), LTPParam = STDPGerstner())
            stim = PoissonStimulus(E, :ge; param = PoissonFixed(rate = 2kHz))
            norm = SynapseNormalization([EE]; param)
            model = compose(; E, EE, stim, norm, silent = true)
            train!(model; duration = 100ms)
            SNNModels.ensure_transpose!(EE)
            Wref = reference_step(EE, norm.W0, param isa AdditiveNorm)
            SNNModels.plasticity!(norm, param)
            @test EE.W == Wref
        end
    end

    @testset "AggregateScalingParameter — constructor" begin
        p = AggregateScalingParameter(10, 5Hz; τ = 10ms, τa = 100ms, τe = 100ms)
        @test p isa AggregateScalingParameter
        @test length(p.Y) == 10
        @test p.τ  ≈ 10ms
        @test p.τa ≈ 100ms
        @test p.Wmax ≈ 250pF
    end

    @testset "AggregateScalingParameter — positional Wmax" begin
        p = AggregateScalingParameter(10, 5Hz; Wmin = 1pF, Wmax = 100pF)
        @test p.Wmax == 100f0 * pF
        @test p.Wmax isa Float32
        @test p.Wmin == 1f0 * pF
        @test length(p.Y) == 10
        # same result as the keyword form
        q = AggregateScalingParameter(; τa = 100ms, τe = 100ms, Y = fill(Float32(5Hz), 10), Wmin = 1pF, Wmax = 100pF)
        @test (p.τ, p.τa, p.τe, p.Y, p.Wmin, p.Wmax) == (q.τ, q.τa, q.τe, q.Y, q.Wmin, q.Wmax)
    end

    @testset "RandomTurnover — constructor" begin
        rt = RandomTurnover(rate = 0.01f0, threshold = 0.1f0)
        @test rt isa RandomTurnover
        @test rt.rate      ≈ 0.01f0
        @test rt.threshold ≈ 0.1f0
    end

    @testset "ActivityDependentTurnover — constructor" begin
        at = ActivityDependentTurnover(rate = 0.01f0, fraction = 0.05f0)
        @test at isa ActivityDependentTurnover
        @test at.fraction ≈ 0.05f0
    end

    @testset "ActivityDependentTurnover — keyword constructor is concrete (Float32)" begin
        # mixed literal types (Int default of `rate`, Float64 and Float32 values) must not give the parameter `{Any}`
        forms = (ActivityDependentTurnover(rate = 1), ActivityDependentTurnover(rate = 0.01), ActivityDependentTurnover(τ = 50ms),
                 ActivityDependentTurnover(τ = 50.0, fraction = 0.2, μ = 2), ActivityDependentTurnover(rate = 1 // 100))
        for at in forms
            @test at isa ActivityDependentTurnover{Float32}
            @test isconcretetype(typeof(at))
            @test all(f -> getfield(at, f) isa Float32, fieldnames(typeof(at)))
        end
        @test ActivityDependentTurnover(τ = 50.0, μ = 2).μ === 2.0f0

        # the explicit form keeps working
        explicit = ActivityDependentTurnover{Float32}(-1.0f0, 50.0f0, 0.1f0, 250.0f0, 250.0f0, 3.0f0)
        @test explicit == ActivityDependentTurnover(τ = 50.0f0)
        @test ActivityDependentTurnover{Float64}(-1.0, 50.0, 0.1, 250.0, 250.0, 3.0) isa ActivityDependentTurnover{Float64}
    end

    @testset "ActivityDependentTurnover — steps without rewiring do not allocate; rewiring equals the explicit form" begin
        function build_turnover(param)
            Random.seed!(3)
            E = IF(N = 30)
            syn = SpikingSynapse(E, E, :ge; conn = (p = 0.3f0, μ = 1.0f0))
            return syn, MetaPlasticity(param, syn)
        end
        kw_param = ActivityDependentTurnover(rate = 0.02, fraction = 0.2, μ = 2)      # Float64 literals, mixed with the Int default
        ex_param = ActivityDependentTurnover{Float32}(0.02f0, 1 / 0.02f0, 0.2f0, 250.0f0, 250.0f0, 2.0f0)
        @test kw_param == ex_param

        # no allocation in a step that does not rewire (step 1 of a period of 50 ms = 400 steps)
        syn, to = build_turnover(kw_param)
        T = SNNModels.Time()
        update_time!(T, 0.125f0)      # step 1: the rewiring is due at multiples of τ / dt = 400 steps
        SNNModels.plasticity!(to, to.param, 0.125f0, T)
        @test (@allocated SNNModels.plasticity!(to, to.param, 0.125f0, T)) == 0

        # the same weights and targets after steps that rewire
        results = map((kw_param, ex_param)) do param
            syn, to = build_turnover(param)
            T = SNNModels.Time()
            Random.seed!(11)
            for step in 1:900
                syn.fireJ .= rand(Float32, length(syn.fireJ)) .< 0.05
                syn.fireI .= rand(Float32, length(syn.fireI)) .< 0.05
                SNNModels.plasticity!(to, to.param, 0.125f0, T)
                update_time!(T, 0.125f0)
            end
            (copy(syn.I), copy(syn.W))
        end
        @test results[1] == results[2]
    end

    @testset "constructors read synced weights (event-driven vSTDPParameter)" begin
        # `W` of an event-driven vSTDP synapse is stale between syncs: the constructors must sync first
        function build_vs()
            dt = 0.125f0; nsteps = 4000
            clock = accumulate((a, _) -> a + dt, 1:nsteps; init = 0.0f0)
            rng = SNNModels.Random.MersenneTwister(4)
            idx = [(k, i) for k in 1:nsteps-1 for i in 1:40 if rand(rng) < 40 * dt * 1e-3]
            src  = Identity(N = 40, name = "src")
            post = IF(N = 20, param = IFParameter(El = -49mV), name = "post")
            stim = SpikeTimeStimulusIdentity(src, :g, param = SpikeTimeParameter(Float32.(clock[first.(idx)]), last.(idx)), name = "stim")
            B = SpikingSynapse(src, post, :ge; conn = (p = 0.5, μ = 2.0), LTPParam = vSTDPParameter(θ_LTD = -60.0f0, θ_LTP = -55.0f0, A_LTP = 5f-3, A_LTD = 1f-3), name = "B")
            return compose(; src, post, B, stim, silent = true), B
        end
        rowsums(B) = (Wc = Float64.(plasticity_value(B, :W)); w = zeros(20); for (s_, i_) in enumerate(B.I); w[i_] += Wc[s_]; end; w)
        m, B = build_vs(); train!(m, 400ms)
        @test maximum(abs.(Float64.(B.W) .- Float64.(plasticity_value(B, :W)))) > 1f-4   # the premise: W is stale here
        nrm = SynapseNormalization([B]; param = MultiplicativeNorm(τ = 100ms))
        @test nrm.W0 ≈ rowsums(B) atol = 1e-4
        m, B = build_vs(); train!(m, 400ms)
        agg = AggregateScaling(20, [B]; param = AggregateScalingParameter(20, 5Hz))
        @test agg.WT ≈ rowsums(B) atol = 1e-4
    end

end
true
