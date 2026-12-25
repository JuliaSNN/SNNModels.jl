using SNNModels
using Test

@testset "BalancedStimulus" begin
    # Create the post population
    E = IF(; N = 3200, param = IFParameter(; El = -49mV))

    # Test BalancedParameter constructor with default parameters
    @testset "BalancedParameter with default parameters" begin
        param = BalancedParameter()
        @test param.kIE ≈ 1.0
        @test param.β ≈ 0.0
        @test param.τ ≈ 50.0ms
        @test param.r0 ≈ 1kHz
        @test param.wIE ≈ 1.0
        @test param.same_input == false
    end

    # Test BalancedParameter constructor with custom parameters
    @testset "BalancedParameter with custom parameters" begin
        param = BalancedParameter(;
            kIE = 2.0,
            β = 0.1,
            τ = 100.0ms,
            r0 = 2kHz,
            wIE = 2.0,
            same_input = true,
        )
        @test param.kIE ≈ 2.0
        @test param.β ≈ 0.1
        @test param.τ ≈ 100.0ms
        @test param.r0 ≈ 2kHz
        @test param.wIE ≈ 2.0
        @test param.same_input == true
    end

    # Test BalancedStimulus constructor with default parameters
    @testset "BalancedStimulus with default parameters" begin
        param = BalancedParameter()
        stim = BalancedStimulus(E, :ge, :gi; param = param)
        @test stim.param == param
        @test stim.N == E.N
        @test stim.targets[:pre] == :BalancedStim
        @test stim.targets[:post] == E.id
        @test stim.r ≈ ones(Float32, E.N) * param.r0
        @test stim.noise ≈ zeros(Float32, E.N)
        @test stim.ge ≈ zeros(Float32, E.N)
        @test stim.gi ≈ zeros(Float32, E.N)
    end

    # Test BalancedStimulus constructor with custom parameters
    @testset "BalancedStimulus with custom parameters" begin
        param = BalancedParameter(;
            kIE = 2.0,
            β = 0.1,
            τ = 100.0ms,
            r0 = 2kHz,
            wIE = 2.0,
            same_input = true,
        )
        stim = BalancedStimulus(E, :ge, :gi; param = param)
        @test stim.param == param
        @test stim.N == E.N
        @test stim.targets[:pre] == :BalancedStim
        @test stim.targets[:post] == E.id
        @test stim.r ≈ ones(Float32, E.N) * param.r0
        @test stim.noise ≈ zeros(Float32, E.N)
        @test stim.ge ≈ zeros(Float32, E.N)
        @test stim.gi ≈ zeros(Float32, E.N)
    end

    # Test Stimulus constructor with BalancedParameter
    @testset "Stimulus with BalancedParameter" begin
        param = BalancedParameter(;
            kIE = 2.0,
            β = 0.1,
            τ = 100.0ms,
            r0 = 2kHz,
            wIE = 2.0,
            same_input = true,
        )
        stim = Stimulus(param, E, :ge)
        @test stim.param == param
        @test stim.N == E.N
        @test stim.targets[:pre] == :BalancedStim
        @test stim.targets[:post] == E.id
        @test stim.r ≈ ones(Float32, E.N) * param.r0
        @test stim.noise ≈ zeros(Float32, E.N)
        @test stim.ge ≈ zeros(Float32, E.N)
        @test stim.gi ≈ zeros(Float32, E.N)
    end

    # Test stimulate! method with BalancedStimulus
    @testset "stimulate! with BalancedStimulus" begin
        param = BalancedParameter(;
            kIE = 2.0,
            β = 0.1,
            τ = 100.0ms,
            r0 = 2kHz,
            wIE = 2.0,
            same_input = true,
        )
        stim = BalancedStimulus(E, :ge, :gi; param = param)
        time = Time()
        dt = 0.001f0
        stimulate!(stim, param, time, dt)
        @test stim.fire isa Vector{Bool}
        @test stim.ge isa Vector{Float32}
        @test stim.gi isa Vector{Float32}
    end

    # Test simulate with composed model
    @testset "Simulate with composed model" begin
        param = BalancedParameter(;
            kIE = 2.0,
            β = 0.1,
            τ = 100.0ms,
            r0 = 2kHz,
            wIE = 2.0,
            same_input = true,
        )
        stim = BalancedStimulus(E, :ge, :gi; param = param)
        model = compose(E = E, S = stim, silent = true)
        monitor!(E, [:fire, :ge, :gi])
        sim!(model; duration = 1s)
        @test true
    end
end
true

@testset "BalancedStimulus runs with defaults; rates per neuron" begin
    for same_input in (false, true)
        P = IF(N = 50)
        param = BalancedParameter(r0 = 1kHz, kIE = 0.5, same_input = same_input)
        stim = Stimulus(param, P, :ge)
        @test stim.ge !== stim.gi
        T = SNNModels.Time()
        dt = 0.125f0
        nsteps = 4000
        for _ = 1:nsteps
            SNNModels.stimulate!(stim, stim.param, T, dt)
        end
        rate_e = stim.ge ./ (nsteps * dt)   # w = 1: summed draws per ms
        rate_i = stim.gi ./ (nsteps * dt)
        @test all(rate_e .> 0.5)            # every neuron is driven
        @test 0.9 < sum(rate_e) / 50 < 1.6  # r0 = 1/ms, adaptive offset relaxes from 1.5 r0
        @test isapprox(sum(rate_i) / 50, 0.5; rtol = 0.05)
    end
    P = IF(N = 5)
    @test BalancedStimulus(P, :ge, :gi; param = 2kHz).param.r0 ≈ 2kHz
    @test_throws ArgumentError Stimulus(BalancedParameter(), P, :foo)
    @test sim!([P], [EmptySynapse()], [Stimulus(BalancedParameter(), P, :ge)]; duration = 10ms) isa SNNModels.Time
end

# ── onto the receptors of a population that stores them as rows of a matrix ───

using Random

# A GLIF population with `AlphaCurrentSynapse` has the receptors `:r1`, `:r2` as views of the rows of one matrix: the stimulus must
# write into that memory (a private copy of the view would lose the input without a message).
@testset "BalancedStimulus onto receptor views" begin
    alpha_population(; N = 12) = GLIF(N = N, param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0]))
    param = BalancedParameter(r0 = 2kHz, w = 0.5, kIE = 1.0)
    dt = 0.125f0

    @testset "the targets are the memory of the population" begin
        G = alpha_population()
        stim = BalancedStimulus(G, :r1, :r2; param)
        @test stim.ge isa SubArray && stim.gi isa SubArray
        @test Base.mightalias(stim.ge, G.receptors.r1)
        @test Base.mightalias(stim.gi, G.receptors.r2)
        @test Base.mightalias(stim.ge, receptor_matrix(G)) && !Base.mightalias(stim.ge, stim.gi)
    end

    @testset "the input arrives and equals that of plain-vector targets" begin
        G = alpha_population()
        P = IF(N = 12)
        stim_view = BalancedStimulus(G, :r1, :r2; param)
        stim_vector = BalancedStimulus(P, :ge, :gi; param)
        @test stim_vector.ge isa Vector{Float32}

        # same random stream for both: the same operations on the same numbers
        Random.seed!(7)
        stimulate!(stim_view, param, SNNModels.Time(), dt)
        Random.seed!(7)
        stimulate!(stim_vector, param, SNNModels.Time(), dt)

        @test any(>(0), G.receptors.r1) && any(>(0), G.receptors.r2)      # the input arrived in the memory of the population
        @test G.receptors.r1 == P.receptors.glu
        @test G.receptors.r2 == P.receptors.gaba
        # each spike adds `w` (excitatory) or `w * wIE` (inhibitory), so every entry is a multiple of it
        @test all(x -> x ≈ round(x / param.w) * param.w, G.receptors.r1)
    end

    @testset "the potential of the population changes in a run" begin
        G = alpha_population()
        stim = Stimulus(BalancedParameter(r0 = 2kHz, w = 5.0), G, :r1, :r2)
        monitor!(G, :v)
        sim!(model = compose(; G, stim, silent = true), duration = 50ms)
        v = record(G, :v)
        @test maximum(v) > minimum(v)          # a lost input leaves the potential exactly constant
    end

    @testset "plain-vector targets keep their type and do not allocate" begin
        P = IF(N = 12)
        stim = BalancedStimulus(P, :ge, :gi; param)
        @test typeof(stim) <: BalancedStimulus{Vector{Float32},Int32,Vector{Float32},Vector{Float32}}
        T = SNNModels.Time()
        stimulate!(stim, param, T, dt)
        @test (@allocated stimulate!(stim, param, T, dt)) == 0
    end
end

# The statistics given in the docstring of BalancedParameter
@testset "Rate noise and initial transient, dt = $dt" for dt in (0.1f0, 0.4f0)
    Random.seed!(1)
    τ, N = 50.0, 2000
    E = IF(; N)
    stim = Stimulus(BalancedParameter(r0 = 1.0f0, β = 0.0f0), E, :ge, :gi)
    T = Time()
    steps_per_s = round(Int, 1000 / dt)
    received(target) = (n = sum(Float64, target); fill!(target, 0); n / (N * 1000))        # spikes per ms and neuron, in 1 s

    for _ in 1:steps_per_s
        stimulate!(stim, stim.param, T, dt)
    end
    # r^E(t) = r0 (1 + exp(-t / 400) / 2) : 1.1836 on average in the first second, 1 + 0.2 (1 - exp(-2.5)) exp(-2.5 k) in second k
    @test abs(received(stim.ge) - (1 + 0.2 * (1 - exp(-2.5)))) < 5 * sqrt(1.2 / (N * 1000)) + 0.002
    @test abs(received(stim.gi) - 1) < 5 * sqrt(1 / (N * 1000))

    for _ in 1:4*steps_per_s
        stimulate!(stim, stim.param, T, dt)
    end
    @test all(r -> abs(r - 0.5) < 0.001, stim.r)                                          # the stationary offset is r0 / 2
    # 2000 independent values of the stationary noise
    sd = sqrt(dt / (12 * (2τ - dt)))
    @test abs(sqrt(sum(abs2, stim.noise) / N) - sd) < 5 * sd / sqrt(2N)
end
