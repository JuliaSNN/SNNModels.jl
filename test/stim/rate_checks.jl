#=
Rates of the Poisson sources
============================

Purpose: a rate that is not a finite number >= 0 is an error, a vector of rates has one entry per neuron, and a source that draws at most one
spike per step warns when `rate * dt > 1`. The checks are made at construction and at the start of a run.

Inputs: Poisson populations, stimuli and layers with wrong rates.
Outputs: test results.
=#
using SNNModels
using Test
using SNNModels.Logging
@load_units

warnings(f) = (logger = TestLogger(min_level = Logging.Warn); with_logger(f, logger); [r.message for r in logger.logs])
saturated(messages) = count(m -> occursin("at most one spike per step", m), messages)
run_population(p) = sim!([p]; duration = 1ms)

@testset "NaN, infinite and negative rates: $rate" for rate in (NaN, Inf, -1.0)
    @test_throws ArgumentError PoissonFixed(; rate)
    @test_throws ArgumentError PoissonInterval(; rate, intervals = [[0.0, 1.0]])
    @test_throws ArgumentError PoissonLayer(; rate, N = 3)
    @test_throws ArgumentError PoissonLayer(rate; N = 3)
    @test_throws ArgumentError PoissonLayerHet(; rates = [1.0, rate, 1.0], N = 3)
    @test_throws ArgumentError BalancedParameter(r0 = rate)
    @test_throws ArgumentError BalancedParameter(kIE = rate)
    @test_throws ArgumentError run_population(PoissonPopulation(N = 3, param = PoissonParameter(rate)))
    @test_throws ArgumentError run_population(PoissonPopulation(N = 3, param = PoissonParameter([1.0, rate, 1.0])))
    @test_throws ArgumentError run_population(VariablePoisson(N = 3, param = VariablePoissonParameter(r0 = rate)))

    # rates changed after the construction
    E = IF(N = 3)
    stim = Stimulus(PoissonFixed(rate = 1.0), E, :ge)
    @test_throws ArgumentError set_variable!(stim, :rate, rate)
    @test stim.param.rate == 1
    stim.param.rate = rate
    @test_throws ArgumentError sim!([E], AbstractConnection[], AbstractStimulus[stim]; duration = 1ms)
    layer = Stimulus(PoissonLayerHet(N = 3, rates = ones(3)), E, :ge; conn = (p = 1.0, μ = 1.0))
    @test_throws ArgumentError set_variable!(layer, :rates, [1.0, rate, 1.0])
    @test layer.param.rates == ones(3)
end

@testset "Rates given as a function of time" begin
    variable_rate(f) = (E = IF(N = 3); stim = Stimulus(PoissonVariable(variables = Dict{Symbol,Any}(), rate = f), E, :ge);
                        sim!([E], AbstractConnection[], AbstractStimulus[stim]; duration = 1ms); E)
    @test_throws ArgumentError variable_rate((t, v) -> NaN)
    @test_throws ArgumentError variable_rate((t, v) -> t > 0.5 ? Inf : 0.0)
    @test variable_rate((t, v) -> -1.0) isa IF       # a function may go below 0: no input there
end

@testset "One rate per neuron" begin
    @test_throws ArgumentError PoissonLayerHet(N = 3, rates = ones(4))
    @test_throws ArgumentError PoissonLayerHet(N = 3, rates = ones(2))
    for n in (2, 4)
        @test_throws ArgumentError run_population(PoissonPopulation(N = 3, param = PoissonParameter(ones(n))))
    end
end

@testset "At most one spike per step: one warning when rate * dt > 1" begin
    # rate in spikes per ms, dt = 0.125 ms: the limit is 8
    for (rate, expected) in ((7.9, 0), (8.1, 1))
        homogeneous(name) = PoissonPopulation(; N = 3, param = PoissonParameter(rate), name)
        heterogeneous(name) = PoissonPopulation(; N = 3, param = PoissonParameter([0.1, rate, 0.1]), name)
        for (k, population) in enumerate((homogeneous, heterogeneous))
            p = population("saturated $rate $k")
            @test saturated(warnings(() -> (run_population(p); run_population(p)))) == expected
        end
        @test saturated(warnings(() -> run_population(VariablePoisson(N = 3, param = VariablePoissonParameter(r0 = 3 * rate), name = "v $rate")))) == expected
        for (k, param) in enumerate((PoissonLayer(; rate, N = 3), PoissonLayerHet(rates = [0.1, rate, 0.1], N = 3)))
            E = IF(N = 3)
            layer = Stimulus(param, E, :ge; conn = (p = 1.0, μ = 0.0001), name = "saturated layer $rate $k")
            @test saturated(warnings(() -> sim!([E], AbstractConnection[], AbstractStimulus[layer]; duration = 1ms))) == expected
        end
        @test saturated(warnings(() -> sample_spikes(1, fill(1000 * rate, 5), 0.0:1.0:4.0; dt = 0.125))) == expected
    end
    # counts drawn from the Poisson distribution have no limit
    E = IF(N = 3)
    stim = Stimulus(PoissonFixed(rate = 100.0, μ = 0.0001), E, :ge)
    @test saturated(warnings(() -> sim!([E], AbstractConnection[], AbstractStimulus[stim]; duration = 1ms))) == 0
end

@testset "The checks add no allocation to a step" begin
    E = IF(N = 100)
    variable = PoissonVariable(variables = Dict{Symbol,Any}(), rate = (t, v) -> 1.0f0)
    silent = PoissonVariable(variables = Dict{Symbol,Any}(), rate = (t, v) -> 0.0f0)
    allocated(stim, param, T) = (stimulate!(stim, param, T, 0.125f0); @allocated stimulate!(stim, param, T, 0.125f0))
    fixed = Stimulus(PoissonFixed(rate = 1.0), E, :ge)
    layer = Stimulus(PoissonLayer(rate = 1.0, N = 100), E, :ge; conn = (p = 0.1, μ = 1.0))
    @test allocated(fixed, fixed.param, Time()) == 0
    @test allocated(layer, layer.param, Time()) == 0
    # the call of a user function allocates its result; a step without input adds nothing to it
    @test allocated(Stimulus(silent, E, :ge), silent, Time()) <= allocated(Stimulus(variable, E, :ge), variable, Time())
end
true
