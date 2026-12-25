#=
Order of the components of a model, and draws from the random stream
====================================================================

Purpose: the stimuli of a model draw from one random stream, one after the other. Their order depends on their names and keys only, so adding a
component that draws nothing changes no result, and assembling a model draws nothing. The rules that act on whole synapses run after the synapses.

Inputs: models with stimuli of the same name.
Outputs: test results.
=#
using SNNModels
using Test
using Random
@load_units

# `n` Poisson stimuli with the same default name, and `nextra` empty spike lists that share another name
function model_with_stimuli(n, nextra; reversed = false)
    Random.seed!(1)
    E = IF(N = 100, name = "E")
    keys_ = [Symbol("s", i) for i in 1:n]
    stims = [Stimulus(PoissonFixed(rate = 0.1f0 * i, μ = 5.0f0), E, :ge) for i in 1:n]
    order = reversed ? (n:-1:1) : (1:n)
    extra = (; (Symbol("zz", i) => SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeParameter(Float64[], Int[]), name = "zz") for i in 1:nextra)...)
    monitor!(E, :fire)
    return compose(; E, extra..., (; zip(keys_[order], stims[order])...)..., silent = true, name = "model")
end
run_model(model) = (Random.seed!(2); sim!(model; duration = 100ms); spiketimes(model.pop.E))
poisson_keys(model) = filter(k -> startswith(string(k), "s"), collect(keys(model.stim)))

@testset "Stimuli of the same name are ordered by their key" begin
    expected = sort([Symbol("s", i) for i in 1:10])
    reference = model_with_stimuli(10, 0)
    @test poisson_keys(reference) == expected
    spikes = run_model(reference)
    @test sum(length, spikes) > 100
    for (nextra, reversed) in ((8, false), (30, false), (0, true), (8, true))
        model = model_with_stimuli(10, nextra; reversed)
        @test poisson_keys(model) == expected
        @test run_model(model) == spikes
    end
    # the name comes first
    E = IF(N = 2)
    named(name) = Stimulus(PoissonFixed(rate = 1.0), E, :ge; name)
    @test keys(compose(; E, a = named("z"), b = named("m"), c = named("m"), silent = true).stim) == (:b, :c, :a)
end

@testset "Rules on whole synapses run after all synapses" begin
    # one potentiation in the second step: with a normalisation in every step, the total weight at the end of each step is the initial one
    function total_weight(name)
        pre, post = Identity(N = 2), Identity(N = 1)
        syn = SpikingSynapse(pre, post, :g; conn = fill(5.0, 1, 2), LTPParam = STDPGerstner(A_pre = 1.0, A_post = 0.0))
        rule = SynapseNormalization([syn]; param = MultiplicativeNorm(τ = 0.125ms))
        model = compose(; pre, post, syn, NamedTuple{(name,)}((rule,))..., silent = true)
        n = Ref(0)
        input(; kwargs...) = (n[] += 1; n[] == 2 && (pre.g[1] = 1); post.g[1] = n[] == 3)
        train!(; model, duration = 0.375ms, perturbation! = input)
        return sum(syn.W)
    end
    @test total_weight(:znorm) ≈ 10
    @test total_weight(:norm) ≈ 10

    E, I = IF(N = 10), IF(N = 10)
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.5, μ = 1.0))
    IE = SpikingSynapse(I, E, :gi; conn = (p = 0.5, μ = 1.0))
    a_norm = SynapseNormalization([EI]; param = AdditiveNorm(τ = 1ms))
    b_turnover = MetaPlasticity(RandomTurnover(τ = 1.0f0), EI)
    scaling = AggregateScaling(10, [IE]; param = AggregateScalingParameter(10, 5Hz))
    inner = compose(; E, I, IE, a_norm, EI, silent = true)
    @test keys(inner.syn) == (:EI, :IE, :a_norm)
    @test keys(compose(inner; scaling, b_turnover, silent = true).syn) == (:EI, :IE, :a_norm, :b_turnover, :scaling)
end

@testset "Assembling and saving a model draws no random number" begin
    E = IF(N = 5)
    next_draws() = rand(copy(Random.default_rng()), 5)
    expected = next_draws()
    model = compose(; E, silent = true)
    @test next_draws() == expected
    @test length(model.name) == 10 && model.name != compose(; E, silent = true).name       # still a new name each time
    mktempdir() do path
        save_config(; path, config = (a = 1,))
        SNNsave(model; path, name = "model", info = (a = 1,))
    end
    @test next_draws() == expected
end
true
