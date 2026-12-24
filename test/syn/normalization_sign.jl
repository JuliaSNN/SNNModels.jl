# SynapseNormalization with negative weights: the sum of the absolute values is kept, no weight changes its sign.
using SNNModels
using Test
using Random
@load_units

# target taken from the weights `W`, then the weights change to `changed` and one normalization follows
function _sign_step(param, W, changed; two = false)
    pre, post = Identity(N = size(W, 2)), Identity(N = size(W, 1))
    syns = [SpikingSynapse(pre, post, :g; conn = W)]
    two && push!(syns, SpikingSynapse(pre, post, :g; conn = -W))
    norm = SynapseNormalization(syns; param)
    foreach(s -> s.W .= vec(changed) .* (s === syns[1] ? 1 : -1), syns)
    SNNModels.plasticity!(norm, param)
    return [reshape(copy(s.W), size(W)) for s in syns]
end

@testset "normalization of negative and mixed weights" begin
    mult, add = MultiplicativeNorm(τ = 1ms), AdditiveNorm(τ = 1ms)
    # negative weights as positive ones
    W, changed = [1.0 2.0; 3.0 5.0], [2.0 3.0; 1.0 4.0]
    for param in (mult, add)
        @test _sign_step(param, -W, -changed)[1] == -_sign_step(param, W, changed)[1]
    end
    @test _sign_step(mult, -W, -changed)[1] ≈ -[2 3; 1 4] .* [3 / 5, 8 / 5]
    @test _sign_step(add, -W, -changed)[1] ≈ -([2 3; 1 4] .+ [-1.0, 1.5])

    # mixed signs: 7 of absolute input, changed to 7.9
    @test _sign_step(mult, [3.0 -4.0], [4.0 -3.9])[1] ≈ [4.0 -3.9] .* (7 / 7.9)
    @test _sign_step(add, [3.0 -4.0], [4.0 -3.9])[1] ≈ [3.55 -3.45]
    # signed sum zero, on two synapses of opposite sign
    a, b = _sign_step(mult, W, changed; two = true)
    @test a ≈ changed .* [3 / 5, 8 / 5] && b == -a

    # the factor is positive and the sum is restored for random weights
    Random.seed!(3)
    W, changed = randn(20, 30), randn(20, 30)
    out = _sign_step(mult, W, changed)[1]
    @test sign.(out) == sign.(changed)
    @test vec(sum(abs, out; dims = 2)) ≈ vec(sum(abs, W; dims = 2)) rtol = 1e-5
end

@testset "additive normalization: a weight that reaches 0 stays there and keeps its sign" begin
    pre, post = Identity(N = 3), Identity(N = 1)
    for s in (1, -1)
        syn = SpikingSynapse(pre, post, :g; conn = s .* [1.0 1.0 1.0])
        norm = SynapseNormalization([syn]; param = AdditiveNorm(τ = 1ms))
        syn.W .= s .* [0.1, 3.0, 4.0]                       # sum 7.1, target 3: offset -4.1/3
        SNNModels.plasticity!(norm, norm.param)
        @test syn.W ≈ s .* [0, 3 - 4.1 / 3, 4 - 4.1 / 3] atol = 1e-6
        foreach(_ -> SNNModels.plasticity!(norm, norm.param), 1:100)
        @test sum(abs, syn.W) ≈ 3 rtol = 1e-5
        syn.W .*= 0.5f0                                     # growth: the weight that was at 0 grows with its old sign
        SNNModels.plasticity!(norm, norm.param)
        @test all(>(0), s .* syn.W)
    end
end
