# `sim!` after `train!` delivers the current weights of a rule that defers its weight changes (`vSTDPParameter`), and changes no value of the rule.
using SNNModels
using Test
@load_units

# one presynaptic spike in the last phase; returns the input that it gives, and the synapse
function _sim_after_train(Rule; delay = nothing, run! = sim!)
    pre, post = Identity(N = 1), Identity(N = 3)
    delays = isnothing(delay) ? (;) : (; delay_dist = SNNModels.Dirac(delay))
    syn = SpikingSynapse(pre, post, :g; conn = [1.0; 2.0; 3.0;;], LTPParam = Rule(A_LTD = 0.0, A_LTP = 1e-2, θ_LTP = -55.0), delays...)
    syn.v_post = [-50.0f0, -48.0f0, -52.0f0]
    model = compose(; pre, post, syn, silent = true)
    n = Ref(0)
    train!(; model, duration = 12.5ms, perturbation! = (; kw...) -> (n[] += 1; n[] == 2 && (pre.g[1] = 1)))
    weights, x = copy(plasticity_value(syn, :W)), copy(plasticity_value(syn, :LTPVars, :x, 0))
    u, v = copy(syn.LTPVars.u), copy(syn.LTPVars.v)
    input, n[] = zeros(3), 0
    hook!(; kw...) = (n[] += 1; input .+= post.g; n[] == 1 && (pre.g[1] = 1))
    run!(; model, duration = 5ms, perturbation! = hook!)
    unchanged = (plasticity_value(syn, :W), plasticity_value(syn, :LTPVars, :x, 0), syn.LTPVars.u, syn.LTPVars.v) == (weights, x, u, v)
    return input, weights, unchanged
end

@testset "sim! after train!: $Rule, delay $delay" for Rule in (vSTDPParameter, vSTDPDenseParameter), delay in (nothing, 1.0)
    input, weights, unchanged = _sim_after_train(Rule; delay)
    @test all(weights .> [1.1, 2.1, 3.1])                 # the rule has changed the weights
    @test input ≈ weights && unchanged
end

@testset "train! goes on after sim! as the clock-driven rule does" begin
    function weights_after(Rule)
        pre, post = Identity(N = 1, VFT = Vector{Float64}), Identity(N = 1, VFT = Vector{Float64})
        syn = SpikingSynapse(pre, post, :g; conn = ones(1, 1), LTPParam = Rule(FT = Float64, A_LTD = 1e-3, A_LTP = 1e-2, θ_LTP = -55.0))
        syn.v_post = [-50.0]
        model, n = compose(; pre, post, syn, silent = true), Ref(0)
        hook!(; kw...) = (n[] += 1; n[] % 40 == 2 && (pre.g[1] = 1))
        for _ in 1:4
            train!(; model, duration = 12.5ms, perturbation! = hook!)
            sim!(; model, duration = 5ms, perturbation! = hook!)
            sim!(; model, duration = 5ms, perturbation! = hook!)
        end
        return plasticity_value(syn, :W)[1]
    end
    @test weights_after(vSTDPParameter) ≈ weights_after(vSTDPDenseParameter) rtol = 1e-10
end
