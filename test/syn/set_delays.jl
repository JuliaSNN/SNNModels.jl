# Transmission delays: a delay of k steps arrives k steps after the emission, `set_delays!`, checks at construction, spikes in flight when the
# delays or the synapses change.
using SNNModels
using Test
using Random
using Distributions: Dirac, Normal, Uniform, truncated
@load_units

const _SD = SNNModels

# Steps (counted from the emission in step 1) and sizes of the inputs of the second population. `change!(syn, n)` runs before step n and returns the synapse.
function _arrivals(pre, post, syn, nsteps; dt = 0.125f0, change! = (syn, n) -> syn, plastic = false, target = p -> sum(p.g))
    T, out = Time(), Tuple{Int,Float64}[]
    step! = plastic ? train! : sim!
    for n in 1:nsteps
        syn = change!(syn, n)
        pre.g .= n == 1
        post.g .= 0
        step!([pre, post], [syn], _SD.AbstractStimulus[], dt, T)
        # the relay has read (and cleared) `g` before the delivery: what is there now is the input of this step
        target(post) > 0 && push!(out, (n - 1, target(post)))
    end
    return out
end

@testset "a delay of k steps is k steps, dt = $dt" for dt in (0.1, 0.05, 0.025, 0.02, 0.01, 0.005, 0.125, 0.3, 0.001)
    for FT in (Float32, Float64)
        steps(delay) = _SD._delay_in_steps(FT(delay), FT(dt))
        @test all(k -> steps(k * dt) == k, 0:65535)
        @test all(k -> steps(Float32(k) * Float32(dt)) == k, 0:65535)       # a product of Float32 numbers
        @test all(k -> steps(k * dt) == k, 2 .^ (16:21))
        # clearly between two steps: rounded up
        @test all(k -> steps((k + 0.1) * dt) == k + 1, 0:65535)
        @test all(k -> steps((k + 0.9) * dt) == k + 1, 0:65535)
    end
end

@testset "arrival step of long delays" begin
    for (k, dt) in ((2054, 0.01), (4100, 0.005), (2054, 0.02))
        pre, post = Identity(N = 1), Identity(N = 1)
        syn = SpikingSynapse(pre, post, :g; conn = ones(1, 1), delay_dist = Dirac(k * dt))
        @test _arrivals(pre, post, syn, k + 5; dt = Float32(dt)) == [(k, 1.0)]
    end
    # multi-receptor synapse: same rounding
    post = GLIF(N = 1, param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0]))
    syn = SpikingSynapse(Identity(N = 1), post; i = [1, 1], j = [1, 1], w = [1.0, 1.0], receptor = [1, 2], delaytime = [20.54, 30.81])
    _SD.forward!(syn, syn.param, 0.01f0, Time())
    @test syn.param.dsteps == [2054, 3081]
end

@testset "set_delays!" begin
    pair(; kw...) = (pre = Identity(N = 2); post = Identity(N = 2); (pre, post, SpikingSynapse(pre, post, :g; conn = [1.0 2.0; 4.0 8.0], delay_dist = Dirac(0.125), kw...)))
    rules = ((;), (; LTPParam = STDPGerstner(A_pre = 0.0, A_post = 0.0)), (; STPParam = MarkramSTPParameter()))
    for rule in rules
        # before the first step, common and per pair (CSC order: 1, 4, 2, 8)
        pre, post, syn = pair(; rule...)
        @test set_delays!(syn, 0.5) === syn
        @test first.(_arrivals(pre, post, syn, 20)) == [4]
        pre, post, syn = pair(; rule...)
        set_delays!(syn, [1, 2, 3, 40] .* 0.125)
        @test _arrivals(pre, post, syn, 60) == [(1, 1.0), (2, 4.0), (3, 2.0), (40, 8.0)]
        # after steps
        for delays in (1.25, fill(1.25, 4), [1.25, 1.25, 1.25, 0.25])
            pre, post, syn = pair(; rule...)
            _arrivals(pre, post, syn, 10)
            set_delays!(syn, delays)
            last_input = delays isa Vector && delays[4] == 0.25 ? [(2, 8.0), (10, 7.0)] : [(10, 15.0)]
            @test _arrivals(pre, post, syn, 20) == last_input
        end
        # a spike in flight is dropped, for longer and shorter new delays; the next one has the new delay
        for (old, new) in ((1.0, 2.0), (1.0, 0.25), (1.0, [0.25, 0.5, 2.0, 0.125]), ([0.25, 0.5, 1.0, 1.5], 0.125), ([0.25, 0.5, 1.0, 1.5], [1.5, 1.0, 0.5, 0.25]))
            pre, post, syn = pair(; rule...)
            set_delays!(syn, old)
            @test isempty(_arrivals(pre, post, syn, 40; change! = (syn, n) -> n == 2 ? set_delays!(syn, new) : syn))
            steps = round.(Int, new ./ 0.125)
            @test Set(first.(_arrivals(pre, post, syn, 40))) == Set(steps)
        end
    end
    # errors
    pre, post, syn = pair()
    @test_throws ArgumentError set_delays!(syn, -1.0)
    @test_throws ArgumentError set_delays!(syn, [1.0, 1.0, NaN, 1.0])
    @test_throws ArgumentError set_delays!(syn, [1.0, 2.0])
    @test_throws ArgumentError set_delays!(SpikingSynapse(pre, post, :g; conn = ones(2, 2)), 1.0)
    # multi-receptor synapse
    post = GLIF(N = 1, param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0]))
    syn = SpikingSynapse(Identity(N = 1), post; i = [1, 1], j = [1, 1], w = [1.0, 1.0], receptor = [1, 2], delaytime = [1.0, 2.0])
    _SD.forward!(syn, syn.param, 0.125f0, Time())
    set_delays!(syn, [0.5, 0.25])
    _SD.forward!(syn, syn.param, 0.125f0, Time())
    @test syn.param.dsteps == [4, 2]
    syn = SpikingSynapse(Identity(N = 1), post; i = [1], j = [1], w = [1.0], receptor = [1])
    @test_throws ArgumentError set_delays!(syn, 1.0)
end

@testset "negative delays given by the user are an error" begin
    pre, post = Identity(N = 20), Identity(N = 20)
    Random.seed!(1)
    @test_throws ArgumentError _SD.SpikingSynapseDelayParameter(delaytime = Float32[1, -0.5])
    given = SpikingSynapse(pre, post, :g; conn = ones(20, 20), delay_dist = Dirac(1.0))
    @test_throws ArgumentError set_delays!(given, -0.5)
    # negative draws: `test/utils/weight_distributions.jl`
    syn = SpikingSynapse(pre, post, :g; conn = ones(20, 20), delay_dist = truncated(Normal(1.0, 1.0), 0.0, Inf))
    @test minimum(syn.param.delaytime) >= 0
end

@testset "the synapse with the longest delay is removed while its spike is in flight; rule installed: $install" for install in (false, true)
    pre, post = Identity(N = 2), Identity(N = 2)
    syn = SpikingSynapse(pre, post, :g; conn = _SD.sparse([1, 2], [1, 2], Float32[1, 4]), delay_dist = Dirac(1.0))
    set_delays!(syn, [2, 10] .* 0.125)
    function change!(syn, n)
        if n == 3
            update_sparse_matrix!(syn, _SD.sparse([1], [1], Float32[1], 2, 2))
            install && return with_plasticity(syn; LTP = STDPGerstner())
        elseif n == 6
            update_sparse_matrix!(syn, _SD.sparse([1, 2], [1, 1], Float32[1, 1], 2, 2))     # rewired again before the arrival
        end
        return syn
    end
    @test _arrivals(pre, post, syn, 30; change!) == [(2, 1.0), (10, 4.0)]
    # a second emission afterwards: the common delay of 2 steps
    install || @test all(==(2), first.(_arrivals(pre, post, syn, 30)))
end

@testset "a plastic synapse with one delay per pair is left with one connection" begin
    pre, post = Identity(N = 2), Identity(N = 2)
    syn = SpikingSynapse(pre, post, :g; conn = _SD.sparse([1, 2], [1, 2], Float32[1, 4]), delay_dist = Dirac(1.0), LTPParam = STDPGerstner())
    set_delays!(syn, [2, 10] .* 0.125)
    _arrivals(pre, post, syn, 20; plastic = true)
    update_sparse_matrix!(syn, _SD.sparse([1], [1], Float32[1], 2, 2))
    for steps in (4, 6)
        set_delays!(syn, [steps * 0.125])
        @test first.(_arrivals(pre, post, syn, 20; plastic = true)) == [steps]
    end
    set_delays!(syn, 0.25)
    @test first.(_arrivals(pre, post, syn, 20; plastic = true)) == [2]
end
