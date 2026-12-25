# A long-term rule switched off and on again in `train!` (`set_LTP!`): the traces decay over the pause, its spikes are not learned from later,
# the weights are constant and transmitted with their current value. `sim!` leaves the state of the rules unchanged.
using SNNModels
using Test
@load_units

const _PP = SNNModels

# One presynaptic and one postsynaptic neuron driven spike by spike. `spikes_pre`, `spikes_post`: steps with a spike; `off`: steps with the rule switched off.
# `V(n)`: postsynaptic potential of step n. Returns the weight and the input received in every step.
function _pause_run(rule, nsteps; spikes_pre = (), spikes_post = (), off = 1:0, V = nothing, dt = _ -> 0.125f0, w0 = 1.0)
    FT = _PP.float_type(rule)
    pre, post = Identity(N = 1, VFT = Vector{FT}), Identity(N = 1, VFT = Vector{FT})
    syn = SpikingSynapse(pre, post, :h; conn = fill(w0, 1, 1), LTPParam = rule)
    syn.v_post = zeros(FT, 1)
    T = Time{FT}()
    weights, input = Float64[], Float64[]
    for n in 1:nsteps
        pre.g[1], post.g[1] = n in spikes_pre, n in spikes_post
        V === nothing || (syn.v_post[1] = V(n))
        n == first(off) && set_LTP!(syn, false)
        n == last(off) + 1 && set_LTP!(syn, true)
        train!([pre, post], [syn], _PP.AbstractStimulus[], FT(dt(n)), T)
        push!(input, post.g[1])            # the relay has read `g` before the delivery; it is overwritten before the next step
        push!(weights, plasticity_value(syn, :W)[1])
    end
    return (; weights, input, syn, pre, post, T)
end

const _PAUSE_RULES = (STDPGerstner(A_pre = 0.1, A_post = -0.05), STDPConfavreux2025(η = 0.1), STDPWeightDependent(η = 0.1), STDPMexicanHat(A = 0.1),
                      STDPTriplet(A2_plus = 0.1, A3_plus = 0.2, A2_minus = 0.05, A3_minus = 0.1), STDPSymmetric(A_x = 5.0, A_y = 30.0), STDPAntiSymmetric(A_x = 5.0, A_y = 4.0),
                      iSTDPRate(η = 0.1), iSTDPPotential(η = 0.001))

@testset "spikes around a pause of 25 ms: exact interval" begin
    # pre spike in step 3, rule off in steps 11:210, post spike in step 220: dw = A exp(-217 dt / τ)
    r = _pause_run(STDPGerstner(FT = Float64, A_pre = 0.1, A_post = 0.0, τpre = 20.0), 230; spikes_pre = 3, spikes_post = 220, off = 11:210)
    @test r.weights[end] - 1 ≈ 0.1 * exp(-217 * 0.125 / 20) rtol = 1e-9
    # the same with spikes of both neurons in the pause
    r2 = _pause_run(STDPGerstner(FT = Float64, A_pre = 0.1, A_post = 0.0, τpre = 20.0), 230; spikes_pre = [3, 50, 200], spikes_post = [100, 220], off = 11:210)
    @test r2.weights == r.weights
    # triplet: r1 over the pause times (A2 + A3 o2), with o2 from the post spike in step 5
    rule = STDPTriplet(FT = Float64, A2_plus = 0.1, A3_plus = 0.2, A2_minus = 0.0, τ_plus = 16.8, τ_y = 40.0)
    r = _pause_run(rule, 230; spikes_pre = [3, 60], spikes_post = [5, 90, 220], off = 11:210)
    first_pair = 0.1 * exp(-2 * 0.125 / 16.8)
    @test r.weights[end] - 1 - first_pair ≈ exp(-217 * 0.125 / 16.8) * (0.1 + 0.2 * exp(-215 * 0.125 / 40)) rtol = 1e-8
end

@testset "a pause equals the same time without spikes: $(nameof(typeof(rule)))" for rule in _PAUSE_RULES
    V(n) = -60 + 20 * sin(n / 9)
    before, after, pause = [3, 9, 14], [220, 226, 240], [40, 41, 90, 205]
    posts = ([5, 12], [223, 224, 250], [40, 60, 90, 208])
    on = _pause_run(rule, 260; spikes_pre = [before; after], spikes_post = [posts[1]; posts[2]], V)
    off = _pause_run(rule, 260; spikes_pre = [before; after; pause], spikes_post = [posts[1]; posts[2]; posts[3]], off = 21:210, V)
    @test off.weights == on.weights
    @test off.weights[20] == off.weights[210] && off.weights[end] != off.weights[210]
    @test off.input[pause] == fill(off.weights[20], 4)       # transmission goes on
    # a new time step within the pause
    dt(n) = n < 100 ? 0.125f0 : 0.05f0
    on = _pause_run(rule, 260; spikes_pre = [before; after], spikes_post = [posts[1]; posts[2]], V, dt)
    off = _pause_run(rule, 260; spikes_pre = [before; after], spikes_post = [posts[1]; posts[2]], off = 21:210, V, dt)
    @test off.weights == on.weights
end

@testset "short-term rules relax while they are off" begin
    for P in (MarkramSTPParameterEvent, MarkramSTPParameterTimestep)
        pre, post = Identity(N = 1, VFT = Vector{Float64}), Identity(N = 1, VFT = Vector{Float64})
        syn = SpikingSynapse(pre, post, :h; conn = ones(1, 1), STPParam = P(FT = Float64, U = 0.3, τF = 30.0, τD = 50.0))
        T = Time{Float64}()
        for n in 1:4001
            pre.g[1] = n in (1, 2000, 4001)
            n == 11 && set_STP!(syn, false)
            n == 3001 && set_STP!(syn, true)
            post.g[1] = 0
            train!([pre, post], [syn], _PP.AbstractStimulus[], 0.01, T)
        end
        # spikes 1 and 4001, 40 ms apart, without the one of the pause
        u = 0.3 + 0.3 * 0.7
        x = 1 - (1 - (1 - u)) * exp(-40 / 50)
        u = 0.3 + (u - 0.3) * exp(-40 / 30)
        @test post.g[1] ≈ (u + 0.3 * (1 - u)) * x rtol = 1e-3
    end
end

# Independent form of the voltage rule: forward Euler in Float64, all quantities as values, and the same treatment of the pause in words of the documentation
function _voltage_rule(p, nsteps, spikes, off, V, dt)
    w, x, u, v = 1.0, 0.0, Float64(V(1)), Float64(V(1))
    weights, input = Float64[], Float64[]
    for n in 1:nsteps
        on, spike = !(n in off), n in spikes
        push!(input, spike ? w : 0.0)
        x += -dt * x / p.τx + (on && spike) / p.τx
        u += dt * (V(n) - u) / p.τu
        v += dt * (V(n) - v) / p.τv
        if on
            spike && (w = max(w - p.A_LTD * max(u - p.θ_LTD, 0), p.Wmin))
            w = min(w + dt * p.A_LTP * x * max(v - p.θ_LTD, 0) * max(V(n) - p.θ_LTP, 0), p.Wmax)
        end
        push!(weights, w)
    end
    return weights, input
end

@testset "voltage rules across a pause: $Rule, epoch $epoch" for (Rule, epoch) in ((vSTDPParameter, 10), (vSTDPParameter, 1), (vSTDPDenseParameter, 0))
    V(n) = n in 60:100 ? -20.0 : -60 + 15 * sin(n / 30)      # the potential moves in the pause too
    kw = epoch > 0 ? (; epoch) : (;)
    rule = Rule(; FT = Float64, A_LTD = 1e-3, A_LTP = 1e-3, θ_LTP = -55.0, kw...)
    spikes, off = [5, 20, 30, 80, 150, 370, 390, 420, 700], 41:360
    r = _pause_run(rule, 800; spikes_pre = spikes, off, V)
    weights, input = _voltage_rule(rule, 800, spikes, off, V, 0.125)
    @test r.weights ≈ weights rtol = 1e-10
    @test r.input ≈ input rtol = 1e-10                      # also the spikes of the pause meet the current weight
    @test weights[41] != 1 && weights[360] == weights[40] && weights[end] != weights[360]
    # as long as the rule is off the stored weights are the current ones
    q = _pause_run(rule, 50; spikes_pre = spikes, off = 41:60, V)
    @test q.syn.W == plasticity_value(q.syn, :W)
end

@testset "a pause longer than many epochs" begin
    V(n) = -50.0
    rule = vSTDPParameter(FT = Float64, A_LTD = 0.0, A_LTP = 1e-3, θ_LTP = -55.0, epoch = 1.0, τx = 1.0)
    r = _pause_run(rule, 3000; spikes_pre = [2, 2900], off = 20:2800, V)
    weights, input = _voltage_rule(rule, 3000, [2, 2900], 20:2800, V, 0.125)
    @test r.weights ≈ weights rtol = 1e-10
end

@testset "sim! changes no trace, whether the rule is on or off" begin
    for rule in (STDPGerstner(), STDPTriplet(), vSTDPParameter()), state in (true, false)
        r = _pause_run(rule, 30; spikes_pre = [3, 9], spikes_post = 5, V = n -> -60.0)
        set_LTP!(r.syn, state)
        before = deepcopy(r.syn.LTPVars)
        foreach(_ -> sim!([r.pre, r.post], [r.syn], _PP.AbstractStimulus[], 0.125f0, r.T), 1:50)
        for f in fieldnames(typeof(before))
            f === :last_call && continue
            @test isequal(getfield(before, f), getfield(r.syn.LTPVars, f))
        end
    end
end

@testset "a rule that is off from the start leaves its state as created; no allocation per step" begin
    for rule in (_PAUSE_RULES..., vSTDPParameter(), vSTDPDenseParameter())
        r = _pause_run(rule, 30; spikes_pre = 3, spikes_post = 5, off = 1:30)
        fresh = _PP.plasticityvariables(r.syn.LTPParam, 1, 1)
        @test all(f -> f in (:last_call, :active) || isequal(getfield(fresh, f), getfield(r.syn.LTPVars, f)), fieldnames(typeof(fresh)))
        r = _pause_run(rule, 30; spikes_pre = 3, spikes_post = 5, off = 10:40)
        step!(syn, T) = (update_traces!(syn, syn.param, 0.125f0, T); plasticity!(syn, syn.param, 0.125f0, T))
        step!(r.syn, r.T)
        @test (@allocated step!(r.syn, r.T)) == 0
    end
end
