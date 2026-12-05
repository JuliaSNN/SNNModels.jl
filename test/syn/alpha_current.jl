# AlphaCurrentSynapse: exact alpha-function current receptors selected by name (BMTK/NEST `receptor_type`).
# Criteria (fixed before the implementation, CLAUDE/plan_glif.md, test 10):
#   (a) one spike of weight w gives I(t) = w e t/τ exp(-t/τ) at every grid point (Float64 rtol 1e-10), peak w at t = τ
#       (Float64 rtol 1e-6); Float32 (not a plan criterion): rounding accumulates over the steps, bound n eps(Float32) relative;
#   (b) I_mean of a step equals the quadrature of I(t) over the step (rtol 1e-10, Float64);
#   (c) input to :r3 changes only receptor 3; the sign of the weight is kept;
#   (d) chunked update equals the whole update; no allocation; Float32 and Float64; wrong target names throw.
using Test
using SNNModels
@load_units

const _AC = SNNModels

# a one-neuron trace of receptor `k` of `syn` driven by `w[n]` at the start of step n: (I at the end of the step, I_mean)
function _ac_trace(syn, FT, dt, w; k = 1)
    sv = _AC.synaptic_variables(syn, 1, FT)
    rec = _AC.synaptic_receptors(syn, 1, FT)
    P = IF(N = 1)
    Iend = zeros(FT, length(w))
    Imean = zeros(FT, length(w))
    for n in eachindex(w)
        rec[k][1] = w[n]
        _AC.update_synapses!(P, syn, rec, sv, FT(dt))
        Iend[n] = sv.I[1, k]
        Imean[n] = sv.I_mean[1]
    end
    return Iend, Imean
end

_alpha(t, w, τ) = w * ℯ * t / τ * exp(-t / τ)

# composite Simpson rule on [a, b], m (even) intervals
function _simpson(f, a, b; m = 2000)
    h = (b - a) / m
    s = f(a) + f(b)
    for j in 1:m-1
        s += (isodd(j) ? 4 : 2) * f(a + j * h)
    end
    return s * h / 3
end

@testset "AlphaCurrentSynapse" verbose = true begin

    @testset "(a) exact kernel and peak w at t = τ" begin
        for FT in (Float32, Float64), (dt, τ) in ((0.1, 2.0), (0.1, 5.5), (0.05, 2.8), (0.01, 8.5))
            syn = AlphaCurrentSynapse(VFT = Vector{FT}, τ = [τ])
            nsteps = round(Int, 6τ / dt)
            w = zeros(nsteps); w[1] = 7.5
            Iend, _ = _ac_trace(syn, FT, dt, w)
            exact = [_alpha(n * dt, 7.5, τ) for n in 1:nsteps]
            # Float32: one rounding per step accumulates along the trace
            rt = FT == Float64 ? 1e-10 : nsteps * eps(Float32)
            @test maximum(abs.(Iend .- exact)) <= rt * 7.5
            npk = round(Int, τ / dt)
            @test isapprox(Iend[npk], 7.5; rtol = FT == Float64 ? 1e-6 : npk * eps(Float32))
            @test argmax(Iend) == npk
        end
    end

    @testset "(b) step mean equals the quadrature" begin
        dt, τ, w0 = 0.1, 2.8, 3.0
        syn = AlphaCurrentSynapse(VFT = Vector{Float64}, τ = [τ])
        w = zeros(40); w[1] = w0; w[5] = -2.0      # two spikes, opposite signs
        _, Imean = _ac_trace(syn, Float64, dt, w)
        Iex(t) = _alpha(t, w0, τ) + (t > 4dt ? _alpha(t - 4dt, -2.0, τ) : 0.0)
        for n in eachindex(w)
            a, b = (n - 1) * dt, n * dt
            q = _simpson(Iex, a, b) / dt
            @test isapprox(Imean[n], q; rtol = 1e-10, atol = 1e-13)
        end
    end

    @testset "(c) receptor routing and sign" begin
        syn = AlphaCurrentSynapse(τ = [5.5, 8.5, 2.8, 5.8])
        @test _AC.synaptic_receptors(syn, 3, Float32) |> keys == (:r1, :r2, :r3, :r4)
        sv = _AC.synaptic_variables(syn, 3, Float32)
        rec = _AC.synaptic_receptors(syn, 3, Float32)
        rec.r3[2] = -4.0f0
        P = IF(N = 3)
        _AC.update_synapses!(P, syn, rec, sv, 0.1f0)
        @test all(iszero, sv.x[:, [1, 2, 4]]) && all(iszero, sv.I[:, [1, 2, 4]])
        @test sv.x[2, 3] < 0 && sv.I[2, 3] < 0 && iszero(sv.x[1, 3]) && iszero(sv.x[3, 3])
        @test all(iszero, rec.r3)                                 # buffers are cleared
        cur = zeros(Float32, 3)
        _AC.synaptic_current!(P, syn, sv, zeros(Float32, 3), cur)
        @test cur[2] > 0 && cur[1] == 0                           # negative weight: positive I_syn (hyperpolarising)
        # names given by the user, and targets resolved through `get_synapse_symbol`
        named = AlphaCurrentSynapse(τ = [2.0, 2.0], names = (:exc, :inh))
        @test _AC.get_synapse_symbol(named, :inh) == :inh
        @test_throws ArgumentError _AC.get_synapse_symbol(named, :ge)
        @test_throws ArgumentError AlphaCurrentSynapse(τ = [2.0, -1.0])
        @test_throws ArgumentError AlphaCurrentSynapse(τ = [2.0, 3.0], names = (:a, :a))
        @test_throws ArgumentError AlphaCurrentSynapse(τ = Float64[])
    end

    @testset "(d) chunks, allocations, precision, population" begin
        for FT in (Float32, Float64)
            syn = AlphaCurrentSynapse(VFT = Vector{FT}, τ = [5.5, 2.8])
            N = 37
            a_sv, b_sv = _AC.synaptic_variables(syn, N, FT), _AC.synaptic_variables(syn, N, FT)
            a_rec, b_rec = _AC.synaptic_receptors(syn, N, FT), _AC.synaptic_receptors(syn, N, FT)
            P = IF(N = N, VFT = Vector{FT})
            for step in 1:50
                inp1 = rand(FT, N) .* (rand(N) .< 0.2)
                inp2 = -rand(FT, N) .* (rand(N) .< 0.1)
                a_rec.r1 .= inp1; b_rec.r1 .= inp1; a_rec.r2 .= inp2; b_rec.r2 .= inp2
                _AC.update_synapses!(P, syn, a_rec, a_sv, FT(0.1))
                _AC.update_synapses!(P, syn, b_rec, b_sv, FT(0.1), 1:20)
                _AC.update_synapses!(P, syn, b_rec, b_sv, FT(0.1), 21:N)
            end
            @test a_sv.I == b_sv.I && a_sv.x == b_sv.x && a_sv.I_mean == b_sv.I_mean
            @test eltype(a_sv.I) === FT
            _AC.update_synapses!(P, syn, a_rec, a_sv, FT(0.1))
            @test (@allocated _AC.update_synapses!(P, syn, a_rec, a_sv, FT(0.1))) == 0
            cur = zeros(FT, N)
            _AC.synaptic_current!(P, syn, a_sv, P.v, cur)
            @test (@allocated _AC.synaptic_current!(P, syn, a_sv, P.v, cur)) == 0
        end
        # an IF population with the synapse: a spike on :r1 depolarises
        E = IF(N = 2, synapse = AlphaCurrentSynapse(τ = [2.0]), param = IFParameter(C = 250pF, gl = 25nS))
        E.v .= -70f0
        E.tabs .= 0
        E.receptors.r1[1] = 100f0
        for _ in 1:20
            integrate!(E, E.param, 0.1f0)
        end
        @test E.v[1] > E.v[2]
    end
end
