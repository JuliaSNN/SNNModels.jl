# GLIF population (Teeter et al. 2018 levels 1-5). Criteria fixed before the implementation (CLAUDE/plan_glif.md):
#   1. Python reference of the same scheme (validation/glif/reference/glif_reference.py), Allen cell 637930677, 5 levels x 3 currents,
#      1 s, dt 0.1 ms: identical spike steps; max |V|, |θ|, |ASC| difference < 1e-8 (Float64). Float32: same spikes (or within one
#      step), max |V| difference < 1e-2 mV away from spikes. (dt 0.01 ms: in the validation folder, the files are too large here.)
#   2. ASC after one spike, no input: closed form within rtol 1e-10 (Float64), 1e-5 (Float32).
#   3. Refractory: exactly round(t_ref/dt) steps with V == reset value, no spike, θs/θv/ASC frozen; the next step resumes.
#   4. θs jump θs e^{-b_s t_ref} + a_s and decay e^{-b_s t} (rtol 1e-10); level 5 under constant subthreshold current:
#      θv -> (a_v/b_v)(V_inf - El) (rtol 1e-8).
#   5. Level 1: first spike time and ISI equal the analytic LIF values within one dt; spike count over 1 s equal to `IF` within 1
#      at dt 0.01.
#   6. Determinism: two runs bitwise equal; chunked updates (and -t 2 with neurons_per_thread) bitwise equal to one range.
#   7. No allocation in integrate! (Float32, Float64, chunked and not).
#  11. GLIF is in _FLOAT64_POPULATIONS; mixed precisions throw.
using Test, Random
using SNNModels
@load_units

const _GL = SNNModels
include(joinpath(@__DIR__, "..", "data", "glif", "glif_configs.jl"))

const _GL_LEVELS = ("lif", "lif_r", "lif_asc", "lif_r_asc", "lif_r_asc_a")
_gl_param(level, FT = Float64) = glif_parameter_from_allen(GLIF_ALLEN_637930677[level]; FT = FT)
_gl_pop(param, N = 1) = GLIF(N = N, param = param, VFT = Vector{float_type(param)})

# current step of the reference runs: on for 100 ms < t <= 900 ms, t = n dt
_gl_stim(n, dt, amp) = (t = n * dt; (t > 100.0) & (t <= 900.0) ? amp : 0.0)

# reference file: header (level, amplitude, dt, steps, stride), spike steps, sampled rows (step, V, θ, asc1, asc2)
function _gl_read_reference(path)
    lines = readlines(path)
    head = split(lines[1])
    amp, dt, nsteps = parse(Float64, head[3]), parse(Float64, head[4]), parse(Int, head[5])
    spikes = isempty(strip(lines[2])) ? Int[] : parse.(Int, split(lines[2]))
    rows = [parse.(Float64, split(l)) for l in lines[3:end]]
    return (; amp, dt, nsteps, spikes, rows)
end

# run one neuron with the reference stimulus; returns the spike steps and the state at every step (V, θ, asc1, asc2)
function _gl_run(param, ref)
    FT = float_type(param)
    E = _gl_pop(param)
    spikes = Int[]
    trace = fill(NaN, ref.nsteps, 4)
    for n in 1:ref.nsteps
        E.I[1] = FT(_gl_stim(n, ref.dt, ref.amp))
        integrate!(E, E.param, FT(ref.dt))
        E.fire[1] && push!(spikes, n)
        trace[n, 1], trace[n, 2] = E.v[1], E.θ[1]
        for j in axes(E.asc, 2)
            trace[n, 2+j] = E.asc[1, j]
        end
    end
    return spikes, trace
end

# one-step current that brings V from El to 0.5 mV above the instantaneous threshold in one step. The pulse must be
# small: the reset starts from the crossing voltage, so a large overshoot gives a reset above the threshold.
function _gl_pulse(param, dt)
    P30 = -expm1(-dt * param.gl / param.C) / param.gl
    return (param.Vt - param.El + 0.5) / P30
end

# drive one neuron to a spike in its first step with a one-step pulse, then run `nsteps` without input
function _gl_single_spike(param, dt, nsteps)
    FT = float_type(param)
    E = _gl_pop(param)
    pulse = _gl_pulse(param, dt)
    out = (v = zeros(nsteps), θs = zeros(nsteps), θv = zeros(nsteps), asc = zeros(nsteps, size(E.asc, 2)), fire = falses(nsteps))
    for n in 1:nsteps
        E.I[1] = n == 1 ? FT(pulse) : zero(FT)
        integrate!(E, E.param, FT(dt))
        out.v[n], out.θs[n], out.θv[n], out.fire[n] = E.v[1], E.θs[1], E.θv[1], E.fire[1]
        out.asc[n, :] .= E.asc[1, :]
    end
    return out
end

@testset "GLIF" verbose = true begin

    @testset "(1) Python reference of the scheme, dt 0.1 ms" begin
        datadir = joinpath(@__DIR__, "..", "data", "glif")
        for level in _GL_LEVELS, k in 1:3
            ref = _gl_read_reference(joinpath(datadir, "ref_$(level)_$(k)_dt0.1.txt"))
            spikes, trace = _gl_run(_gl_param(level, Float64), ref)
            @test spikes == ref.spikes
            err = maximum(maximum(abs(trace[Int(r[1]), c] - r[c+1]) for c in 1:4 if !isnan(r[c+1])) for r in ref.rows)
            @test err < 1e-8

            # Float32: same spikes within one step, V within 1e-2 mV at the samples 1 ms or more away from any spike
            spikes32, trace32 = _gl_run(_gl_param(level, Float32), ref)
            @test length(spikes32) == length(spikes) && all(abs.(spikes32 .- spikes) .<= 1)
            near(n) = any(abs(n - s) <= 10 for s in vcat(spikes, spikes32))
            far = [Int(r[1]) for r in ref.rows if !near(Int(r[1]))]
            @test maximum(abs(trace32[n, 1] - trace[n, 1]) for n in far) < 1e-2
        end
    end

    @testset "(2) ASC after one spike" begin
        for FT in (Float64, Float32)
            param = _gl_param("lif_asc", FT)
            dt = 0.1
            nabs = round(Int, param.t_ref / dt)
            out = _gl_single_spike(param, dt, 1 + nabs + 200)
            @test out.fire[1] && count(out.fire) == 1
            rt = FT == Float64 ? 1e-10 : 1e-5
            for j in 1:2, n in 1:(1+nabs+200)
                active = max(0, n - 1 - nabs)       # steps of decay after the refractory period
                expected = param.asc_amp[j] * exp(-param.asc_k[j] * active * dt)
                @test isapprox(out.asc[n, j], expected; rtol = rt)
            end
        end
    end

    @testset "(3) refractory period" begin
        param = _gl_param("lif_r_asc_a", Float64)
        dt = 0.1
        nabs = round(Int, param.t_ref / dt)
        out = _gl_single_spike(param, dt, nabs + 5)
        @test out.fire[1]
        frozen = 2:(1+nabs)
        @test all(out.v[frozen] .== out.v[1]) && !any(out.fire[frozen])
        @test all(out.θs[frozen] .== out.θs[1]) && all(out.θv[frozen] .== out.θv[1])
        @test all(out.asc[frozen, :] .== out.asc[1:1, :])
        @test out.v[nabs+2] != out.v[1] && out.θs[nabs+2] != out.θs[1]
        # level 5 reset from the crossing voltage
        @test out.v[1] < param.Vt
    end

    @testset "(4) threshold adaptation" begin
        # spike component: two pulse-driven spikes, θs from the closed form
        param = _gl_param("lif_r", Float64)
        dt = 0.1
        nabs = round(Int, param.t_ref / dt)
        E = _gl_pop(param)
        pulse = _gl_pulse(param, dt)
        gap = nabs + 300                         # second pulse 300 active steps after the first refractory period
        θs_hist = zeros(gap + nabs + 200)
        spikes = Int[]
        for n in eachindex(θs_hist)
            E.I[1] = (n == 1 || n == gap + 1) ? pulse : 0.0
            integrate!(E, E.param, dt)
            E.fire[1] && push!(spikes, n)
            θs_hist[n] = E.θs[1]
        end
        @test spikes == [1, gap + 1]
        @test isapprox(θs_hist[1], param.a_s; rtol = 1e-10)
        before = param.a_s * exp(-param.b_s * (gap - nabs) * dt)            # decayed over the active steps, incl. the spike step
        after = before * exp(-param.b_s * param.t_ref) + param.a_s
        @test isapprox(θs_hist[gap+1], after; rtol = 1e-10)
        for n in (gap + 1 + nabs):length(θs_hist)
            @test isapprox(θs_hist[n], after * exp(-param.b_s * (n - gap - 1 - nabs) * dt); rtol = 1e-10)
        end

        # voltage component at steady state under a constant subthreshold current
        param5 = _gl_param("lif_r_asc_a", Float64)
        E5 = _gl_pop(param5)
        I0 = 0.5 * param5.gl * (param5.Vt - param5.El)
        E5.I .= I0
        for _ in 1:Int(3000 / dt)
            integrate!(E5, E5.param, dt)
        end
        @test !any(E5.fire)
        @test isapprox(E5.v[1] - param5.El, I0 / param5.gl; rtol = 1e-8)
        @test isapprox(E5.θv[1], param5.a_v / param5.b_v * I0 / param5.gl; rtol = 1e-8)
    end

    @testset "(5) level 1: analytic LIF and IF" begin
        param = _gl_param("lif", Float64)
        τ = param.C / param.gl
        θinf = param.Vt - param.El
        for dt in (0.1, 0.01)
            E = _gl_pop(param)
            I0 = 1.3 * param.gl * θinf
            E.I .= I0
            spikes = Int[]
            for n in 1:Int(1000 / dt)
                integrate!(E, E.param, dt)
                E.fire[1] && push!(spikes, n)
            end
            t_star = -τ * log(1 - param.gl * θinf / I0)          # rise from El to the threshold
            @test abs(spikes[1] * dt - t_star) <= dt
            # reset to Vr = El: every ISI is the refractory period plus the same rise
            @test all(abs.(diff(spikes) .* dt .- (round(param.t_ref / dt) * dt + t_star)) .<= dt)
        end

        # vs IF (forward Euler) at dt 0.01: spike counts over 1 s within 1
        dt = 0.01f0
        p32 = _gl_param("lif", Float32)
        G = _gl_pop(p32)
        F = IF(N = 1, param = IFParameter(C = p32.C, gl = p32.gl, El = p32.El, Vt = p32.Vt, Vr = p32.Vr),
               spike = PostSpike(τabs = p32.t_ref))
        F.v .= p32.El
        F.tabs .= 0
        I0 = 1.3f0 * p32.gl * (p32.Vt - p32.El)
        G.I .= I0
        F.I .= I0
        nG = nF = 0
        for _ in 1:Int(1000 / dt)
            integrate!(G, G.param, dt)
            integrate!(F, F.param, dt)
            nG += G.fire[1]
            nF += F.fire[1]
        end
        @test nG > 10 && abs(nG - nF) <= 1
    end

    @testset "(6) determinism and chunks" begin
        function run(N, ranges; seed = 1, FT = Float32)
            Random.seed!(seed)
            E = GLIF(N = N, param = GLIFParameter(5; FT = FT), VFT = Vector{FT},
                     synapse = AlphaCurrentSynapse(VFT = Vector{FT}, τ = [5.5, 2.8]))
            dt = FT(0.1)
            for _ in 1:3000
                E.I .= FT(300) .* rand(FT, N)
                E.receptors.r1 .= FT(40) .* (rand(N) .< 0.05)
                E.receptors.r2 .= -FT(40) .* (rand(N) .< 0.05)
                if ranges === nothing
                    integrate!(E, E.param, dt)
                else
                    for r in ranges                  # the three stages per range, as the chunked integrate!
                        _GL.update_synapses!(E, E.synapse, E.receptors, E.synvars, dt, r)
                        _GL.synaptic_current!(E, E.synapse, E.synvars, r)
                        _GL.update_neuron!(E, E.param, dt, r)
                    end
                end
            end
            return E
        end
        a, b = run(300, nothing), run(300, nothing)
        @test a.v == b.v && a.θs == b.θs && a.θv == b.θv && a.asc == b.asc && a.tabs == b.tabs
        @test sum(a.tabs .> 0) > 0                   # the neurons fire
        c = run(300, (1:64, 65:200, 201:300))
        @test a.v == c.v && a.θ == c.θ && a.asc == c.asc && a.synvars.I == c.synvars.I
        if Threads.nthreads() > 1
            d = _GL.with_neurons_per_thread(128) do
                run(300, nothing)
            end
            @test a.v == d.v && a.θ == d.θ && a.asc == d.asc
        end
    end

    @testset "(7) no allocation" begin
        for FT in (Float32, Float64), level in (1, 3, 5)
            E = GLIF(N = 1000, param = GLIFParameter(level; FT = FT), VFT = Vector{FT})
            E.I .= FT(260)
            dt = FT(0.1)
            integrate!(E, E.param, dt)
            @test (@allocated integrate!(E, E.param, dt)) == 0
            _GL.update_neuron!(E, E.param, dt, 1:500)
            @test (@allocated _GL.update_neuron!(E, E.param, dt, 1:500)) == 0
            # chunked integrate!: allocation-free on one thread. With several threads the library's threaded dispatch
            # (`foreach_chunk` / `@batch`) allocates for every population (criterion 7 amended 2026-12-05, plan_glif.md):
            # GLIF must then allocate no more than IF on the same path, so that an allocation of GLIF's own would fail.
            F = IF(N = 1000, VFT = Vector{FT}, synapse = AlphaCurrentSynapse(VFT = Vector{FT}))   # same synapse object: the size of the captured structs sets the bytes
            _GL.with_neurons_per_thread(128) do
                integrate!(E, E.param, dt)
                integrate!(F, F.param, dt)
                glif_bytes = @allocated integrate!(E, E.param, dt)
                if_bytes = @allocated integrate!(F, F.param, dt)
                if Threads.nthreads() == 1
                    @test glif_bytes == 0
                else
                    # the receptor buffers of AlphaCurrentSynapse are row views of one matrix: the closure of the fork captures
                    # them (about 48 bytes per receptor more than plain vectors), so the bound has a margin of 64 bytes
                    @test glif_bytes <= if_bytes + 64
                end
            end
        end
    end

    @testset "(11) precision" begin
        @test occursin("GLIF", _GL._FLOAT64_POPULATIONS)
        @test float_type(GLIF(N = 2, VFT = Vector{Float64})) === Float64
        @test_throws ArgumentError GLIF(N = 2, VFT = Vector{Float64}, param = GLIFParameter())
        @test_throws ArgumentError GLIF(N = 2, synapse = AlphaCurrentSynapse(VFT = Vector{Float64}))
        @test_throws ArgumentError GLIF(N = 2, param = GLIFParameter(3), asc = zeros(Float32, 2, 1))
    end

    @testset "network and recording" begin
        # GLIF with the BMTK receptors, driven by Poisson input on receptor 1 and inhibited on receptor 2
        E = GLIF(N = 50, param = glif_parameter_from_nest(GLIF_NEST_593618144),
                 synapse = glif_synapse_from_nest(GLIF_NEST_593618144))
        P = SNNModels.PoissonPopulation(N = 100, param = SNNModels.PoissonParameter(20Hz))   # qualified: Distributions also exports Poisson
        exc = SpikingSynapse(P, E, :r1; conn = (μ = 60.0, p = 0.2))
        inh = SpikingSynapse(E, E, :r2; conn = (μ = -5.0, p = 0.2))
        @test_throws ArgumentError SpikingSynapse(P, E, :ge; conn = (μ = 1.0, p = 0.1))
        model = compose(; E, P, exc, inh, silent = true)
        monitor!(E, [:v, :θ, :fire])
        sim!(model, 500ms)
        @test any(E.v .!= E.param.El)
        @test sum(length, spiketimes(E)) > 0
        @test length(getrecord(E, :θ)) > 0
    end
end
