# The time integral of the conductance (or current) after one input, for every synapse model, against the value of the equations;
# results that do not depend on the size of the population.
using SNNModels, Test
@load_units

# ∫ x dt of the state variable(s) read by `x(p)` after inputs of weight 1, written where the connections write them: after the step
function _charge(p, inputs, x, dt; duration = 600)
    integrate!(p, p.param, dt)
    foreach(b -> b .+= 1, inputs)
    total = 0.0
    for _ in 1:round(Int, duration / dt)
        integrate!(p, p.param, dt)
        total += dt * x(p)
    end
    return total
end

@testset "synaptic charge" begin
    @testset "exponential synapses: w τ at any dt, $FT" for FT in (Float32, Float64)
        VFT = Vector{FT}
        for τ in (0.5, 6.0), dt in (0.01, 0.125, 0.25, 0.5, 1.0, 5.0)
            for synapse in (SingleExpSynapse(; FT, τe = τ, τi = τ), CurrentSynapse(; FT, τe = τ, τi = τ)),
                p in (IF(; N = 1, VFT, synapse), GLIF(; N = 1, VFT, param = GLIFParameter(1; FT), synapse))
                @test _charge(p, values(p.receptors), p -> p.synvars.ge[1], FT(dt); duration = 200) ≈ τ rtol = (FT === Float32 ? 1e-4 : 1e-10)
                @test all(>=(0), p.synvars.ge)
            end
        end
    end

    @testset "the value used in a step is the mean of the exponential over the step" begin
        for dt in (0.1, 0.5, 3.0), τ in (0.5, 6.0)
            p = IF(; N = 1, VFT = Vector{Float64}, synapse = SingleExpSynapse(FT = Float64, τe = τ))
            p.receptors.glu .= 3
            for k in 0:5
                integrate!(p, p.param, dt)
                @test p.synvars.ge[1] ≈ 3 * τ / dt * (exp(-k * dt / τ) - exp(-(k + 1) * dt / τ)) rtol = 1e-12
            end
        end
    end

    @testset "other kinetics, defaults, dt = $dt" for dt in (0.01, 0.125, 0.25)
        make(synapse) = IF(; N = 1, VFT = Vector{Float64}, synapse)
        both(p) = values(p.receptors)
        tolerance = 1e-6
        p = make(DoubleExpSynapse(FT = Float64))
        @test _charge(p, both(p), p -> p.synvars.ge[1], dt) ≈ 1 * 6 rtol = tolerance
        p = make(DoubleExpCurrentSynapse(FT = Float64))
        @test _charge(p, both(p), p -> p.synvars.gi[1], dt) ≈ 0.5 * 2 rtol = tolerance
        for (field, τ) in ((:gAMPA, 5), (:gNMDA, 5), (:gGABA, 10))
            p = make(Confavreux2025Synapse(FT = Float64))
            @test _charge(p, both(p), p -> getfield(p.synvars, field)[1], dt; duration = 3000) ≈ τ rtol = tolerance
        end
        p = make(AlphaCurrentSynapse(VFT = Vector{Float64}, τ = [2.0]))       # ∫ e t/τ e^{-t/τ} dt = e τ
        @test _charge(p, both(p), p -> p.synvars.I_mean[1], dt) ≈ ℯ * 2 rtol = tolerance
        p = make(DeltaSynapse())                                              # a current during one step
        @test _charge(p, both(p), p -> -p.syn_curr[1], dt) ≈ 0 atol = 1e-12   # excitation and inhibition cancel
        # exact kernel e^{-t/τd} - e^{-t/τr} at the grid points: ∫ = τd - τr, up to dt²/12 (1/τr - 1/τd) of the rectangle sum
        p = make(convert_precision(ReceptorSynapse(), Float64))
        for (n, (τr, τd)) in enumerate(((1, 6), (1, 100), (0.5, 10), (30, 400)))
            p.synvars.g .= 0; p.synvars.h .= 0
            @test _charge(p, both(p), p -> p.synvars.g[1, n], dt; duration = max(3000, 20τd)) ≈ τd - τr atol = 1.01 * dt^2 / 12 * (1 / τr - 1 / τd) + 1e-6
        end
    end

    @testset "excitatory and inhibitory variables with different time constants, dt = $dt" for dt in (0.01, 0.125, 0.25)
        make(synapse) = IF(; N = 1, VFT = Vector{Float64}, synapse)
        tolerance = 1e-6

        # (synapse, excitatory variable, its charge, inhibitory variable, its charge); the input of one kind drives its variable only
        models = (
            (SingleExpSynapse(FT = Float64, τe = 3.0, τi = 0.7), :ge, 3.0, :gi, 0.7),
            (CurrentSynapse(FT = Float64, τe = 3.0, τi = 0.7), :ge, 3.0, :gi, 0.7),
            (DoubleExpSynapse(FT = Float64, τre = 0.8, τde = 5.0, τri = 0.4, τdi = 3.0), :ge, 0.8 * 5.0, :gi, 0.4 * 3.0),
            (DoubleExpCurrentSynapse(FT = Float64, τre = 0.8, τde = 5.0, τri = 0.4, τdi = 3.0), :ge, 0.8 * 5.0, :gi, 0.4 * 3.0),
        )
        for (synapse, excitatory, Qe, inhibitory, Qi) in models
            p = make(synapse)
            @test _charge(p, [p.receptors.glu], p -> getfield(p.synvars, excitatory)[1], dt) ≈ Qe rtol = tolerance
            @test all(==(0), getfield(p.synvars, inhibitory))

            p = make(synapse)
            @test _charge(p, [p.receptors.gaba], p -> getfield(p.synvars, inhibitory)[1], dt) ≈ Qi rtol = tolerance
            @test all(==(0), getfield(p.synvars, excitatory))
        end

        # a weight of 1 is a current of 1 pA during one step (charge dt), excitatory or inhibitory with the opposite sign
        p = make(DeltaSynapse())
        @test _charge(p, [p.receptors.glu], p -> -p.syn_curr[1], dt; duration = 10) ≈ dt rtol = tolerance
        p = make(DeltaSynapse())
        @test _charge(p, [p.receptors.gaba], p -> -p.syn_curr[1], dt; duration = 10) ≈ -dt rtol = tolerance

        # one alpha receptor at a time: ∫ e t/τ e^{-t/τ} dt = e τ
        for (n, τ) in enumerate((2.0, 5.0))
            p = make(AlphaCurrentSynapse(VFT = Vector{Float64}, τ = [2.0, 5.0]))
            @test _charge(p, [getfield(p.receptors, Symbol("r$n"))], p -> p.synvars.I_mean[1], dt) ≈ ℯ * τ rtol = tolerance
        end
    end

    @testset "excitation depolarises and inhibition hyperpolarises, dt = $dt" for dt in (0.1, 0.5)
        # a membrane at rest, where the leak current is 0 (C dv/dt = -g_l (v - E_l) - I_syn): one step moves v by dt (-I_syn) / C,
        # with the current I_syn that the synapse has after its own update for the same step (weight w arrives at the start of the step)
        C, gl, El, w = 200.0, 10.0, -70.0, 3.0
        displacement(synapse, input) = begin
            p = IF(; N = 1, VFT = Vector{Float64}, param = IFParameter(FT = Float64, C = C, gl = gl, El = El), synapse)
            p.v .= El
            p.tabs .= 0                                          # a new neuron is refractory for its first step
            getfield(p.receptors, input) .= w
            integrate!(p, p.param, dt)
            return p.v[1] - El
        end

        τ = 6.0
        mean_decay = τ * (1 - exp(-dt / τ)) / dt                 # mean over the step of the exponential of the current synapse
        currents = (
            DeltaSynapse() => 1.0,                                # the whole weight, for one step
            CurrentSynapse(FT = Float64, τe = τ, τi = τ) => mean_decay,
            DoubleExpCurrentSynapse(FT = Float64, τre = 1.0, τde = τ, τri = 1.0, τdi = τ) => dt,   # ge = dt he, he = w
        )
        for (synapse, factor) in currents
            @test displacement(synapse, :glu) ≈ dt * factor * w / C rtol = 1e-10
            @test displacement(synapse, :gaba) ≈ -dt * factor * w / C rtol = 1e-10
        end

        # conductances at -70 mV: excitation (reversal at 0 mV) pushes v up, inhibition (reversal at -75 mV) pushes it down
        for synapse in (SingleExpSynapse(FT = Float64), DoubleExpSynapse(FT = Float64))
            @test displacement(synapse, :glu) > 0
            @test displacement(synapse, :gaba) < 0
        end
    end

    @testset "conductances stored in the population" begin
        # a conductance g acts on the membrane as dt g (E - v)/C: read from the displacement of a potential without other currents
        for dt in (0.01, 0.125, 0.5)
            p = ExtendedIF(N = 1, VFT = Vector{Float64}, param = ExtendedIFParameter(FT = Float64, gl = 0, E_e = 1000, Vt = 1e9))
            p.v .= 0
            integrate!(p, p.param, dt)
            p.g_Exc .+= 1e-6
            for _ in 1:round(Int, 200 / dt); integrate!(p, p.param, dt); end
            @test p.v[1] * 250 / 1000 / 1e-6 ≈ 6 rtol = 1e-5          # w τe

            z = IZ(N = 1, VFT = Vector{Float64}, param = IZParameter(FT = Float64, a = 0, d = 0, c = 0))
            quiet = IZ(N = 1, VFT = Vector{Float64}, param = z.param)
            z.ge .= 1e-7
            seen = 0.0
            for _ in 1:round(Int, 100 / dt)
                # difference between the populations with and without the conductance, over one step from the same state
                quiet.v .= z.v; quiet.u .= z.u
                integrate!(z, z.param, dt); integrate!(quiet, quiet.param, dt)
                seen += (z.v[1] - quiet.v[1]) / (0 - quiet.v[1])
            end
            @test seen ≈ 1e-7 * 5 rtol = 1e-4                         # w τe
        end
    end

    @testset "the result of a neuron does not depend on the population: $(nameof(typeof(synapse))) in $P" for
            synapse in (CurrentSynapse(), SingleExpSynapse(), DoubleExpSynapse(), DoubleExpCurrentSynapse(), Confavreux2025Synapse(), ReceptorSynapse(), DeltaSynapse()),
            P in (IF, AdEx, GLIF)
        function run(N)
            p = P(; N, synapse)
            fill!(p.v, -60); p.I .= 300
            for k in 1:1000
                k % 16 == 1 && foreach(b -> b .+= 7, values(p.receptors))
                integrate!(p, p.param, 0.1f0)
            end
            state = vcat([reshape(getfield(p.synvars, f), N, :) for f in fieldnames(typeof(p.synvars)) if getfield(p.synvars, f) isa Array{Float32} && !isempty(getfield(p.synvars, f))]...)
            return p.v, state
        end
        v1, s1 = run(1)
        for N in (15, 16, 17, 33)
            v, s = run(N)
            @test all(==(v1[1]), v)
            @test all(col -> length(unique(col)) <= length(unique(s1)), eachcol(s))
            @test Set(s) == Set(s1)
        end
    end

    @testset "allocations and time constants" begin
        for synapse in (SingleExpSynapse(), CurrentSynapse())
            p = IF(; N = 100, synapse)
            step!(p, param) = @allocated integrate!(p, param, 0.125f0)      # function barrier: `param` is of an abstract field type
            step!(p, p.param)
            @test step!(p, p.param) == 0
        end
        for (S, names) in ((SingleExpSynapse, (:τe, :τi)), (CurrentSynapse, (:τe, :τi)), (DoubleExpSynapse, (:τre, :τde, :τri, :τdi)),
                           (DoubleExpCurrentSynapse, (:τre, :τde, :τri, :τdi)), (Confavreux2025Synapse, (:τAMPA, :τNMDA, :τGABA))),
            name in names, value in (0, -1, NaN)
            @test_throws ArgumentError S(; (name => value,)...)
        end
    end
end
