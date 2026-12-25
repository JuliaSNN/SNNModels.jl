# Receptors and the synapse models built from them: index lists, time constants, names of the receptor groups.
using SNNModels, Test
@load_units

_rc(target; τr = 1, τd = 6) = Receptor(; τr, τd, g0 = 1, target)

@testset "receptor checks" begin
    @testset "index lists of ReceptorSynapse follow the targets" begin
        lists(targets...) = (s = ReceptorSynapse(syn = Receptors(_rc.(targets)...)); (s.glu_receptors, s.gaba_receptors))
        @test lists(:glu, :gaba) == ([1], [2])
        @test lists(:gaba, :glu, :glu) == ([2, 3], [1])
        @test lists(:glu, :gaba, :glu, :gaba) == ([1, 3], [2, 4])
        @test lists(:glu, :glu, :gaba, :gaba, :glu) == ([1, 2, 5], [3, 4])
        @test lists(:glu) == ([1], Int[])
        # four receptors without targets, or with empty place holders: AMPA, NMDA, GABAa, GABAb
        @test lists(:none, :none, :none, :none) == ([1, 2], [3, 4])
        s = ReceptorSynapse(syn = Receptors(AMPA = _rc(:glu), GABAa = _rc(:gaba)))
        @test (s.glu_receptors, s.gaba_receptors) == ([1, 2], [3, 4])
        @test (ReceptorSynapse().glu_receptors, ReceptorSynapse().gaba_receptors) == ([1, 2], [3, 4])
        # no information: both lists are needed
        for targets in ((:none, :none), (:AMPA, :gaba), (:glu, :gaba, :none))
            err = try lists(targets...) catch e; e end
            @test err isa ArgumentError && occursin("glu_receptors", err.msg) && occursin("gaba_receptors", err.msg)
        end
        two = Receptors(_rc(:none), _rc(:none))
        @test ReceptorSynapse(syn = two, glu_receptors = [1], gaba_receptors = [2]).gaba_receptors == [2]
    end

    @testset "a glutamate spike opens the glutamate receptors only, within the state" begin
        E = IF(N = 5, synapse = ReceptorSynapse(syn = Receptors(_rc(:glu), _rc(:gaba))))
        E.receptors.glu .= 1
        integrate!(E, E.param, 0.125f0)
        @test all(E.synvars.g[:, 1] .> 0) && all(iszero, E.synvars.g[:, 2])
    end

    @testset "invalid lists" begin
        syn = Receptors(_rc(:glu), _rc(:gaba))
        @test_throws ArgumentError ReceptorSynapse(; syn, glu_receptors = [1, 2], gaba_receptors = [3, 4])     # outside
        @test_throws ArgumentError ReceptorSynapse(; syn, glu_receptors = [0], gaba_receptors = [2])
        @test_throws ArgumentError ReceptorSynapse(; syn, glu_receptors = [1, 1], gaba_receptors = [2])        # driven twice
        @test_throws ArgumentError ReceptorSynapse(; syn, glu_receptors = [1], gaba_receptors = [1, 2])
        @test_throws ArgumentError ReceptorSynapse(; syn, glu_receptors = [1, 2])                              # 2 is a gaba receptor
        @test_throws ArgumentError MultiReceptorSynapse(; syn, receptors = (a = [1], b = [3]))
        @test_throws ArgumentError MultiReceptorSynapse(; syn, receptors = (a = [1, 2], b = [2]))
        # a receptor in neither list is switched off
        off = IF(N = 1, synapse = ReceptorSynapse(; syn, glu_receptors = Int[], gaba_receptors = [2]))
        off.receptors.glu .= 1; off.receptors.gaba .= 1
        integrate!(off, off.param, 0.125f0)
        @test off.synvars.g[1, 1] == 0 && off.synvars.g[1, 2] > 0
    end

    @testset "time constants of a receptor" begin
        for (τr, τd) in ((0, 5), (5, 0), (5, 5), (1, -5), (-1, 5), (1, Inf), (NaN, 5))
            @test_throws ArgumentError Receptor(; τr, τd, g0 = 1)
        end
        @test_throws ArgumentError Receptor(g0 = 1)                      # time constants not given
        @test_throws ArgumentError Receptor(gsyn = 1)
        @test_throws ArgumentError Receptor(τr = 1, τd = 5, g0 = -1)
        @test Receptor().gsyn == 0 && Receptor(target = :glu).α == 0     # place holder
        # the kernel of almost equal time constants has the peak g0, at t = τ, as the alpha function; in both precisions
        for FT in (Float32, Float64), δ in (1e-4, 1e-3, 9e-3, 0.011, 0.05)
            r = Receptor(T = FT, τr = FT(5), τd = FT(5 * (1 + δ)), g0 = FT(2))
            kernel(t) = Float64(r.gsyn) * (exp(-t * Float64(r.τd⁻)) - exp(-t * Float64(r.τr⁻)))
            # the difference of the stored rates carries the Float32 rounding: at most 1e-7/δ
            @test maximum(kernel, 0:0.01:20) ≈ 2 rtol = 1e-5 + (FT === Float32 ? 3e-7 / δ : 0)
            τr, τd = big(Float64(FT(5))), big(Float64(FT(5 * (1 + δ))))
            t = τr * τd / (τd - τr) * log(τd / τr)
            @test norm_synapse(FT(5), FT(5 * (1 + δ))) ≈ 1 / (exp(-t / τd) - exp(-t / τr)) rtol = 100 * eps(FT)
        end
    end

    @testset "names of the receptor groups" begin
        target(groups, sym) = (E = IF(N = 2, synapse = MultiReceptorSynapse(Receptors(_rc.(groups)...)));
                               c = SpikingSynapse(Identity(N = 1), E, sym; conn = ones(Float32, 2, 1));
                               only(k for k in keys(E.receptors) if getfield(E.receptors, k) === c.g))
        @test target((:glu, :he), :he) === :he && target((:glu, :he), :glu) === :glu      # the exact name first
        @test target((:glu, :gaba), :he) === :glu && target((:glu, :gaba), :gi) === :gaba  # aliases
        @test target((:ge, :gi), :glu) === :ge && target((:AMPA, :glu), :AMPA) === :AMPA
        @test_throws ArgumentError target((:ge, :he), :glu)                                # ambiguous
        @test_throws ArgumentError target((:AMPA, :GABA), :glu)                            # absent
        # models with the two inputs glu and gaba
        for P in (IF(N = 1), AdEx(N = 1), GLIF(N = 1, synapse = CurrentSynapse()))
            c = SpikingSynapse(Identity(N = 1), P, :he; conn = ones(Float32, 1, 1))
            @test c.g === P.receptors.glu
            @test_throws ArgumentError SpikingSynapse(Identity(N = 1), P, :AMPA; conn = ones(Float32, 1, 1))
        end
    end
end
