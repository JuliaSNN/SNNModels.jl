# `@update` of parameter objects: computed fields follow the updated ones, the floating-point type is kept, explicit values survive.
using SNNModels, Test
using SNNModels: rebuild_parameter, snn_kw_derived, update_with_merge
@load_units
const _RB = SNNModels

# all fields equal; `rtol` for floats rounded once more
_rebuilt_same(a, b; rtol = 0) = typeof(a) == typeof(b) && all(fieldnames(typeof(a))) do f
    x, y = getfield(a, f), getfield(b, f)
    x isa AbstractFloat && rtol > 0 ? isapprox(x, y; rtol) : isequal(x, y)
end

@testset "rebuild_parameter" begin
    @testset "Receptor: computed fields ($FT)" for FT in (Float32, Float64)
        old = Receptor(T = FT, name = "AMPA", E_rev = 0, τr = 1, τd = 6, g0 = 1, target = :glu)
        config = (rec = old,)
        for (field, value) in ((:g0, 5.0), (:τr, 0.5), (:τd, 60.0))
            new = update_with_merge(config, [:rec, field], value).rec
            expected = Receptor(; T = FT, name = "AMPA", E_rev = 0, τr = 1, τd = 6, g0 = 1, target = :glu, (field => value,)...)
            @test _rebuilt_same(new, expected; rtol = 4 * eps(FT))
        end
        # independent value: the peak of gsyn (e^{-t/60} - e^{-t}) is g0
        new = (@update config rec.τd = 60.0).rec
        @test maximum(t -> new.gsyn * (exp(-t / 60) - exp(-t)), 0:0.001:20) ≈ 1 rtol = 1e-5
        @test config.rec === old
    end

    @testset "Receptor: explicit gsyn" begin
        config = (rec = Receptor(τr = 1, τd = 6, g0 = 1, gsyn = 3),)
        kept = @update config rec.τd = 60.0
        @test kept.rec.gsyn === 3f0 && kept.rec.α ≈ 1 - 1 / 60 && kept.rec.τd⁻ ≈ 1 / 60
        @test (@update config rec.E_rev = -10).rec.gsyn === 3f0
        @test (@update config rec.g0 = 2).rec.gsyn ≈ Receptor(τr = 1, τd = 6, g0 = 2).gsyn     # a new g0 always counts
        @test (@update config rec.gsyn = 4).rec.gsyn === 4f0
        # gsyn given without g0
        only_gsyn = (rec = Receptor(τr = 1, τd = 6, gsyn = 3),)
        @test (@update only_gsyn rec.τr = 2).rec.gsyn === 3f0
        @test convert_precision(only_gsyn.rec, Float64).gsyn === 3.0
    end

    @testset "invalid values are refused" begin
        config = (rec = Receptor(τr = 1, τd = 6, g0 = 1), adex = AdExParameter())
        @test_throws ArgumentError @update config rec.τr = 6
        @test_throws ArgumentError @update config rec.τd = 0
        @test_throws ArgumentError @update config adex.τw = 0
        @test_throws MethodError @update config rec.no_field = 0
    end

    @testset "synapse models and dendrites" begin
        r(target, τd) = Receptor(τr = 1, τd = τd, g0 = 1, target = target)
        config = (multi = MultiReceptorSynapse(Receptors(r(:a, 5), r(:b, 6))), rec = ReceptorSynapse(syn = Receptors(r(:glu, 5), r(:gaba, 6))),
                  tripod = TripodParameter(ds = [300um, 200um]), stick = BallAndStickParameter(ds = [300um]))
        three = Receptors(r(:gaba, 5), r(:glu, 6), r(:glu, 7))
        new = @update config begin
            multi.syn = Receptors(r(:c, 5), r(:a, 6), r(:c, 7))
            rec.syn = three
        end
        @test new.multi.receptors.a == [2] && new.multi.receptors.c == [1, 3] && length(new.multi.receptors) == 2
        @test new.rec.glu_receptors == [2, 3] && new.rec.gaba_receptors == [1]
        # lists given by the user are kept, and checked against the new receptors
        given = (rec = ReceptorSynapse(syn = three, glu_receptors = [2], gaba_receptors = [1]),)
        @test (@update given rec.syn = Receptors(r(:gaba, 1.5), r(:glu, 6), r(:glu, 8))).rec.glu_receptors == [2]
        @test_throws ArgumentError @update given rec.syn = Receptors(r(:glu, 5))

        @test (@update config tripod.ds = [100um, 150um]).tripod.type isa SNNModels.TripodNeuron
        more = (@update config tripod.ds = [100um, 150um, 200um]).tripod
        @test more.type isa MultipodNeuron && more.geometry == [:s => :d1, :s => :d2, :s => :d3]
        @test (@update config stick.ds = [100um]).stick.geometry == [:s => :d]
        two = (pod = MultipodParameter(ds = [300um, 200um]),)          # Multipod chosen by the user for two dendrites
        @test (@update two pod.ds = [100um, 150um]).pod.type isa MultipodNeuron
        @test (@update two pod.El_dend = -65mV).pod.El_dend === -65f0
    end

    # Every parameter object: updating a field with its own value changes nothing, in both precisions; another value changes this field
    # and the fields computed from it only, and equals the object built with it.
    objects(FT) = Any[
        AdExParameter(; FT), IFParameter(; FT), ExtendedIFParameter(; FT), PostSpike(; FT), HHParameter(; FT), IZParameter(; FT),
        _RB.MorrisLecarParameter(; FT), SigmoidRateParameter(; FT), GLIFParameter(3; FT), GLIFParameter(5; FT),
        PoissonHomoParameter(; FT), PoissonHetParameter(; FT), VariablePoissonParameter(; FT), InhomogeneousPoissonParam(; FT),
        SingleExpSynapse(; FT), CurrentSynapse(; FT), DoubleExpSynapse(; FT), DoubleExpCurrentSynapse(; FT), Confavreux2025Synapse(; FT),
        convert_precision(ReceptorSynapse(), FT), convert_precision(MultiReceptorSynapse(), FT), NMDAVoltageDependency(T = FT),
        AlphaCurrentSynapse(VFT = Vector{FT}, τ = [2.0, 5.0], polarity = [:exc, :inh]),
        STDPGerstner(; FT), STDPMexicanHat(; FT), STDPTriplet(; FT), vSTDPParameter(; FT), iSTDPRate(; FT), iSTDPPotential(; FT),
        MarkramSTPParameterEvent(; FT), MarkramSTPParameterTimestep(; FT), _RB.RateSynapseParameter(; FT), MultiplicativeNorm(; FT, τ = FT(20)), AdditiveNorm(; FT, τ = FT(20)),
        RandomTurnover(; FT, rate = FT(0.01)), BalancedParameter(; FT),
        make_heterogeneous(AdExParameter(; FT), 3; Vt = [-50.0, -45.0]), GLIFParameter([GLIFParameter(3; FT, C = c) for c in (50, 60)], [1, 2, 1]),
    ]
    @testset "every parameter type ($FT)" for FT in (Float32, Float64)
        for x in objects(FT), field in fieldnames(typeof(x))
            same = rebuild_parameter(x, NamedTuple{(field,)}((getfield(x, field),)))
            ok = typeof(same) == typeof(x) && all(f -> isequal(getfield(same, f), getfield(x, f)), fieldnames(typeof(x)))
            ok || @error "changed by the update" typeof(x) field
            @test ok
        end
        config = (a = AdExParameter(; FT), s = DoubleExpSynapse(; FT), g = GLIFParameter(1; FT), al = AlphaCurrentSynapse(VFT = Vector{FT}))
        new = @update config begin
            a.Vt = -51.3
            s.τre = 2
            g.C = 60.0
            al.τ = [3.0]
        end
        @test all(x -> float_type(x) === FT, values(new))
        @test new.a.Vt === FT(-51.3) && new.s.τre === FT(2) && new.g.C === FT(60) && new.al.τ == FT[3]
        # τ = 1/rate
        turnover = rebuild_parameter(RandomTurnover(; FT, rate = FT(0.01)), (rate = 0.1,))
        @test turnover.τ ≈ 10 && float_type(turnover) === FT
    end

    @testset "heterogeneous parameters" begin
        p = make_heterogeneous(AdExParameter(FT = Float64), 4; Vt = SNNModels.Uniform(-52, -48))
        @test p isa AdExParameter{Vector{Float64}}
        q = rebuild_parameter(p, (b = 10,))
        @test q.b == fill(10.0, 4) && q.Vt == p.Vt && q isa AdExParameter{Vector{Float64}}
    end

    @testset "DoubleAlphaCurrentSynapse through its keywords" begin
        table(values) = Indexed(values, [1, 2, 1])
        for x in (DoubleAlphaCurrentSynapse(τ_fast = [2, 3], τ_slow = [8, 9], amp_slow = [0.5, 0.2], polarity = [:exc, :inh], VFT = Vector{Float64}),
                  DoubleAlphaCurrentSynapse(τ_fast = table([2.0 3; 4 5]), τ_slow = table([8.0 9; 10 11]), amp_slow = table([0.5 0.2; 0.1 0.3])))
            y = rebuild_parameter(x, (;))
            @test typeof(y) == typeof(x) && y.τ == x.τ && y.amp == x.amp && y.polarity == x.polarity
        end
        x = DoubleAlphaCurrentSynapse(τ_fast = [2, 3], τ_slow = [8, 9], amp_slow = [0.5, 0.2])
        @test rebuild_parameter(x, (τ_fast = [4, 5],)).τ == [4, 8, 5, 9]
    end

    @testset "conversion, copy and file keep the fields consistent" begin
        r32 = Receptor(τr = 0.3, τd = 3.0, g0 = 0.9)
        r64 = convert_precision(r32, Float64)
        τr, τd = Float64(0.3f0), Float64(3.0f0)
        @test r64.α ≈ 1 / τr - 1 / τd rtol = 1e-15
        @test r64.gsyn ≈ Float64(0.9f0) * norm_synapse(τr, τd) rtol = 1e-15
        updated = rebuild_parameter(r32, (τd = 5.0,))
        E = IF(N = 2, synapse = ReceptorSynapse(syn = Receptors(updated), glu_receptors = [1], gaba_receptors = Int[]))
        @test modelcopy(E).synapse.syn == E.synapse.syn
        mktempdir() do dir
            save_model(model = compose(; E, silent = true), path = dir, name = "receptor", info = (N = 2,))
            @test load_model(dir, "receptor", (N = 2,)).model.pop.E.synapse.syn == E.synapse.syn
        end
    end

    @testset "computed fields found by the macro" begin
        @test keys(snn_kw_derived(Receptor)) == (:gsyn, :α, :τr⁻, :τd⁻)
        @test snn_kw_derived(MultiReceptorSynapse) == (receptors = (:syn,),)
        @test isempty(snn_kw_derived(AdExParameter)) && snn_kw_derived(Int) == (;)
    end
end
