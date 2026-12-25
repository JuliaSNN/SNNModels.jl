# Input that used to be accepted and gave wrong results, or was refused without a clear error.
using SNNModels, Test
using JLD2
@load_units

@testset "parameter checks" begin
    @testset "impossible values" begin
        for f in (() -> IFParameter(C = -281, gl = 40), () -> IFParameter(C = 0, gl = 40), () -> AdExParameter(C = 281, gl = -40),
                  () -> AdExParameter(τw = 0), () -> IFParameter(τw = -1), () -> IFParameter(τm = 0, R = 0.06),
                  () -> PostSpike(τabs = -1), () -> PostSpike(up = -1), () -> PostSpike(τA = 0),
                  () -> ExtendedIFParameter(Cm = 0), () -> ExtendedIFParameter(τabs = -1), () -> IZParameter(τe = 0), () -> IZParameter(τi = -1),
                  () -> HHParameter(τe = 0), () -> SNNModels.MorrisLecarParameter(Cm = -1), () -> HetRecParameter(τm = 0),
                  () -> HetRecParameter(τabs = -1), () -> make_heterogeneous(AdExParameter(), 3; C = [-1.0, -2.0]))
            @test_throws ArgumentError f()
        end
        err = try AdExParameter(C = -281, gl = 40) catch e; e end
        @test occursin("`C` must be positive", err.msg)
        # used on purpose: no adaptation, no refractory period
        @test IFParameter(τw = 0).τw == 0 && PostSpike(τabs = 0, up = 0).τabs == 0
    end

    @testset "make_heterogeneous" begin
        err = try make_heterogeneous(AdExParameter(), 5; EL = SNNModels.Uniform(-72, -68)) catch e; e end
        @test err isa ArgumentError && occursin("EL", err.msg) && occursin("El", err.msg)
        @test_throws ArgumentError make_heterogeneous(GLIFParameter(1), 5; EL = [1.0])
        p = make_heterogeneous(AdExParameter(), 200; El = SNNModels.Uniform(-72, -68))
        @test length(unique(p.El)) > 100 && p isa AdExParameter{Vector{Float32}}
        # drawn again for one field: the others are kept
        q = make_heterogeneous(p, 200; b = [10.0])
        @test q.El == p.El && all(==(10), q.b)
        @test_throws ArgumentError make_heterogeneous(p, 100)
        # a Float64 population runs with its Float64 parameters
        d = make_heterogeneous(AdExParameter(FT = Float64), 4; b = [10.0, 80.0])
        E = AdEx(N = 4, VFT = Vector{Float64}, param = d, v = fill(-60.0, 4), θ = copy(d.Vt))
        integrate!(E, E.param, 0.1)
        @test all(isfinite, E.v)
    end

    @testset "number of dendrites" begin
        @test_throws ArgumentError BallAndStick(N = 1, param = TripodParameter(ds = [300um, 150um]))
        @test_throws ArgumentError Tripod(N = 1, param = BallAndStickParameter(ds = [300um]))
        @test_throws ArgumentError Tripod(N = 1, param = MultipodParameter(ds = fill(300um, 3)))
        err = try Tripod(N = 1, param = BallAndStickParameter(ds = [300um])) catch e; e end
        @test occursin("BallAndStick", err.msg)
    end

    @testset "different receptors on soma and dendrite" begin
        AMPA = MultiReceptorSynapse(Receptors(Receptor(τr = 1, τd = 6, g0 = 1, target = :AMPA)))
        alpha = AlphaCurrentSynapse(τ = [2.0])
        input(post, sym, comp) = SpikingSynapse(Identity(N = 1), post, sym, comp; conn = ones(Float32, 1, 1))
        stick(; kw...) = BallAndStick(; N = 1, param = BallAndStickParameter(ds = [200um]), kw...)
        tripod(; kw...) = Tripod(; N = 1, param = TripodParameter(ds = [200um, 200um]), kw...)

        b = stick(dend_syn = AMPA)
        @test keys(b.receptors_d) == (:AMPA,) && keys(b.receptors_s) == (:glu, :gaba)
        @test input(b, :AMPA, :d).g === b.receptors_d.AMPA && input(b, :ge, :s).g === b.receptors_s.glu
        @test_throws ArgumentError input(b, :glu, :d)

        for (p, d) in ((stick(soma_syn = alpha), :d), (tripod(soma_syn = alpha), :d1))
            c = input(p, :glu, d)
            @test c.g === getfield(p, Symbol(:receptors_, d)).glu
            @test Base.mightalias(input(p, :r1, :s).g, p.receptors_s.r1)
            @test_throws ArgumentError input(p, :glu, :s)
            # the input reaches the soma: against the same neuron without it
            other = p isa Tripod ? tripod(soma_syn = alpha) : stick(soma_syn = alpha)
            for q in (p, other), f in fieldnames(typeof(q)); startswith(string(f), "v_") && f != :v_pred && fill!(getfield(q, f), -70.6f0); end
            c.g .= 30
            for _ in 1:80; integrate!(p, p.param, 0.125f0); integrate!(other, other.param, 0.125f0); end
            @test p.v_s[1] > other.v_s[1] + 0.5
        end
    end

    @testset "BallAndStick of a file written before the soma had its own receptor type" begin
        b = BallAndStick(N = 2)
        T = typeof(b)
        old = T.parameters[1:11]
        @test SNNModels._upgrade_target("SNNModels.BallAndStick", Any[old...]) === T
        stored = NamedTuple{fieldnames(T)}(map(f -> getfield(b, f), fieldnames(T)))
        @test JLD2.rconvert(T, stored).v_s === b.v_s
    end
end
