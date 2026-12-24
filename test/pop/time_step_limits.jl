# Stability limit of the time step of the dendritic models: against simulation and against the eigenvalues, and the warning of a run.
using SNNModels, Test
using SNNModels.LinearAlgebra
using SNNModels: largest_time_step
@load_units

# passive neuron (no exponential term, no spikes, no adaptation), displaced from rest; returns the final distance from rest
function _displaced(p, dt, steps)
    p.v_s .= -70.6
    getfield(p, hasfield(typeof(p), :v_d) ? :v_d : :v_d1) .= -69.6
    for _ in 1:steps
        integrate!(p, p.param, dt)
    end
    return abs(getfield(p, hasfield(typeof(p), :v_d) ? :v_d : :v_d1)[1] + 70.6)
end

@testset "time step limits" begin
    adex = AdExParameter(FT = Float64, ΔT = -1, a = 0, b = 0)
    common = (; VFT = Vector{Float64}, adex, Vspike = 1.0f9)
    mice(ds) = (; ds, physiology = mouse_dend)
    neurons = [
        Tripod(; N = 1, common..., param = TripodParameter(ds = [60um, 60um])),
        Tripod(; N = 1, common..., param = TripodParameter(ds = [80um, 400um])),
        Tripod(; N = 1, common..., param = TripodParameter(; mice([100um, 60um])...)),
        BallAndStick(; N = 1, common..., param = BallAndStickParameter(ds = [70um])),
        BallAndStick(; N = 1, common..., param = BallAndStickParameter(; mice([200um])...)),
        Multipod(; N = 1, common..., param = MultipodParameter(ds = [90um, 80um, 300um, 80um])),
        Tripod(; N = 1, common..., param = TripodParameter(ds = [60um, 100um]), scheme = PaperScheme()),
        Tripod(; N = 1, common..., param = TripodParameter(; mice([60um, 100um])...), scheme = PaperScheme()),
    ]
    for p in neurons
        limit = largest_time_step(p)
        @test _displaced(p, 0.98 * limit, 4000) < 1e-3
        @test _displaced(p, 1.02 * limit, 4000) > 1e6
    end

    @testset "eigenvalues of the linear equations, adaptation included" begin
        p = Tripod(N = 1, VFT = Vector{Float64}, param = TripodParameter(ds = [80um, 150um]))
        C, gl, a, τw = p.adex.C, p.adex.gl, p.adex.a, p.adex.τw
        (g1, m1, C1), (g2, m2, C2) = ((d.gax[1], d.gm[1], d.C[1]) for d in (p.d1, p.d2))
        A = [-(gl+g1+g2)/C  g1/C            g2/C           -1/C
             g1/C1          -(m1+g1)/C1     0              0
             g2/C2          0               -(m2+g2)/C2    0
             a/τw           0               0              -1/τw]
        @test largest_time_step(p) ≈ 2 / maximum(abs, eigvals(A)) rtol = 1e-3
        # about 8 Cd Ri l²/d for a short dendrite
        @test largest_time_step(Tripod(N = 1, param = TripodParameter(ds = [30um, 400um]))) ≈ 0.018 rtol = 0.02
    end

    @testset "warning at the start of a run" begin
        short(N = 3) = Tripod(; N, name = "short", param = TripodParameter(ds = [60um, 300um]))
        @test_logs (:warn, r"Tripod `short`.*dt = 0.125 ms.*3 of 3 neurons.*60.0 um.*Largest stable dt: 0.07") match_mode = :any sim!([short()]; duration = 1ms)
        logs, _ = Test.collect_test_logs(() -> sim!([short()]; duration = 5ms); min_level = SNNModels.Logging.Warn)
        @test length(logs) == 1                                     # once per run
        logs, _ = Test.collect_test_logs(() -> train!([short()]; duration = 5ms); min_level = SNNModels.Logging.Warn)
        @test length(logs) == 1
        for quiet in (short(), Tripod(N = 5), BallAndStick(N = 5), Multipod(N = 5), Tripod(N = 2, param = TripodParameter(ds = soma_only)), Tripod(N = 0))
            dt = quiet.name == "short" ? 0.05ms : 0.125ms
            @test_logs min_level = SNNModels.Logging.Warn sim!([quiet]; duration = 1ms, dt)
        end
        # one neuron with a short dendrite is enough
        mixed = Tripod(N = 20)
        set_dendrite_length!(mixed, 2, 50um; neurons = 7:7)
        @test_logs (:warn, r"1 of 20 neurons.*50.0 um") match_mode = :any sim!([mixed]; duration = 1ms)
    end

    @testset "forward Euler synapses" begin
        run(p, dt) = Test.collect_test_logs(() -> sim!([p]; duration = 2ms, dt); min_level = SNNModels.Logging.Warn)[1]
        @test isempty(run(IF(N = 2), 0.5f0))                                     # dt = τri: the rise takes one step
        @test occursin("τri", only(run(IF(N = 2, name = "e"), 0.75f0)).message)
        @test isempty(run(IF(N = 2, synapse = SingleExpSynapse()), 0.75f0))      # exact at any dt
        @test occursin("τGABA", only(run(AdEx(N = 2, synapse = Confavreux2025Synapse(τGABA = 0.2)), 0.25f0)).message)
    end
end
