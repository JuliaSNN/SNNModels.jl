# GLIFParameter: validation rules (NEST glif_psc) and the converters from Allen neuron_config and NEST dictionaries.
# Criteria (CLAUDE/plan_glif.md, tests 8 and 9):
#   8. each invalid parameter set throws ArgumentError;
#   9. Allen 637930677_lif_r_asc_a -> values computed independently in Python (rtol 1e-12, Float64); levels of the five
#      configurations; NEST 593618144 dictionary -> fields equal the dictionary values, synapse with its tau_syn.
using Test
using SNNModels
@load_units

include(joinpath(@__DIR__, "..", "data", "glif", "glif_configs.jl"))

@testset "GLIFParameter" verbose = true begin

    @testset "levels and defaults" begin
        for level in 1:5
            p = GLIFParameter(level)
            @test glif_level(p) == level
            @test float_type(p) === Float32
        end
        p64 = GLIFParameter(5; FT = Float64)
        @test float_type(p64) === Float64 && eltype(p64.asc_k) === Float64
        @test convert_precision(GLIFParameter(4), Float64) isa GLIFParameter{Float64,Vector{Float64}}
        @test_throws ArgumentError GLIFParameter(6)
        @test_throws ArgumentError make_heterogeneous(GLIFParameter(1), 10)
    end

    @testset "(8) validation" begin
        bad = [
            (spike_dependent_threshold = false, after_spike_currents = false, adapting_threshold = true),   # A without R, ASC
            (spike_dependent_threshold = true, after_spike_currents = false, adapting_threshold = true),    # R + A without ASC
            (spike_dependent_threshold = false, after_spike_currents = true, adapting_threshold = true),    # ASC + A without R
            (C = -1.0,), (gl = 0.0,), (t_ref = 0.0,),
            (asc_k = [0.1],),                                     # lengths differ
            (Vr = -40.0,),                                        # Vr >= Vt without R
        ]
        for kw in bad
            @test_throws ArgumentError GLIFParameter(; kw...)
        end
        @test_throws ArgumentError GLIFParameter(3; asc_k = [0.1, -0.2])
        @test_throws ArgumentError GLIFParameter(3; asc_r = [1.0, 1.5])
        @test_throws ArgumentError GLIFParameter(2; b_s = 0.0)
        @test_throws ArgumentError GLIFParameter(2; f_v = 1.2)
        @test_throws ArgumentError GLIFParameter(5; b_v = 0.0)
        # unused mechanisms are not validated (NEST: V_reset only matters without R)
        @test GLIFParameter(2; Vr = -40.0) isa GLIFParameter
        # NEST caveat: reset above the post-spike threshold warns
        @test_logs (:warn,) GLIFParameter(2; f_v = 1.0, δv = 5.0, a_s = 0.1)
    end

    @testset "(9) Allen neuron_config 637930677" begin
        p = glif_parameter_from_allen(GLIF_ALLEN_637930677["lif_r_asc_a"]; FT = Float64)
        # expected values computed in Python from the JSON file (validation/glif/reference)
        expected = (El = -71.39990234375, Vt = -53.39118007336395, gl = 2.9407850592455422, C = 85.87009771685807,
            t_ref = 6.7, a_s = 1.9193415026425238, b_s = 0.10299935176846839, a_v = 0.009244321037622336,
            b_v = 0.034344467877141946, f_v = 0.3987646006290668, δv = 4.055590135223554)
        for (k, v) in pairs(expected)
            @test isapprox(getfield(p, k), v; rtol = 1e-12)
        end
        @test isapprox(p.asc_k, [0.03, 0.3]; rtol = 1e-12)
        @test isapprox(p.asc_amp, [-73.83464366961142, -449.68285427360047]; rtol = 1e-12)
        @test p.asc_r == [1.0, 1.0] && p.asc_init == [0.0, 0.0]
        @test glif_level(p) == 5

        levels = Dict("lif" => 1, "lif_r" => 2, "lif_asc" => 3, "lif_r_asc" => 4, "lif_r_asc_a" => 5)
        for (name, level) in levels
            q = glif_parameter_from_allen(GLIF_ALLEN_637930677[name])
            @test glif_level(q) == level
            @test float_type(q) === Float32
            # levels 1 and 3 reset to El_reference
            level in (1, 3) && @test q.Vr ≈ -71.39990234375f0
            # models without ASC carry no currents
            level in (1, 2) && @test isempty(q.asc_k)
        end
    end

    @testset "(9) NEST / BMTK dictionary 593618144" begin
        d = GLIF_NEST_593618144
        p = glif_parameter_from_nest(d; FT = Float64)
        @test (p.C, p.gl, p.El, p.Vt, p.Vr, p.t_ref) == (d["C_m"], d["g"], d["E_L"], d["V_th"], d["V_reset"], d["t_ref"])
        @test p.asc_k == Float64.(d["asc_decay"]) && p.asc_amp == Float64.(d["asc_amps"]) && p.asc_init == Float64.(d["asc_init"])
        @test p.asc_r == [1.0, 1.0]
        @test glif_level(p) == 3
        syn = glif_synapse_from_nest(d)
        @test syn.τ == Float32[5.5, 8.5, 2.8, 5.8] && syn.names == (:r1, :r2, :r3, :r4)
        @test glif_synapse_from_nest(Dict{String,Any}()).τ == Float32[2.0]
    end
end
