# Saved models: a GLIF network written by SNNModels 2.4.0 (test/data/glif/model_v240.jld2, made by make_v240_model_fixture.jl) loads
# with the current types and continues bit for bit; files written now round-trip; a newer format is refused with a readable message.
using Test, Random, JLD2
using SNNModels
@load_units

include(joinpath(@__DIR__, "..", "data", "glif", "make_v240_model_fixture.jl"))
const _IO_DATA = joinpath(@__DIR__, "..", "data", "glif")

@testset "model saved by SNNModels 2.4.0" begin
    r = SNNload(path = joinpath(_IO_DATA, "model_v240.jld2"))
    E = r.model.pop.E
    @test E isa GLIF
    @test E.coefs isa SNNModels.ConstCoefs
    @test E.param isa GLIFParameter
    @test E.synvars.coefs isa SNNModels.AlphaConstCoefs
    @test !hasproperty(r, Symbol(SNNModels.FORMAT_KEY))
    # the file stores its spike source under the former type name `SNNModels.Poisson`: it loads as `PoissonPopulation`
    @test r.model.pop.P isa PoissonPopulation
    @test r.model.pop.P.N == 30
    @test glif_fixture_continuation(r.model) == readlines(joinpath(_IO_DATA, "model_v240_continuation.txt"))
end

@testset "round trip of the current format" begin
    mktempdir() do dir
        model = glif_fixture_model()
        sim!(model, 20ms)
        file = SNNsave(model; path = dir, name = "rt", info = (v = 1,), type = :model)
        @test JLD2.load(file)[SNNModels.FORMAT_KEY] == SNNModels.FORMAT_VERSION
        r = SNNload(path = file)
        @test r.model.pop.E.v == model.pop.E.v
        @test typeof(r.model.pop.E) == typeof(model.pop.E)
        # a population with Indexed parameters
        table = [GLIFParameter(3; C = 50.0 + i, El = -70.0 - i) for i in 1:4]
        param = GLIFParameter(table, rand(1:4, 20))
        syn = AlphaCurrentSynapse([2.0 5.0; 3.0 6.0; 4.0 7.0], rand(1:3, 20))
        E = GLIF(N = 20, param = param, synapse = syn, name = "H")
        het = compose(; E, silent = true)
        file = SNNsave(het; path = dir, name = "het", info = (v = 1,), type = :model)
        r = SNNload(path = file)
        @test r.model.pop.E.param.El == E.param.El
        @test r.model.pop.E.coefs isa typeof(E.coefs)
    end
end

@testset "newer format is refused" begin
    mktempdir() do dir
        file = joinpath(dir, "future.jld2")
        JLD2.save(file, Dict("model" => 1, SNNModels.FORMAT_KEY => SNNModels.FORMAT_VERSION + 1))
        @test_throws ArgumentError SNNload(path = file)
        msg = try SNNload(path = file); "" catch e; sprint(showerror, e) end
        @test occursin("format version", msg)
    end
end
