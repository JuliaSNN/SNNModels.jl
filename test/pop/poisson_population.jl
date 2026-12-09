# PoissonPopulation: the exported name of the Poisson spike-source population (renamed from `Poisson` in 2.6.0, because `Poisson`
# clashed with `Distributions.Poisson`). `SNNModels.Poisson` stays as a deprecated, non-exported binding of the same type.
using SNNModels
using Test
using Random
@load_units

@testset "PoissonPopulation: new name" begin
    P = PoissonPopulation(N = 40, param = PoissonParameter(10Hz))
    @test P isa PoissonPopulation
    @test P isa SNNModels.AbstractPopulation
    @test P.N == 40
    @test P.param.rate ≈ 10.0f0Hz
    # the generic constructor from a parameter object returns the same type
    @test SNNModels.Population(PoissonParameter(10Hz); N = 5) isa PoissonPopulation
    # the default name of the population is unchanged
    @test PoissonPopulation(N = 3).name == "Poisson"
end

@testset "export list: PoissonPopulation yes, Poisson no" begin
    @test :PoissonPopulation in names(SNNModels)
    @test !(:Poisson in names(SNNModels))
    # `using SNNModels` and `using Distributions` together leave the bare name `Poisson` to Distributions
    @test !Base.isexported(SNNModels, :Poisson)
end

@testset "deprecated alias SNNModels.Poisson" begin
    # same type object: construction, dispatch, subtyping and `isa` behave identically
    @test SNNModels.Poisson === SNNModels.PoissonPopulation
    P = SNNModels.Poisson(N = 20, param = SNNModels.PoissonParameter(20Hz))
    @test P isa SNNModels.PoissonPopulation
    @test typeof(P) === typeof(PoissonPopulation(N = 20, param = PoissonParameter(20Hz)))
    f(::SNNModels.Poisson) = :old
    @test f(PoissonPopulation(N = 2)) === :old
    g(::PoissonPopulation) = :new
    @test g(SNNModels.Poisson(N = 2)) === :new
    # simulation behaviour: same seed, same spikes through both names
    spikes(T) = begin
        Random.seed!(7)
        E = T(N = 50, param = SNNModels.PoissonParameter(50Hz))
        monitor!(E, [:fire])
        sim!([E]; duration = 100ms)
        sum(length, spiketimes(E))
    end
    @test spikes(SNNModels.Poisson) == spikes(PoissonPopulation)
end

@testset "deprecation warning, qualified use, in a fresh process" begin
    # the deprecation of a binding is issued where the name is used; checked in a new session (`--depwarn=yes`)
    code = "using SNNModels; P = SNNModels.Poisson(N = 3); println(\"TYPE \", typeof(P).name.name)"
    err = Pipe()
    out = read(pipeline(`$(Base.julia_cmd()) --depwarn=yes --project=$(Base.active_project()) -e $code`; stderr = err), String)
    close(err.in)
    warnings = read(err, String)
    @test occursin("TYPE PoissonPopulation", out)
    @test occursin("deprecated", warnings)
    @test occursin("PoissonPopulation", warnings)
end

@testset "old file layout: stored type name SNNModels.Poisson" begin
    VFT, IT, PP = Vector{Float32}, Int32, SNNModels.PoissonHomoParameter{Float32}
    @test SNNModels._upgrade_target("SNNModels.Poisson", Any[VFT, IT, PP]) === PoissonPopulation{VFT,IT,PP}
    # a file with the new name goes through the default typemap
    @test SNNModels._upgrade_target("SNNModels.PoissonPopulation", Any[VFT, IT, PP]) === nothing
end
