#=
Every population type that the package exports: a partitioned run equals the serial run, or `partition` refuses the type and says why.

Inputs    the exported names of the package.
Outputs   tests; a population type that is exported without a case here fails.
=#
@isdefined(test_exact) || include("helpers.jl")

# Exported population types, without the abstract ones that serve to extend the package.
exported_populations() = filter(names(SNNModels)) do name
    type = getfield(SNNModels, name)
    type isa Type && type <: PSM.AbstractPopulation && !startswith(String(name), "Abstract")
end

const NOISE = (rate = 4kHz, μ = 3.0f0)
driven(build, target = :ge; μ = NOISE.μ, rate = NOISE.rate) = () -> begin
    p = build(N = 160, name = "p")
    network([p], [], [PoissonStimulus(p, target; param = PoissonFixed(; rate, μ))])
end
dendritic(build, compartments) = () -> begin
    p = build(N = 160, name = "p")
    network([p], [], [Stimulus(PoissonLayer(20Hz, N = 1000), p, :glu, c; conn = (p = 0.2, μ = 3.0)) for c in (:s, compartments...)])
end
alone(build; kwargs...) = () -> network([build(; N = 160, name = "p", kwargs...)])

# A network whose first population has the type; its state and its spikes, if it has any, are compared.
const EXACT = Dict(
    :IF => driven(IF), :AdEx => driven(AdEx; μ = 10.0f0), :ExtendedIF => driven(ExtendedIF), :HH => driven(HH), :IZ => driven(IZ),
    :MorrisLecar => driven(MorrisLecar; μ = 20.0f0), :GLIF => driven(GLIF, :r1; μ = 150.0f0),
    :Tripod => dendritic(Tripod, (:d1, :d2)), :BallAndStick => dendritic(BallAndStick, (:d,)), :Multipod => dendritic(Multipod, (:d1, :d2)),
    :Identity => driven(Identity, :g; rate = 100Hz),
    :PoissonPopulation => alone(PoissonPopulation; param = PoissonParameter(20Hz)),
    :InhomogeneousPoisson => alone(InhomogeneousPoisson; param = InhomogeneousPoissonParam(r0 = 20Hz, β = 3.0)),
    :VariablePoisson => alone(VariablePoisson; param = VariablePoissonParameter(r0 = 3kHz, β = 3.0)),
    :Rate => alone(Rate), :WilsonCowan => alone(WilsonCowan),
    :SigmoidRate => () -> network([SigmoidRate(; N = 160, name = "p", x = collect(Float32, 1:160) ./ 20)]),
)
const REFUSED = Dict(
    :HetRec => (() -> PSM.Population(HetRecParameter(); N = 160), "its somas read the dendrites of other neurons"),
)

@testset "the exported population types" begin
    @test Set(exported_populations()) == union(keys(EXACT), keys(REFUSED))
    @test isdisjoint(keys(EXACT), keys(REFUSED))
end

@testset "$name" for name in sort!(exported_populations())
    if haskey(REFUSED, name)
        build, reason = REFUSED[name]
        message = try
            partition(network([build()])..., 2; dt = PDT)
            "no error"
        catch e
            e isa ArgumentError ? e.msg : rethrow()
        end
        @test occursin("population type $name is not supported", message) && occursin(reason, message)
        continue
    end

    function build()
        Random.seed!(1)
        net = EXACT[name]()
        p = net.P[1]
        @assert p isa getfield(SNNModels, name)
        hasfield(typeof(p), :fire) ? monitor!(p, :fire; monitor_rate = 900Hz, monitor_time = 200ms) : monitor!(p, [:r]; SAMPLE_SIZE...)
        return net
    end
    initial, A = build().P[1], run_serial!(build())
    active(p) = haskey(p.records, :fire) ? !isempty(first(fire_events(p))) : p.x != initial.x
    @test active(A.P[1])
    for owners in (nothing, random_owners), nparts in (2, 3)
        B = build()
        pm = run_partitions!(B, nparts; assignment = assign(B, nparts, owners))
        @test isempty(differences(A, B, pm))
        gather!(pm)
        @test isempty(population_differences(A, (; slices = [[1:160]], parts = [(; P = B.P)])))
    end
end
