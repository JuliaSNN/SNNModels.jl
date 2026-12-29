#=
A slice is compared with the part of the original that it must hold.

Inputs    populations whose constructor changes a field, or whose field shows an array that is cut.
Outputs   tests: `partition` names the field that differs; a constructor that leaves the values of a slice as they are is accepted.
=#
@isdefined(test_exact) || include("../helpers.jl")
@isdefined(UserModels) || include("../user_models.jl")

split_population(p, nparts = 2) = partition(network([p])..., nparts; dt = PDT)

@testset "a constructor that changes a field" begin
    weights = rand(Xoshiro(1), Float32, 64)
    @test_throws "population E.w: the value of the slice is not that of its neurons in the original" split_population(
        UserModels.Normalised(; N = 64, w = weights))

    # a bound applied twice changes nothing
    build() = network([UserModels.Bounded(; N = 64, w = 3 .* weights)])
    A, B = run_serial!(build(); chunks = [1.0f0]), build()
    pm = run_partitions!(B, 2; chunks = [1.0f0])
    @test A.P[1].v == reduce(vcat, [part.P[1].v for part in pm.parts]) && maximum(A.P[1].w) == 1
end

@testset "a view of an array that is cut, declared common" begin
    # its copy would show the rows of one partition with the size of the whole
    @test_throws "population E.shown: the value of the slice is not that" split_population(UserModels.DeclaredView(; N = 64))
end

@testset "NaN and signed zeros are compared as values" begin
    p = IF(; N = 64)
    p.v[1:3] .= NaN32
    p.w .= -0.0f0
    pm = split_population(p)
    @test all(isnan, pm.parts[1].P[1].v[1:3]) && all(part -> all(signbit, part.P[1].w), pm.parts)
end
