# Parameter forms of het.jl: Cst, Indexed, compact_index, sample_rows, table_field.
using Test, Random
using SNNModels

@testset "Utils - het.jl" begin
    @testset "Cst" begin
        c = Cst(2.5f0)
        @test c[1] == 2.5f0 && c[7, 3] == 2.5f0
    end

    @testset "Indexed vector table" begin
        table = Float32[10, 20, 30]
        x = Indexed(table, [3, 1, 1, 2])
        @test eltype(x.index) === UInt8
        @test size(x) == (4,) && length(x) == 4 && eltype(x) === Float32
        @test collect(x) == Float32[30, 10, 10, 20]
        @test x[2] == 10f0
        @test sum(x) == 70f0
    end

    @testset "Indexed matrix table" begin
        table = [1.0 2.0; 3.0 4.0; 5.0 6.0]
        x = Indexed(table, [2, 3, 3, 1])
        @test size(x) == (4, 2)
        @test x[1, :] == [3.0, 4.0] && x[4, 2] == 2.0
        @test Matrix(x) == table[[2, 3, 3, 1], :]
    end

    @testset "index type and validation" begin
        @test eltype(compact_index([1, 2], 255)) === UInt8
        @test eltype(compact_index([1, 2], 256)) === UInt16
        @test eltype(compact_index([1, 2], 65_536)) === UInt32
        @test_throws ArgumentError Indexed([1.0, 2.0], [1, 3])
        @test_throws ArgumentError Indexed([1.0, 2.0], [0, 1])
        @test_throws ArgumentError Indexed(zeros(2, 2, 2), [1])
        # a map of the compact type is shared, not copied
        index = compact_index([1, 2, 1], 2)
        @test Indexed([1.0, 2.0], index).index === index && Indexed([3.0, 4.0], index).index === index
        @test compact_index(index, 2) === index
        # 256 rows need UInt16 and are read correctly
        table = collect(1.0:256.0)
        @test Indexed(table, [256, 1]) |> collect == [256.0, 1.0]
    end

    @testset "sample_rows" begin
        a = sample_rows(MersenneTwister(1), 40, 1000)
        @test a == sample_rows(MersenneTwister(1), 40, 1000)
        @test eltype(a) === UInt8 && length(a) == 1000 && 1 <= minimum(a) && maximum(a) <= 40
        @test length(unique(a)) == 40
        @test eltype(sample_rows(MersenneTwister(1), 300, 10)) === UInt16
        # weights: a row with zero weight is never drawn, one with all the weight always
        w = sample_rows(MersenneTwister(2), 3, 5000; weights = [0.0, 1.0, 3.0])
        @test !(1 in w) && 0.7 < count(==(3), w) / length(w) < 0.8
        @test all(==(2), sample_rows(MersenneTwister(2), 3, 50; weights = [0, 1, 0]))
        @test_throws ArgumentError sample_rows(MersenneTwister(1), 3, 5; weights = [1.0, 2.0])
        @test_throws ArgumentError sample_rows(MersenneTwister(1), 3, 5; weights = [0.0, 0.0, 0.0])
        @test_throws ArgumentError sample_rows(MersenneTwister(1), 3, 5; weights = [-1.0, 2.0, 1.0])
    end

    @testset "table_field" begin
        index = compact_index([1, 2, 2], 2)
        @test table_field([1.5, 1.5], index) === 1.5
        x = table_field([1.0, 2.0], index)
        @test x isa Indexed && x.index === index && collect(x) == [1.0, 2.0, 2.0]
        @test table_field([[1.0, 2.0], [1.0, 2.0]], index) == [1.0, 2.0]
        m = table_field([[1.0, 2.0], [3.0, 4.0]], index)
        @test m isa Indexed && size(m) == (3, 2) && m[3, :] == [3.0, 4.0]
        @test_throws ArgumentError table_field([[1.0], [1.0, 2.0]], index)
    end
end
