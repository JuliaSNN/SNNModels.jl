# Define test structs
using Test
@kwdef struct TestStruct
    z::Any
    s::Any
end

@kwdef struct AnotherStruct
    x::Any
    y::Any
end
# Test cases for @update and @update! macros with nested structs
# function test_update_macros_with_structs()


@testset "Update macros" begin
    # Test case 1: Simple struct update
    struct_config1 = TestStruct(10, AnotherStruct(5, 6))
    config1 = (a = 10, b = 2, c = struct_config1)
    @update! config1 begin
        z = 20
        s = 30
    end
    @test config1.a == 10
    @test config1.b == 2
    @test config1.c.z == 10
    @test config1.c.s == AnotherStruct(5, 6)

    # Test case 2: Nested struct update
    struct_config2 = TestStruct(10, AnotherStruct(5, 6))
    config2 = (a = 10, b = 2, c = struct_config2)
    @update! config2 begin
        c.z = 20
        c.s = 30
    end
    @test config2.a == 10
    @test config2.b == 2
    @test config2.c.z == 20
    @test config2.c.s == 30

    # Test case 3: Deep nested struct update
    struct_config3 = TestStruct(10, AdExParameter())
    config3 = (a = 10, b = 2, c = struct_config3)
    @update! config3 begin
        c.s.Vr = 200
    end
    @test config3.a == 10
    @test config3.b == 2
    @test config3.c.z == 10
    @test config3.c.s.Vr == 200

    # Test case 4: Mixed named tuple and struct update
    struct_config4 = TestStruct(10, AnotherStruct(5, 6))
    config4 = (a = 10, b = (d = 2, e = 3), c = struct_config4)
    @update! config4 begin
        b.d = 4
        c.z = 20
        c.s.x = 100
    end
    @test config4.a == 10
    @test config4.b.d == 4
    @test config4.b.e == 3
    @test config4.c.z == 20
    @test config4.c.s.x == 100
    @test config4.c.s.y == 6

    # Test case 5: Create new nested struct
    struct_config5 = TestStruct(10, AnotherStruct(5, 6))
    config5 = (a = 10, b = 2, c = struct_config5)
    @test_throws MethodError @update! config5 begin
        c.s.new_field = 100
    end
    @test config5.a == 10
    @test config5.b == 2
    @test config5.c.z == 10
    @test config5.c.s.x == 5
    @test config5.c.s.y == 6


    config1 = (a = 1, b = (c = 2, d = 3))
    updated1 = @update! config1 begin
        a = 4
    end
    @test updated1.a == 4
    @test updated1.b.c == 2
    @test updated1.b.d == 3

    # Test case 2: Nested update
    config2 = (a = 1, b = (c = 2, d = 3))
    updated2 = @update config2 begin
        b.c = 5
    end
    @test updated2.a == 1
    @test updated2.b.c == 5
    @test updated2.b.d == 3

    # Test case 3: Multiple updates in a block
    config3 = (a = 1, b = (c = 2, d = 3))
    updated3 = @update config3 begin
        a = 4
        b.c = 5
    end
    @test updated3.a == 4
    @test updated3.b.c == 5
    @test updated3.b.d == 3

    # Test case 4: Create new nested structure
    config4 = (a = 1,)
    updated4 = @update config4 begin
        b.c = 2
    end
    @test updated4.a == 1
    @test updated4.b.c == 2

    # Test case 5: Overwrite non-NamedTuple field
    config5 = (a = 1, b = 2)
    @test_throws TypeError updated5 = @update config5 begin
        b.c = 3
    end

    # Test case 6: Simple update with !
    config6 = (a = 1, b = (c = 2, d = 3))
    @update! config6 begin
        a = 4
    end
    @test config6.a == 4
    @test config6.b.c == 2
    @test config6.b.d == 3

    # Test case 7: Nested update with !
    config7 = (a = 1, b = (c = 2, d = 3))
    @update! config7 begin
        b.c = 5
    end
    @test config7.a == 1
    @test config7.b.c == 5
    @test config7.b.d == 3

    # Test case 8: Multiple updates in a block with !
    config8 = (a = 1, b = (c = 2, d = 3))
    @update! config8 begin
        a = 4
        b.c = 5
    end
    @test config8.a == 4
    @test config8.b.c == 5
    @test config8.b.d == 3

    # Test case 9: Create new nested structure with !
    config9 = (a = 1,)
    @update! config9 begin
        b.c = 2
    end
    @test config9.a == 1
    @test config9.b.c == 2

    # Test case 10: Overwrite non-NamedTuple field with !
    config10 = (a = 1, b = 2)
    @test_throws TypeError @update! config10 begin
        b.c = 3
    end
    @test config10.a == 1
    @test config10.b == 2
    # @test config10.b.c == 3

end

@testset "@update and @update!: updating operators" begin
    E = IFParameter(Vt = -50mV)
    config = (a = 10.0, b = (c = 2.0, d = [1.0, 2.0]), E = E)
    # single line
    @test (@update config a += 5).a == 15
    @test (@update config a -= 5).a == 5
    @test (@update config a *= 5).a == 50
    @test (@update config a /= 5).a == 2
    @test (@update config a ^= 2).a == 100
    @test (@update config b.c *= 3).b == (c = 6.0, d = [1.0, 2.0])
    @test (@update config b.d += [1.0, 1.0]).b.d == [2.0, 3.0]
    @test (@update config E.Vt *= 1.5).E.Vt === -75.0f0
    @test config == (a = 10.0, b = (c = 2.0, d = [1.0, 2.0]), E = E)      # unchanged
    # block: every line sees the lines before it; the right-hand side is evaluated once, in the scope of the caller
    calls = Ref(0)
    step() = (calls[] += 1; 1.0)
    new = @update config begin
        a = 1
        a += step()
        a *= 10
        b.c -= config.a
    end
    @test (new.a, new.b.c, calls[]) == (20.0, -8.0, 1)
    # in place
    copy1, copy2 = deepcopy(config), deepcopy(config)
    @update! copy1 b.c += 1
    @test copy1.b.c == 3
    @update! copy2 begin
        a /= 2
        E.Vt += 5mV
    end
    @test copy2.a == 5 && copy2.E.Vt === -45.0f0
    # a field that does not exist has no old value
    @test_throws ArgumentError @update config z += 1
    @test_throws ArgumentError @update config b.z += 1
    @test_throws ArgumentError @update config E.nofield += 1
end

@testset "@update and @update!: other forms are refused when the macro expands" begin
    expansion_error(ex) = try
        macroexpand(@__MODULE__, ex)
        nothing
    catch e
        e isa LoadError ? e.error : e
    end
    wrong = (:(a ÷= 2), :(a .+= 2), :(a .= 2), :(a => 2), :(a == 2), :(a), :(f(2)), :((a, b.c) = (1, 2)), :(b[1] = 2), :(a[1].c = 2), :(b.c.d), 3,
             :(a := 2), :(a::Int = 2))
    for ex in wrong, name in (Symbol("@update"), Symbol("@update!"))
        for form in (ex, Expr(:block, :(a = 1), ex))
            e = expansion_error(Expr(:macrocall, name, LineNumberNode(1), :config, form))
            @test e isa ArgumentError && occursin(string(name), e.msg) && occursin("path.to.field", e.msg)
        end
    end
end
