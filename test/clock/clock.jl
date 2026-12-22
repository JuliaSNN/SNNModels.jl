#=
The simulation clock (`Time`)
=============================

Purpose: the time is the value given by the integer step counter, for any run length, any `dt` and both precisions of
the model; it is never the result of an accumulation.

Inputs: none (clocks are built and advanced here, without a network, except for the chunk and step-count tests).
Outputs: test results.
=#
using SNNModels
using Test
using Random
@load_units

# advance `T` by `n` steps (function barrier: the loop is compiled for the types of `T` and `dt`)
function advance!(T, dt, n)
    for _ in 1:n
        update_time!(T, dt)
    end
    return T
end

# one day in ms, and the time at which a Float32 clock stops at every dt
const DAY_MS = 86_400_000.0
const FLOAT32_STOP_MS = 2.0^21

@testset "Exact clock" begin

    @testset "10 million steps: dt = $dt, $FT" for dt in (0.1, 0.125, 0.05), FT in (Float32, Float64)
        T = advance!(Time{FT}(; dt = FT(dt)), FT(dt), 10_000_000)
        steps_per_ms = round(Int, 1 / dt)
        @test get_step(T) == 10_000_000
        @test get_time(T) == 10_000_000 / steps_per_ms
    end

    @testset "every step is the decimal multiple of dt" begin
        T = Time()
        times = [(update_time!(T, 0.1f0); get_time(T)) for _ in 1:20_000]
        @test times == [n / 10 for n in 1:20_000]
        @test times[3] === 0.3
    end

    @testset "past $what: dt = $dt, $FT" for (what, t0) in (("2^21 ms", FLOAT32_STOP_MS), ("24 h", DAY_MS)),
        dt in (0.1, 0.125, 0.05), FT in (Float32, Float64)

        T = Time{FT}(t0; dt = FT(dt))
        n0 = get_step(T)
        @test n0 == round(Int, t0 / dt)
        # one step moves the clock by one dt, also where Float32 cannot represent it
        advance!(T, FT(dt), 1)
        @test get_time(T) ≈ t0 + dt atol = 1e-7
        advance!(T, FT(dt), 99_999)
        @test get_step(T) == n0 + 100_000
        @test get_time(T) ≈ t0 + 100_000 * dt atol = 1e-7
    end

    @testset "types: Float64 time and integer steps for both precisions" begin
        for FT in (Float32, Float64)
            T = advance!(Time{FT}(), FT(0.1), 3)
            @test get_time(T) isa Float64
            @test get_step(T) isa Int
            @test get_dt(T) === FT(0.1)
            @test float_type(T) === FT
        end
    end

    @testset "a dt that is not a whole fraction of 1 ms" begin
        T = advance!(Time(), 0.3f0, 1_000_000)
        @test get_time(T) ≈ 300_000.0 atol = 1e-7
    end

    @testset "no allocation per step" begin
        allocated(T, dt) = @allocated advance!(T, dt, 1000)
        for FT in (Float32, Float64)
            T = Time{FT}(DAY_MS; dt = FT(0.1))
            allocated(T, FT(0.1))
            @test allocated(T, FT(0.1)) == 0
        end
    end

    @testset "change of dt: time continuous, one count per step" begin
        T = Time()
        expected, steps = 0.0, 0
        for dt in (0.1f0, 0.125f0, 0.05f0, 0.1f0)
            advance!(T, dt, 12_345)
            expected += 12_345 * parse(Float64, string(dt))
            steps += 12_345
            @test get_time(T) ≈ expected atol = 1e-9
            @test get_step(T) == steps
            @test get_dt(T) === dt
        end
    end

    @testset "direct writes to the time and to the step counter" begin
        T = advance!(Time(), 0.1f0, 10)

        # the written time is kept, the counter goes on
        T.t[1] = 600_000.0
        advance!(T, 0.1f0, 5)
        @test get_time(T) ≈ 600_000.5 atol = 1e-9
        @test get_step(T) == 15

        # the written counter is kept, the time goes on
        T.tt[1] = 40_000_000
        advance!(T, 0.1f0, 5)
        @test get_step(T) == 40_000_005
        @test get_time(T) ≈ 600_001.0 atol = 1e-9
    end

    @testset "copy, reset, modelcopy" begin
        source = advance!(Time{Float64}(DAY_MS; dt = 0.1), 0.1, 7)
        for FT in (Float32, Float64)
            T = Time{FT}()
            update_time!(T, source)
            @test get_time(T) == get_time(source) && get_step(T) == get_step(source)
            # dt and base are copied too: both clocks go on together
            advance!(T, FT(0.1), 1000); other = advance!(deepcopy(source), 0.1, 1000)
            @test get_time(T) == get_time(other) && get_step(T) == get_step(other)
        end

        T = modelcopy(source)
        advance!(T, 0.1, 1)
        @test get_step(T) == get_step(source) + 1
        @test get_time(T) ≈ get_time(source) + 0.1 atol = 1e-7

        reset_time!(source)
        @test get_time(source) == 0 && get_step(source) == 0
        advance!(source, 0.1, 3)
        @test get_time(source) == 0.3
    end

    @testset "constructors" begin
        for FT in (Float32, Float64)
            # vectors of either precision and integer width; the clock owns its vectors
            t = [600_000.0]
            T = Time{FT}(; t, tt = Int32[6_000_000], dt = 0.1)
            advance!(T, FT(0.1), 1)
            @test get_time(T) == 600_000.1 && get_step(T) == 6_000_001
            @test t[1] == 600_000.0
            @test get_time(Time{FT}(; t = Float32[0.5], tt = [4], dt = 0.125)) == 0.5
            # positional form: the precision is that of dt
            T = Time(Float32[0], Int32[0], FT(0.1))
            @test T isa Time{FT} && get_time(advance!(T, FT(0.1), 3)) == 0.3
        end
        # a Float32 start time means its decimal value
        @test get_time(Time(0.3f0; dt = 0.1f0)) == 0.3
        @test get_step(Time(0.3f0; dt = 0.1f0)) == 3
        @test get_step(Time(DAY_MS; dt = 0.01f0)) == 8_640_000_000   # beyond Int32
    end

    @testset "a dt written from outside takes effect: $old to $new" for (old, new) in ((0.125f0, 0.1f0), (0.1f0, 0.125f0), (0.1f0, 0.3f0))
        exact(dt) = parse(Float64, string(dt))
        # before any step, and in the middle of a run
        for steps_before in (0, 80)
            T = advance!(Time(; dt = old), old, steps_before)
            T.dt = new
            @test get_dt(T) === new
            advance!(T, new, 1000)
            @test get_time(T) ≈ steps_before * exact(old) + 1000 * exact(new) atol = 1e-9
            @test get_step(T) == steps_before + 1000
        end
        # written, then run with another dt
        T = Time(; dt = old); T.dt = new
        @test get_time(advance!(T, old, 1000)) == 1000 * exact(old)
        model = compose(; E = IF(N = 1), silent = true)
        model.time.dt = new
        sim!(model, 900.0; dt = new)
        @test get_time(model) ≈ 900 atol = 1e-9
        @test_throws ArgumentError (T.dt = 0)
    end

    @testset "get_interval has one point per step" begin
        for dt in (0.1f0, 0.125f0, 0.05f0), n in (0, 1, 3, 9_999, 1_234_567)
            T = advance!(Time(), dt, n)
            points = SNNModels.get_interval(T)
            @test length(points) == get_step(T)
            n > 0 && @test last(points) == get_time(T)
            n > 0 && @test first(points) ≈ dt
        end
    end
end

@testset "Runs and steps" begin
    # steps simulated by a run of `duration`
    function steps_of(run!, duration, dt)
        T = Time()
        run!([IF(N = 1)]; time = T, duration, dt)
        return get_step(T)
    end

    @testset "sim! and train! agree with the exact count: $duration ($(typeof(duration))), dt = $dt" for
        (duration, dt, steps) in (
            (10.0f0, 0.1f0, 100), (10.0, 0.1f0, 100), (10.0, 0.1, 100), (10, 0.125, 80),
            (100.0, 0.1f0, 1000), (100.0f0, 0.05f0, 2000), (1000.0, 0.05f0, 20_000),
            (0.3, 0.1f0, 3), (0.3f0, 0.1f0, 3), (0.7f0, 0.1f0, 7), (100.7f0, 0.1f0, 1007), (100.7, 0.1f0, 1007),
            # Float64 products with a Float32 factor, a dt that is not a decimal number
            (1000.0 * 0.7f0, 0.1f0, 7000), (1000.0 * 0.9f0, 0.1f0, 9000), (100.0 * 0.7f0, 0.1f0, 700), (1000.0 * 0.6f0, 0.1f0, 6000),
            (1000.0 * 0.01f0, 0.01f0, 1000), (1000.0, 1.0f0 / 3, 3000), (1000.0f0, 1.0f0 / 3, 3000), (1000.0, 0.3f0, 3333),
            (10.06, 0.125, 80), (10.06f0, 0.125f0, 80),   # a duration between two steps: the last whole step
            (0.05, 0.1f0, 0), (0.0, 0.1f0, 0), (-5.0, 0.1f0, 0),
            (100_000.0, 0.1f0, 1_000_000), (100_000.0f0, 0.1f0, 1_000_000),
        )

        @test steps_of(sim!, duration, dt) == steps
        @test steps_of(train!, duration, dt) == steps
    end

    @testset "chunks give the clock of one run: dt = $dt" for dt in (0.1f0, 0.125f0)
        whole, chunked = Time(), Time()
        P = [IF(N = 1)]
        sim!(P; time = whole, duration = 60_000.0, dt)
        foreach(_ -> sim!(P; time = chunked, duration = 300.0, dt), 1:200)
        @test get_time(whole) == get_time(chunked) == 60_000
        @test get_step(whole) == get_step(chunked)
    end

    @testset "perturbation! gets the exact time since the start of the run" begin
        for start in (0.0, 2_100_000.0), pbar in (false, true)
            seen, starts = Float64[], Float64[]
            hook = (; t, start_time, kwargs...) -> (push!(seen, t); push!(starts, start_time))
            redirect_stderr(devnull) do
                sim!([IF(N = 1)]; time = Time(start; dt = 0.1f0), duration = 100.0, dt = 0.1f0, perturbation! = hook, pbar)
            end
            @test seen == [n / 10 for n in 0:999]
            @test all(==(start), starts)
        end
    end
end
