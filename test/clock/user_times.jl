#=
Times given by the user against the clock
=========================================

Purpose: spike lists and stimulus intervals are followed to the step, whether they are given in Float32 or Float64, and
the helpers of `src/time/user_times.jl` have the properties the simulation relies on.

Inputs: random times on and off the grid of time steps.
Outputs: test results.
=#
using SNNModels
using Test
using Random
@load_units

using SNNModels: _ms64, _reached, _same_time, _step_count, _time_grid

@testset "Times in Float32" begin
    @testset "_ms64: decimal value of a Float32 time" begin
        @test _ms64(10.3f0) === 10.3
        @test _ms64(0.1f0) === 0.1
        @test _ms64(600_000.0f0) === 600_000.0
        @test _ms64(600_000.1f0) === 600_000.125      # exact multiple of 0.125: kept
        @test _ms64(10.3) === 10.3
        @test _ms64(7) === 7.0
        @test _ms64(Inf32) === Inf
        # the shortest decimal: the number that Julia prints
        for x in rand(MersenneTwister(5), Float32, 10_000), scale in (1.0f-2, 1.0f0, 1.0f3, 1.0f5)
            _ms64(x * scale) == (isinteger(8 * x * scale) ? Float64(x * scale) : parse(Float64, string(x * scale))) || error("_ms64($(x * scale))")
        end
        # the conversion keeps the order and the Float32 value
        times = sort(rand(MersenneTwister(1), Float32, 10_000) .* 1000)
        @test issorted(_ms64.(times)) && Float32.(_ms64.(times)) == times
    end

    @testset "at 0.125 ms below 2^21 ms the comparisons are the plain Float32 ones" begin
        # bit-identity of the simulations at dt = 0.125: the clock is exact in Float32 there
        rng = MersenneTwister(2)
        dt = 0.125f0
        agree = true
        for _ in 1:1_000_000
            t = rand(rng, 0:2^24) * 0.125
            a = Float32(rand(rng, Bool) ? t + rand(rng, -3:3) * 0.125 : t + 2 * (rand(rng) - 0.5))
            a >= 0 || continue
            # the tolerance of the Float64 comparison acts below the spacing of Float32 only close to 0
            0 < abs(a - t) <= 1e-6 * dt && continue
            agree &= _reached(a, t, dt) == (a <= Float32(t))
            agree &= _same_time(a, t, dt) == (a == Float32(t))
        end
        @test agree
    end

    @testset "a Float32 time is reached in the step it names: dt = $dt" for dt in (0.1f0, 0.05f0)
        dt64, steps_per_ms = _time_grid(dt)
        rng = MersenneTwister(3)
        # below 2^19 ms (0.1 ms) the rounding of Float32 is less than half a step
        limit = dt == 0.1f0 ? 2^19 : 2^18
        on_time = all(1:200_000) do _
            n = rand(rng, 1:floor(Int, limit / dt64))
            a = Float32(n / steps_per_ms)
            _reached(a, n / steps_per_ms, dt) && !_reached(a, (n - 1) / steps_per_ms, dt) && _same_time(a, n / steps_per_ms, dt)
        end
        @test on_time
    end

    @testset "no allocation" begin
        compare(a, t, dt) = _reached(a, t, dt) | _same_time(a, t, dt) | (_ms64(a) > 11)
        compare(10.3f0, 10.3, 0.1f0); compare(10.3, 10.3, 0.1f0)
        @test (@allocated compare(10.3f0, 10.3, 0.1f0)) == 0
        @test (@allocated compare(10.3, 10.3, 0.1f0)) == 0
    end
end

# step (counted from `start`) at which each spike of `param` is delivered to neuron 1:N
function _delivery_steps(param, N, start, dt, nsteps; shift! = identity)
    E = IF(N = N)
    stim = SpikeTimeStimulusIdentity(E, :ge; param)
    shift!(stim)
    T = Time(start; dt)
    steps = zeros(Int, N)
    for n in 1:nsteps
        update_time!(T, dt)
        stimulate!(stim, stim.param, T, dt)
        for j in findall(stim.fire)
            steps[j] == 0 || error("neuron $j received its spike twice")
            steps[j] = n
        end
    end
    @test stim.next_index[1] == -1         # all delivered
    return steps
end

@testset "Spike lists" begin
    N, nsteps = 200, 2000

    @testset "every spike in its step: start $start ms, dt = $dt" for start in (0.0, 600_000.0, 2_100_000.0, 86_400_000.0),
        dt in (0.1f0, 0.125f0)

        steps_per_ms = round(Int, 1 / dt)
        expected = sort(rand(MersenneTwister(4), 1:nsteps, N))
        relative = [n / steps_per_ms for n in expected]
        ids = collect(1:N)

        @testset "Float64 list" begin
            param = SpikeTimeParameter(start .+ relative, ids)
            @test _delivery_steps(param, N, start, dt, nsteps) == expected
        end
        @testset "shift_spikes!" begin
            param = SpikeTimeParameter(relative, ids)
            @test _delivery_steps(param, N, start, dt, nsteps; shift! = s -> shift_spikes!(s, start)) == expected
        end
        @testset "update_spikes!" begin
            new = SpikeTimeParameter(relative, ids)
            for start_time in (start, Float32(start))
                param = SpikeTimeParameter([start + 1.0], [1])
                @test _delivery_steps(param, N, start, dt, nsteps; shift! = s -> update_spikes!(s, new, start_time)) == expected
            end
        end
        @testset "Float32 lists, where their rounding is below half a step" begin
            start <= 600_000 || dt == 0.125f0 && start < 2^21 || continue
            param = SpikeTimeParameter(; spiketimes = Float32.(start .+ relative), neurons = ids)
            @test eltype(param.spiketimes) == Float32
            @test _delivery_steps(param, N, start, dt, nsteps) == expected
            param = SpikeTimeParameter(; spiketimes = Float32.(relative), neurons = ids)
            @test _delivery_steps(param, N, start, dt, nsteps; shift! = s -> shift_spikes!(s, Float32(start))) == expected
        end
    end

    @testset "Float64 spikes off the grid of steps: start $start ms, dt = $dt" for start in (0.0, 600_000.0, 2_100_000.0, 4_200_000.0, 86_400_000.0),
        dt in (0.1f0, 0.125f0, 0.05f0)

        # delivered in the first step that ends at or after the spike, also for times that are Float32 numbers (multiples of 0.25 ms and 1/32 ms)
        rng = MersenneTwister(6)
        relative = sort(vcat(rand(rng, N ÷ 2) .* 90, rand(rng, 1:360, N ÷ 4) ./ 4, rand(rng, 1:2880, N ÷ 4) ./ 32))
        steps_per_ms = round(Int, 1 / dt)
        expected = [ceil(Int, t * steps_per_ms - 1e-5) for t in relative]
        @test _delivery_steps(SpikeTimeParameter(start .+ relative, collect(1:N)), N, start, dt, nsteps) == expected
    end

    @testset "the list is Float64 and shared with the user" begin
        for FT in (Float32, Float64)
            E = IF(N = 5, VFT = Vector{FT}, param = IFParameter(; FT), synapse = DoubleExpSynapse(; FT), spike = PostSpike(; FT))
            param = SpikeTimeParameter([10.3f0, 5.1f0], [1, 2])
            @test param.spiketimes == [5.1, 10.3]
            stim = SpikeTimeStimulusIdentity(E, :ge; param)
            @test stim.param === param
            @test eltype(stim.next_spike) == FT
            # a spike appended from outside is delivered
            push!(param.spiketimes, 20.0); push!(param.neurons, 3)
            monitor!(stim, :fire)
            sim!([E], [EmptySynapse()], [stim]; duration = 30.0, dt = 0.1)
            @test spiketimes(Float64, stim)[1:3] == [[10.3], [5.1], [20.0]]
        end
        # updating a stimulus with its own list shifts it
        E = IF(N = 5)
        stim = SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeParameter([1.0, 2.0], [1, 2]))
        update_spikes!(stim, stim.param, 100.0)
        @test stim.param.spiketimes == [101.0, 102.0] && stim.param.neurons == [1, 2]
        @test stim.next_index == [1] && stim.next_spike == [101]
    end

    @testset "a Float32 list shifted beyond its precision: warning, once" begin
        times = Float32[1.0, 2.1]
        logger = Test.TestLogger(respect_maxlog = true)
        SNNModels.Logging.with_logger(logger) do
            shift_spikes!(times, 2000.0)
            shift_spikes!(times, 2_000_000.0)
            shift_spikes!(times, 1.0)
        end
        @test count(r -> occursin("Float32 spike list", r.message), logger.logs) == 1
        @test Test.@test_logs(shift_spikes!([1.0, 2.1], 2_000_000.0)) == [2_000_001.0, 2_000_002.1]
    end
end

@testset "PoissonInterval" begin
    # steps (from `start`) at which the stimulus is on
    function active_steps(intervals, start, dt, nsteps)
        param = PoissonInterval(; rate = 1.0f0, intervals)
        T = Time(start; dt)
        return [n for n in 1:nsteps if (update_time!(T, dt); get_poisson_rate(param, T) > 0)]
    end

    @testset "strict bounds: start $start ms, dt = $dt" for start in (0.0, 600_000.0, 2_100_000.0, 86_400_000.0),
        (dt, on, off) in ((0.1f0, 10.3, 20.7), (0.125f0, 10.375, 20.75))

        n_on, n_off = round(Int, on / dt), round(Int, off / dt)
        @test active_steps([[start + on, start + off]], start, dt, 300) == n_on+1:n_off-1
        if start <= 600_000
            @test active_steps([Float32[start+on, start+off]], start, dt, 300) == n_on+1:n_off-1
        end
    end

    @testset "the bounds are not narrowed" begin
        E = IF(N = 3)
        param = PoissonInterval(rate = 1kHz, intervals = [[600_000.1, 600_000.2]])
        stim = Stimulus(param, E, :ge)
        @test stim.param.intervals == [[600_000.1, 600_000.2]]
        # Float64 target: the rate is converted, the intervals are Float64 for every target
        E64 = IF(N = 3, VFT = Vector{Float64}, param = IFParameter(FT = Float64), synapse = DoubleExpSynapse(FT = Float64), spike = PostSpike(FT = Float64))
        stim = Stimulus(PoissonInterval(rate = 1kHz, intervals = [[1.0f0, 2.0f0]]), E64, :ge)
        @test float_type(stim.param) == Float64 && stim.param.intervals isa Vector{Vector{Float64}}
        # bounds in Float32 are read as decimal values; a Float64 list stays shared
        @test PoissonInterval(rate = 1kHz, intervals = [Float32[10.3, 20.7]]).intervals == [[10.3, 20.7]]
        bounds = [[1.0, 2.0]]
        @test PoissonInterval(rate = 1kHz, intervals = bounds).intervals === bounds
        stim = Stimulus(PoissonInterval(rate = 1kHz), E, :ge)
        set_intervals!(stim, [Float32[10.3, 20.7]])
        @test stim.param.intervals == [[10.3, 20.7]]
        # a parameter with Float32 storage, as read from older files: one warning when bounds are rounded
        old = PoissonInterval{Float32,Vector{Vector{Float32}}}(1.0f0, [Float32[1, 2]], 1.0f0, [true])
        stim = Stimulus(old, E, :ge)
        logger = Test.TestLogger(respect_maxlog = true)
        SNNModels.Logging.with_logger(logger) do
            set_intervals!(stim, [[10.3, 20.7]])
            foreach(_ -> set_intervals!(stim, [[2_100_000.1, 2_100_000.4]]), 1:2)
        end
        @test count(r -> occursin("Float32 intervals", r.message), logger.logs) == 1
        # intervals set at run time on the default (empty) list
        stim = Stimulus(PoissonInterval(rate = 1kHz), E, :ge)
        set_intervals!(stim, [[2_100_000.1, 2_100_000.3]])
        @test stim.param.intervals == [[2_100_000.1, 2_100_000.3]]
    end
end
