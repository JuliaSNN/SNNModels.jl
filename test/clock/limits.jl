#=
Limits of the counters, sums and times
======================================

Purpose: no limit of a stored quantity is passed silently. Counters and sums that ran into the end of their type do not any more; what
is left (step counter, resolution of the clock, Int32 indices, Float32 times given by the user) is an error or a warning that names it.

Inputs: small components set close to the limit.
Outputs: test results.
=#
using SNNModels
using Test
using Random
using SNNModels.SparseArrays
@load_units

# message of the `ArgumentError` thrown by `f` ("" if nothing is thrown)
_error_message(f) = try (f(); "") catch e; e isa ArgumentError ? e.msg : rethrow() end

# warnings of `f` whose message contains `text`, with the limit of repetitions applied
function _warnings(f, text)
    logger = Test.TestLogger(respect_maxlog = true)
    SNNModels.Logging.with_logger(f, logger)
    return [r.message for r in logger.logs if occursin(text, r.message)]
end

# ── Counters and sums ────────────────────────────────────────────────────────
@testset "HetRec: a neuron silent for more than 2^31 steps fires again" begin
    model(rate) = Population(HetRecParameter(; rate = SNNModels.Uniform(rate, rate + 1e-3), τabs = 2ms); N = 4)
    p = model(100.0)
    p.tabs .= typemin(Int32)                         # the value after 2^31 silent steps without a floor
    integrate!(p, p.param, 0.125f0)
    @test all(p.fire)                                # a rate far above 1/dt: every neuron that is not refractory fires
    @test all(==(16), p.tabs)
    # the counter stops at 0
    p = model(0.0)
    p.r .= 0; p.tabs .= Int32[3, 1, 0, 0]
    foreach(_ -> integrate!(p, p.param, 0.125f0), 1:10)
    @test all(==(0), p.tabs)
end

@testset "AggregateScaling: slow changes of the target weight are not lost ($FT, dt = $dt)" for FT in (Float32, Float64), dt in (0.1, 0.125)
    state = (; VFT = Vector{FT}, param = IFParameter(; FT), synapse = DoubleExpSynapse(; FT), spike = PostSpike(; FT))
    pre, post = IF(; N = 1, state...), IF(; N = 1, state...)
    τe, Wmax, steps = 1_000_000.0, 2000.0, 200_000
    syn = SpikingSynapse(pre, post, :ge; conn = fill(1000.0, 1, 1))
    scaling = AggregateScaling(post, [syn]; param = AggregateScalingParameter(1, 10Hz; τ = 1000ms, τe, Wmax))
    @test scaling.WT isa Vector{Float64} && float_type(scaling) == FT
    monitor!(scaling, [:WT]; sr = 1kHz)
    model = compose(; pre, post, syn, scaling, silent = true, time = Time{FT}(; dt = FT(dt)))
    train!(model, steps * dt; dt = FT(dt))

    # no spike: WT relaxes to Wmax with the time constant τe * Wmax
    gain = (Wmax - 1000) * -expm1(-steps * dt / (τe * Wmax))
    @test scaling.WT[1] - 1000 ≈ gain rtol = 1e-3
    @test syn.W[1] ≈ scaling.WT[1] atol = 1e-3
    # recorded in the precision of the synapse, as the other variables
    @test eltype(getvariable(scaling, :WT)) == FT
    @test getvariable(scaling, :WT)[1, end] ≈ scaling.WT[1]
end

@testset "Identity: warning when the cumulative input reaches 2^24" begin
    p = Identity(N = 2, name = "relay")
    run!() = sim!([p]; duration = 1.0)
    @test isempty(_warnings(run!, "cumulative input"))
    p.h[2] = 2.0f0^24
    messages = _warnings(() -> (run!(); run!()), "cumulative input")
    @test length(messages) == 1 && occursin("relay", messages[1]) && occursin("Float64", messages[1])
    p = Identity(N = 2, VFT = Vector{Float64}); p.h[2] = 2.0^24
    @test isempty(_warnings(run!, "cumulative input"))
end

# ── Step counter, clock and duration ─────────────────────────────────────────
@testset "The step counter cannot overflow: $(nameof(run!))" for run! in (sim!, train!)
    P = [IF(N = 1)]
    clock(left) = Time(; t = [1.0], tt = [typemax(Int64) - left])
    T = clock(8)
    @test occursin("step counter", _error_message(() -> run!(P; time = T, duration = 10.0)))
    @test get_time(T) == 1 && get_step(T) == typemax(Int64) - 8         # before the first step
    run!(P; time = T, duration = 1.0)                                      # the steps that are left
    @test get_step(T) == typemax(Int64)
    # one step at a time
    P, C, S = AbstractPopulation[P...], AbstractConnection[], AbstractStimulus[]
    @test occursin("step counter", _error_message(() -> run!(P, C, S, 0.125f0, T)))
    @test occursin("step counter", _error_message(() -> update_time!(T, 0.125f0)))
    @test get_step(T) == typemax(Int64) && get_time(T) == 2
end

@testset "Durations and time steps: $(nameof(run!))" for run! in (sim!, train!)
    message(; duration = 1.0, dt = 0.125f0, time = Time()) = _error_message(() -> run!([IF(N = 1)]; duration, dt, time))
    for duration in (Inf, -Inf, NaN, Inf32, NaN32)
        @test occursin("duration", message(; duration)) && occursin("not finite", message(; duration))
    end
    for duration in (1e30, 1.0f30, 2.0^62, big(10)^20)
        @test occursin("duration", message(; duration)) && occursin("Int64", message(; duration))
    end
    for dt in (0.0, -0.1, NaN, Inf)
        @test occursin("time step", message(; dt))
    end
    # a time that Float64 cannot advance by one step
    @test occursin("Float64", message(; duration = 1e16))
    @test message(; duration = -5.0) == "" && message(; duration = 0) == ""
end

@testset "Clock" begin
    @test occursin("Float64", _error_message(() -> Time(1e16)))
    @test all(t -> occursin("Float64", _error_message(() -> Time(t))), (Inf, NaN))
    T = Time(); T.t[1] = 1e16
    @test occursin("Float64", _error_message(() -> update_time!(T, 0.125f0)))
    @test occursin("time step", _error_message(() -> update_time!(Time(), NaN32)))
    @test occursin("monitor_time", _error_message(() -> monitor!(IF(N = 1), [:v]; monitor_time = Inf)))
end

# ── Int32 indices ────────────────────────────────────────────────────────────
@testset "Int32 indices" begin
    too_many = 2^31
    for make in (SNNModels.SpikeIndex, SNNModels.fed_spike_index, SNNModels.owned_spike_index, SNNModels.TouchList)
        @test occursin("number of neurons", _error_message(() -> make(too_many)))
    end
    @test occursin("postsynaptic neurons", _error_message(() -> SNNModels._csc_int32(spzeros(Float32, too_many, 1))))
    @test occursin("synapses", _error_message(() -> SNNModels._check_int32_count(too_many, "number of synapses of one connection")))
    @test SNNModels._check_int32_count(2^31 - 2, "number of neurons") == 2^31 - 2
end

# `UInt16`: the steps of a `SpikingSynapse` (test/arrival/delay_limit.jl); `Int32`: those of a multi-receptor synapse
@testset "Delays beyond the largest number of steps, stored as $Stored" for (Stored, too_long) in (UInt16 => 7e3, Int32 => 3e8)
    for FT in (Float32, Float64)
        in_steps(delay) = SNNModels._delay_in_steps(Stored, FT(delay), FT(0.1))
        @test in_steps(1.5) === 15 && in_steps(0) === 0
        @test all(d -> occursin("synaptic delay", _error_message(() -> in_steps(d))), (too_long, Inf, NaN))
    end
    E = IF(N = 2)
    syn = SpikingSynapse(E, E, :ge; conn = [0 1; 1 0], delay_dist = SNNModels.Dirac(3.0f8))
    @test occursin("synaptic delay", _error_message(() -> sim!([E], [syn]; duration = 1.0)))
end

# ── Float32 times given by the user ──────────────────────────────────────────
@testset "Float32 spike list and interval bounds beyond the resolution of Float32" begin
    run!(E, stim, T = Time(2_100_000.0)) = sim!([E], [EmptySynapse()], [stim]; time = T, duration = 1.0)
    late, early = 2_100_000.3, 1_000.3
    E = IF(N = 2)

    # the keyword form keeps the Float32 vector
    list(name, times) = SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeParameter(; spiketimes = times, neurons = [1, 2]), name)
    stim = list("list_f32", Float32[early, late])
    messages = _warnings(() -> (run!(E, stim); run!(E, stim)), "Float32")
    @test length(messages) == 1 && occursin("list_f32", messages[1]) && occursin("SpikeTimeParameter(Float64", messages[1])
    # exact lists: Float64, below the limit, whole numbers of ms
    for (name, times) in (("list_f64", [early, late]), ("list_early", Float32[1, early]), ("list_whole", Float32[early, 2_100_000]))
        @test isempty(_warnings(() -> run!(E, list(name, times)), "Float32"))
    end
    # a converted list is checked when it is converted
    for convert_list in (() -> SpikeTimeParameter(Float32[late], [1]), () -> SpikeTimeParameter([Float32[late]]))
        @test length(_warnings(convert_list, "SpikeTimeParameter")) == 1
        @test isempty(_warnings(() -> SpikeTimeParameter([late], [1]), "SpikeTimeParameter"))
    end

    interval(name, bounds) = Stimulus(PoissonInterval(rate = 1kHz, intervals = [bounds]), E, :ge; name)
    stim = interval("burst_f32", Float32[late, late + 1])
    messages = _warnings(() -> (run!(E, stim); run!(E, stim)), "Float32")
    @test length(messages) == 1 && occursin("burst_f32", messages[1]) && occursin("Float64[start, stop]", messages[1])
    for (name, bounds) in (("burst_f64", [late, late + 1]), ("burst_early", Float32[1, early]), ("burst_whole", Float32[2_100_000, 2_100_001]))
        @test isempty(_warnings(() -> run!(E, interval(name, bounds)), "Float32"))
    end
end
