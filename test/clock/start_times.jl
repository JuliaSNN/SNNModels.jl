#=
The same simulation started at different times
==============================================

Purpose: nothing depends on the absolute time. A network started at 0 s, 600 s, 2100 s and 24 h with the same seed gives the same result
relative to its start: dynamics, plasticity, stimuli, records with their time axes, and statistics.

Inputs: small feed-forward networks; the start time is set with `Time(t0; dt)`.
Outputs: test results. The run started at 0 is the reference. At `dt = 0.125` ms all times are exact and the results are equal. At
`dt = 0.1` ms the Float64 time at 24 h is known to 1.5e-8 ms: intervals between times carry that error, and after the conversion to
Float32 they can differ in the last bit (hence the tolerances below).
=#
using SNNModels
using Test
using Random
using Statistics
@load_units

const _STARTS = (600_000.0, 2_100_000.0, 86_400_000.0)
const _START_DTS = (0.125f0, 0.1f0)
const _DURATION = 500.0

# last `n` samples along time: a run from 0 has one more, taken before the first step
_last_samples(x::AbstractMatrix, n) = x[:, (end-n+1):end]

# comparison with the reference run, exact at 0.125 ms
_same(a, b, dt; rtol = 0, atol = 0) = dt == 0.125f0 ? a == b : isapprox(a, b; rtol, atol)

# ── Synapses with plasticity ─────────────────────────────────────────────────
# Poisson spikes onto LIF neurons through a synapse with the rules `LTP` and `STP`
function _plastic_run(start, dt; LTP = NoLTP(), STP = NoSTP())
    Random.seed!(5)
    pre = PoissonPopulation(N = 40, param = PoissonParameter(40Hz), name = "pre")
    post = IF(N = 20, name = "post")
    syn = SpikingSynapse(pre, post, :ge; conn = (p = 0.5, μ = 12.0), LTPParam = LTP, STPParam = STP)
    monitor!([pre, post], [:fire]; sr = 1kHz)
    model = compose(; pre, post, syn, silent = true, time = Time(start; dt))
    train!(model, _DURATION; dt)
    return (; syn, pre, post, model, spikes = [st .- start for st in spiketimes(Float64, model.pop)])
end

@testset "Plasticity from any start: $name, dt = $dt" for dt in _START_DTS,
    (name, rules) in (
        "STP event" => (; STP = MarkramSTPParameter(τD = 100ms, τF = 300ms, U = 0.3)),
        "STP per neuron" => (; STP = MarkramSTPParameterHet(τD = fill(100.0f0, 40), τF = fill(300.0f0, 40), U = fill(0.3f0, 40))),
        "pair STDP" => (; LTP = STDPGerstner(A_pre = 5e-2, A_post = -5e-2)),
        "triplet STDP" => (; LTP = STDPTriplet()),
    )

    reference = _plastic_run(0.0, dt; rules...)
    @test sum(length, reference.spikes[41:60]) > 20            # the target fires
    for start in _STARTS
        run = _plastic_run(start, dt; rules...)
        # same spikes, up to the resolution of the clock
        @test length.(run.spikes) == length.(reference.spikes)
        @test maximum(maximum.(map((a, b) -> abs.(a .- b), run.spikes, reference.spikes); init = 0.0)) <= 1e-7
        # the STDP rules do not read the time; the STP rules use intervals between spikes (rounded to Float32)
        if haskey(rules, :LTP)
            @test run.syn.W == reference.syn.W
        else
            for field in (:u, :x, :_ρ)
                @test _same(getfield(run.syn.STPVars, field), getfield(reference.syn.STPVars, field), dt; rtol = 1e-6)
            end
            @test _same(run.syn.ρ, reference.syn.ρ, dt; rtol = 1e-6)
            for key in (:u, :x)
                values(r) = plasticity_value(r.syn, :STPVars, key, r.model.time)
                @test eltype(values(run)) == Float32
                @test _same(values(run), values(reference), dt; rtol = 1e-6)
            end
        end
    end
end

@testset "Times stored by the plasticity rules are exact" begin
    for FT in (Float32, Float64)
        pre = Identity(N = 1, VFT = Vector{FT}); post = IF(N = 1, VFT = Vector{FT}, param = IFParameter(; FT), synapse = DoubleExpSynapse(; FT), spike = PostSpike(; FT))
        syn = SpikingSynapse(pre, post, :ge; conn = ones(1, 1), LTPParam = STDPGerstner(; FT), STPParam = MarkramSTPParameter(; FT))
        stim = SpikeTimeStimulusIdentity(pre, :g; param = SpikeTimeParameter([600_000.1, 600_000.3], [1, 1]))
        model = compose(; pre, post, syn, stim, silent = true, time = Time{FT}(600_000.0; dt = 0.1))
        train!(model, 0.3; dt = 0.1)
        @test syn.STPVars.last_spike == [600_000.3]
        @test syn.LTPVars.last_pre == [600_000.3]
    end
end

# ── Stimuli that read the time ───────────────────────────────────────────────
# conductance added by the stimulus at every step
function _input_trace(make_stimulus, start, dt)
    Random.seed!(6)
    E = IF(N = 30)
    stim = make_stimulus(E, start)
    T = Time(start; dt)
    input = map(1:round(Int, _DURATION / dt)) do _
        fill!(stim.g, 0)
        update_time!(T, dt)
        stimulate!(stim, stim.param, T, dt)
        copy(stim.g)
    end
    return reduce(hcat, input)
end

@testset "Stimuli from any start: $name, dt = $dt" for dt in _START_DTS,
    (name, make_stimulus) in (
        "PoissonVariable" => (E, start) -> Stimulus(PoissonVariable(variables = Dict{Symbol,Any}(:start => start),
            rate = (t, v) -> 1kHz * (1 + sin(2π * (t - v[:start]) / 100))), E, :ge),
        "PoissonInterval" => (E, start) -> Stimulus(PoissonInterval(rate = 2kHz, intervals = [[start + 50.5, start + 200], [start + 300, start + 350]]), E, :ge),
        "SpikeTimeStimulus" => (E, start) -> begin
            rng = MersenneTwister(8)
            param = SpikeTimeParameter(rand(rng, 1:4000, 100) ./ 10, rand(rng, 1:30, 100))
            shift_spikes!(SpikeTimeStimulusIdentity(E, :ge; param), start)
        end,
    )

    reference = _input_trace(make_stimulus, 0.0, dt)
    @test sum(reference) > 0
    for start in _STARTS
        @test _input_trace(make_stimulus, start, dt) == reference
    end
end

@testset "PoissonVariable gets a Float64 time" begin
    seen = Any[]
    param = PoissonVariable(variables = Dict{Symbol,Any}(), rate = (t, v) -> (push!(seen, t); 0.0))
    get_poisson_rate(param, Time(600_000.1; dt = 0.1f0))
    @test seen == [600_000.1] && seen[1] isa Float64
end

# ── Records, their time axes and the statistics ──────────────────────────────
function _recorded_run(start, dt; run! = sim!)
    Random.seed!(9)
    E = IF(N = 10, param = IFParameter(El = -45mV), name = "E")
    stim = Stimulus(PoissonFixed(rate = 2kHz, μ = 1.0), E, :ge)
    monitor!(E, [:fire, :v]; sr = 1kHz)         # COO spikes, dense samples
    monitor!(E, [:tabs]; sr = 500Hz)            # Vector{Int}: legacy snapshots
    model = compose(; E, stim, silent = true, time = Time(start; dt))
    # a current step at a time given relative to the start, applied by the hook
    hook!(; t, start_time, kwargs...) = (E.I .= 100 <= start_time + t - start < 200 ? 200pA : 0pA)
    run!(model, _DURATION; dt, perturbation! = hook!)
    return E
end

@testset "Records from any start: dt = $dt" for dt in _START_DTS
    reference = _recorded_run(0.0, dt)
    @test sum(length, spiketimes(reference)) > 100

    for start in _STARTS
        E = _recorded_run(start, dt)

        @testset "spikes, start $start" begin
            exact, relative = spiketimes(E), spiketimes(Float32, E; origin = start)
            reference_trains = spiketimes(Float64, reference)
            @test exact isa Spiketimes && relative isa Vector{Vector{Float32}}
            steps(trains, origin) = [round.(Int, (st .- origin) ./ dt) for st in trains]
            @test steps(exact, start) == steps(reference_trains, 0)
            @test all(map((a, b) -> _same(a, b, dt; atol = 1e-5), relative, spiketimes(Float32, reference)))
            # strict bounds, compared with the exact times; also for the spikes of a window relative to its start
            lo, hi = 100.5, 301.5
            window = spiketimes(E; interval = (start + lo, start + hi), origin = start + lo)
            @test length.(window) == [count(t -> lo + 1e-6 < t < hi - 1e-6, st) for st in reference_trains]
            @test all(st -> all(t -> 0 < t < hi - lo, st), window)
            @test spikecount(E, (start+lo):1:(start+hi), [1, 2]) == sum(length, window[1:2])
        end

        @testset "samples and time axes, start $start" begin
            for (key, period) in ((:v, 1.0), (:tabs, 2.0))
                samples, expected = getvariable(E, key), getvariable(reference, key)
                n = size(samples, 2)
                @test n == Int(_DURATION / period)
                @test samples == _last_samples(expected, n)
                axis = SNNModels.get_measure_interval(E, key, n)
                @test eltype(axis) == Float64
                @test first(axis) == start + period && last(axis) == start + _DURATION
            end
            v, r = record(E, :v; range = true)
            @test r[end] == start + _DURATION
            for t in (1.0, 57.25, 499.5)
                @test v(3, start + t) ≈ record(reference, :v)(3, t) atol = 1e-4
            end
            # the whole recorded window can be asked for, also with Float32 bounds
            window = record(E, :v; interval = (start+1):1ms:(start+_DURATION))
            @test window(2, start + _DURATION) ≈ v(2, start + _DURATION)
        end

        @testset "statistics, start $start" begin
            grid(t0) = (t0+0.0):5.0:(t0+_DURATION)
            @test first(firing_rate(E; interval = grid(start), interpolate = false)) ≈
                  first(firing_rate(reference; interval = grid(0.0), interpolate = false))
            @test first(firing_rate(E; interval = grid(start), time_average = true)) ≈
                  first(firing_rate(reference; interval = grid(0.0), time_average = true))
            # bins of one step: the spikes are all on bin edges
            bin_width = parse(Float64, string(dt))
            bin_edges(t0) = range(t0; step = bin_width, length = 4000)
            bins(p, t0) = first(bin_spiketimes(p; interval = bin_edges(t0), do_sparse = false))
            @test bins(E, start) == bins(reference, 0.0)
            @test bins(E, start)[:, 2:end] |> sum == count(t -> 0 < t < 4000 * dt - 1e-3, reduce(vcat, spiketimes(Float64, reference)))
            @test all(isapprox.(isi(E), isi(reference); atol = 1e-5))
            @test isi(E) isa Vector{Vector{Float64}}
            @test ISI_CV2(E) ≈ ISI_CV2(reference) rtol = 1e-4
            @test ISI_CV(E) ≈ ISI_CV(reference) rtol = 1e-4
            @test SNNModels.CV(E) ≈ SNNModels.CV(reference) rtol = 1e-4
            @test FanoFactor(E; interval = grid(start)) ≈ FanoFactor(reference; interval = grid(0.0))
            @test STTC(E, 5ms, grid(start)) ≈ STTC(reference, 5ms, grid(0.0)) atol = 1e-4
            @test first(average_firing_rate([E]; interval = grid(start))) == first(average_firing_rate([reference]; interval = grid(0.0)))
            model(p) = (pop = (Exc = p,), time = Time())
            @test collect(asynchronous_state(model(E), grid(start))) ≈ collect(asynchronous_state(model(reference), grid(0.0))) rtol = 1e-4
            trains(p) = spiketimes(Float64, p)
            @test last(SNNModels.compute_cross_correlogram(trains(E)[1] .- start, trains(E)[2] .- start)) ≈
                  last(SNNModels.compute_cross_correlogram(trains(reference)[1], trains(reference)[2])) atol = 1e-6
        end
    end
end

@testset "Spike times that Float32 cannot represent: one warning naming the alternatives" begin
    E = _recorded_run(86_400_000.0, 0.1f0)
    logger = Test.TestLogger(respect_maxlog = true)
    SNNModels.Logging.with_logger(logger) do
        spiketimes(Float32, E); spiketimes(Float32, E)
        spiketimes(E); spiketimes(Float64, E); spiketimes(Float32, E; origin = 86_400_000.0)     # nothing is rounded
    end
    messages = [r.message for r in logger.logs]
    @test length(messages) == 1
    @test occursin("`spiketimes(p)`", messages[1]) && occursin("origin", messages[1])
end

# ── perturbation_test ────────────────────────────────────────────────────────
@testset "perturbation_test from any start: dt = $dt" for dt in _START_DTS
    function perturbed(start)
        Random.seed!(10)
        E = IF(N = 5, param = IFParameter(El = -45mV), name = "E")
        model = compose(; E, silent = true, time = Time(start; dt))
        monitor!(E, [:v, :fire]; sr = 1kHz)
        sim!(model, 100.0; dt)
        perturbation_test(model, 50.0; trigger! = m -> (m.pop.E.I .+= 200pA), add_records = "kick", train = false, dt)
        sim!(model, 100.0; dt)
        return E
    end
    reference = perturbed(0.0)
    for start in _STARTS
        E = perturbed(start)
        for variable in (:v, :fire)
            window = only(perturbation_windows(E, variable, "kick"))
            first_sample = variable === :v ? 1.0 : parse(Float64, string(dt))
            @test window.tstart isa Float64
            @test window.tstart == start + 100 + first_sample && window.tend == start + 150
        end
        v, r = perturbation_record(E, :v, "kick", (start+10):1ms:(start+200))
        v0, _ = perturbation_record(reference, :v, "kick", 10:1ms:200)
        @test v ≈ v0 rtol = 1e-5
        @test first(r) == start + 10 && last(r) == start + 200
        spikes, spikes0 = only(perturbation_windows(E, :fire, "kick")).data, only(perturbation_windows(reference, :fire, "kick")).data
        @test spikes.neuron == spikes0.neuron && !isempty(spikes.neuron)
        @test maximum(abs.(spikes.times .- start .- spikes0.times)) <= 1e-7
    end
end

# ── Chunks ───────────────────────────────────────────────────────────────────
@testset "Chunks against one run: start $start, dt = $dt" for start in (0.0, 2_100_000.0), dt in _START_DTS
    function network()
        Random.seed!(11)
        pre = PoissonPopulation(N = 40, param = PoissonParameter(40Hz), name = "pre")
        E = IF(N = 20, name = "E")
        syn = SpikingSynapse(pre, E, :ge; conn = (p = 0.5, μ = 12.0), LTPParam = STDPGerstner(), STPParam = MarkramSTPParameter())
        norm = SynapseNormalization([syn]; param = MultiplicativeNorm(τ = 20ms))
        monitor!(E, [:fire, :v]; sr = 1kHz); monitor!(E, [:tabs]; sr = 1kHz)
        return compose(; pre, E, syn, norm, silent = true, time = Time(start; dt))
    end
    run!(model, durations) = (Random.seed!(12); foreach(d -> train!(model, d; dt), durations); model)
    whole, chunked = run!(network(), 300.0), run!(network(), (0.5, 99.5, 7.0, 193.0))

    @test get_time(whole) == get_time(chunked) == start + 300
    @test get_step(whole.time) == get_step(chunked.time)
    @test whole.syn.syn.W == chunked.syn.syn.W && whole.pop.E.v == chunked.pop.E.v
    @test whole.syn.syn.STPVars.last_spike == chunked.syn.syn.STPVars.last_spike
    @test spiketimes(Float64, whole.pop.E) == spiketimes(Float64, chunked.pop.E)
    for key in (:v, :tabs)
        @test getvariable(whole.pop.E, key) == getvariable(chunked.pop.E, key)
    end
    @test whole.pop.E.records[:start_time] == chunked.pop.E.records[:start_time]
    @test whole.pop.E.records[:end_time] == chunked.pop.E.records[:end_time]
end
