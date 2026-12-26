#=
A clock that goes back
======================

Purpose: a reset of the clock (`reset_time!` of a model or of a clock, a direct write of an earlier time, a new clock) never changes the
age of a past event. A plastic network that is reset gives the same result as one that is not; records go on with their old data at
negative times; a spike list applies again.

Inputs: small networks, compared with the same run without a reset (same seed).
Outputs: test results. At `dt = 0.125` ms all times are exact and the results are equal. At `dt = 0.1` ms the shifted times differ from the
others by the rounding of a Float64 subtraction (below 1e-9 ms), which can change the last bit of an interval converted to Float32.
=#
using SNNModels
using Test
using Random
@load_units

const _RESET_DTS = (0.125f0, 0.1f0)

# ways to set the clock of `model` to 0; the runs use the vector form with the clock returned here
const _RESETS = (
    "reset_time!(model)" => model -> (reset_time!(model); model.time),
    "reset_time!(T)" => model -> (reset_time!(model.time); model.time),
    "T.t[1], T.tt[1] = 0" => model -> (model.time.t[1] = 0; model.time.tt[1] = 0; model.time),
    "a new clock" => model -> Time(),
)

const _RESET_RULES = (
    "Event" => () -> MarkramSTPParameter(τD = 800ms, τF = 1500ms, U = 0.2),
    "Het" => () -> MarkramSTPParameterHet(τD = fill(800.0f0, 40), τF = fill(1500.0f0, 40), U = fill(0.2f0, 40)),
)

# Poisson spikes onto LIF neurons through a synapse with short-term plasticity and pair STDP
function _reset_network(rule; start = 0.0, dt = 0.125f0)
    Random.seed!(21)
    pre = PoissonPopulation(N = 40, param = PoissonParameter(5Hz), name = "pre")
    post = IF(N = 20, name = "post")
    syn = SpikingSynapse(pre, post, :ge; conn = (p = 0.5, μ = 40.0), LTPParam = STDPGerstner(), STPParam = rule)
    monitor!(post, [:fire])
    return compose(; pre, post, syn, silent = true, time = Time(start; dt))
end

_run_phase!(run!, model, time, duration, dt) = run!([model.pop...], [model.syn...], [EmptyStimulus()]; time, duration, dt)

# state of the synapse and spikes of the last phase, relative to its start
function _phase_result(model, time, phase_start)
    (; STPVars, LTPVars) = model.syn.syn
    now = get_time(time)
    spikes = [filter(>(1e-6), st .- phase_start) for st in spiketimes(Float64, model.pop.post)]
    return (; state = [STPVars.u, STPVars.x, STPVars._ρ, model.syn.syn.ρ, model.syn.syn.W],
              ages = [now .- STPVars.last_spike, now .- LTPVars.last_pre, now .- LTPVars.last_post], spikes)
end

function _test_same_phase(a, b, dt)
    exact = dt == 0.125f0
    @test all(exact ? x == y : isapprox(x, y; rtol = 1e-6) for (x, y) in zip(a.state, b.state))
    # the ages of the neurons that have fired; -Inf (never) gives Inf in both
    @test all(all(p -> p[1] == p[2] || abs(p[1] - p[2]) < 1e-6, zip(x, y)) for (x, y) in zip(a.ages[1:1], b.ages[1:1]))
    @test length.(a.spikes) == length.(b.spikes)
    @test all(all(abs.(x .- y) .< 1e-6) for (x, y) in zip(a.spikes, b.spikes))
end

@testset "STP $name after $how: dt = $dt, start $start" for (name, rule) in _RESET_RULES, (how, reset!) in _RESETS,
    dt in _RESET_DTS, start in (0.0, 2_100_000.0)

    reset, straight = _reset_network(rule(); start, dt), _reset_network(rule(); start, dt)
    for model in (reset, straight)
        Random.seed!(22)
        _run_phase!(train!, model, model.time, 1000.0, dt)
    end
    synapse = reset.syn.syn
    ages = 1000 + start .- synapse.STPVars.last_spike
    value = plasticity_value(straight.syn.syn, :STPVars, :x, straight.time)

    clock = reset!(reset)
    # the values read right after the reset, before the next step, are those from before it
    @test plasticity_value(synapse, :STPVars, :x, clock) ≈ value rtol = 1e-6

    # one step later the stored times have the same age; a neuron that has not fired stays at -Inf
    for (model, time) in ((reset, clock), (straight, straight.time))
        Random.seed!(23)
        _run_phase!(train!, model, time, 1000.0, dt)
    end
    @test get_time(clock) == 1000 && get_time(straight.time) == start + 2000
    @test count(isfinite, ages) > 30
    _test_same_phase(_phase_result(reset, clock, 0.0), _phase_result(straight, straight.time, start + 1000), dt)
end

@testset "A sim! phase before the reset ($how)" for (how, reset!) in _RESETS
    # the efficacy is not updated by `sim!`, but the time that passes counts as recovery
    reset, straight = _reset_network(MarkramSTPParameter(τD = 800ms)), _reset_network(MarkramSTPParameter(τD = 800ms))
    results = map((reset, straight)) do model
        Random.seed!(24)
        _run_phase!(train!, model, model.time, 500.0, 0.125f0)
        _run_phase!(sim!, model, model.time, 300.0, 0.125f0)
        time = model === reset ? reset!(model) : model.time
        _run_phase!(train!, model, time, 500.0, 0.125f0)
        _phase_result(model, time, model === reset ? 0.0 : 800.0)
    end
    _test_same_phase(results..., 0.125f0)
end

@testset "Several resets, resets at 0 and after one step ($how)" for (how, reset!) in _RESETS
    durations = (0.125, 300.0, 200.0, 400.0)
    results = map((true, false)) do with_reset
        model = _reset_network(MarkramSTPParameter())
        time = model.time
        # before the first step, and twice in a row
        with_reset && (time = reset!(model); time = reset!(model))
        Random.seed!(25)
        for duration in durations
            _run_phase!(train!, model, time, duration, 0.125f0)
            with_reset && duration != last(durations) && (time = reset!(model); how == "a new clock" || (time = reset!(model)))
        end
        _phase_result(model, time, with_reset ? 0.0 : 500.125)
    end
    _test_same_phase(results..., 0.125f0)
end

@testset "An earlier time other than 0, and the single-step form" begin
    results = map((true, false)) do with_write
        model = _reset_network(MarkramSTPParameter())
        P, C, S = AbstractPopulation[model.pop...], AbstractConnection[model.syn...], AbstractStimulus[]
        T = model.time
        Random.seed!(26)
        foreach(_ -> train!(P, C, S, 0.125f0, T), 1:4000)
        with_write && (T.t[1] = 200.0; T.tt[1] = 1600)
        foreach(_ -> train!(P, C, S, 0.125f0, T), 1:4000)
        @test get_time(T) == (with_write ? 700 : 1000)
        _phase_result(model, T, with_write ? 200.0 : 500.0)
    end
    _test_same_phase(results..., 0.125f0)
end

@testset "Exact shift of the stored times" begin
    model = _reset_network(MarkramSTPParameter())
    (; STPVars, LTPVars) = model.syn.syn
    STPVars.u[1] = 0.7f0
    train!(model, 50.0)
    @test any(==(-Inf), STPVars.last_spike)
    before = copy(STPVars.last_spike), copy(LTPVars.last_pre), copy(LTPVars.last_post)
    reset_time!(model)
    @test STPVars.last_spike == before[1] .- 50 && LTPVars.last_pre == before[2] .- 50 && LTPVars.last_post == before[3] .- 50
    @test maximum(STPVars.last_spike) <= 0
    sim!(model, 0.125)                                # nothing is shifted twice
    @test STPVars.last_spike == before[1] .- 50

    # triplet rule, and a synapse whose rule is switched off during the reset
    pre, post = IF(N = 2, name = "pre"), IF(N = 2, name = "post")
    syn = SpikingSynapse(pre, post, :ge; conn = ones(2, 2), LTPParam = STDPTriplet(), STPParam = MarkramSTPParameter())
    T = Time()
    train!([pre, post], [syn], [EmptyStimulus()]; time = T, duration = 8.0)
    syn.LTPVars.last_pre .= [3.0, 7.0]; syn.STPVars.last_spike .= [3.0, -Inf]
    set_LTP!(syn, false); set_STP!(syn, false)
    train!([pre, post], [syn], [EmptyStimulus()]; time = T, duration = 2.0)
    reset_time!(T)
    train!([pre, post], [syn], [EmptyStimulus()]; time = T, duration = 1.0)
    @test syn.LTPVars.last_pre == [-7.0, -3.0] && syn.STPVars.last_spike == [-7.0, -Inf]
end

@testset "Save, load, reset ($how)" for (how, reset!) in _RESETS
    model = _reset_network(MarkramSTPParameter())
    Random.seed!(27)
    train!(model, 500.0)
    mktempdir() do dir
        save_model(; model, path = dir, name = "reset", info = (n = 1,))
        loaded = load_model(dir, "reset", (n = 1,)).model
        results = map((model, loaded)) do m
            time = m === loaded ? reset!(m) : m.time
            Random.seed!(28)
            _run_phase!(train!, m, time, 500.0, 0.125f0)
            (; STPVars, ρ) = m.syn.syn
            (STPVars.u, STPVars.x, ρ, get_time(time) .- STPVars.last_spike)
        end
        @test results[1] == results[2]
    end
end

@testset "Files of 2.5.0 and 2.6.1 ($tag), $how" for tag in ("v250", "v261"), (how, reset!) in _RESETS
    # these files do not hold the time of the last step: it is that of the clock in the file
    model = SNNload(path = joinpath(@__DIR__, "..", "data", "clock", "data_$tag.jld2")).model
    (; STPVars) = model.syn.syn
    start, stored = get_time(model), copy(STPVars.last_spike)
    clock = reset!(model)
    train!([model.pop...], [model.syn...], [model.stim...]; time = clock, duration = 0.1, dt = 0.1f0)
    silent = STPVars.last_spike .< 0.05
    @test count(silent) > 20
    @test all(k -> STPVars.last_spike[k] == -Inf || abs(STPVars.last_spike[k] - (stored[k] - start)) < 1e-9, findall(silent))
    @test all(<=(0.1), STPVars.last_spike)
    # the spike list applies again
    @test model.stim.stim.next_index == [1]
    # the records follow
    @test all(st -> issorted(st) && all(<=(0.1 + 1e-9), st), spiketimes(Float64, model.pop.post))
    @test model.pop.post.records[:end_time][:v] ≈ -0.0 atol = 0.1
    window = only(perturbation_windows(model.pop.post, :v, "kick"))
    @test window.tend < 0
end

# ── Spike list ───────────────────────────────────────────────────────────────
# (time, neuron) of the spikes delivered by the runs; `actions[k]` is applied before run `k`
function _delivered(spiketimes, neurons, durations, actions; dt = 0.125f0)
    E = IF(N = 4, name = "E")
    stim = SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeParameter(; spiketimes, neurons))
    T, delivered = Time(; dt), Vector{Tuple{Float64,Int}}[]
    for (duration, action!) in zip(durations, actions)
        action!(T)
        spikes = Tuple{Float64,Int}[]
        foreach(1:round(Int, duration / dt)) do _
            sim!([E], [EmptySynapse()], [stim]; time = T, duration = dt, dt)
            append!(spikes, [(get_time(T), n) for n in findall(stim.fire)])
        end
        push!(delivered, spikes)
    end
    return delivered
end

@testset "The spike list applies again: dt = $dt" for dt in _RESET_DTS
    times, neurons = [0.0, 1.0, 2.5, 6.0], [1, 2, 3, 4]
    steps(t) = max(1, ceil(Int, t / dt - 1e-3)) * (dt == 0.1f0 ? 0.1 : 0.125)
    fresh = [(steps(t), n) for (t, n) in zip(times, neurons)]
    same(a, b) = length(a) == length(b) && all(((x, y),) -> x[2] == y[2] && abs(x[1] - y[1]) < 1e-9, zip(a, b))
    nothing!(T) = nothing
    write!(t) = T -> (T.t[1] = t; T.tt[1] = round(Int, t / dt))

    # reset during the list, and after it
    first_run, second_run = _delivered(times, neurons, (3.0, 8.0), (nothing!, reset_time!); dt)
    @test same(first_run, fresh[1:3]) && same(second_run, fresh)
    @test same(last(_delivered(times, neurons, (8.0, 8.0), (nothing!, reset_time!); dt)), fresh)
    # back to a time inside the list: the spikes up to this time are not delivered again
    @test same(last(_delivered(times, neurons, (8.0, 6.0), (nothing!, write!(1.5)); dt)), fresh[3:4])
    @test same(last(_delivered(times, neurons, (8.0, 6.0), (nothing!, write!(2.5)); dt)), fresh[4:4])
    # nothing to repeat
    @test isempty(last(_delivered(times, neurons, (8.0, 1.0), (nothing!, write!(7.0)); dt)))
    @test same(last(_delivered(times, neurons, (3.5, 5.0), (nothing!, write!(3.0)); dt)), fresh[4:4])
    # an unsorted list is read in its order, as before a reset
    unsorted = _delivered([3.0, 1.0], [1, 2], (4.0, 4.0), (nothing!, reset_time!); dt)
    @test same(unsorted[1], [(3.0, 1), (3.0, 2)]) && same(unsorted[2], unsorted[1])
end

# neurons that receive a spike of the list 1, 2, 3, 4 ms (to neurons 1 to 4) in `run!`
function _delivered_neurons(stim, run!)
    clear_records!(stim)
    run!()
    return findall(!isempty, spiketimes(stim))
end

@testset "A position in the spike list set by the user" begin
    function network()
        E = IF(N = 4, name = "E")
        stim = SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeParameter([1.0, 2.0, 3.0, 4.0], [1, 2, 3, 4]))
        monitor!(stim, [:fire])
        return stim, compose(; E, stim, silent = true)
    end
    vector_run(model, time = model.time) = sim!([model.pop.E], [EmptySynapse()], [model.stim.stim]; time, duration = 6.0)
    positions = ((3, [3, 4]), (-1, Int[]))                    # skip two spikes, mute

    @testset "next_index = $index" for (index, expected) in positions
        # before the first run
        for run! in (sim!, train!)
            stim, model = network()
            stim.next_index[1] = index
            @test _delivered_neurons(stim, () -> run!(model, 6.0)) == expected
        end
        # together with `next_spike`, and with a clock that does not start at 0
        stim, model = network()
        stim.next_index[1] = index; stim.next_spike[1] = index == -1 ? Inf : index
        @test _delivered_neurons(stim, () -> vector_run(model, Time(0.5))) == expected
        # between two runs
        stim, model = network()
        sim!(model, 0.5); stim.next_index[1] = index
        @test _delivered_neurons(stim, () -> sim!(model, 6.0)) == expected
        # after `reset_time!(model)`, during and after the list; also the form for a stimulus without a model
        for before in (2.5, 6.0), reset! in (reset_time!, m -> reset_time!((; time = m.time, stim = (; s = m.stim.stim))))
            stim, model = network()
            sim!(model, before); reset!(model); stim.next_index[1] = index
            @test _delivered_neurons(stim, () -> sim!(model, 6.0)) == expected
        end
        # after a reset of the clock alone the stimulus goes back to the start of the list at its next step: the position is replaced
        for reset! in (reset_time!, T -> (T.t[1] = 0; T.tt[1] = 0))
            stim, model = network()
            sim!(model, 6.0); reset!(model.time); stim.next_index[1] = index
            @test _delivered_neurons(stim, () -> sim!(model, 6.0)) == [1, 2, 3, 4]
        end
        # saved and loaded before the first run
        stim, model = network()
        stim.next_index[1] = index
        mktempdir() do dir
            save_model(; model, path = dir, name = "position", info = (n = 1,))
            loaded = load_model(dir, "position", (n = 1,)).model
            @test _delivered_neurons(loaded.stim.stim, () -> sim!(loaded, 6.0)) == expected
        end
    end
end

@testset "A position set after loading a file of $tag" for tag in ("v250", "v261")
    # the list has one spike every 10.3 ms; the file ends at 300 ms with 29 delivered
    load() = SNNload(path = joinpath(@__DIR__, "..", "data", "clock", "data_$tag.jld2")).model
    delivered(stim, model) = (n = sum(length, spiketimes(stim)); train!(model, 40.0; dt = 0.1f0); sum(length, spiketimes(stim)) - n)
    model = load(); stim = model.stim.stim
    @test stim.next_index == [30]
    @test delivered(stim, model) == 4                        # 309.0, 319.3, 329.6, 339.9 ms
    for (index, expected) in ((32, 2), (-1, 0))
        model = load(); stim = model.stim.stim
        stim.next_index[1] = index
        @test delivered(stim, model) == expected
    end
end

@testset "A component registered under several names is shifted once" begin
    pre, post = Identity(N = 2, name = "pre"), IF(N = 2, name = "post")
    monitor!(post, [:v])
    syn = SpikingSynapse(pre, post, :ge; conn = ones(2, 2), STPParam = MarkramSTPParameter())
    stim = SpikeTimeStimulusIdentity(pre, :g; param = SpikeTimeParameter([10.0, 20.0], [1, 2]))
    group = StimulusGroup(; param = stim.param, elements = AbstractStimulus[stim])
    model = (pop = (; pre, post, again = post), syn = (; syn, again = syn), stim = (; stim, group), time = Time(), name = "twice")
    train!([pre, post], [syn], [stim]; time = model.time, duration = 100.0)
    spikes = copy(syn.STPVars.last_spike)
    @test all(isfinite, spikes)
    reset_time!(model)
    @test syn.STPVars.last_spike == spikes .- 100
    @test post.records[:start_time][:v] == -100 && post.records[:end_time][:v] == 0
end

@testset "Spike lists of models and groups; a list shifted by the user" begin
    E = Tripod(N = 2, name = "E")
    param = SpikeTimeParameter([1.0, 2.0], [1, 2])
    group = MultiCompartmentStimulusGroup(param, E, :glu, [:d1, :d2]; conn = ones(2, 2))
    model = compose(; E, group, silent = true)
    sim!(model, 5.0)
    @test all(s -> s.next_index == [-1], group.elements)
    reset_time!(model)
    @test all(s -> s.next_index == [1] && s.next_spike == [1], group.elements)
    @test param.spiketimes == [1.0, 2.0]             # times of the model: not shifted

    # moving delivered spikes to later times without a reset does not deliver them again
    E = IF(N = 2); stim = SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeParameter([1.0, 2.0], [1, 2]))
    T = Time()
    sim!([E], [EmptySynapse()], [stim]; time = T, duration = 5.0)
    shift_spikes!(stim.param, 10.0)
    sim!([E], [EmptySynapse()], [stim]; time = T, duration = 10.0)
    @test stim.next_index == [-1]
end

# ── Records ──────────────────────────────────────────────────────────────────
@testset "Records after $how: dt = $dt" for (how, reset!) in _RESETS, dt in _RESET_DTS
    function recorded(with_reset)
        Random.seed!(31)
        E = IF(N = 10, param = IFParameter(El = -45mV), name = "E")
        noise = Stimulus(PoissonFixed(rate = 2kHz, μ = 1.0), E, :ge)
        monitor!(E, [:fire, :v]; sr = 1kHz)
        monitor!(E, [:tabs]; sr = 500Hz)            # list of snapshots
        model = compose(; E, noise, silent = true, time = Time(; dt))
        train!(model, 1000.0; dt)
        perturbation_test(model, 50.0; trigger! = m -> (m.pop.E.I .+= 200pA), add_records = "kick", train = false, dt)
        time = with_reset ? reset!(model) : model.time
        train!([E], [EmptySynapse()], [noise]; time, duration = 1000.0, dt)
        return E
    end
    reset, straight = recorded(true), recorded(false)

    # the spikes: same trains, earlier by 1 s, in a sorted buffer
    exact, expected = spiketimes(Float64, reset), spiketimes(Float64, straight)
    @test length.(exact) == length.(expected)
    @test all(maximum(abs.(a .- (b .- 1000)); init = 0.0) < 1e-6 for (a, b) in zip(exact, expected))
    written = length(reset.records[:fire][:times_buf]) - reset.records[:meta][:allocated][:fire]
    @test issorted(reset.records[:fire][:times_buf][1:written])

    # only the new spikes count in the window after the reset
    grid(t0) = (t0+0.0):10.0:(t0+1000.0)
    @test spikecount(reset, grid(0.0), collect(1:10)) == sum(st -> count(t -> 1000 + 1e-6 < t < 2000 - 1e-6, st), expected)
    @test first(firing_rate(reset; interval = grid(0.0), interpolate = false)) ≈
          first(firing_rate(straight; interval = grid(1000.0), interpolate = false))

    # the samples: the same ones, on an even axis that goes through 0
    for (key, period) in ((:v, 1.0), (:tabs, 2.0))
        samples = getvariable(reset, key)
        @test samples == getvariable(straight, key)
        axis = SNNModels.get_measure_interval(reset, key, size(samples, 2))
        @test first(axis) == -1000 && last(axis) == 1000 && step(axis) ≈ period
    end
    @test record(reset, :v)(3, 499.0) ≈ record(straight, :v)(3, 1499.0) atol = 1e-4

    # the perturbation windows
    for variable in (:v, :fire)
        a, b = only(perturbation_windows(reset, variable, "kick")), only(perturbation_windows(straight, variable, "kick"))
        @test a.tstart ≈ b.tstart - 1000 && a.tend ≈ b.tend - 1000 && a.tend ≈ 50
        variable === :v ? (@test a.data == b.data) : (@test a.data.times ≈ b.data.times .- 1000)
    end
end

@testset "Reset between two samples: one warning that names the variable" begin
    for (key, rate) in ((:v, 1kHz), (:tabs, 1kHz))
        E = IF(N = 2, name = "E_$key")
        monitor!(E, [key]; sr = rate)
        model = compose(; E, silent = true)
        logger = Test.TestLogger(respect_maxlog = true)
        SNNModels.Logging.with_logger(logger) do
            sim!(model, 10.0; dt = 0.125f0); reset_time!(model)       # on a sample: nothing to say
        end
        @test !any(r -> occursin("between two samples", r.message), logger.logs)
        SNNModels.Logging.with_logger(logger) do
            sim!(model, 10.5; dt = 0.125f0); reset_time!(model)
            sim!(model, 10.5; dt = 0.125f0); reset_time!(model.time); sim!(model, 1.0; dt = 0.125f0)
        end
        messages = [r.message for r in logger.logs if occursin("between two samples", r.message)]
        @test length(messages) == 1 && occursin(":$key", messages[1]) && occursin("clear_records!", messages[1])
        @test occursin("add up", messages[1])
        @test E.records[:end_time][key] == 1
    end
end

@testset "Records without the time of the last step (older files)" begin
    # sampled records only: the time of the reset is known to within a sampling period, with a warning; not with reset_time!(model)
    function sampled(name)
        E = IF(N = 2; name)
        monitor!(E, [:v]; sr = 100Hz)
        model = compose(; E, silent = true)
        sim!(model, 105.0)
        delete!(E.records[:meta], :last_call)
        return model
    end
    warnings(f) = (logger = Test.TestLogger(respect_maxlog = true); SNNModels.Logging.with_logger(f, logger);
                   count(r -> occursin("within one sampling period", r.message), logger.logs))
    model = sampled("lazy")
    @test warnings(() -> (reset_time!(model.time); sim!(model, 10.0))) == 1
    @test model.pop.E.records[:start_time][:v] == -100      # -105 is the exact value
    model = sampled("eager")
    @test warnings(() -> (reset_time!(model); sim!(model, 10.0))) == 0
    @test model.pop.E.records[:start_time][:v] == -105
end

@testset "Perturbation windows in the layout before 1.9.2" begin
    E = IF(N = 2, name = "E")
    windows = Dict(1 => Dict{String,Any}("interval" => Float32[10, 20], "data" => [Float32[12, 13], Float32[]]))
    E.records[:perturbation] = Dict{Symbol,Any}(:fire => Dict{String,Any}("kick" => windows))
    model = compose(; E, silent = true, time = Time(100.0))
    reset_time!(model)
    @test windows[1]["interval"] == Float32[-90, -80] && windows[1]["data"] == [Float32[-88, -87], Float32[]]
    compact_perturbation_records!(model)
    @test only(perturbation_windows(E, :fire, "kick")).data.times == [-88, -87]
end

@testset "Spikes recorded one entry per step (legacy layout)" begin
    # `:time` holds the time of each step with spikes, `:neurons` the neurons that fired in it
    E = IF(N = 3, name = "E")
    E.records[:fire] = Dict{Symbol,AbstractVector}(:time => [110.5, 120.0, 135.25], :neurons => [[1, 2], [3], [1]])
    model = compose(; E, silent = true, time = Time(100.0))
    reset_time!(model)

    # every time is 100 ms earlier, the neurons are the same
    @test E.records[:fire][:time] == [10.5, 20.0, 35.25]
    @test E.records[:fire][:neurons] == [[1, 2], [3], [1]]
    @test spiketimes(E; interval = (0, 40)) == [[10.5, 35.25], [10.5], [20.0]]
end

@testset "No allocation per step" begin
    # as in test/sim/allocations.jl: the bytes of a run do not depend on its length
    bytes(model, duration) = @allocated train!(model, duration)
    pre, post = Identity(N = 5, name = "pre"), IF(N = 5, name = "post")
    syn = SpikingSynapse(pre, post, :ge; conn = ones(5, 5), LTPParam = STDPGerstner(), STPParam = MarkramSTPParameter())
    noise = Stimulus(PoissonFixed(rate = 100Hz), pre, :g)
    monitor!(post, [:fire]; monitor_time = 10_000.0)
    model = compose(; pre, post, syn, noise, silent = true)
    for with_reset in (false, true)
        foreach(_ -> (train!(model, 5.0); bytes(model, 5.0)), 1:2)
        with_reset && reset_time!(model)
        short, long = (minimum(bytes(model, duration) for _ in 1:3) for duration in (5.0, 100.0))
        @test (long - short) / 760 < 1
    end
end
