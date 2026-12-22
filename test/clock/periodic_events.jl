#=
Periodic events at large step counts
====================================

Purpose: the operations that run every `period` steps (weight normalisation, aggregate scaling, turnover, sampled
records) happen exactly once per period, at the right steps, also where the step counter is above 2^24. A step counter
read as Float32 rounds neighbouring steps together there: the events come several times in a row, or never.

Inputs: a small plastic network and a clock set just below 2^24, 2^25 and 2^26.
Outputs: test results. The tests count effects (weights changed, samples written), not the modulo.
=#
using SNNModels
using Test
using Random
@load_units

# clocks that cross a power of two where Float32 loses one bit of the integers
const _EVENT_STARTS = (2^24, 2^25, 2^26)

# an even and an odd number of steps: with rounded counters the first repeats events, the second also misses them
const _EVENT_PERIODS = (10, 7)

# dt used by the manual loops: with 0.125 ms the periods in ms below are exact
const _EVENT_DT = 0.125f0

# steps at which `changed()` reports an effect during `nsteps` calls of `step!(T)`, the counter starting at `first_step`
function _effect_steps(step!, changed, first_step, nsteps)
    T = Time(; t = [first_step * 0.125], tt = [first_step], dt = _EVENT_DT)
    steps = Int[]
    for n in 1:nsteps
        update_time!(T, _EVENT_DT)
        step!(T)
        changed() && push!(steps, first_step + n)
    end
    return steps
end

# steps in the window that are multiples of the period
_expected_steps(first_step, nsteps, period) = [n for n in first_step+1:first_step+nsteps if n % period == 0]

# plastic synapse whose weights are pushed away from their set point before every step, so that every event changes them
function _event_synapse()
    Random.seed!(7)
    pre, post = IF(N = 12, name = "pre"), IF(N = 8, name = "post")
    return SpikingSynapse(pre, post, :ge; conn = (p = 0.5, μ = 2.0))
end

@testset "Periodic events: counter from $start, period $period steps" for start in _EVENT_STARTS, period in _EVENT_PERIODS
    first_step = start - 25
    nsteps = 100
    τ = period * _EVENT_DT
    expected = _expected_steps(first_step, nsteps, period)

    # effect: the weights are disturbed before each step and compared with the disturbed values after it
    function weight_events(meta, syn)
        disturbed = copy(syn.W)
        step! = T -> begin
            syn.W .= rand(Float32, length(syn.W)) .+ 1.0f0
            resize!(disturbed, length(syn.W)); copyto!(disturbed, syn.W)
            SNNModels.plasticity!(meta, meta.param, _EVENT_DT, T)
        end
        return _effect_steps(step!, () -> syn.W != disturbed, first_step, nsteps)
    end

    @testset "SynapseNormalization ($(nameof(typeof(param))))" for param in (MultiplicativeNorm(; τ), AdditiveNorm(; τ))
        syn = _event_synapse()
        @test weight_events(SynapseNormalization([syn]; param), syn) == expected
    end

    @testset "AggregateScaling" begin
        syn = _event_synapse()
        param = AggregateScalingParameter(8, 5Hz; τ, τa = 100ms, τe = 100ms)
        @test weight_events(AggregateScaling(IF(N = 8), [syn]; param), syn) == expected
    end

    @testset "RandomTurnover" begin
        syn = _event_synapse()
        @test weight_events(MetaPlasticity(RandomTurnover(; τ, threshold = 1.0f0), syn), syn) == expected
    end

    @testset "ActivityDependentTurnover" begin
        syn = _event_synapse()
        @test weight_events(MetaPlasticity(ActivityDependentTurnover(; τ, fraction = 1.0f0), syn), syn) == expected
    end

    @testset "records: $mode" for mode in ("dense", "legacy")
        E = IF(N = 3)
        monitor!(E, mode == "dense" ? [:v] : [:tabs]; sr = 1 / τ)
        key = mode == "dense" ? :v : :tabs
        @test E.records[:meta][:mode][key] === Symbol(mode)
        SNNModels._allocate_records!([E], [], [], _EVENT_DT, 100.0f0)
        samples() = mode == "dense" ? size(getvariable(E, key), 2) : length(E.records[key])
        before = Ref(samples())
        changed = () -> (n = samples(); n == before[] ? false : (@test n == before[] + 1; before[] = n; true))
        @test _effect_steps(T -> SNNModels.record!(E, T), changed, first_step, nsteps) == expected
        # the window of the samples is the time of the first and of the last one
        @test E.records[:start_time][key] == first(expected) * 0.125
        @test E.records[:end_time][key] == last(expected) * 0.125
    end
end

@testset "The period of a legacy record follows the dt of the run" begin
    # `:tabs` is a Vector{Int}: recorded by snapshots (legacy storage), at 1 kHz
    for dt in (0.1f0, 0.125f0, 0.05f0)
        E = IF(N = 2)
        monitor!(E, [:tabs]; sr = 1kHz)
        sim!([E]; duration = 100.0, dt)
        @test length(E.records[:tabs]) == 101                       # t = 0 and every ms
        @test step(SNNModels.get_measure_interval(E, :tabs, 101)) ≈ 1
    end
end
