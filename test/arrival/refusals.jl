#=
Rules and delays that do not go together are refused; a rule of the user that reads the arriving spikes is accepted.

Outputs   tests: a rule without `sees_arrivals` on a delayed synapse, and different delays with a rule that has no traces per synapse, are an `ArgumentError` when the
          synapse is built, gets the rule, or takes a plastic step; what is not defined for different delays is refused; a declared rule sees the spikes at their arrival.
=#
@isdefined(reference_run) || include("reference.jl")

# ---- rules of a user ----------------------------------------------------------------------------------------------------------------------

abstract type SpikeCounterRule <: ASM.STDPParameter end               # a subtype of a library supertype is not trusted either
struct ArrivalCounter <: SpikeCounterRule end
struct EmissionCounter <: SpikeCounterRule end

struct SpikeCounts <: ASM.LTPVariables
    count::Vector{Int}
    active::Vector{Bool}
end
ASM.plasticityvariables(::SpikeCounterRule, Npre, Npost) = SpikeCounts(zeros(Int, Npre), [true])
ASM.sees_arrivals(::ArrivalCounter) = true

function count_arrivals!(c, vars)
    for j in ASM.arriving_spikes(c)
        vars.count[j] += 1
    end
    @assert findall(ASM.arriving_flags(c)) == ASM.arriving_spikes(c)
    return nothing
end
ASM.plasticity!(c::ASM.AbstractSparseSynapse, ::SpikeCounterRule, vars::SpikeCounts, dt::AbstractFloat, T::Time) = count_arrivals!(c, vars)

synapse_with(; delay_dist = nothing, LTPParam = NoLTP(), STPParam = NoSTP()) =
    SpikingSynapse(Identity(N = NPRE), Identity(N = NPOST), :g; conn = ones(Float32, NPOST, NPRE), delay_dist, LTPParam, STPParam)

const ONE_DELAY, PAIR_DELAYS = ASM.Dirac(1.0), ASM.Uniform(0.5, 2.0)

one_step!(c) = (clock = Time(); update_time!(clock, 0.1f0); update_traces!(c, c.param, 0.1f0, clock); ASM.forward!(c, c.param, 0.1f0, clock))

@testset "trait of the library rules" begin
    for (name, rule) in [LONG_TERM_RULES; SHORT_TERM_RULES]
        @test (name, ASM.sees_arrivals(rule(Float32))) == (name, true)
    end
    @test ASM.sees_arrivals(NoLTP()) && ASM.sees_arrivals(NoSTP())
    @test !ASM.sees_arrivals(EmissionCounter())
end

@testset "a rule that may read the emitted spikes" begin
    @test_throws "sees_arrivals" synapse_with(; delay_dist = ONE_DELAY, LTPParam = EmissionCounter())
    @test_throws "EmissionCounter" ASM.with_plasticity(synapse_with(; delay_dist = ONE_DELAY); LTP = EmissionCounter())
    @test synapse_with(; LTPParam = EmissionCounter()) isa SpikingSynapse          # without delay emission and arrival are the same step
end

@testset "a declared rule sees the spikes at their arrival" begin
    pre = falses(NPRE, 40)
    pre[2, [3, 4, 20]] .= true
    p = Protocol(pre, falses(NPOST, 40), fill(-70.0, NPOST, 40), 0.1)
    c, clock = synapse_with(; delay_dist = ONE_DELAY, LTPParam = ArrivalCounter()), Time()        # 10 steps
    counts = map((1:12, 13:13, 14:29, 30:40)) do steps
        drive!(c, p; steps, clock)
        c.LTPVars.count[2]
    end
    @test counts == (0, 1, 2, 3)
    @test sum(c.LTPVars.count) == 3
end

@testset "different delays with the lazy voltage rule or a rule of a user" begin
    for rule in (vSTDPParameter(), ArrivalCounter())
        @test_throws "one transmission delay" synapse_with(; delay_dist = PAIR_DELAYS, LTPParam = rule)
        plain = synapse_with(; delay_dist = PAIR_DELAYS)                           # no rule: any delays
        @test_throws "one transmission delay" ASM.with_plasticity(plain; LTP = rule)

        # delays written after the construction, or read from a file: refused at the first plastic step
        c = synapse_with(; delay_dist = ONE_DELAY, LTPParam = rule)
        one_step!(c)
        c.param.delaytime = collect(range(0.5f0, 2.0f0; length = NPOST * NPRE))
        @test_throws "one transmission delay" one_step!(c)
        @test_throws "one transmission delay" plasticity!(c, c.param, 0.1f0, Time())
    end
    @test_throws "vSTDPDenseParameter" synapse_with(; delay_dist = PAIR_DELAYS, LTPParam = vSTDPParameter())
end

@testset "there is no list of arriving spikes with one delay per pair" begin
    c = synapse_with(; delay_dist = PAIR_DELAYS, LTPParam = STDPGerstner())
    one_step!(c)
    @test_throws "no list of arriving spikes" ASM.arriving_spikes(c)
    @test_throws "no list of arriving spikes" ASM.arriving_flags(c)
end

@testset "traces per synapse cannot become traces per neuron" begin
    c = synapse_with(; delay_dist = PAIR_DELAYS, LTPParam = STDPGerstner())
    one_step!(c)
    c.param.delaytime = [1.0f0]
    @test_throws "one presynaptic trace per synapse" one_step!(c)
end

# a trace that the first rule did not need: `update_plasticity!` makes it, an assignment cannot
@testset "a rule assigned to the field" begin
    pair_triplet(A3_minus) = STDPTriplet(; A3_minus)
    c = synapse_with(; delay_dist = PAIR_DELAYS, LTPParam = pair_triplet(0.0))
    one_step!(c)
    c.LTPParam = pair_triplet(0.1f0)
    @test_throws "update_plasticity!" one_step!(c)
    ASM.update_plasticity!(c; LTP = pair_triplet(0.1f0))
    one_step!(c)
    @test length(c.LTPVars.r2) == length(c.W)
end

@testset "delays written before and after monitor!" begin
    build() = (pre = Identity(N = NPRE); post = Identity(N = NPOST);
               (pre, post, SpikingSynapse(pre, post, :g; conn = ones(Float32, NPOST, NPRE), delay_dist = ONE_DELAY, LTPParam = STDPGerstner())))
    pair_delays = collect(range(0.5f0, 2.0f0; length = NPOST * NPRE))
    run!(pre, post, c) = train!([pre, post], [c]; duration = 5ms, dt = 0.1f0)

    # before: one value per synapse is recorded
    pre, post, c = build()
    c.param.delaytime = copy(pair_delays)
    monitor!(c, [:tpre], :LTPVars; sr = 1000Hz)
    run!(pre, post, c)
    @test size(c.records[:LTPVars_tpre], 1) == NPOST * NPRE
    run!(pre, post, c)                                                               # a second run goes on

    for has_run in (false, true)
        pre, post, c = build()
        monitor!(c, [:tpre], :LTPVars; sr = 1000Hz)
        has_run && run!(pre, post, c)
        c.param.delaytime = copy(pair_delays)
        @test_throws "tpre is monitored" run!(pre, post, c)
    end
end

# The rule is another one than the state was made for: refused before the rewiring has changed anything.
@testset "a rule assigned to the field, then a rewiring" begin
    pairs = ASM.SparseArrays.sparse([1, 2, 3, 1], [1, 1, 2, 2], Float32[1, 2, 4, 8], 5, 4)
    more = ASM.SparseArrays.sparse([1, 2, 3, 4, 5], [1, 1, 2, 2, 3], Float32[1, 2, 4, 8, 16], 5, 4)
    rewire(c) = ASM.update_sparse_matrix!(c, more)
    turn_over(c) = ASM.synaptic_turnover!(c; p_values = zeros(Float32, length(c.W)), p_rewire = 0.5)
    for change! in (rewire, ASM.update_sparse_matrix!, turn_over)
        c = SpikingSynapse(Identity(N = 4), Identity(N = 5), :g; conn = pairs, LTPParam = STDPTriplet(A3_minus = 0.0, Wmax = 100.0), delay_dist = ASM.Uniform(0.5, 1.5))
        clock = Time()
        update_time!(clock, 0.1f0)
        ASM.prepare_spikes!(c)
        ASM.forward!(c, c.param, 0.1f0, clock)
        plasticity!(c, c.param, 0.1f0, clock)
        ASM.release_spikes!(c)

        c.LTPParam = STDPTriplet(A3_minus = 0.1, Wmax = 100.0)            # reads a second trace, which is not stored
        before = map(copy, (c.I, c.colptr, c.rowptr, c.W, c.param.delaytime, c.LTPVars.r1))
        @test_throws "update_plasticity!" change!(c)
        @test (c.I, c.colptr, c.rowptr, c.W, c.param.delaytime, c.LTPVars.r1) == before
    end
end
