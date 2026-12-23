#=
Rules and delays that do not go together are refused; a rule of the user that reads the arriving spikes is accepted.

Outputs   tests: a rule without `sees_arrivals` on a delayed synapse, and different delays with a rule, are an `ArgumentError` when the synapse is built, gets
          the rule, or takes a plastic step; a declared rule sees the spikes at their arrival.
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

@testset "different delays with a rule" begin
    long, short = STDPGerstner(), MarkramSTPParameterEvent()
    @test_throws "one transmission delay" synapse_with(; delay_dist = PAIR_DELAYS, LTPParam = long)
    @test_throws "one transmission delay" synapse_with(; delay_dist = PAIR_DELAYS, STPParam = short)

    plain = synapse_with(; delay_dist = PAIR_DELAYS)                               # no rule: any delays
    @test_throws "one transmission delay" ASM.with_plasticity(plain; LTP = long)
    @test_throws "one transmission delay" ASM.with_plasticity(plain; STP = short)
    @test ASM.without_plasticity(plain) isa SpikingSynapse

    # delays written after the construction, or read from a file: refused at the first plastic step
    c = synapse_with(; delay_dist = ONE_DELAY, LTPParam = long)
    one_step!(c)
    c.param.delaytime = collect(range(0.5f0, 2.0f0; length = NPOST * NPRE))
    @test_throws "one transmission delay" one_step!(c)
    @test_throws "one transmission delay" plasticity!(c, c.param, 0.1f0, Time())
end
