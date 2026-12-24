#=
A step that fails leaves nothing behind that changes the arrival of later spikes.

A failed step is fatal by the documentation of `train!`, but nothing prevents another run of the same model by the serial loop (several partitions
refuse it, see `test/partition/clock.jl`).
The plastic step stores the emitted spikes in the ring before the rules run: when a rule throws, the next step must still store its own spikes.

Outputs   tests: spikes emitted before and after a failed step arrive with the delay counted in the steps that were completed.
=#
using SNNModels, Test
@load_units

# a rule that throws in the step in which `fail` is set, between the storage of the spikes and their delivery
struct FailingRule <: SNNModels.LTPParameter
    fail::Base.RefValue{Bool}
end
struct FailingRuleVariables <: SNNModels.LTPVariables
    active::Vector{Bool}
end
SNNModels.plasticityvariables(::FailingRule, Npre, Npost) = FailingRuleVariables([true])
SNNModels.convert_precision(rule::FailingRule, ::Type{<:AbstractFloat}) = rule
SNNModels.sees_arrivals(::FailingRule) = true
function SNNModels.update_traces!(c::SNNModels.AbstractSparseSynapse, rule::FailingRule, ::FailingRuleVariables, dt::AbstractFloat, T::Time)
    rule.fail[] && (rule.fail[] = false; error("the rule fails"))
    return nothing
end
SNNModels.plasticity!(c::SNNModels.AbstractSparseSynapse, ::FailingRule, ::FailingRuleVariables, dt::AbstractFloat, T::Time) = nothing

const DELAY = 4

function failing_model()
    pre, post = Identity(N = 1, name = "pre"), Identity(N = 1, name = "post")
    rule = FailingRule(Ref(false))
    c = SpikingSynapse(pre, post, :g; conn = ones(Float32, 1, 1), delay_dist = SNNModels.Dirac(DELAY * 0.125), LTPParam = rule)
    return (; pre, post, c, rule, clock = Time())
end

# one step of the serial loop for the synapse alone, with or without a presynaptic spike; returns whether a spike arrives
function step!(m, emits; plastic = true)
    m.c.fireJ .= emits
    fill!(m.c.g, 0)
    update_time!(m.clock, 0.125f0)
    step_component! = plastic ? SNNModels._train_component! : SNNModels._sim_component!
    step_component!(m.c, m.c.param, 0.125f0, m.clock)
    return m.c.g[1] != 0
end

# The failed step does not count: its spike is lost, and the steps before and after it follow each other.
@testset "the step after a failed one stores its spikes: $mode, spike in the failed step: $lost" for (mode, plastic) in ("train!" => true, "sim!" => false),
    lost in (true, false)

    m = failing_model()
    before = [step!(m, n == 3) for n in 1:4]                        # emitted in step 3, one step before the failure

    m.rule.fail[] = true
    @test_throws ErrorException step!(m, lost)

    after = [step!(m, n == (lost ? 2 : 1); plastic) for n in 1:8]   # a spike in the first step, or, if one was lost, in the second
    @test !any(before)
    @test findall(after) == [DELAY - 1, (lost ? 2 : 1) + DELAY]
end
