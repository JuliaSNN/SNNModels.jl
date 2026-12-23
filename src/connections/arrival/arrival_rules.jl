#=
Plasticity rules on a synapse with transmission delays: which rules may be used, and with which delays.

Purpose   The delay of a synapse is axonal: a rule must read the presynaptic spikes when they arrive (`arriving_spikes`, `arriving_flags`). A rule that
          reads the emitted spikes would give wrong weight changes without any sign of it, so it is refused.

Inputs    the delay parameter and the rules of a `SpikingSynapse`.
Outputs   the trait `sees_arrivals`; `_check_rules_with_delays`, which throws an `ArgumentError`.
=#

"""
    sees_arrivals(rule::PlasticityParameter) -> Bool

Whether the kernels of the rule read the presynaptic spikes when they arrive at the synapse, through [`arriving_spikes`](@ref) or
[`arriving_flags`](@ref), and not when they are emitted (`c.fireJ`, `presynaptic_spikes(c)`). `true` for the rules of the library, `false` by default.

A synapse with transmission delays refuses a rule for which it is `false`. For a rule of your own, read the spikes with these functions, then define
`SNNModels.sees_arrivals(::MyRule) = true`. Such a rule needs one delay common to all synapses.
"""
sees_arrivals(::PlasticityParameter) = false

# The concrete types, not their supertypes: a rule of a user that extends `STDPParameter` has kernels that are not known here.
sees_arrivals(::Union{NoLTP,NoSTP,STDPGerstner,STDPConfavreux2025,STDPWeightDependent,STDPAntiSymmetric,STDPSymmetric,STDPTriplet,STDPMexicanHat,
                      iSTDPRate,iSTDPPotential,vSTDPParameter,vSTDPDenseParameter,MarkramSTPParameterEvent,MarkramSTPParameterTimestep,
                      MarkramSTPParameterHet}) = true

# Rules whose kernels work with one delay per pair: the arrivals of a step are then synapses, not neurons (`arrivals_of_step`). Not for rules of a user.
_sees_pair_delays(::PlasticityParameter) = false
_sees_pair_delays(::Union{NoLTP,NoSTP,_ArrivalRule,MarkramSTPParameterEvent,MarkramSTPParameterTimestep,MarkramSTPParameterHet}) = true

# ---- checks -------------------------------------------------------------------------------------------------------------------------------

# Called when a synapse is built or gets another rule, and at every plastic step (a file or an assignment to `delaytime` can bring what the constructor
# refuses). The test costs two comparisons: the types are known when the call is compiled.
_check_rules_with_delays(::AbstractSpikingSynapseParameter, LTP, STP) = nothing
@inline function _check_rules_with_delays(param::SpikingSynapseDelayParameter, LTP, STP)
    LTP isa NoLTP && STP isa NoSTP && return nothing
    sees_arrivals(LTP) || _refuse_emission_rule(LTP)
    sees_arrivals(STP) || _refuse_emission_rule(STP)
    length(param.delaytime) > 1 && !(_sees_pair_delays(LTP) && _sees_pair_delays(STP)) && _refuse_pair_delays(_sees_pair_delays(LTP) ? STP : LTP)
    return nothing
end

# at every plastic step
_check_delays(c::AbstractSparseSynapse) = nothing
@inline _check_delays(c::SpikingSynapse) = _check_rules_with_delays(c.param, c.LTPParam, c.STPParam)

@noinline _refuse_emission_rule(rule) = throw(ArgumentError(
    "the rule $(nameof(typeof(rule))) cannot be used on a synapse with transmission delays: SNNModels.sees_arrivals is false for it, so it may read the " *
    "presynaptic spikes when they are emitted and not when they arrive. Read them with SNNModels.arriving_spikes(c) or SNNModels.arriving_flags(c), then " *
    "define SNNModels.sees_arrivals(::$(nameof(typeof(rule)))) = true"))

@noinline _refuse_pair_delays(rule) = throw(ArgumentError(
    "the rule $(nameof(typeof(rule))) needs one transmission delay common to all synapses (e.g. delay_dist = Dirac(1ms)): a different delay per synapse is not " *
    "supported" * (rule isa vSTDPParameter ? "; its clock-driven form vSTDPDenseParameter accepts it" : "")))
