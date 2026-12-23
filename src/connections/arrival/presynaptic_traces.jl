#=
Presynaptic traces as the rules read them.

Purpose   One accessor for all rules: a rule asks for the trace of the presynaptic neuron `j` as the synapse `s` sees it in this step, and does not know how
          it is stored.

Inputs    the stored trace of every presynaptic neuron and the factor common to them (see "Lazy traces" in `sparse_plasticity/STDP_kernels.jl`).
Outputs   `trace_reader(x, scale)`: a function `(j, s) -> value`.
=#

"""
    CommonTrace(x, scale)

Reader of a trace that is the same for all synapses of a presynaptic neuron: `x[j] * scale`, whatever the synapse. This is the case without transmission
delay and with one delay common to all synapses, where the rules advance the trace with the arriving spikes.
"""
struct CommonTrace{VT<:AbstractVector,T}
    x::VT
    scale::T
end

@inline (trace::CommonTrace)(j, s) = trace.x[j] * trace.scale

trace_reader(x::AbstractVector, scale) = CommonTrace(x, scale)
