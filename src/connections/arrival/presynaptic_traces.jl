#=
Presynaptic traces as the rules read them.

Purpose   One accessor for all rules: a rule asks for the trace of the presynaptic neuron `j` as the synapse `s` sees it in this step, and does not know how
          it is stored.

Inputs    the stored trace of every presynaptic neuron and the factor common to them (see "Lazy traces" in `sparse_plasticity/STDP_kernels.jl`).
Outputs   `seen_trace(x, scale, j, s)`: the value.
=#

# `x` and `scale` are separate arguments, not one object: the closures of the rules capture them side by side, without the padding of a nested struct, and
# so does the block of arguments that every threaded pass allocates.
"""
    seen_trace(x, scale, j, s)

Value of the presynaptic trace of neuron `j` seen by the synapse `s` in this step: `x[j] * scale`, whatever the synapse. This is the case without transmission
delay and with one delay common to all synapses, where the rules advance the trace with the arriving spikes.
"""
@inline seen_trace(x::AbstractVector, scale, j, s) = x[j] * scale
