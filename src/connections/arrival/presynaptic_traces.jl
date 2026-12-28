#=
Presynaptic traces as the rules read them.

Purpose   One accessor for all rules: a rule asks for the trace of the presynaptic neuron `j` as the synapse `s` sees it in this step, and does not know how
          it is stored.

Storage   Without delay, or with one delay common to all pairs, all synapses of a neuron see its spikes in the same step: one trace per presynaptic neuron. With
          one delay per pair each synapse sees them in its own step: one trace per synapse, in the order of `W`, increased when a spike arrives there. In
          both cases the value is the stored number times a factor common to all (see "Lazy traces" in `sparse_plasticity/STDP_kernels.jl`).

Inputs    the stored traces, and the arrivals of the step (a list of neurons, or `ArrivalEvents`).
Outputs   `trace_storage(arrivals)` and `seen_trace(storage, x, scale, j, s)`: the value; `_ensure_pair_traces!`: the change to one trace per synapse.
=#

struct OneTracePerNeuron end
struct OneTracePerSynapse end

"""
    trace_storage(arrivals)

How the presynaptic traces are stored in a step with these arrivals: `OneTracePerNeuron()` or `OneTracePerSynapse()`. To be passed to [`seen_trace`](@ref).
"""
@inline trace_storage(arrivals) = OneTracePerNeuron()
@inline trace_storage(arrivals::ArrivalEvents) = OneTracePerSynapse()

# `storage`, `x` and `scale` are separate arguments, not one object: the closures of the rules capture them side by side, without the padding of a nested struct,
# and so does the block of arguments that every threaded pass allocates. `storage` has no size.
"""
    seen_trace(storage, x, scale, j, s)

Value of the presynaptic trace of neuron `j` seen by the synapse `s` in this step: `x[j] * scale`, or `x[s] * scale` if there is one trace per synapse.
"""
@inline seen_trace(::OneTracePerNeuron, x, scale, j, s) = x[j] * scale
@inline seen_trace(::OneTracePerSynapse, x, scale, j, s) = x[s] * scale

# ---- storage ------------------------------------------------------------------------------------------------------------------------------

# names of the presynaptic traces in the state of a rule
_presynaptic_traces(vars) = ()
# whether the rule reads this trace: with one trace per synapse, one that is not read is not stored
_uses_trace(rule, name::Symbol) = true

"""
    _ensure_pair_traces!(c)

Give the long-term rule of `c` one presynaptic trace per synapse if `c` has one delay per pair. A synapse gets the trace of its neuron: the spikes seen until now have
been seen by all synapses. A no-op once done, and for all other synapses.
"""
_ensure_pair_traces!(c) = nothing
@inline _ensure_pair_traces!(c::SpikingSynapse) = _ensure_pair_traces!(c, c.param)
_ensure_pair_traces!(c, ::AbstractSpikingSynapseParameter) = nothing
@inline function _ensure_pair_traces!(c, param::SpikingSynapseDelayParameter)
    param.pair_traces == _has_pair_delays(param) && (!param.pair_traces || _have_one_entry_per_synapse(c)) && return nothing
    return _change_trace_storage!(c, param)
end

# Before a rewiring, which moves the traces with their synapses: the rule must have those that it reads. Refused here, and not by the next step, because the arrays of
# the synapse would then have been changed.
_check_traces_can_move(c) = nothing
_check_traces_can_move(c::SpikingSynapse) = (_has_pair_traces(c.param) && _ensure_pair_traces!(c); nothing)

# The mark `pair_traces` is in the delay parameter, the traces are in the state of the rule: either, and the rule itself, may have been replaced by the user.
@inline _have_one_entry_per_synapse(c) = _have_length(c.LTPVars, c.LTPParam, length(c.W), _presynaptic_traces(c.LTPVars)...)
@inline _have_length(vars, rule, n) = true
@inline _have_length(vars, rule, n, name, others...) =
    (length(getfield(vars, name)) == n || !_uses_trace(rule, name)) && _have_length(vars, rule, n, others...)

@noinline function _change_trace_storage!(c, param)
    names = _presynaptic_traces(c.LTPVars)
    pair = _has_pair_delays(param)
    pair || isempty(names) || throw(ArgumentError(
        "synapse $(c.name): its plasticity rule has one presynaptic trace per synapse, for the different delays that it had; it cannot continue with one common " *
        "delay. Install the rule again with `with_plasticity`"))
    for name in names
        x = getfield(c.LTPVars, name)
        _check_trace_storage(c, name, length(x))
        per_neuron = copy(x)
        resize!(x, _uses_trace(c.LTPParam, name) ? length(c.W) : 0)
        isempty(x) && continue
        for j in 1:(length(c.colptr)-1), s in c.colptr[j]:(c.colptr[j+1]-1)
            x[s] = per_neuron[j]
        end
    end
    param.pair_traces = pair
    return nothing
end

# A trace that can be given to the synapses: one entry per presynaptic neuron, and no monitor of this size.
function _check_trace_storage(c, name, n)
    n == length(c.colptr) - 1 || throw(ArgumentError(
        "synapse $(c.name): the trace $name of its plasticity rule has $n entries, neither one per presynaptic neuron nor one per synapse. If the rule was " *
        "assigned to the field `LTPParam`, use `update_plasticity!`, or `with_plasticity` for another type of rule: they make the state that it needs"))
    Symbol(:LTPVars_, name) in get(c.records, :data, ()) && n != length(c.W) && throw(ArgumentError(
        "synapse $(c.name): the trace $name is monitored, with one value per presynaptic neuron, and now needs one per synapse, for the different delays that the " *
        "synapse was given. Remove its monitor with `clear_monitor!` and call `monitor!` again, or set the delays before `monitor!`"))
    return nothing
end

# the presynaptic traces of `c` stored per synapse, which move with the synapses when these are reordered; empty otherwise
_traces_per_synapse(c) = ()
_traces_per_synapse(c::SpikingSynapse) = _has_pair_traces(c.param) ? map(name -> getfield(c.LTPVars, name), _presynaptic_traces(c.LTPVars)) : ()
# those that the rule reads: they are resized with the synapses, the others are not stored
_used_traces_per_synapse(c) = _traces_per_synapse(c)
_used_traces_per_synapse(c::SpikingSynapse) = _has_pair_traces(c.param) ?
    [getfield(c.LTPVars, name) for name in _presynaptic_traces(c.LTPVars) if _uses_trace(c.LTPParam, name)] : ()
# of a connection, or of its delay parameter
_has_pair_traces(x) = false
_has_pair_traces(c::SpikingSynapse) = _has_pair_traces(c.param)
_has_pair_traces(param::SpikingSynapseDelayParameter) = param.pair_traces
