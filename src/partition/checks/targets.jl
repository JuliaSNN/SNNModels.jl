#=
References that wire a network: the vectors of the populations that a synapse, a stimulus or a rule reads and writes.

Purpose   the slice of a connection or stimulus is wired by its constructor, from the identifiers and the name of the target in `targets`. The original
          object holds the vectors themselves, which may have been replaced since (`c.g = other`). A partition would then use another vector than the
          serial simulation: the difference is refused.
Inputs    the original components, and those of one partition: a reference is right if it is at the same place in the original population as in the slice.
Outputs   `_check_wiring`, which throws an `ArgumentError` naming the component and the field.
=#

"""
    _check_wiring(network, part)

Compare the references of the original connections and stimuli of `network` with those of their slices in the partition `part`.
"""
function _check_wiring(network, part)
    (; pops, conns, stims, slices, index) = network
    _check_sent_targets(network)
    neurons_of(x) = (i = index[x.targets[:post]]; (pops[i], part.P[i], slices[i][part.id]))

    for (c, q) in zip(conns, part.C)
        c isa EmptySynapse || _check_connection_wiring(c, q, pops, index, neurons_of(c), conns)
    end
    for (s, q) in zip(stims, part.S)
        # the targets of a `CurrentStimulus` and of a `BalancedStimulus` are found by the vectors themselves
        hasfield(typeof(s), :g) && _check_target("stimulus $(_owner_name(s))", :g, s.g, q.g, pops, neurons_of(s))
    end
    return nothing
end

# ---- the vector that a population sends ----------------------------------------------------------------------------------------

# A population posts the sent vector (`SendsValues`) after its integration; the connections of the step run after it. What a connection adds into that vector
# would reach the readers of the next step in the serial loop and not in the partitions, which read the values posted.
function _check_sent_targets(network)
    (; pops, conns, layouts) = network
    for (p, layout) in zip(pops, layouts)
        layout.sends isa SendsValues || continue
        field = layout.sends.field
        sent = getfield(p, field)
        for c in conns
            hasfield(typeof(c), :g) && _same_memory(c.g, sent) && throw(ArgumentError(
                "partition: connection $(_owner_name(c)) adds into the field `$field` of the $(_describe(p)), the vector that the population sends to the " *
                "other partitions (`SendsValues(:$field)`): the connections run after the values of the step are posted, so that the readers would not " *
                "see what it adds, as they do in the serial loop. Connect it to another vector of the population"))
        end
    end
    return nothing
end

# ---- connections ---------------------------------------------------------------------------------------------------------------

function _check_connection_wiring(c::SpikingSynapse, q, pops, index, post, conns)
    what = "synapse $(c.name)"
    pre = pops[index[c.targets[:pre]]]
    if c.param isa SpikingSynapseReceptorParameter
        c.g === receptor_matrix(first(post)) || _refuse_target(what, :g, "the receptor matrix of the $(_describe(first(post)))")
    else
        _check_target(what, :g, c.g, q.g, pops, post)
    end
    _reads_potential(c) && _check_target(what, :v_post, c.v_post, q.v_post, pops, post)

    c.fireJ === pre.fire || _refuse_target(what, :fireJ, "`fire` of the $(_describe(pre))")
    c.fireI === first(post).fire || _refuse_target(what, :fireI, "`fire` of the $(_describe(first(post)))")
    # a list that a population fills must be that of the same population; any other one is derived from the flags
    follows(list, p) = !(list.fed || list.owned) || (hasfield(typeof(p), :spikes) && list === p.spikes)
    follows(c.pre_spikes, pre) || _refuse_target(what, :pre_spikes, "`spikes` of the $(_describe(pre))")
    follows(c.post_spikes, first(post)) || _refuse_target(what, :post_spikes, "`spikes` of the $(_describe(first(post)))")
    return nothing
end

function _check_connection_wiring(c::SpikeRateSynapse, q, pops, index, post, conns)
    what, pre = "connection $(c.name)", pops[index[c.targets[:pre]]]
    _check_target(what, :g, c.g, q.g, pops, post)
    c.fireJ === pre.fire || _refuse_target(what, :fireJ, "`fire` of the $(_describe(pre))")
    return nothing
end

# The values that a partition receives are those of the field that the population sends (`SendsValues`).
function _check_connection_wiring(c::RateReader, q, pops, index, post, conns)
    what, rows = "connection $(c.name)", _stored_rows(q)
    _check_target(what, :g, c.g, rows.g, pops, post)
    ends = c isa RateSynapse ? (:rJ => pops[index[c.targets[:pre]]], :rI => first(post)) : (:rJ => pops[index[c.targets[:pre]]],)
    for (field, p) in ends
        sent = partition_layout(p).sends.field
        getfield(c, field) === getfield(p, sent) || _refuse_target(what, field, "`$sent` of the $(_describe(p))")
    end
    return nothing
end

# Whether a rule of `c` reads the postsynaptic potential; a rule of a user may.
_reads_potential(c::SpikingSynapse) = _reads_potential(c.LTPParam) || _reads_potential(c.STPParam)
_reads_potential(rule) = true
_reads_potential(::Union{NoLTP,NoSTP,STDPGerstner,STDPConfavreux2025,STDPMexicanHat,STDPTriplet,STDPWeightDependent,STDPSymmetric,STDPAntiSymmetric,
                         iSTDPRate,MarkramSTPParameterTimestep,MarkramSTPParameterEvent,MarkramSTPParameterHet}) = false

# A rule that acts on synapses holds them, and its slice is given the synapses with their identifiers.
function _check_connection_wiring(c::AbstractConnection, q, pops, index, post, conns)
    what = "connection $(_owner_name(c))"
    synapses = c isa Turnover ? [c.synapse] : c.synapses
    ids = c.targets[:synapses]
    same = length(ids) == length(synapses) && all(zip(ids, synapses)) do (id, held)
        _is_same_synapse(c, held, conns[findfirst(x -> _is_transmitting(x) && x.id == id, conns)])
    end
    same || throw(ArgumentError("partition: $what acts on a synapse that is not that of the model with the same `id`, for example the one that " *
                                "`with_plasticity` has replaced: build it again with the synapses of the model"))
    c isa AggregateScaling && c.fire !== first(post).fire && _refuse_target(what, :fire, "`fire` of the $(_describe(first(post)))")
    return nothing
end

# `with_plasticity` returns another synapse with the same weights: it is as good, unless its weights are behind (`sync_weights!` is called on `held`).
_is_same_synapse(c, held, synapse) = held === synapse ||
    !(c isa Turnover) && held.W === synapse.W && held.I === synapse.I && !(:W in lazy_variables(synapse.LTPVars))

# ---- one reference -------------------------------------------------------------------------------------------------------------

# `x`: vector that the original component holds in its field `field`; `y`: that of its slice; `post`: population, its slice, and the neurons of the slice.
function _check_target(what, field::Symbol, x, y, pops, (whole, slice, neurons))
    place = _counterpart(slice, whole, y)
    if place === nothing
        # a vector that the constructor makes, e.g. the potential of an `Identity`: it must not be the state of a population, and hold the same values
        is_state = any(p -> _counterpart(p, p, x) !== nothing, pops)
        !is_state && length(x) == whole.N && isequal(view(x, neurons), y) && return nothing
    elseif place.value === x
        return nothing
    end
    _refuse_target(what, field, place === nothing ? "the vector" : "`$(place.name)` of the $(_describe(whole))")
end

"""
    _counterpart(part, whole, x) -> (; value, name) or nothing

Value of `whole` at the place where `part`, a struct of the same type, holds the object `x`, and the name of this place; `nothing` if `part` does not hold it.
"""
function _counterpart(part, whole, x, name = "")
    for f in _field_names(part)
        f in (:id, :records, :targets) && continue
        y, z = getfield(part, f), getfield(whole, f)
        place = isempty(name) ? String(f) : "$name.$f"
        y === x && return (; value = z, name = place)
        found = _has_layout(y) && _has_layout(z) ? _counterpart(y, z, x, place) : nothing
        found === nothing || return found
    end
    return nothing
end

_refuse_target(what, field::Symbol, expected) = throw(ArgumentError(
    "partition: $what: the field `$field` is not $expected, to which `targets` refers: it was replaced after the construction, or belongs to a copy of " *
    "the population. A partition would be wired to the named target: build the component again on the vector that it must use"))
