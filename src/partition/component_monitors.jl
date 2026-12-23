#=
Monitors of connections and stimuli in partitions.

Purpose   the variables of the synapses (weights, efficacies, delays), of their plasticity rules (traces), of the rules that act on a population
          (normalisation, scaling) and of the stimuli (the input that they write) are recorded in the original components, with the samples, the sampling
          steps and the order of the rows of the serial run.
Inputs    the monitors of an original connection or stimulus (`monitor!`), its layout, and the neurons and synapses of the partitions (`SampleOwners`).
Outputs   `_connection_monitors`, `_stimulus_monitors` (`MonitoredVariable`s, see `monitors.jl`), `_connection_owners`, `_stimulus_owners`, and the methods that
          record a rate connection that learns (`LocalRateSynapse`).

The records of a slice are written by the recorder of the serial loop, at the place of the step where it records: a connection after its `forward!` and
`plasticity!`, a stimulus after `stimulate!`. What differs from a population is only which rows a partition writes:
- a value per postsynaptic neuron (`PerNeuron`): the rows of its neurons;
- a value per synapse (`PerSynapse`, `PerSynapseOrCommon`): the rows of its synapses, at their places in the storage of the whole synapse, which are not
  contiguous in general;
- a value per presynaptic neuron, or a vector of the whole presynaptic population (`fireJ`, `rJ`): every partition holds it whole, the first one records it;
- the target vector of the synapse or stimulus (`g`, `ge`, `gi`, `I`, `v_post`, `fireI`, `rI`) is that of the slice of the population: the rows of its neurons.
The structure of a synapse (`I`, `J`, `colptr`, `rowptr`, `index`) holds numbers of the slice, not of the whole synapse, and is refused.
=#

# ---- connections ----------------------------------------------------------------------------------------------------------------

# Fields that the constructor of a connection makes as references to a vector of a population, with the rows that a partition writes of it. `fireJ` and `rJ`
# are the whole vector of the presynaptic population in every partition.
const _REFERENCES_TO_POPULATIONS = (g = PerNeuron(), v_post = PerNeuron(), fireI = PerNeuron(), fireJ = Shared(), rI = PerNeuron(), rJ = Shared())

"""
    _connection_role(c, key, layout)

Role of the variable `key` of the connection `c` in its layout; the references to the vectors of the populations, which the layout leaves to the constructor,
have the role of the vector.
"""
function _connection_role(c::AbstractConnection, key::Symbol, layout::PartitionLayout)
    # the weights of a rate connection that learns are the whole of them, written by the partitions together (`LocalRateSynapse`)
    c isa RateSynapse && key === :W && return Shared()
    variable = get(c.records[:meta][:var_map], key, nothing)
    if variable !== nothing                                  # a variable of a rule: `LTPVars_tpre`
        struct_field, name = variable
        role = layout.roles[struct_field]
        inner = role isa Constant ? role.layout : role
        return inner isa PartitionLayout ? get(inner.roles, name, Rebuilt()) : inner
    end
    role = get(layout.roles, key, Rebuilt())
    role isa Rebuilt || return role
    reference = get(_REFERENCES_TO_POPULATIONS, key, role)
    # a multi-receptor synapse adds to a matrix with a column per neuron (receptors x neurons)
    return reference isa PerNeuron && ndims(getfield(c, key)) == 2 ? PerNeuronColumn() : reference
end

"""
    _connection_owners(c, index, pops, slices, conns) -> SampleOwners

Neurons and synapses of the partitions for the samples of the connection `c`: the neurons of its postsynaptic population, and the entries of its storage that
end on them.
"""
function _connection_owners(c::AbstractConnection, index, pops, slices, conns)
    post = index[c.targets[:post]]
    moving = any(t -> t isa Turnover && t.synapse === c, conns)
    hasfield(typeof(c), :W) && hasfield(typeof(c), :I) || return SampleOwners(pops[post].N, slices[post])
    return SampleOwners(Int(pops[post].N), slices[post], length(c.W), _synapse_rows(c.I, slices[post]), moving)
end

# Positions, in the storage of the whole synapse, of the synapses that end on the neurons of each partition.
_synapse_rows(I, neurons) = RowList[RowList(findall(i -> i in r, I)) for r in neurons]

"""
    _connection_monitors(c, layout, owners) -> Vector{MonitoredVariable}

Recorded variables of the connection `c`. An `ArgumentError` names a monitor that cannot be split.
"""
function _connection_monitors(c::AbstractConnection, layout::PartitionLayout, owners::SampleOwners)
    :fire in get(c.records, :data, ()) && _refuse_monitor(c, :fire, "the spikes of a connection are those of its presynaptic population")
    return _monitored_variables(c, key -> _connection_role(c, key, layout), owners)
end

# ---- stimuli --------------------------------------------------------------------------------------------------------------------

# The variables of a stimulus that its form in a partition holds as the serial stimulus does: the vectors that it writes, and the layers' weights.
_stimulus_variables(::PoissonStimulus) = (; g = PerNeuron())
_stimulus_variables(::CurrentStimulus) = (; I = PerNeuron())
_stimulus_variables(::BalancedStimulus) = (; ge = PerNeuron(), gi = PerNeuron())
_stimulus_variables(::PoissonStimulusLayer) = (; g = PerNeuron(), W = PerSynapse())
_stimulus_variables(::SpikeTimeStimulus) = (; g = PerNeuron(), W = PerSynapse(), next_spike = Shared())
_stimulus_variables(::AbstractStimulus) = (;)

function _stimulus_role(s::AbstractStimulus, key::Symbol)
    variables = _stimulus_variables(s)
    haskey(variables, key) && return variables[key]
    names = isempty(keys(variables)) ? "none" : join(string.(keys(variables)), ", ")
    _refuse_monitor(s, key, "in a partition the stimulus holds only the variables that it writes or that all partitions have in common ($names); the " *
                            "others are the state of the draws of the serial stimulus")
end

function _stimulus_owners(s::AbstractStimulus, index, pops, slices)
    post = index[s.targets[:post]]
    hasfield(typeof(s), :W) || return SampleOwners(pops[post].N, slices[post])
    return SampleOwners(Int(pops[post].N), slices[post], length(s.W), _synapse_rows(s.I, slices[post]), false)
end

"""
    _stimulus_monitors(s, owners) -> Vector{MonitoredVariable}

Recorded variables of the stimulus `s`.
"""
function _stimulus_monitors(s::AbstractStimulus, owners::SampleOwners)
    :fire in get(s.records, :data, ()) && _refuse_monitor(s, :fire, "the spikes of a stimulus are not recorded in partitions")
    for key in keys(get(get(s.records, :meta, Dict()), :var_map, Dict()))
        _refuse_monitor(s, key, "it is a variable of a struct of the stimulus")
    end
    return _monitored_variables(s, key -> _stimulus_role(s, key), owners)
end
