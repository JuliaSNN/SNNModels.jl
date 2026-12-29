#=
Layouts of the connections of the library, of their delays and of the state of their plasticity rules. "Neuron" is the postsynaptic neuron: a
partition owns the synapses that end on its neurons.

Inputs    a connection, a parameter of it, or the state of a rule.
Outputs   methods of `partition_layout`.
=#

# ---- synapses ------------------------------------------------------------------------------------------------------------------
# The structure (`colptr`, `I` and what derives from it) and the references to the populations are made by the constructor of the slice.

partition_layout(::SpikingSynapse) = PartitionLayout(; roles = _roles(
    Rebuilt() => (:id, :rowptr, :colptr, :I, :J, :index, :fireI, :fireJ, :v_post, :g, :targets, :records, :pre_spikes, :post_spikes, :chunkptr),
    Shared() => (:name,), PerSynapse() => (:W, :ρ), Nested() => (:param, :LTPVars, :STPVars), Constant() => (:LTPParam, :STPParam)))

partition_layout(::SpikingSynapseParameter) = PartitionLayout()

# The rings of the spikes in flight and of their efficacies turn in the same way in all partitions; the additions in flight belong to the neurons. `flags` is
# overwritten in every step, the queues `events` are made again from the rings.
partition_layout(::SpikingSynapseDelayParameter) = PartitionLayout(; roles = _roles(
    PerSynapseOrCommon() => (:delaytime, :delaysteps), PerNeuron() => (:buffer,),
    Shared() => (:dt, :pos, :spike_ring, :drain, :stored, :efficacy_ring, :weights_change, :pair_traces, :idle, :removed_delays, :removed_steps),
    Scratch() => (:flags,), Rebuilt() => (:events,)))

# Multi-receptor synapse. The sums `acc` are zero between two steps; one common delay keeps lists of presynaptic neurons, several ones lists of synapses.
partition_layout(::SpikingSynapseReceptorParameter) = PartitionLayout(; roles = _roles(
    PerSynapse() => (:receptor, :delaytime, :dsteps), PerSynapseQueues() => (:pending,), PerNeuronColumn() => (:acc,),
    Shared() => (:nrec, :dt, :dconst, :nslots, :spike_ring, :pos), Rebuilt() => (:groups,)))

# ---- connections of rate units -------------------------------------------------------------------------------------------------
# As for the synapses, the structure and the references to the populations are made for the slice (`slicing_rates.jl`).

partition_layout(::SpikeRateSynapse) = PartitionLayout(; roles = _roles(
    Rebuilt() => (:id, :colptr, :I, :rI, :fireJ, :g, :targets, :records), Shared() => (:name,), PerSynapse() => (:W,), Constant() => (:param,)))

partition_layout(::RateSynapse) = PartitionLayout(; roles = _roles(
    Rebuilt() => (:id, :colptr, :I, :rI, :rJ, :g, :targets, :records), Shared() => (:name,), PerSynapse() => (:W,), Constant() => (:param,)))
partition_layout(::RateSpikeSynapse) = PartitionLayout(; roles = _roles(
    Rebuilt() => (:id, :colptr, :I, :rJ, :g, :targets, :records), Shared() => (:name,), PerSynapse() => (:W,), Constant() => (:param,)))

partition_layout(::RateSpikeSynapseParameter) = PartitionLayout()
partition_layout(x::RateSynapseParameter) = PartitionLayout(; roles = _all_fields(x, Shared()))

partition_layout(x::EmptySynapse) = PartitionLayout(; roles = _all_fields(x, Rebuilt()))

# ---- parameters of the rules ---------------------------------------------------------------------------------------------------

partition_layout(x::Union{NoLTP,NoSTP,LTP,STP,STDPGerstner,STDPConfavreux2025,STDPMexicanHat,STDPTriplet,STDPWeightDependent,STDPSymmetric,
                          STDPAntiSymmetric,iSTDPRate,iSTDPPotential,vSTDPParameter,vSTDPDenseParameter,MarkramSTPParameterTimestep,
                          MarkramSTPParameterEvent}) =
    PartitionLayout(; roles = _all_fields(x, Shared()))
partition_layout(x::MarkramSTPParameterHet) = PartitionLayout(; roles = _all_fields(x, PerPre()))

# ---- state of the rules --------------------------------------------------------------------------------------------------------

# State with the vectors `post` (one entry per neuron) and `pre` (one per presynaptic neuron); the other fields are common.
_rule_state_layout(vars; post = (), pre = (), others...) = PartitionLayout(; roles = merge(
    _all_fields(vars, Shared()), _roles(NeuronCount() => (:Npost,), PerNeuron() => post, PerPre() => pre), values(others)))

partition_layout(x::NoVariables) = PartitionLayout(; roles = _all_fields(x, Shared()))
partition_layout(x::STDPVariables) = _rule_state_layout(x; post = (:tpost, :last_post), pre = (:tpre, :last_pre))
partition_layout(x::STDPTripletVariables) = _rule_state_layout(x; post = (:o1, :o2, :last_post), pre = (:r1, :r2, :last_pre))
partition_layout(x::STDPStructuredVariables) = _rule_state_layout(x; post = (:to_x, :to_y), pre = (:tr_x, :tr_y))
partition_layout(x::iSTDPVariables) = _rule_state_layout(x; post = (:tpost, :last_spike), pre = (:tpre,))
partition_layout(x::MarkramSTPVariables) = _rule_state_layout(x; pre = (:u, :x, :_ρ, :last_spike))

# `snap` and `vbuf` are empty until the first use
partition_layout(x::vSTDPVariables) =
    _rule_state_layout(x; post = (:u, :v, :K), pre = (:x,), snap = PerSynapse(), vbuf = PerNeuronSlots(), Wcur = Scratch())
partition_layout(x::vSTDPDenseVariables) = _rule_state_layout(x; post = (:u, :v), pre = (:x,), vbuf = PerNeuronSlots())

# ---- normalisation, scaling, turnover -----------------------------------------------------------------------------------------
# The synapses on which these rules act are the slices of the partition: `synapses` and `targets` are given when the slice is built.

partition_layout(::SynapseNormalization) = PartitionLayout(; roles = _roles(
    Rebuilt() => (:id, :records, :synapses, :targets), Shared() => (:name, :t), Constant() => (:param,), PerNeuron() => (:W0, :W1, :μ)))
partition_layout(x::Union{MultiplicativeNorm,AdditiveNorm}) = PartitionLayout(; roles = _all_fields(x, Shared()))

partition_layout(::AggregateScaling) = PartitionLayout(; roles = _roles(
    Rebuilt() => (:id, :records, :synapses, :targets, :fire), NeuronCount() => (:N,), Constant() => (:param,), PerNeuron() => (:Wt, :WT, :WTmin, :y, :μ)))
partition_layout(x::AggregateScalingParameter) = PartitionLayout(; roles = merge(_all_fields(x, Shared()), (; Y = PerNeuron())))

# A turnover event acts on the whole synapse, with the stream of the model: `turnover.jl`.
partition_layout(x::Turnover) = PartitionLayout(; roles = _all_fields(x, Rebuilt()), sends = SendsReduction(), draws = CommonDraws())
