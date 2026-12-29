#=
Layouts of the synaptic models of a population: parameters and state of its receptors.

Inputs    the parameters (`AbstractSynapseParameter`) or the state (`AbstractSynapseVariable`) of a synaptic model of the library.
Outputs   methods of `partition_layout`.
=#

# ---- parameters -----------------------------------------------------------------------------------------------------------------

partition_layout(x::Union{DoubleExpSynapse,DoubleExpCurrentSynapse,SingleExpSynapse,CurrentSynapse,DeltaSynapse,Confavreux2025Synapse}) =
    PartitionLayout(; roles = _all_fields(x, PerNeuron()))

# tables of receptors, never per neuron
partition_layout(x::Union{ReceptorSynapse,MultiReceptorSynapse}) = PartitionLayout(; roles = _all_fields(x, Shared()))

# A vector has one entry per receptor, a matrix one row per neuron.
_receptor_role(x) = x isa AbstractMatrix ? PerNeuron() : Shared()
partition_layout(x::AlphaCurrentSynapse) =
    PartitionLayout(; roles = _roles(_receptor_role(x.τ) => (:τ,), Shared() => (:names, :polarity)))
partition_layout(x::DoubleAlphaCurrentSynapse) =
    PartitionLayout(; roles = _roles(_receptor_role(x.τ) => (:τ,), _receptor_role(x.amp) => (:amp,), Shared() => (:names, :polarity)))

# ---- state ----------------------------------------------------------------------------------------------------------------------

partition_layout(x::Union{DoubleExpSynapseVars,DoubleExpCurrentSynapseVars,SingleExpSynapseVars,CurrentSynapseVars,DeltaSynapseVars,
                          Confavreux2025SynapseVars,ReceptorSynapseVars}) =
    PartitionLayout(; roles = merge(_all_fields(x, PerNeuron()), (; N = NeuronCount())))

# `I_exc` and `I_inh` are empty while they are not recorded
partition_layout(::AlphaCurrentSynapseVars) = PartitionLayout(; roles = _roles(
    NeuronCount() => (:N,), PerNeuron() => (:x, :I, :I_mean, :I_exc, :I_inh), Constant() => (:coefs,)))
