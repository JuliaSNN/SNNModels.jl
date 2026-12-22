#=
Layouts of the populations of the library and of their parameters.

Inputs    a population, or a parameter or coefficient struct that it holds.
Outputs   methods of `partition_layout`; `_refusal`: why a population type of the library cannot be split.

A number is common to all neurons also in a field that is `PerNeuron`: the parameters that may be numbers or arrays with one value per neuron need
one declaration.
=#

# ---- populations that are not supported -----------------------------------------------------------------------------------------

# Reason, or `nothing` for a population that is described by its layout.
_refusal(::AbstractPopulation) = nothing
_refusal(::Union{Rate,SigmoidRate,WilsonCowan,Identity,PoissonPopulation,VariablePoisson,InhomogeneousPoisson}) =
    "is not supported by the partition runner"
_refusal(::HetRec) = "is not supported: its somas read the dendrites of other neurons and its spikes are drawn at random"

# ---- point neurons --------------------------------------------------------------------------------------------------------------

# Roles of a population of the library, which draws no random number: the fields that all of them have, and those in `groups`.
_library_population(groups...) = PartitionLayout(; draws = NoDraws(), sends = SendsSpikes(), roles = _roles(
    Rebuilt() => (:id, :spikes, :records), Shared() => (:name,), NeuronCount() => (:N,), Constant() => (:param,), PerNeuron() => (:fire,), groups...))

# synaptic model of a point neuron; the input buffers are vectors, or rows of a matrix with one column per neuron
const _POINT_SYNAPSES = (Constant() => (:synapse,), Nested() => (:synvars,), PerNeuronColumn() => (:receptors,))

partition_layout(::IF) =
    _library_population(Constant() => (:spike,), PerNeuron() => (:v, :w, :tabs, :I, :syn_curr), _POINT_SYNAPSES...)
partition_layout(::AdEx) =
    _library_population(Constant() => (:spike,), PerNeuron() => (:v, :w, :θ, :tabs, :I, :syn_curr), _POINT_SYNAPSES...)
partition_layout(::ExtendedIF) =
    _library_population(PerNeuron() => (:v, :g_Exc, :g_PV, :g_SST, :tabs, :w, :I, :Δv, :Δv_temp))
partition_layout(::GLIF) =
    _library_population(Constant() => (:coefs,), PerNeuron() => (:v, :θs, :θv, :θ, :asc, :asc_sum, :tabs, :I, :syn_curr), _POINT_SYNAPSES...)
partition_layout(::HH) = _library_population(PerNeuron() => (:v, :m, :n, :h, :ge, :gi, :I))
partition_layout(::IZ) = _library_population(PerNeuron() => (:v, :u, :I, :ge, :gi))
partition_layout(::MorrisLecar) = _library_population(PerNeuron() => (:v, :w, :ge, :gi, :I))

# ---- multicompartment populations ----------------------------------------------------------------------------------------------
# `Δv`, `Δv_temp`, `is`, `v_pred` are work arrays with one row per neuron.

const _SOMA_AND_WORK = (
    Constant() => (:adex, :soma_syn, :dend_syn, :spike),
    Shared() => (:Vspike,),
    PerNeuron() => (:v_s, :w_s, :tabs, :θ, :Δv, :Δv_temp, :is, :v_pred),
    Nested() => (:synvars_s,),
    PerNeuronColumn() => (:receptors_s,),
)

partition_layout(::Tripod) = _library_population(_SOMA_AND_WORK...,
    Shared() => (:scheme,), Scratch() => (:ic,), Constant() => (:d1, :d2), PerNeuron() => (:v_d1, :v_d2, :I, :I_d),
    Nested() => (:synvars_d1, :synvars_d2), PerNeuronColumn() => (:receptors_d1, :receptors_d2))

partition_layout(::BallAndStick) = _library_population(_SOMA_AND_WORK...,
    Scratch() => (:ic,), Constant() => (:d,), PerNeuron() => (:v_d, :Is, :Id), Nested() => (:synvars_d,), PerNeuronColumn() => (:receptors_d,))

partition_layout(::Multipod{D}) where {D} = _library_population(_SOMA_AND_WORK...,
    Shared() => (:scheme,), PerNeuron() => (:I, :I_d), Constant() => _dend_fieldnames(:d, D), PerNeuron() => _dend_fieldnames(:v_d, D),
    Nested() => _dend_fieldnames(:synvars_d, D), PerNeuronColumn() => _dend_fieldnames(:receptors_d, D))

# ---- parameters -----------------------------------------------------------------------------------------------------------------

partition_layout(x::Union{IFParameter,AdExParameter,ExtendedIFParameter,HHParameter,IZParameter,MorrisLecarParameter,PostSpike}) =
    PartitionLayout(; roles = _all_fields(x, PerNeuron()))

# one entry per dendrite, never per neuron
partition_layout(x::DendNeuronParameter) = PartitionLayout(; roles = _all_fields(x, Shared()))

# cable constants of one dendrite of every neuron
partition_layout(::Dendrite) = PartitionLayout(; roles = _roles(NeuronCount() => (:N,), PerNeuron() => (:El, :l, :d, :C, :gax, :gm)))

# The parameters of the after-spike currents have one entry per current as vectors, and one row per neuron as matrices.
function partition_layout(x::GLIFParameter)
    currents = (; (f => (getfield(x, f) isa AbstractMatrix ? PerNeuron() : Shared()) for f in _GLIF_ASC_FIELDS)...)
    return PartitionLayout(; roles = merge(_all_fields(x, PerNeuron()), currents))
end

# ---- step coefficients of the parameters ---------------------------------------------------------------------------------------
# Stored per neuron (`index === nothing`), or per row of the parameter tables, with the row map of the parameters.

_coefficient_role(x) = x.index === nothing ? PerNeuron() : Shared()

partition_layout(::Union{ConstCoefs,AlphaConstCoefs}) = PartitionLayout()
partition_layout(x::StoredCoefs) =
    PartitionLayout(; roles = _roles(_coefficient_role(x) => (:scalar, :asc), PerNeuron() => (:index,), Shared() => (:dt,)))
partition_layout(x::AlphaStoredCoefs) =
    PartitionLayout(; roles = _roles(_coefficient_role(x) => (:coef,), PerNeuron() => (:index,), Shared() => (:dt,)))
