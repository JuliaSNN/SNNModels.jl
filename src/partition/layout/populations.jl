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
_refusal(::HetRec) = "is not supported: its somas read the dendrites of other neurons, whose potentials the same " *
                      "`integrate!` has just updated. The partitions exchange values before and after the update of a population, not inside it"

# ---- groups of fields -----------------------------------------------------------------------------------------------------------

# Roles of a population of the library: the fields that all of them have, and those in `groups`.
_population(groups...; sends, draws) = PartitionLayout(; sends, draws, roles = _roles(
    Rebuilt() => (:id, :records), Shared() => (:name,), NeuronCount() => (:N,), Constant() => (:param,), groups...))

# Integrate-and-fire and conductance-based neurons: they draw no random number, and their spike list is derived from `fire`.
_library_population(groups...) =
    _population(Rebuilt() => (:spikes,), PerNeuron() => (:fire,), groups...; sends = SendsSpikes(), draws = NoDraws())

# ---- point neurons --------------------------------------------------------------------------------------------------------------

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

# ---- rate units ----------------------------------------------------------------------------------------------------------------
# They have no spikes. A connection from them would read `r` of the whole population in every step.

partition_layout(::Union{Rate,SigmoidRate,WilsonCowan}) =
    _population(PerNeuron() => (:x, :r, :g, :I); sends = SendsValues(:r), draws = NoDraws())

# ---- relay ---------------------------------------------------------------------------------------------------------------------
# `spikes`, `inbox` and the counters of the writers belong to the sparse update (`Identity`). The synapses and stimuli of the slice count
# themselves when they are built; the first step is dense (`_rebuilt_state`).

partition_layout(::Identity) = _population(
    Rebuilt() => (:spikes, :inbox, :nwriters, :ndrivers, :tracked), PerNeuron() => (:g, :spikecount, :h, :fire);
    sends = SendsSpikes(), draws = NoDraws())

# ---- random spike sources -----------------------------------------------------------------------------------------------------
# The uniform numbers of a step (`randcache`, `randcache_β`) are drawn again before they are used.

_spike_source(groups...; draws) = _population(FedSpikes() => (:spikes,), PerNeuron() => (:fire,), groups...; sends = SendsSpikes(), draws)

# A parameter type of a user has an update of its own, whose draws are not known here: it must declare them.
partition_layout(p::PoissonPopulation) = _spike_source(Scratch() => (:randcache,);
    draws = p.param isa Union{PoissonHomoParameter,PoissonHetParameter} ? PrivateDraws() : nothing)
partition_layout(::InhomogeneousPoisson) =
    _spike_source(Rebuilt() => (:targets,), Scratch() => (:randcache_β,), PerNeuron() => (:r, :noise, :pspike); draws = PrivateDraws())

# One rate, moved by one noise, is common to all the neurons, and each fires with the probability `rate / N` of the whole population.
partition_layout(::VariablePoisson) =
    _spike_source(Scratch() => (:randcache,), Shared() => (:noise, :r, :Erate); draws = CommonDraws())

# ---- parameters -----------------------------------------------------------------------------------------------------------------

partition_layout(x::Union{IFParameter,AdExParameter,ExtendedIFParameter,HHParameter,IZParameter,MorrisLecarParameter,PostSpike}) =
    PartitionLayout(; roles = _all_fields(x, PerNeuron()))

# a rate per neuron, or one rate; the rate units and the relay have parameters without fields
partition_layout(::PoissonHetParameter) = PartitionLayout(; roles = (; rate = PerNeuron()))
partition_layout(x::Union{PoissonHomoParameter,VariablePoissonParameter,InhomogeneousPoissonParam,SigmoidRateParameter}) =
    PartitionLayout(; roles = _all_fields(x, Shared()))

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
