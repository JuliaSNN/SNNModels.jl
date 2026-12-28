#=
Declared layout of a component: what every field of a population, connection or parameter struct holds, seen from a partition.

Purpose   one description per type, read by everything that cuts a component into partitions and puts it together again (`dispatcher.jl`,
          the monitors, the checks). The update functions of the model are not described and do not change.
Inputs    a component or one of the structs it holds.
Outputs   the roles of a field, `PartitionLayout`, and `partition_layout`, the function that the author of a type extends.
=#

# ---- roles of a field -----------------------------------------------------------------------------------------------------------

"""
    FieldRole

What a field holds, seen from a partition that owns some of the neurons. For a connection, "neuron" means postsynaptic neuron. A field that
is a number or `nothing` is common to all neurons, also with a role per neuron; a role per neuron given to a `NamedTuple` holds for each of
its entries. The roles are:

| Role | The field holds | Partition | `gather!` |
|---|---|---|---|
| `PerNeuron()` | an array whose first dimension is the neurons | the rows of its neurons | rows put back |
| `PerNeuronColumn()` | an array whose last dimension is the neurons | the columns of its neurons | columns put back |
| `PerNeuronSlots()` | a vector of `k N` entries: `k` blocks with one entry per neuron | the entries of its neurons | put back |
| `PerPre()` | an array with one entry per presynaptic neuron | all of it | taken from one partition |
| `PerSynapse()` | a vector with one entry per stored synapse | the entries of its synapses | put back |
| `PerSynapseOrCommon()` | the same, or a single value for all the synapses | the same, or the value | put back |
| `PerSynapseQueues()` | lists of synapses in flight, by position in the storage | the entries of its synapses | put back |
| `Shared()` | a value common to all neurons, equal in all partitions at every step | its own copy | taken from one partition |
| `NeuronCount()` | the number of neurons | the number of its neurons | left as it is |
| `Scratch()` | a work array without a meaning between two steps | a new one | left as it is |
| `Rebuilt()` | an object that the constructor makes (identifiers, spike lists, records) | a new one | left as it is |
| `FedSpikes()` | a `SpikeIndex` that the update fills together with the flags `fire` | the spikes of its neurons | the spikes of all partitions |
| `Nested()` | a struct with a layout of its own | a struct cut by its layout | by its layout |
| `Constant()` | the same, for a struct that a run does not change (parameters, coefficients derived from them) | the same | left as it is |

The names are not exported: write `SNNModels.PerNeuron()`.
"""
abstract type FieldRole end

struct PerNeuron <: FieldRole end
struct PerNeuronColumn <: FieldRole end
struct PerNeuronSlots <: FieldRole end
struct PerPre <: FieldRole end
struct PerSynapse <: FieldRole end
struct PerSynapseOrCommon <: FieldRole end
struct PerSynapseQueues <: FieldRole end
struct Shared <: FieldRole end
struct NeuronCount <: FieldRole end
struct Scratch <: FieldRole end
struct Rebuilt <: FieldRole end
struct FedSpikes <: FieldRole end
struct Nested <: FieldRole end

# `layout`: that of the struct, set when the layout of the component is completed (`inference.jl`)
struct Constant{L} <: FieldRole
    layout::L
end
Constant() = Constant(nothing)

# ---- what crosses the partitions ------------------------------------------------------------------------------------------------

"""
    SendsSpikes()
    SendsValues(field)
    SendsReduction()

What the other partitions need from a component: the spikes of a population at every step, the values of its field `field` at every step, or
the state of all partitions put together, at events that are known in advance.

The field of `SendsValues` is updated in place by `integrate!` (a vector put in its place during a run is an error at its end), and no connection takes it
as its target: connections run after the values of the step are posted (a stimulus may, it runs before the integration).
"""
struct SendsSpikes end
struct SendsValues
    field::Symbol
end
struct SendsReduction end

# ---- random numbers -------------------------------------------------------------------------------------------------------------

"""
    NoDraws()
    PrivateDraws()
    CommonDraws()

Whose random numbers the update of a component draws: none, numbers that each belong to one neuron (postsynaptic neuron for a stimulus), or
numbers that reach the whole model. How the partitions share the draws of a stimulus is described in `streams.jl`, those of a population in
`random_populations.jl`.
"""
struct NoDraws end
struct PrivateDraws end
struct CommonDraws end

# ---- layout ---------------------------------------------------------------------------------------------------------------------

"""
    PartitionLayout(; roles = (;), sends = nothing, draws = nothing)

Layout of a type, returned by [`partition_layout`](@ref).

- `roles`: a `NamedTuple` field => role (see `SNNModels.FieldRole`), or a `PartitionLayout` for a field that holds a struct. A field that
  is not named is inferred, or refused if its content can be read in two ways.
- `sends`: `nothing`, `SNNModels.SendsSpikes()`, `SNNModels.SendsValues(field)` or `SNNModels.SendsReduction()`. A population with the fields
  `fire` and `spikes` sends its spikes without a declaration.
- `draws`: `SNNModels.NoDraws()`, `SNNModels.PrivateDraws()`, `SNNModels.CommonDraws()`, or `nothing` if it is not declared: the update is
  then taken to draw no random number, and this is checked at every step.

`inferred` holds the names of the fields whose role was not declared, in the layout that `partition` completes.
"""
struct PartitionLayout
    roles::NamedTuple
    sends::Union{Nothing,SendsSpikes,SendsValues,SendsReduction}
    draws::Union{Nothing,NoDraws,PrivateDraws,CommonDraws}
    inferred::Vector{Symbol}
end
PartitionLayout(; roles::NamedTuple = (;), sends = nothing, draws = nothing) = PartitionLayout(roles, sends, draws, Symbol[])

"""
    partition_layout(x) -> PartitionLayout

Layout of the type of `x` (a population, a connection, a parameter struct or any struct they hold) for [`partition`](@ref). Add a method for
a type of yours if `partition` refuses it, or to state what it cannot know. The default declares nothing: `partition` infers the layout.

# A population that needs no declaration
The fields of a population defined with `@snn_kw` are understood if their size alone tells what they hold. `partition` builds two small
populations with the same parameters and other numbers of neurons: an array whose first dimension follows `N` has one row per neuron, an array
whose size does not change is common to all neurons.

```julia
using SNNModels, Random
using SNNModels: @snn_kw, AbstractPopulation, AbstractPopulationParameter, SpikeIndex, owned_spike_index

@snn_kw struct LeakyParameter <: AbstractPopulationParameter
    τm::Float32 = 20.0f0
    threshold::Float32 = 15.0f0
end

@snn_kw mutable struct Leaky{VFT = Vector{Float32},VBT = Vector{Bool}} <: AbstractPopulation
    id::String = randstring(12)               # the components of a model refer to a population by its `id`: it must be unique
    name::String = "Leaky"
    param::LeakyParameter = LeakyParameter()
    N::Int32 = 100
    v::VFT = zeros(Float32, N)
    g::VFT = zeros(Float32, N)
    fire::VBT = zeros(Bool, N)
    spikes::SpikeIndex = owned_spike_index(N)
    records::Dict = Dict()
end
```

With methods of `SNNModels.integrate!` and `SNNModels.synaptic_target`, as for the serial simulation, `partition` accepts this population.

# A parameter with one value per neuron
A parameter array says nothing about its meaning: 100 gains can be those of 100 neurons, or a table that by chance has 100 entries.
`partition` refuses it (`ArgumentError` naming the type and the field) until the parameter type is declared:

```julia
@snn_kw struct GainParameter{VFT = Vector{Float32}} <: AbstractPopulationParameter
    τm::Float32 = 20.0f0
    gains::VFT                                # one per neuron
    table::VFT = zeros(Float32, 100)          # the same for all neurons
end

SNNModels.partition_layout(::GainParameter) =
    PartitionLayout(; roles = (; gains = SNNModels.PerNeuron(), table = SNNModels.Shared()))
```

The other fields (`τm`) are still inferred. A layout may depend on the value `x`, e.g. on the number of dimensions of one of its arrays.

# A population that draws random numbers
Declare whose numbers they are. `SNNModels.PrivateDraws()`: every number belongs to one neuron, so that a partition can draw those of its own
neurons (`streams = :independent`). `SNNModels.CommonDraws()`: a number acts on several neurons, or its distribution depends on the number of
neurons.

```julia
SNNModels.partition_layout(::NoisySource) = PartitionLayout(; draws = SNNModels.PrivateDraws())
```

To make the draws of the serial run, every partition updates a copy of the whole population and keeps the neurons it owns: with
`streams = :replay` for both kinds of draws, with `:independent` for common draws. A population with such draws cannot receive the input of a
synapse or of a stimulus in these cases (`ArgumentError`), since a partition has the input of its own neurons only.

# A population of rate units
A connection that reads the rates of a population (`RateSynapse`, `RateSpikeSynapse`) needs those of the neurons of all partitions. Name the field that holds
them, one value per neuron, computed by the update and not changed by the connections; it is exchanged in every step, if a connection reads it:

```julia
SNNModels.partition_layout(::MyRates) = PartitionLayout(; sends = SNNModels.SendsValues(:r))
```

# What the update must respect
The update of a neuron reads the state of this neuron, its input and the common values. Two violations are detected during a run, for the
fields and the draws that are not declared:
- a common value that differs between the partitions, e.g. a field that holds the sum of the activity of all the neurons: an error at the end of
  the run and in `gather!` names the population and the field;
- random numbers: an error names the population. Declare `draws` as `SNNModels.PrivateDraws()` or `SNNModels.CommonDraws()`.

The slice of a population has its own `N` and numbers its neurons from 1. The following updates give wrong results in partitions, and nothing in the
fields tells so: they are NOT detected.
- Neuron numbers stored as values: a list, a `Set` or the keys of a `Dict` whose size does not follow `N`, e.g. `leaders = [3, 70, 90]` read as
  `i in p.leaders`. A list whose size follows `N` (`partner = shuffle(1:N)`) is cut as one entry per neuron, with the numbers of the whole population. Store a vector with one entry per neuron instead: `is_leader::Vector{Bool}`.
- A function of the neuron number, e.g. `gain(i)` in a field, or a formula with the loop index in the update. Store its values, one per neuron.
- `N` in a formula, e.g. `rate / p.N`: it is the number of neurons of the partition. Store the size of the whole population in the parameter.
- A value per neuron given to a field whose default has a constant length: with the default `table = zeros(Float32, 100)`, the size of the field does not
  follow `N`, so that it is taken as common, also if you give it the values of 100 neurons. Declare it `SNNModels.PerNeuron()`, or give it a default
  whose size follows `N`.
- An update that reads other neurons of its population without storing anything common, or writes in a global variable.
- Random numbers drawn by a plasticity rule of yours.
- Spike times stored by a rule of yours, if the clock is reset: the rule needs the methods of `SNNModels.follow_clock!` and `SNNModels.shift_times!` that
  the serial simulation needs too. With them the partitions follow a reset as well.
To find them, compare a short run with `nparts = 2` and `streams = :replay` with the serial run.

`partition` refuses, with an `ArgumentError` that names the field: an array, `Dict`, `Set` or tuple whose size follows `N` but does not have one row per
neuron; a constructor (`snn_kw_finalize`) that changes the fields of the slice again; a mutable object that two components hold in common and that a
run may change (two populations with one parameter struct of yours that contains an array: give each its own copy, or declare the field
`SNNModels.Constant()` in the layout of the population if no update changes it).
"""
partition_layout(x) = PartitionLayout()

# Roles from groups of fields, `role => (:field, ...)`: the layouts of the library are written by role.
_roles(groups::Pair{<:FieldRole,<:Tuple{Vararg{Symbol}}}...) =
    merge((;), (NamedTuple{fields}(ntuple(_ -> role, length(fields))) for (role, fields) in groups)...)

# The same role for all the fields of `x`.
_all_fields(x, role::FieldRole) = _roles(role => fieldnames(typeof(x)))
