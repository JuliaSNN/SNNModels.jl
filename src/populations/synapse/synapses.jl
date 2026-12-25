@doc raw"""
    AbstractSynapseParameter <: AbstractComponent

Supertype of the synapse models used by point-neuron populations (`IF`, `AdEx`, `ExtendedIF`,
...) and by the compartments of multicompartment populations (`Tripod`, `BallAndStick`).

A synapse model is a parameter struct that is stored in the population (field `synapse`, or
`soma_syn`/`dend_syn` for dendritic models). It defines how the spikes delivered by the
connections are turned into a synaptic current. Each population owns three objects created
from it:

- `receptors::NamedTuple` (built by `synaptic_receptors`): one vector (`Float32` by default) of length `N`
  per receptor group, by default `(glu = ..., gaba = ...)`. Connections (`SpikingSynapse`)
  add the weight of every presynaptic spike to the entry of the postsynaptic neuron in
  `forward!`.
- `synvars::AbstractSynapseVariable` (built by `synaptic_variables`): the state variables
  (conductances, auxiliary rise variables) of the synapse model.
- the current vector `syn_curr` (or the columns of `is` in dendritic models), written by
  `synaptic_current!`.

At every `integrate!` step the population calls, in order,
`update_synapses!` (move the content of `receptors` into the synaptic state, integrate the
state over `dt`, then zero the `receptors` buffers) and `synaptic_current!` (compute the
current from the state and the membrane potential). The neuron equations use the sign
convention ``C\,dV/dt = \ldots - I_{syn}``, so a positive `syn_curr` hyperpolarises.

# Interface to implement for a new synapse model
- `synaptic_variables(synapse, N, FT)` returning an `AbstractSynapseVariable` with state of element type `FT`;
- `synaptic_receptors(synapse, N, FT)` (optional, default `(glu = zeros(FT, N), gaba = zeros(FT, N))`);
- `update_synapses!(p, synapse, receptors, synvars, dt)`;
- `synaptic_current!(p, synapse, synvars, v, syn_curr)`.

# Available models
`DeltaSynapse`, `CurrentSynapse`, `SingleExpSynapse`, `DoubleExpSynapse`,
`DoubleExpCurrentSynapse`, `ReceptorSynapse`, `MultiReceptorSynapse`, `Confavreux2025Synapse`, `AlphaCurrentSynapse`, `DoubleAlphaCurrentSynapse`.
"""
abstract type AbstractSynapseParameter <: AbstractComponent end

"""
    AbstractSynapseVariable <: AbstractComponent

Supertype of the state containers of the synapse models (one container per population or
per compartment, created by `synaptic_variables(synapse, N)`).

# Available subtypes
- `DeltaSynapseVars` (for `DeltaSynapse`): `ge`, `gi`
- `CurrentSynapseVars` (for `CurrentSynapse`): `ge`, `gi`
- `SingleExpSynapseVars` (for `SingleExpSynapse`): `ge`, `gi`
- `DoubleExpSynapseVars` (for `DoubleExpSynapse`): `ge`, `gi`, `he`, `hi`
- `DoubleExpCurrentSynapseVars` (for `DoubleExpCurrentSynapse`): `ge`, `gi`, `he`, `hi`
- `ReceptorSynapseVars` (for `ReceptorSynapse` and `MultiReceptorSynapse`, via the abstract
  `AbstractReceptorVariable`): matrices `g`, `h` of size `N x n_receptors`
- `Confavreux2025SynapseVars` (for `Confavreux2025Synapse`): `gAMPA`, `gNMDA`, `gGABA`
- `AlphaCurrentSynapseVars` (for `AlphaCurrentSynapse` and `DoubleAlphaCurrentSynapse`): matrices `x`, `I` of size `N x n_receptors`, vector `I_mean`

The state variables have the precision of the population (`Float32` by default, `Float64` for a population built with
`VFT = Vector{Float64}`).
"""
abstract type AbstractSynapseVariable <: AbstractComponent end
_has_state(::AbstractSynapseVariable) = true     # see `rebuild_parameter`

include("synapses/CurrentSynapse.jl")
include("synapses/DeltaSynapse.jl")
include("synapses/DoubleExpSynapse.jl")
include("synapses/SingleExpSynapse.jl")
include("synapses/ReceptorSynapse.jl")
include("synapses/DoubleExpCurrentSynapse.jl")
include("synapses/Confraveux2025.jl")
include("synapses/AlphaCurrentSynapse.jl")
include("synapses/DoubleAlphaCurrentSynapse.jl")

"""
    get_synapse_symbol(synapse::AbstractSynapseParameter, sym::Symbol) -> Symbol

Map the receptor symbol given to a connection (e.g. `SpikingSynapse(pre, post, :ge)`) to the
name of the receptor buffer of the postsynaptic population. The aliases `:ge` and `:he` map to
`:glu`, and `:gi` and `:hi` map to `:gaba`; any other symbol (e.g. `:glu`, `:gaba`, or a receptor
group name of a `MultiReceptorSynapse` such as `:AMPA`) is returned unchanged.

    get_synapse_symbol(synapse::MultiReceptorSynapse, sym::Symbol) -> Symbol

A receptor group called `sym` is taken as it is, also when its name is one of the aliases (a group `:he` next to `:glu`). Otherwise
the three excitatory names `:glu`, `:ge`, `:he` stand for each other, and so do `:gaba`, `:gi`, `:hi`: `sym` selects the only group with
one of these names. No such group, or more than one, is an `ArgumentError`.
"""
function get_synapse_symbol(synapse::T, sym::Symbol) where {T<:AbstractSynapseParameter}
    sym == :glu && return :glu
    sym == :gaba && return :gaba
    sym == :he && return :glu
    sym == :hi && return :gaba
    sym == :ge && return :glu
    sym == :gi && return :gaba
    return sym
end

function get_synapse_symbol(synapse::MultiReceptorSynapse, sym::Symbol)
    groups = keys(synapse.receptors)
    sym in groups && return sym
    alias_sets = ((:glu, :ge, :he), (:gaba, :gi, :hi))
    n = findfirst(set -> sym in set, alias_sets)
    matches = n === nothing ? () : filter(g -> g in alias_sets[n], groups)
    length(matches) == 1 && return only(matches)
    isempty(matches) && throw(ArgumentError("MultiReceptorSynapse has no receptor group `$sym`; groups: $groups"))
    throw(ArgumentError("`$sym` is ambiguous: it may be any of the receptor groups $matches; give the name of the group"))
end

# Input buffer `sym` of the receptors of a population: `(name, buffer)`, an `ArgumentError` with the valid names otherwise
function _receptor_input(post, synapse, buffers::NamedTuple, sym::Symbol, where_ = nameof(typeof(post)))
    name = get_synapse_symbol(synapse, sym)
    haskey(buffers, name) && return name, getfield(buffers, name)
    throw(ArgumentError("$where_ has no receptor input `$name`; inputs: $(keys(buffers))"))
end

"""
    receptor_matrix(post::AbstractPopulation) -> Matrix or nothing
    receptor_matrix(synapse::AbstractSynapseParameter, receptors::NamedTuple)

The input buffers of all receptors of `post` as one `n_receptors x N` matrix (column-major: the receptors of one neuron are adjacent in
memory); row `k` is the buffer of the `k`-th receptor, and the named buffers of `post.receptors`
(`:r1`, ..., `:rn`) are views of its rows. `nothing` for a population whose synapse model does not store its receptors this way. Multi-receptor
`SpikingSynapse` objects add into this matrix. Implemented by `AlphaCurrentSynapse` and `DoubleAlphaCurrentSynapse`.
"""
receptor_matrix(::AbstractSynapseParameter, receptors) = nothing
receptor_matrix(post::AbstractPopulation) =
    hasproperty(post, :synapse) && hasproperty(post, :receptors) ? receptor_matrix(post.synapse, post.receptors) : nothing

"""
    synaptic_variables(synapse::AbstractSynapseParameter, N::Integer[, FT]) -> AbstractSynapseVariable

Allocate the state variables (all zero, element type `FT`, default `float_type(synapse)`) of the synapse model
`synapse` for `N` neurons or compartments. Every synapse model implements the three-argument method.
"""
synaptic_variables(synapse::AbstractSynapseParameter, N::Int) = synaptic_variables(synapse, N, float_type(synapse))
function synaptic_variables(synapse::AbstractSynapseParameter, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    _two_argument_only(synaptic_variables, synapse, FT) && return synaptic_variables(synapse, N)
    error("synaptic_variables not implemented for synapse type $(typeof(synapse))")
end

# Any `Integer` population size is accepted (e.g. `IF(N = Int32(10))`): it is converted to `Int` here, once, and the `Int` methods
# above and the model-specific ones do the work.
synaptic_variables(synapse::AbstractSynapseParameter, N::Integer) = synaptic_variables(synapse, Int(N))
synaptic_variables(synapse::AbstractSynapseParameter, N::Integer, ::Type{FT}) where {FT<:AbstractFloat} =
    synaptic_variables(synapse, Int(N), FT)

# A synapse model that defines only the two-argument `synaptic_variables`/`synaptic_receptors` keeps working when `FT` is
# its own precision; for another precision the error asks for the three-argument method.
function _two_argument_only(f, synapse, ::Type{FT}) where {FT}
    which(f, Tuple{typeof(synapse),Int}).sig == Tuple{typeof(f),AbstractSynapseParameter,Int} && return false
    FT === float_type(synapse) && return true
    error("synapse type $(typeof(synapse)) defines only `$(nameof(f))(synapse, N)` (precision $(float_type(synapse))); " *
          "a $FT population needs the method `$(nameof(f))(synapse, N, FT)` (SNNModels 1.10)")
end

"""
    synaptic_receptors(synapse::AbstractSynapseParameter, N::Integer[, FT]) -> NamedTuple

Allocate the spike-input buffers of a population: a `NamedTuple` of `Vector{FT}` of length
`N`, one per receptor group. The default is `(glu = zeros(FT, N), gaba = zeros(FT, N))`;
`MultiReceptorSynapse` creates one buffer per distinct receptor `target`. Connections add their
weights into these buffers and `update_synapses!` empties them at every step. `FT` defaults to `float_type(synapse)`.
"""
synaptic_receptors(synapse::AbstractSynapseParameter, N::Int) = synaptic_receptors(synapse, N, float_type(synapse))
function synaptic_receptors(synapse::AbstractSynapseParameter, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    _two_argument_only(synaptic_receptors, synapse, FT) && return synaptic_receptors(synapse, N)
    return (glu = zeros(FT, N), gaba = zeros(FT, N))
end

synaptic_receptors(synapse::AbstractSynapseParameter, N::Integer) = synaptic_receptors(synapse, Int(N))
synaptic_receptors(synapse::AbstractSynapseParameter, N::Integer, ::Type{FT}) where {FT<:AbstractFloat} =
    synaptic_receptors(synapse, Int(N), FT)

# Copy of a synapse model in precision `T`; the object itself when already in `T` or without floating-point fields.
convert_precision(x::AbstractSynapseParameter, ::Type{T}) where {T<:AbstractFloat} = _convert_float_struct(x, T)

"""
    update_synapses!(p, synapse, receptors::NamedTuple, synvars::AbstractSynapseVariable, dt::Float32)

Advance the synaptic state `synvars` of population `p` by one time step `dt`: add the input
accumulated since the previous step in the `receptors` buffers (sum of the weights of the
presynaptic spikes, written by the connections), integrate the synaptic kinetics, and reset
the buffers to zero. Each synapse model provides a method; see the docstring of the model for
the equations and the integration scheme.

The method with signature `(p, synapse, glu, gaba, synvars, dt)` defined in this file is a
legacy fallback that only throws an error.
"""
function update_synapses!(
    p::P,
    synapse::T,
    glu::Vector{Float32},
    gaba::Vector{Float32},
    synvars::AbstractSynapseVariable,
    dt::Float32,
) where {P<:AbstractGeneralizedIF,T<:AbstractSinExpParameter}
    error("update_synapses! not implemented for synapse type $(typeof(synapse))")
end

@doc raw"""
    synaptic_current!(p, synapse, synvars, v::AbstractVector, syn_curr::AbstractVector)
    synaptic_current!(p, synapse, synvars)

Write into `syn_curr` the synaptic current (pA) of every neuron of `p`, computed from the
synaptic state `synvars` and the membrane potential `v` (mV). Conductance-based models
return ``\sum_r g_r (V - E_r)``, current-based models return ``-(g_e - g_i)``; the neuron
equations subtract `syn_curr`. The three-argument form, used by generalized IF populations,
reads `v` and `syn_curr` from the population fields `p.v` and `p.syn_curr`.

The fallback method defined in this file (for `AbstractSinExpParameter`) only throws an error.
"""
@inline function synaptic_current!(
    p::P,
    synapse::T,
    synvars::AbstractSynapseVariable,
    v::VT1, # membrane potential
    syncurr::VT2, # synaptic current
) where {
    P<:AbstractGeneralizedIF,
    T<:AbstractSinExpParameter,
    VT1<:AbstractVector,
    VT2<:AbstractVector,
}
    error("synaptic_current! not implemented for synapse type $(typeof(synapse))")
end

export synaptic_current!,
    receptor_matrix,
    update_synapses!,
    synaptic_variables,
    synaptic_target,
    CurrentSynapse,
    DeltaSynapse,
    DoubleExpSynapse,
    SingleExpSynapse,
    ReceptorSynapse,
    AbstractSynapseParameter,
    AbstractSynapseVariable
