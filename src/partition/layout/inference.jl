#=
Completion of the layouts: the declared roles, and those of the other fields when their content can be read in one way only.

Purpose   no field is guessed silently. A role is inferred from a proof (a probe: the same component built with other numbers of neurons) or
          because the field holds nothing whose size could be that of the population; otherwise the field is refused by name.
Inputs    a component of a model.
Outputs   `_complete_layout(component)`: a `PartitionLayout` with a role for every field, in which the structs that have a layout of their own
          are nested; `inferred` lists the fields that were not declared.
=#

# Numbers of neurons of the probes. Primes: a field with a constant size does not have them by chance.
const _PROBE_SIZES = (83, 107, 131)

# Values that describe a component and do not depend on its number of neurons: a probe is built with those of the component.
const ParameterLike = Union{AbstractParameter,AbstractSynapseParameter,AbstractSpikeParameter}

"""
    Probed(N, sizes = Int[]; note = "", is_parameter = false)

What the inference of a struct knows: the number of neurons `N`, the numbers of neurons `sizes` of the probes, empty if there is no probe, in
`note` why there is none, and whether the struct is a parameter, which a probe cannot explain.
"""
struct Probed
    N::Int
    sizes::Vector{Int}
    note::String
    is_parameter::Bool
end
Probed(N::Integer, sizes = Int[]; note = "", is_parameter = false) = Probed(Int(N), sizes, note, is_parameter)
_without_probe(p::Probed) = Probed(p.N; p.note, p.is_parameter)
_for_parameter(p::Probed) = Probed(p.N; is_parameter = true)

# ---- completion -----------------------------------------------------------------------------------------------------------------

"""
    _complete_layout(x, probes, probed, what, declared = partition_layout(x)) -> PartitionLayout

Layout of the struct `x` with the role of every field. `probes` are the structs at the place of `x` in the probes; `what` names `x` in an error.
"""
function _complete_layout(x, probes, probed::Probed, what::String, declared::PartitionLayout = partition_layout(x))
    fields = _field_names(x)
    unknown = setdiff(keys(declared.roles), fields)
    isempty(unknown) || throw(ArgumentError(
        "partition: $what: the layout of $(nameof(typeof(x))) declares $(join(unknown, ", ")), which is not a field"))

    inferred = Symbol[f for f in fields if !haskey(declared.roles, f)]
    roles = map(fields) do f
        value, name = getfield(x, f), "$what.$f"
        inside = [getfield(probe, f) for probe in probes]
        haskey(declared.roles, f) ? _complete_role(declared.roles[f], value, inside, probed, name) :
                                    _infer_role(x, f, value, inside, probed, name)
    end
    return PartitionLayout(NamedTuple{fields}(roles), declared.sends, declared.draws, inferred)
end

_field_names(x) = fieldnames(typeof(x))
_field_names(x::NamedTuple) = keys(x)

# A declared role is kept; the layout of a nested struct is completed.
_complete_role(role::FieldRole, value, probes, probed, what) = role
_complete_role(::Nested, value, probes, probed, what) = _nested_layout(value, probes, probed, what)
_complete_role(::Constant, value, probes, probed, what) = Constant(_nested_layout(value, [], _for_parameter(probed), what))
_complete_role(role::PartitionLayout, value, probes, probed, what) =
    _same_type(probes, value) ? _complete_layout(value, probes, probed, what, role) :
                                _complete_layout(value, [], _without_probe(probed), what, role)

function _nested_layout(value, probes, probed, what)
    count('.', what) > _MAX_NESTING && throw(ArgumentError("partition: $what: structs nested too deeply, or a struct that refers to itself"))
    _has_layout(value) || throw(ArgumentError("partition: $what is declared as a struct with a layout of its own, but it holds a value of " *
                                              "type $(typeof(value))"))
    _same_type(probes, value) && return _complete_layout(value, probes, probed, what)
    return _complete_layout(value, [], _without_probe(probed), what)
end

_same_type(probes, value) = !isempty(probes) && all(probe -> typeof(probe) === typeof(value), probes)

# Whether the fields of `x` can have roles: structs and named tuples, but not containers, whose content has no field names.
const Opaque = Union{AbstractArray,AbstractDict,AbstractSet,AbstractString,Number,Symbol,Function,Tuple,Type,Module,Random.AbstractRNG,Nothing}
_has_layout(x) = !(x isa Opaque) && isstructtype(typeof(x)) && all(k -> isdefined(x, k), 1:nfields(x))

const _MAX_NESTING = 12             # structs inside structs; more of them are a struct that refers to itself

# ---- inference of a field ------------------------------------------------------------------------------------------------------

function _infer_role(owner, field::Symbol, value, probes, probed::Probed, what::String)
    role = _conventional_role(owner, Val(field), value)
    role === nothing || return role

    value isa Union{AbstractPopulation,AbstractConnection,AbstractStimulus} && throw(ArgumentError(
        "partition: $what: a component inside another one is not supported (it would be in every partition)"))

    # The probes hold the same parameters: that the size of a parameter array does not change proves nothing.
    is_parameter = field === :param || value isa ParameterLike
    return is_parameter ? _role_of_content(owner, field, value, Any[], _for_parameter(probed), what) :
                          _role_of_content(owner, field, value, probes, probed, what)
end

# Fields with the same meaning in every population.
_conventional_role(owner, field, value) = nothing
# the list of an integrate-and-fire population is derived from `fire` in every step; any other one is filled by its owner
_conventional_role(owner, field, list::SpikeIndex) = list.owned ? Rebuilt() : FedSpikes()
_conventional_role(::AbstractPopulation, ::Val{:N}, value) = NeuronCount()
_conventional_role(::AbstractPopulation, ::Val{:name}, value) = Shared()
_conventional_role(::AbstractPopulation, ::Union{Val{:id},Val{:records},Val{:targets}}, value) = Rebuilt()

# A number of neurons is told from another number by the probes. A parameter does not depend on the population: it is common.
function _role_of_content(owner, field, value::Number, probes, probed, what)
    (value isa Integer && value == probed.N && !probed.is_parameter) || return Shared()
    isempty(probes) && _refuse_undecided(owner, field, value, probed, what)
    return all(probes .== probed.sizes) ? NeuronCount() : Shared()
end

function _role_of_content(owner, field, value::AbstractArray, probes, probed, what)
    if _same_type(probes, value) && !_is_view(value)
        inside = _elements_may_be_per_neuron(value, probed.N)
        !inside && _rows_follow(value, probes, probed) && return PerNeuron()
        !inside && all(probe -> size(probe) == size(value), probes) && return Shared()
    end
    _may_be_per_neuron(value, probed.N) && _refuse_undecided(owner, field, value, probed, what)
    return Shared()
end

# Structs are entered: a type inside may be declared, and a field that cannot be decided is named. A struct in which everything is common is one
# common value. Containers (dictionaries, tuples, functions) are common to the partitions or refused as a whole.
function _role_of_content(owner, field, value, probes, probed, what)
    if _has_layout(value)
        layout = _nested_layout(value, probes, probed, what)
        declares_nothing = length(layout.inferred) == length(layout.roles) && layout.draws === nothing
        return declares_nothing && all(role -> role isa Shared, values(layout.roles)) ? Shared() : layout
    end
    _may_be_per_neuron(value, probed.N) && _refuse_undecided(owner, field, value, probed, what)
    return Shared()
end

# The first dimension is the number of neurons, here and in all the probes, and the other dimensions do not depend on it.
_rows_follow(value, probes, probed) = ndims(value) >= 1 && size(value, 1) == probed.N &&
    all(size(probe, 1) == n && size(probe)[2:end] == size(value)[2:end] for (probe, n) in zip(probes, probed.sizes))

# A slice of a view would no longer be a part of the array that it shows.
_is_view(x::AbstractArray) = parent(x) !== x && !(x isa Indexed)

function _refuse_undecided(owner, field, value, probed, what)
    type = nameof(typeof(owner))
    held, role = value isa Integer ? ("the number $value, which may be the number of neurons", "NeuronCount") :
                 value isa AbstractArray ? ("an array of size $(size(value)), which may have one entry per neuron", "PerNeuron") :
                                           ("a value of type $(typeof(value)), which may have one entry per neuron", "PerNeuron")
    how = owner isa Union{NamedTuple,Function} ? "declare it in the layout of the struct that holds it" :
          "declare it, e.g. `SNNModels.partition_layout(::$type) = PartitionLayout(; roles = (; $field = SNNModels.$role()))`, or " *
          "`SNNModels.Shared()` if it is common"
    note = isempty(probed.note) ? "" : " ($(probed.note))"
    throw(ArgumentError("partition: $what: the field `$field` of $type holds $held (N = $(probed.N)) or be common to all " *
                        "neurons: $how$note"))
end

# ---- content that may be per neuron --------------------------------------------------------------------------------------------

# Whether `x` contains, at any depth, an array with a dimension that is a multiple of `N`.
_may_be_per_neuron(x, N::Int) = _contains(y -> y isa AbstractArray && any(d -> d > 0 && d % N == 0, size(y)), x)
_elements_may_be_per_neuron(x::AbstractArray, N::Int) =
    !isbitstype(eltype(x)) && any(k -> isassigned(x, k) && _may_be_per_neuron(x[k], N), eachindex(x))

# Whether `test` holds for `x` or a value inside it. `seen`: containers already visited (references may be cyclic).
_contains(test::F, x, seen = Base.IdSet{Any}()) where {F} = test(x) || _content_contains(test, x, seen)

_content_contains(test, ::Union{Number,AbstractString,Symbol,Nothing,Type,Module}, seen) = false
_content_contains(test, x::AbstractDict, seen) = _any_unseen(test, x, keys(x), haskey, getindex, seen)
_content_contains(test, x, seen) = _any_unseen(test, x, 1:nfields(x), isdefined, getfield, seen)
function _content_contains(test, x::AbstractArray, seen)
    isbitstype(eltype(x)) && return false
    return _any_unseen(test, x, eachindex(x), (y, k) -> isassigned(y, k), (y, k) -> y[k], seen)
end

function _any_unseen(test::T, x, parts, has::F, read::G, seen) where {T,F,G}
    if ismutable(x)
        x in seen && return false
        push!(seen, x)
    end
    return any(k -> has(x, k) && _contains(test, read(x, k), seen), parts)
end

# ---- populations ----------------------------------------------------------------------------------------------------------------

_describe(x) = "population $(x.name)"

function _complete_layout(p::AbstractPopulation)
    declared = partition_layout(p)
    probes, probed = _is_declared(p, declared) ? (Any[], Probed(p.N)) : _probe(p)
    layout = _complete_layout(p, probes, probed, _describe(p), declared)
    return PartitionLayout(layout.roles, _what_is_sent(p, layout), _what_is_drawn(p, layout), layout.inferred)
end

# Whether every field has a declared role, also in the structs that hold a part of the state: no probe is needed.
_is_declared(x, declared::PartitionLayout = partition_layout(x)) = all(_field_names(x)) do f
    role = get(declared.roles, f, nothing)
    role isa Nested ? _is_declared(getfield(x, f)) : role !== nothing
end

"""
    _probe(p) -> (probes, Probed)

Populations of the type and parameters of `p` with other numbers of neurons, built by its keyword constructor; none if it cannot build them.
The random stream of the caller is left as it is.
"""
function _probe(p::AbstractPopulation)
    N = Int(p.N)
    sizes = collect(Iterators.take(Iterators.filter(!=(N), _PROBE_SIZES), 2))
    parameters = [f => getfield(p, f) for f in fieldnames(typeof(p)) if f === :param || getfield(p, f) isa ParameterLike]

    stream = copy(Random.default_rng())              # the defaults of the fields may draw
    try
        return Any[_construct_with_keywords(typeof(p); N = n, parameters...) for n in sizes], Probed(N, sizes)
    catch e
        e isa InterruptException && rethrow()
        reason = first(split(sprint(showerror, e), '\n'))
        return Any[], Probed(N; note = "a population with another number of neurons could not be built to find out: $reason")
    finally
        copy!(Random.default_rng(), stream)
    end
end

function _what_is_sent(p, layout::PartitionLayout)
    layout.sends === nothing || return layout.sends
    return hasfield(typeof(p), :fire) && hasfield(typeof(p), :spikes) ? SendsSpikes() : nothing
end

# Draws of the update: those of the population and of the structs in it (a parameter type may declare them). One common draw makes them common:
# the partitions then make all of them.
function _what_is_drawn(p, layout::PartitionLayout)
    _any_layout(node -> node.draws isa CommonDraws, layout) && return CommonDraws()
    _any_layout(node -> node.draws isa PrivateDraws, layout) && return PrivateDraws()
    layout.draws === nothing && _holds_generator(p) && throw(ArgumentError(
        "partition: $(_describe(p)) ($(nameof(typeof(p)))) holds a random number generator: declare `draws` in its `partition_layout`"))
    return layout.draws
end

_holds_generator(p) = _contains(x -> x isa Random.AbstractRNG, p)

# Whether the draws of the update are not known: those of the population, or of a struct in it whose type is not declared.
_draws_unknown(layout::PartitionLayout) = layout.draws === nothing ||
    layout.draws isa NoDraws && _any_layout(node -> node !== layout && node.draws === nothing && !isempty(node.inferred), layout)

# Whether `test` holds for a layout or one nested in it.
_any_layout(test::F, layout::PartitionLayout) where {F} = test(layout) || any(role -> _any_layout(test, role), values(layout.roles))
_any_layout(test, role::Constant) = role.layout !== nothing && _any_layout(test, role.layout)
_any_layout(test, role::FieldRole) = false

# ---- connections ---------------------------------------------------------------------------------------------------------------

function _complete_layout(c::AbstractConnection)
    what = "connection $(_owner_name(c))"
    return _complete_layout(c, Any[], Probed(_number_of_targets(c)), what)
end

# A synapse knows its numbers of neurons, and its rules can be probed for other ones.
function _complete_layout(c::SpikingSynapse)
    layout = _complete_layout(c, Any[], Probed(_number_of_targets(c)), "synapse $(c.name)",
                              PartitionLayout(; roles = merge(partition_layout(c).roles, (; LTPVars = Rebuilt(), STPVars = Rebuilt()))))
    rules = (LTPVars = _rule_layout(c, :LTPVars), STPVars = _rule_layout(c, :STPVars))
    return PartitionLayout(merge(layout.roles, rules), layout.sends, layout.draws, layout.inferred)
end

_number_of_targets(c::SpikingSynapse) = length(c.fireI)
_number_of_targets(c::AbstractNormalization) = length(first(c.synapses).fireI)
_number_of_targets(c::Turnover) = length(c.post)
_number_of_targets(c::EmptySynapse) = 1                       # it has no arrays

# ---- state of the plasticity rules ---------------------------------------------------------------------------------------------

_rule_param(c::SpikingSynapse, group::Symbol) = group === :LTPVars ? c.LTPParam : c.STPParam

# Layout of the state of a rule of `c` (`group`: `:LTPVars` or `:STPVars`).
function _rule_layout(c::SpikingSynapse, group::Symbol)
    vars, what = getfield(c, group), "synapse $(c.name).$group"
    declared = partition_layout(vars)
    probed = Probed(length(c.fireI))
    _is_declared(vars, declared) && return _complete_layout(vars, Any[], probed, what, declared)

    Npre, Npost = length(c.colptr) - 1, length(c.fireI)
    probes = _probe_rule(_rule_param(c, group), Npre, Npost)
    inferred = Symbol[f for f in fieldnames(typeof(vars)) if !haskey(declared.roles, f)]
    roles = NamedTuple{Tuple(inferred)}(map(f -> _infer_rule_role(c, vars, f, probes, probed, "$what.$f"), inferred))
    layout = _complete_layout(vars, Any[], probed, what, PartitionLayout(; roles = merge(roles, declared.roles)))
    return PartitionLayout(layout.roles, layout.sends, layout.draws, inferred)
end

"""
    _probe_rule(param, Npre, Npost) -> (actual, other_post, other_pre)

State of the rule `param` for the sizes of its synapse, for another number of postsynaptic neurons, and for another number of presynaptic
neurons (`nothing` if the rule cannot be built, e.g. because it has one parameter per presynaptic neuron).
"""
function _probe_rule(param, Npre::Int, Npost::Int)
    stream = copy(Random.default_rng())
    build(npre, npost) = try
        plasticityvariables(param, npre, npost)
    catch e
        e isa InterruptException ? rethrow() : nothing
    end
    probes = (build(Npre, Npost), build(Npre, Npost + 17), build(Npre + 23, Npost))
    copy!(Random.default_rng(), stream)
    return probes
end

function _infer_rule_role(c, vars, field::Symbol, probes, probed, what)
    x = getfield(vars, field)
    actual, other_post, other_pre = map(probe -> probe === nothing ? nothing : _size_or_value(getfield(probe, field)), probes)
    follows_post = actual != other_post
    # without this probe nothing is lost: an array per presynaptic neuron and a common one are treated in the same way
    follows_pre = other_pre !== nothing && actual != other_pre

    if x isa Union{Number,AbstractArray{<:Number}} && actual !== nothing && other_post !== nothing && _size_or_value(x) == actual
        follows_post || return follows_pre ? PerPre() : Shared()
        if !follows_pre && first(actual) == probed.N && first(other_post) == probed.N + 17 && actual[2:end] == other_post[2:end]
            return x isa Number ? NeuronCount() : PerNeuron()
        end
    end
    # an array of another size than in a new rule, or whose size depends on the neurons in another way
    if x isa AbstractArray && (follows_post || length(x) == length(c.W) > 1) && !isempty(x)
        _refuse_undecided(vars, field, x, probed, what)
    end
    return _role_of_content(vars, field, x, Any[], probed, what)
end

_size_or_value(x) = x
_size_or_value(x::Number) = (x,)
_size_or_value(x::AbstractArray) = size(x)
