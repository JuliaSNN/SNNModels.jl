#=
What a `perturbation!` may change and a run does not: the parameters of the populations, connections and stimuli, and the weights of the layers.

Purpose   `gather!` leaves the fields that are declared `Constant` as they are. After a run with a `perturbation!` they are written back too, so that the
          original model goes on as the serial one.
Inputs    a `PartitionedModel` that has run with a `perturbation!`.
Outputs   `_gather_parameters!`; `_whole_value`, a struct of the whole component from its parts.
=#

function _gather_parameters!(pm::PartitionedModel)
    for (i, pop) in enumerate(pm.pops)
        _gather_population_parameters!(pop, pm, i)
    end
    for (k, c) in enumerate(pm.conns)
        # a rule in the place of a turnover cannot be changed
        c isa Union{EmptySynapse,Turnover} && continue
        synapses, neurons = _slices_of_synapse(pm, k)
        pieces = _is_transmitting(c) ? Pieces(length(c isa SpikingSynapse ? c.fireI : c.g), neurons, synapses) : Pieces(sum(length, neurons), neurons)
        _gather_constants!(c, _complete_layout(first(synapses)), synapses, pieces)
    end
    for (k, s) in enumerate(pm.stims)
        target = findfirst(p -> p.id == s.targets[:post], pm.pops)
        _gather_stimulus_parameters!(s, [part.S[k] for part in pm.parts], pm.slices[target])
    end
    return nothing
end

function _gather_population_parameters!(pop, pm::PartitionedModel, i::Int)
    replica = _replica_of(first(pm.parts), i)
    if replica !== nothing                               # a copy of the whole population, equal in all the partitions
        whole = replica.population
        return _gather_constants!(pop, _population_layout_of(whole), [whole], Pieces(pop.N, [1:Int(pop.N)]))
    end
    parts = [part.P[i] for part in pm.parts]
    return _gather_constants!(pop, _population_layout_of(first(parts)), parts, Pieces(pop.N, pm.slices[i]))
end

# The fields of `owner` declared `Constant`, also in the structs that hold a part of its state; `parts`: the slices of `owner`, `layout`: that of a slice.
function _gather_constants!(owner, layout::PartitionLayout, parts, pieces::Pieces)
    for (f, role) in pairs(layout.roles)
        inside = [getfield(part, f) for part in parts]
        if role isa PartitionLayout
            _gather_constants!(getfield(owner, f), role, inside, pieces)
        elseif role isa Constant
            _set_parameter!(owner, f, _whole_value(role, inside, pieces))
        end
    end
    return nothing
end

# The parameter is put in the place of the old one, which other components may hold; that of an immutable component is changed inside.
function _set_parameter!(owner, f::Symbol, value)
    _same_value(getfield(owner, f), value) && return nothing
    ismutable(owner) && !isconst(typeof(owner), f) ? setfield!(owner, f, deepcopy(value)) : _restore_field!(owner, f, value)
    return nothing
end

# ---- a value of the whole from those of the partitions -------------------------------------------------------------------------

_whole_value(role::Constant, parts, pieces::Pieces) = _whole_value(role.layout, parts, pieces)
function _whole_value(layout::PartitionLayout, parts, pieces::Pieces)
    one = first(parts)
    fields = _field_names(one)
    values = map(f -> _whole_value(layout.roles[f], [getfield(part, f) for part in parts], pieces), fields)
    all(k -> values[k] === getfield(one, fields[k]), eachindex(fields)) && return one
    return one isa NamedTuple ? NamedTuple{fields}(values) : typeof(one)(values...)
end

_whole_value(::FieldRole, parts, pieces::Pieces) = first(parts)
_whole_value(::NeuronCount, parts, pieces::Pieces) = oftype(first(parts), pieces.N)
_whole_value(role::Union{PerNeuronRole,PerNeuronSlots,PerSynapse,PerSynapseOrCommon}, parts, pieces::Pieces) = _whole_array(role, parts, first(parts), pieces)

_whole_array(role, parts, ::Any, pieces) = first(parts)                      # one value for all neurons
_whole_array(role, parts, ::AbstractArray, pieces) = _merge_parts(role, parts, pieces)
_whole_array(role, parts, one::NamedTuple, pieces) =
    NamedTuple{keys(one)}(map(k -> _whole_array(role, [part[k] for part in parts], one[k], pieces), keys(one)))
_whole_array(role, parts, one::Indexed, pieces) = _indexed_unchecked(one.table, _merge_parts(role, [part.index for part in parts], pieces))

# ---- stimuli --------------------------------------------------------------------------------------------------------------------
# The parameters that all the partitions hold whole are written by every `gather!` (`_gather_stimulus!`).

_gather_stimulus_parameters!(s, parts, neurons) = nothing
function _gather_stimulus_parameters!(s::CurrentStimulus, parts, neurons)
    for f in (:I_base, :α), (q, r) in zip(parts, neurons)
        view(getfield(s.param, f), r) .= getfield(q.param, f)
    end
    return nothing
end
function _gather_stimulus_parameters!(s::Union{PoissonStimulusLayer,SpikeTimeStimulus}, parts, neurons)
    _merge_columns!(s.W, parts, [q.W for q in parts], _column_order(parts, neurons))
    return nothing
end
