#=
State of the partitions written back into the original model.

Inputs    a `PartitionedModel` that has run.
Outputs   `merged_weights` (weights of one connection), `gather!` (the original model with the state of the partitions).
=#

"""
    merged_weights(pm::PartitionedModel, k) -> Vector

Current weights of the `k`-th connection of the model, in the order of the weights of the unsliced synapse (columns by presynaptic neuron,
ascending postsynaptic index within a column).
"""
merged_weights(pm::PartitionedModel, k::Integer) = _merge_per_synapse(pm.parts, k, c -> plasticity_value(c, :W))

# ---- populations ----------------------------------------------------------------------------------------------------------------

# Write the stacked slices `values` into the per-neuron array `x`; anything else is left as it is.
_gather_value!(x, values, N) = nothing
function _gather_value!(x::AbstractArray, values, N)
    ndims(x) in (1, 2) && size(x, 1) == N && (x .= reduce(vcat, values))
    return nothing
end
function _gather_value!(x::Union{NamedTuple,Dendrite,AbstractSynapseVariable}, values, N)
    for f in (x isa NamedTuple ? keys(x) : fieldnames(typeof(x)))
        _gather_value!(getfield(x, f), [getfield(v, f) for v in values], N)
    end
    return nothing
end

function _gather_population!(pop::AbstractPopulation, locals)
    for f in fieldnames(typeof(pop))
        f in (:id, :name, :records, :spikes, :param, :N) && continue
        _gather_value!(getfield(pop, f), [getfield(q, f) for q in locals], Int(pop.N))
    end
    return nothing
end

# ---- connections ----------------------------------------------------------------------------------------------------------------

function _gather_connection!(c::SpikingSynapse, pm::PartitionedModel, k::Integer)
    synapses = [part.C[k] for part in pm.parts]
    any(t -> t.synapse == k, pm.turnovers) && _gather_structure!(c, synapses, pm.slices[_target_position(pm, c)])

    _assign!(c.W, _merge_columns(synapses, [q.W for q in synapses]))
    _assign!(c.ρ, _merge_efficacy(synapses))
    _gather_rule!(c, synapses, :LTPVars)
    _gather_rule!(c, synapses, :STPVars)
    c.param isa SpikingSynapseDelayParameter && _gather_delay!(c.param, synapses, pm.dt, length(c.fireI))
    return nothing
end

_target_position(pm::PartitionedModel, c) = findfirst(p -> p.id == c.targets[:post], pm.pops)

# Structure and delays of a synapse that was rewired. The object `c` and its rules stay the same.
function _gather_structure!(c::SpikingSynapse, synapses, slices)
    colptr, I = _merge_colptr(synapses), _merge_targets(synapses, slices)
    W = _merge_columns(synapses, [q.W for q in synapses])
    _set_sparse_storage!(c, _rowptr_int32(I, length(c.rowptr) - 1), colptr, I, _column_index(colptr), W)
    invalidate_chunk_ptr!(c.chunkptr)
    c.param isa SpikingSynapseDelayParameter && (c.param.delaytime = _merge_delaytime(synapses))
    return nothing
end

# Spikes in flight. All partitions have the same ring slots and presynaptic lists; each has the buffer rows of its own neurons.
function _gather_delay!(param::SpikingSynapseDelayParameter, synapses, dt, Npost::Int)
    param.dt[1] = NaN                                     # the delays in steps are computed again
    _delay_steps!(param, dt, Npost)

    slices = [c.param for c in synapses]
    param.buffer = all(p -> isempty(p.buffer), slices) ? copy(first(slices).buffer) : reduce(vcat, [p.buffer for p in slices])
    param.spike_ring = map(copy, first(slices).spike_ring)
    copyto!(param.pos, first(slices).pos)
    copyto!(param.drain, first(slices).drain)
    return nothing
end

# State of the rule in `group` (`:LTPVars` or `:STPVars`): the inverse of `_slice_rule!`.
function _gather_rule!(c::SpikingSynapse, synapses, group::Symbol)
    vars = getfield(c, group)
    vars isa NoVariables && return nothing
    for (f, kind) in _rule_field_kinds(_rule_param(c, group), length(c.colptr) - 1)
        kind === :scratch && continue
        slices = [getfield(getfield(q, group), f) for q in synapses]
        _assign!(getfield(vars, f), _merge_rule_field(kind, slices, synapses))
    end
    return nothing
end

function _merge_rule_field(kind::Symbol, slices, synapses)
    kind === :post && return reduce(vcat, slices)
    kind === :synapse && return all(isempty, slices) ? first(slices) : _merge_columns(synapses, slices)
    kind === :post_slots && return vec(reduce(vcat, [reshape(x, length(q.fireI), :) for (x, q) in zip(slices, synapses)]))
    return first(slices)                                  # `:pre`, `:shared`: equal in all partitions
end

_gather_connection!(c::SynapseNormalization, pm::PartitionedModel, k::Integer) = _gather_fields!(c, pm, k, (:W0, :W1, :μ))
_gather_connection!(c::AggregateScaling, pm::PartitionedModel, k::Integer) = _gather_fields!(c, pm, k, (:Wt, :WT, :y, :μ))
_gather_connection!(::EmptySynapse, pm::PartitionedModel, k::Integer) = nothing

function _gather_fields!(c, pm::PartitionedModel, k::Integer, fields)
    for f in fields
        getfield(c, f) .= reduce(vcat, [getfield(part.C[k], f) for part in pm.parts])
    end
    return nothing
end

function _gather_connection!(c::Turnover, pm::PartitionedModel, k::Integer)
    rule = only(t.rule for t in pm.turnovers if t.connection == k)
    _assign!(c.p_values, rule.p_values)
    _assign!(c.p_rewire, rule.p_rewire)
    return nothing
end

# ---- stimuli --------------------------------------------------------------------------------------------------------------------

# `s`: original stimulus, `q`: the stimulus of a partition; the state of a stimulus is the same in all of them.
_gather_stimulus!(s::PoissonStimulus, q) = _restore_state!(s.param, q.param)
_gather_stimulus!(s::CurrentStimulus, q) = nothing        # its parameter is constant, its target is a field of the population
function _gather_stimulus!(s::Union{PoissonStimulusLayer,SpikeTimeStimulus}, q)
    _restore_state!(s.param, q.param)
    _copy_layer_state!(s, q)
    return nothing
end

"""
    _restore_state!(dest, src)

Give the parameter `dest` the values of its copy `src`. Arrays, dictionaries and mutable structs are updated in place, so that other
references to them (another stimulus, the user) see the new values; nothing in `dest` refers to `src` afterwards.
"""
function _restore_state!(dest, src)
    for f in fieldnames(typeof(dest))
        (isdefined(dest, f) && isdefined(src, f)) || continue
        x, y = getfield(dest, f), getfield(src, f)
        if _is_updated_in_place(x, y)
            _restore_state!(x, y)
        elseif ismutable(dest) && !isconst(typeof(dest), f)
            setfield!(dest, f, deepcopy(y))
        end
    end
    return nothing
end

function _restore_state!(dest::AbstractDict, src::AbstractDict)
    foreach(key -> delete!(dest, key), setdiff(collect(keys(dest)), keys(src)))
    for (key, y) in src
        x = get(dest, key, nothing)
        _is_updated_in_place(x, y) ? _restore_state!(x, y) : (dest[key] = deepcopy(y))
    end
    return nothing
end

function _restore_state!(dest::AbstractArray, src::AbstractArray)
    dest isa Vector && resize!(dest, length(src))
    copyto!(dest, deepcopy(src))
    return nothing
end

# Whether `y` can be written into the object `x`: a container or a mutable struct of the same type and, for an array that cannot be
# resized, of the same size. Immutable structs are entered: their fields may be mutable (`PoissonVariable`).
_is_updated_in_place(x, y) = typeof(x) === typeof(y) && !isbits(x) && !(x isa Union{AbstractString,Symbol,Type,Module})
_is_updated_in_place(x::AbstractArray, y::AbstractArray) = typeof(x) === typeof(y) && (x isa Vector || size(x) == size(y))

# ---- whole model ----------------------------------------------------------------------------------------------------------------

"""
    gather!(pm::PartitionedModel) -> pm

Write the state of the partitions into the original model: neuron state, structure and weights of the synapses, spikes in flight,
plasticity variables, state of the stimuli and clock. The model can then be continued with `sim!` / `train!`, saved, or partitioned again.

The random stream of the caller is set to that of the model. With `streams = :replay` it is the stream of the serial run, and so are the
results of a continuation. With `streams = :independent`, if the model has private noise, it is a new stream derived from all the streams
of the partitions: the noise of a continuation is independent of the past noise and reproducible for the same seed and number of
partitions. To continue on the same streams, run `pm` again instead.

Not supported with `exchange = :block` for a model with synapses (`ArgumentError`): the partitions hold spikes that the serial model has
delivered to its delay buffers.

With one partition the model already has this state: only the random stream is set.
"""
function gather!(pm::PartitionedModel)
    if pm.nparts == 1                                     # the runs act on the original objects
        copy!(Random.default_rng(), only(pm.parts).rng)
        return pm
    end
    pm.exchange === :block && !isempty(pm.sources) && throw(ArgumentError(
        "gather!: with exchange = :block the spikes in flight are held in the exchange buffers; use exchange = :in_step"))

    for (i, pop) in enumerate(pm.pops)
        _gather_population!(pop, [part.P[i] for part in pm.parts])
    end
    for (k, c) in enumerate(pm.conns)
        _gather_connection!(c, pm, k)
    end
    foreach(_gather_stimulus!, pm.stims, pm.parts[1].S)

    update_time!(pm.time, pm.parts[1].time)
    copy!(Random.default_rng(), _stream_after(pm.parts))
    return pm
end
