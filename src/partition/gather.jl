#=
State of the partitions written back into the original model.

Inputs    a `PartitionedModel` that has run.
Outputs   `merged_weights` (weights of one connection), `gather!` (the original model with the state of the partitions).
=#

"""
    merged_weights(pm::PartitionedModel, k) -> Vector

Current weights of the `k`-th connection of the model, in the order of the weights of the unsliced synapse (columns by presynaptic neuron,
ascending postsynaptic index within a column). With several processes all must call it; process 1 gets the weights, the others `nothing`.
"""
function merged_weights(pm::PartitionedModel, k::Integer)
    synapses, neurons = _slices_of_synapse(pm, k)
    synapses === nothing && return nothing
    return _merge_columns(synapses, map(_current_weights, synapses), _column_order(synapses, neurons))
end

# With the updates that a rule has deferred.
_current_weights(c::SpikingSynapse) = plasticity_value(c, :W)
_current_weights(c) = c.W

# Slices of the `k`-th connection, a synapse, and the neurons of every partition in its postsynaptic population.
_slices_of_synapse(pm::PartitionedModel, k::Integer) =
    _from_all_partitions(part -> _stored_rows(part.C[k]), pm), pm.slices[_target_position(pm, pm.conns[k])]

# ---- connections ----------------------------------------------------------------------------------------------------------------

function _gather_connection!(c::SpikingSynapse, pm::PartitionedModel, k::Integer)
    synapses, neurons = _slices_of_synapse(pm, k)
    pieces = Pieces(length(c.fireI), neurons, synapses)
    any(t -> t.synapse == k, pm.turnovers) && _gather_structure!(c, pieces)
    _gather_fields!(c, synapses, _layout_to_gather(pm, k), pieces)
    invalidate_arrivals!(c)
    return nothing
end

# With an exchange period the delays of the slices are shorter than those of the synapse, and their buffers have fewer slots: the delay parameter of
# the synapse is not gathered but rebuilt (`gather_block.jl`).
function _layout_to_gather(pm::PartitionedModel, k::Integer)
    layout = pm.conn_layouts[k]
    (pm.exchange === :block && layout.roles.param isa PartitionLayout) || return layout
    return PartitionLayout(merge(layout.roles, (; param = Constant())), layout.sends, layout.draws, layout.inferred)
end

function _gather_connection!(c::Union{SpikeRateSynapse,RateReader}, pm::PartitionedModel, k::Integer)
    synapses, neurons = _slices_of_synapse(pm, k)
    _gather_fields!(c, synapses, pm.conn_layouts[k], Pieces(length(c.g), neurons, synapses))
    return nothing
end

_target_position(pm::PartitionedModel, c) = findfirst(p -> p.id == c.targets[:post], pm.pops)

# Structure of a synapse that was rewired. The object `c` and its rules stay the same.
function _gather_structure!(c::SpikingSynapse, pieces::Pieces)
    (; synapses, neurons, order) = pieces
    colptr, I = _merge_colptr(synapses), _merge_targets(synapses, neurons, order)
    W = _merge_columns(synapses, [q.W for q in synapses], order)
    _set_sparse_storage!(c, _rowptr_int32(I, length(c.rowptr) - 1), colptr, I, _column_index(colptr), W)
    invalidate_chunk_ptr!(c.chunkptr)
    return nothing
end

function _gather_connection!(c::AbstractNormalization, pm::PartitionedModel, k::Integer)
    slices = pm.slices[_target_position(pm, c)]
    _gather_fields!(c, [part.C[k] for part in pm.parts], pm.conn_layouts[k], Pieces(sum(length, slices), slices))
    return nothing
end
_gather_connection!(::EmptySynapse, pm::PartitionedModel, k::Integer) = nothing

function _gather_connection!(c::Turnover, pm::PartitionedModel, k::Integer)
    rule = only(t.rule for t in pm.turnovers if t.connection == k)
    copyto!(c.pre, rule.pre)
    copyto!(c.post, rule.post)
    _assign!(c.p_values, rule.p_values)
    _assign!(c.p_rewire, rule.p_rewire)
    return nothing
end

# ---- stimuli --------------------------------------------------------------------------------------------------------------------

# `s`: original stimulus, `parts`: the stimulus of every partition, whose neurons are `neurons`. The state of most stimuli is the same in all of them.
_gather_stimulus!(s, parts, neurons) = _gather_stimulus!(s, first(parts))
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
# resized, of the same size. Immutable structs are entered if only their mutable fields have changed (`PoissonVariable`).
_is_updated_in_place(x, y) = typeof(x) === typeof(y) && !isbits(x) && !(x isa Union{AbstractString,Symbol,Type,Module}) &&
    (ismutable(x) || all(f -> _can_be_written(x, y, f), fieldnames(typeof(x))))
_can_be_written(x, y, f) = !(isdefined(x, f) && isdefined(y, f)) || _same_value(getfield(x, f), getfield(y, f)) ||
                           _is_updated_in_place(getfield(x, f), getfield(y, f))
_is_updated_in_place(x::AbstractArray, y::AbstractArray) = typeof(x) === typeof(y) && (x isa Vector || size(x) == size(y))

# ---- whole model ----------------------------------------------------------------------------------------------------------------

"""
    gather!(pm::PartitionedModel) -> pm

Write the state of the partitions into the original model: neuron state, structure and weights of the synapses, spikes in flight,
plasticity variables, state of the stimuli and of the random populations, clock, the parameters that a `perturbation!` has changed, and the recorded spikes that still wait
for [`merge_records!`](@ref). The model can then be
continued with `sim!` / `train!`, saved, or partitioned again, or the partitions can go on and be gathered again. Until `gather!` the original model holds the state at the
start of the partitioned run, and simulating, partitioning, copying (`modelcopy`) or saving it is an `ArgumentError`; after it the model is saved as a serial one, and a
loaded model can be partitioned and continued (the file holds no random stream, in a serial run neither).

Partitions that are out of date (the model has run without them), whose last run failed, or whose clock was moved by hand are an `ArgumentError`, see
[`run_partitioned!`](@ref). If the partitions have made no step, only the random stream is set.

The random stream of the caller is set to that of the model. With `streams = :replay` it is the stream of the serial run, and so are the
results of a continuation. With `streams = :independent`, if the model has private noise, it is a new stream derived from all the streams
of the partitions: the noise of a continuation is independent of the past noise and reproducible for the same seed and number of
partitions. To continue on the same streams, run `pm` again instead.

With `exchange = :block` the partitions hold the spikes of the last period in their exchange buffers, and their synapses hold delays that are
shorter by the period. The gathered synapses have the state of the serial run: delay buffer, ring of spike lists or, in a multi-receptor synapse with
several delays, queues of synapses, with the spikes of the last period in it (`gather_block.jl`), and the short-term state after these spikes
(`arrival_state.jl`). Spike lists are delivered with the weight at the arrival. A model with spikes in flight can be partitioned again only with
`exchange = :in_step`.

With one partition the model already has this state: only the random stream is set.
"""
function gather!(pm::PartitionedModel)
    _nprocesses(pm) > 1 && return _gather_processes!(pm)
    _check_is_current(pm, "gather!")
    if pm.nparts == 1 || !pm.has_run                      # the runs act on the original objects, or nothing has changed
        copy!(Random.default_rng(), first(pm.parts).rng)
        return pm
    end

    _check_common_values(pm)
    _take_reset!(pm)
    _merge_logs!(pm)                                      # the spikes of runs with `merge = false`
    for (i, pop) in enumerate(pm.pops)
        _gather_fields!(pop, [part.P[i] for part in pm.parts], pm.layouts[i], Pieces(pop.N, pm.slices[i]))
        _reset_rebuilt_state!(pop)
    end
    for (k, c) in enumerate(pm.conns)
        _gather_connection!(c, pm, k)
    end
    for (k, s) in enumerate(pm.stims)
        target = findfirst(p -> p.id == s.targets[:post], pm.pops)
        _gather_stimulus!(s, [part.S[k] for part in pm.parts], pm.slices[target])
    end

    pm.is_perturbed && _gather_parameters!(pm)
    pm.exchange === :block && _deliver_spikes_in_flight!(pm)

    update_time!(pm.time, pm.parts[1].time)
    copy!(Random.default_rng(), _stream_after(pm.parts))
    pm.time.is_in_partitions = false
    return pm
end

# The partitions go to process 1, which writes them into the model as in a single process. The stream of the caller is the same in all processes afterwards.
function _gather_processes!(pm::PartitionedModel)
    transport = pm.processes.transport
    _share_clock!(pm)
    _in_agreement(() -> _check_is_current(pm, "gather!"), transport)
    _or_abort(transport) do
        _take_reset!(pm)
        _merge_logs!(pm)                                  # empties the logs in all processes; `gather!` would empty those of the copies
        whole = _in_one_process(pm)
        whole === nothing || gather!(whole)
        copy!(Random.default_rng(), _broadcast_object(transport, copy(Random.default_rng())))
    end
    pm.time.is_in_partitions = false
    return pm
end
