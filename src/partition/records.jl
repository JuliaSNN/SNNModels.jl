#=
Records of a partitioned run, in the layout of a serial run.

Inputs    the monitors of the original populations; during a run, the state and the spikes of the slices.
Outputs   the records of the original populations. `_mirror_monitors!` sets the monitors of the slices, `_open_records!` and
          `_close_records!` surround a run, `merge_records!` moves the spikes.

Dense variables: the buffer of the original population is sized before the loop, and every partition writes the rows of its own neurons
directly into it: nothing is copied after the run. Two partitions with contiguous slices write to a common cache line only at the bound of their
slices; with scattered neurons they do in every sample.
`:fire`: every partition appends its spikes to a list of its own (`FireLog`); the lists, each sorted by step and neuron, are merged after the run.
Spikes that wait for a merge belong to the record: they are dropped if the record is cleared.
The cost of both is proportional to the samples and spikes of the run, not to those recorded before.
=#

# ---- monitors of the slices -----------------------------------------------------------------------------------------------------

"""
    _mirror_monitors!(q, p, layout, r) -> FireLog or nothing

Set on the slice `q` = neurons `r` of the population `p` the monitors of the dense variables of `p`; returns the log of its spikes if `p` records
them. A monitor that cannot be split by neurons is an `ArgumentError`.
"""
function _mirror_monitors!(q::AbstractPopulation, p::AbstractPopulation, layout::PartitionLayout, r::NeuronList)
    haskey(p.records, :data) || return nothing
    foreach(key -> _check_monitor(p, key, layout), p.records[:data])
    for key in _dense_keys(p)
        # variable of a struct field, e.g. `g` of `synvars_d1`: recorded under a composed name, mapped to (field, variable)
        nested = get(p.records[:meta][:var_map], key, nothing)
        sr = p.records[:sr][key]
        nested === nothing ? monitor!(q, [key]; sr) : monitor!(q, [nested[2]], nested[1]; sr)
    end
    return :fire in p.records[:data] ? FireLog(r) : nothing
end

_dense_keys(p) = filter(!=(:fire), p.records[:data])

function _check_monitor(p::AbstractPopulation, key::Symbol, layout::PartitionLayout)
    refuse(why) = throw(ArgumentError("partition: the monitor of $key of the population $(p.name) is not supported: $why"))
    meta = p.records[:meta]
    haskey(p.records[:indices], key) && refuse("it records a subset of the neurons")
    get(meta[:mode], key, :legacy) === :dense || refuse("its samples are not stored in a dense array of Float32")
    key === :fire && return hasfield(typeof(p), :spikes) ? nothing : refuse("it needs the field `spikes` (`owned_spike_index(N)`)")
    _monitored_role(p, key, layout) isa PerNeuronRole && !isempty(meta[:snapshot_size][key]) || refuse("the variable has no value per neuron")
    return nothing
end

# Role of the variable recorded as `key`: it tells which dimension of the samples is the neurons.
function _monitored_role(p::AbstractPopulation, key::Symbol, layout::PartitionLayout)
    variable = get(p.records[:meta][:var_map], key, nothing)
    if variable !== nothing
        struct_field, name = variable
        role = layout.roles[struct_field]
        # a role given to a `NamedTuple` holds for its entries
        inner = role isa Constant ? role.layout : role
        return inner isa PartitionLayout ? inner.roles[name] : inner
    end
    # a quantity that a model derives while it is recorded (`syn_curr_exc`) has one value per neuron
    return get(layout.roles, key, PerNeuron())
end

# ---- a run ----------------------------------------------------------------------------------------------------------------------

"""
    _open_records!(pm, nsteps, duration)

Before a run of `nsteps` steps: size the buffers of the original populations as the serial simulation does for `duration` (ms), extend those that
would overflow during the run, and point the dense records of the slices to their rows.
"""
function _open_records!(pm::PartitionedModel, nsteps::Int, duration)
    foreach(i -> _check_same_monitors(pm, i), eachindex(pm.pops))
    _drop_cleared_spikes!(pm)                            # a cleared record can be told until its buffer is allocated again
    _allocate_records!(pm.pops, (), (), Float32(pm.dt), Float32(duration))
    for (i, pop) in enumerate(pm.pops)
        slices = [part.P[i] for part in pm.parts]
        haskey(pop.records, :data) || continue
        for key in _dense_keys(pop)
            _ensure_samples!(pop, key, pm.parts[1].time, nsteps)
            role = _monitored_role(pop, key, pm.layouts[i])
            foreach((q, r) -> _open_rows!(q, pop, key, role, r), slices, pm.slices[i])
        end
    end
    foreach(part -> _reserve_logs!(part, pm, nsteps), pm.parts)
    return nothing
end

# The slices were given the monitors of population `i` by `partition`: the dense variables in their records, `:fire` as a log. A monitor
# of a subset of the neurons is always a change, since `partition` refuses it.
function _check_same_monitors(pm::PartitionedModel, i::Int)
    pop, part = pm.pops[i], first(pm.parts)
    monitored = get(pop.records, :data, Symbol[])
    mirrored = copy(get(part.P[i].records, :data, Symbol[]))
    any(log -> first(log) == i, part.firelogs) && push!(mirrored, :fire)

    unchanged = Set(monitored) == Set(mirrored) && !any(key -> haskey(pop.records[:indices], key), monitored)
    unchanged || throw(ArgumentError(
        "run_partitioned!: the monitors of the population $(pop.name) have changed since the call of `partition`"))
    return nothing
end

# Forget the spikes not yet merged whose record was cleared by the user (`clear_records!`, or `clear_monitor!` and `monitor!`). Every run
# allocates at least one slot in the `:fire` buffer of the original population, so an empty buffer means that it was cleared since.
function _drop_cleared_spikes!(pm::PartitionedModel)
    for part in pm.parts, (i, log) in part.firelogs
        records = pm.pops[i].records
        haskey(records, :fire) && !isempty(records[:fire][:times_buf]) || _clear_log!(log)
    end
    return nothing
end

# Room in the buffer of `key` for the samples of the next `nsteps` steps.
function _ensure_samples!(pop::AbstractPopulation, key::Symbol, T::Time, nsteps::Int)
    meta = pop.records[:meta]
    period = meta[:period][key]
    first_step = Int(T.tt[1]) + (get_time(T) > 0)        # a model at time 0 is sampled before its first step
    # the recorder reads the step counter as a Float32
    samples = count(step -> Float32(step) % period == 0, first_step:(Int(T.tt[1])+nsteps))
    missing_samples = samples - meta[:allocated][key]
    missing_samples > 0 && _extend_dense!(pop.records, meta, key, missing_samples)
    return nothing
end

function _open_rows!(q::AbstractPopulation, pop::AbstractPopulation, key::Symbol, role, r::AbstractVector{Int})
    q.records[key] = _sample_rows(role, pop.records[key], r)
    for setting in (:allocated, :period)
        q.records[:meta][setting][key] = pop.records[:meta][setting][key]
    end
    q.records[:start_time][key] = NaN32                  # first sample of this run
    return nothing
end

# The neurons `r` in all the samples of a buffer, whose last dimension is the time.
_sample_rows(::PerNeuron, buffer, r) = view(buffer, r, ntuple(_ -> Colon(), ndims(buffer) - 1)...)
_sample_rows(::PerNeuronColumn, buffer, r) = view(buffer, ntuple(_ -> Colon(), ndims(buffer) - 2)..., r, :)

# Room for the spikes that the buffers of the original populations expect, shared equally among the partitions.
function _reserve_logs!(part::Partition, pm::PartitionedModel, nsteps::Int)
    for (i, log) in part.firelogs
        expected = get(pm.pops[i].records[:meta][:allocated], :fire, 0) ÷ pm.nparts
        # more capacity, so that the loop does not allocate; the lengths are unchanged
        reserve!(x, n) = sizehint!(x, length(x) + n; shrink = false)
        reserve!(log.neurons, expected)
        foreach(x -> reserve!(x, min(expected, nsteps + 1)), (log.steps, log.times, log.last))
    end
    return nothing
end

# Record the slices of a partition at the time `T`: dense variables into the rows of the original buffers, spikes into the logs.
function _record_partition!(part::Partition, T::Time)
    for p in part.P
        record!(p, T)
        nothing                       # keeps the value of `record!` from being boxed
    end
    for (i, log) in part.firelogs
        _log_spikes!(log, part.P[i], T)
    end
    return nothing
end

# After a run: the samples written by the partitions become part of the records of the original populations. The times of the `:fire` record
# are set here too, whether its spikes are merged now or later.
function _close_records!(pm::PartitionedModel)
    for (i, log) in first(pm.parts).firelogs             # all the partitions logged the same steps
        _extend_sample_times!(pm.pops[i], :fire, log.start_time, log.end_time)
    end
    for (pop, q) in zip(pm.pops, first(pm.parts).P)      # all the slices took the same samples
        haskey(pop.records, :data) || continue
        for key in _dense_keys(pop)
            pop.records[:meta][:allocated][key] = q.records[:meta][:allocated][key]
            _extend_sample_times!(pop, key, q.records[:start_time][key], get(q.records[:end_time], key, NaN32))
        end
    end
    return nothing
end

# The first run sets the start of a record, every run its end; `start` is `NaN` when nothing was sampled.
function _extend_sample_times!(pop, key::Symbol, start, stop)
    isnan(start) && return nothing
    isnan(get(pop.records[:start_time], key, NaN32)) && (pop.records[:start_time][key] = start)
    pop.records[:end_time][key] = stop
    return nothing
end

# ---- merge of the spikes --------------------------------------------------------------------------------------------------------

"""
    merge_records!(pm::PartitionedModel)

Append the spikes logged by the partitions to the `:fire` records of the original populations, by ascending time and neuron as in a serial run,
and empty the logs. A run does it at its end unless it is called with `merge = false`. The samples of the other variables are written into the
original records during the run and need no merge. Spikes whose record was cleared (`clear_records!` on the original population) are
discarded, as the rest of the record.
"""
function merge_records!(pm::PartitionedModel)
    _drop_cleared_spikes!(pm)
    for (i, pop) in enumerate(pm.pops)
        logs = FireLog[log for part in pm.parts for (k, log) in part.firelogs if k == i]
        isempty(logs) && continue
        :fire in get(pop.records, :data, ()) && _append_spikes!(pop, logs, _in_order(pm.slices[i]))
        foreach(_clear_log!, logs)
    end
    return nothing
end

# Merge of the logs, which are sorted by step and, within a step, by neuron. `in_order`: the slices follow one another in the population, so the
# spikes of a step do too; otherwise they are merged by neuron. The spikes of one step have the same time.
function _append_spikes!(pop::AbstractPopulation, logs::Vector{FireLog}, in_order::Bool)
    meta = pop.records[:meta]
    total = sum(log -> length(log.neurons), logs)
    total == 0 && return nothing

    times, neurons, n = _fire_slots!(pop.records[:fire], meta, meta[:allocated], total)
    next = ones(Int, length(logs))                       # position in `steps` of the first step of each log not yet merged
    buffer = MergeBuffer(in_order ? 0 : pop.N, length(logs))
    merged = 0
    while merged < total
        step = minimum(k -> next[k] > length(logs[k].steps) ? typemax(Int32) : logs[k].steps[next[k]], eachindex(logs))
        start = n + merged + 1
        for (k, log) in enumerate(logs)
            if next[k] <= length(log.steps) && log.steps[next[k]] == step
                merged += _copy_step!(times, neurons, n + merged, log, next[k])
                next[k] += 1
            end
            buffer.ends[k] = n + merged                  # no entry if the log has no spike in this step
        end
        in_order || _merge_runs!(neurons, buffer.spare, start, buffer.ends, length(logs))
    end
    meta[:allocated][:fire] -= total
    return nothing
end

# Copy the spikes of the `k`-th step of `log` after the position `n`; returns their number.
function _copy_step!(times, neurons, n::Int, log::FireLog, k::Int)
    first_spike = k == 1 ? 1 : log.last[k-1] + 1
    count = log.last[k] - first_spike + 1
    copyto!(neurons, n + 1, log.neurons, first_spike, count)
    @inbounds fill!(view(times, (n+1):(n+count)), log.times[k])
    return count
end
