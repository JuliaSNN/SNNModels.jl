#=
Records of a partitioned run, in the layout of a serial run.

Inputs    the recorded variables of the original populations (`monitors.jl`); during a run, the state and the spikes of the slices.
Outputs   the records of the original populations. `_open_records!` and `_close_records!` surround a run, `merge_records!` moves the spikes.

Dense variables: the buffer of the original population is sized before the loop, and every partition writes the rows of its own neurons
directly into it: nothing is copied after the run. Two partitions with contiguous slices write to a common cache line only at the bound of their
slices; with scattered neurons they do in every sample.
Other variables (numbers that are not `Float32`, lists of rows of a matrix, vectors of vectors): the slices keep their samples during the run, in vectors as the
serial recorder; the samples are put together after it.
`:fire`: every partition appends its spikes to a list of its own (`FireLog`); the lists, each sorted by step and neuron, are merged after the run.
Spikes that wait for a merge belong to the record: they are dropped if the record is cleared.
The cost of both is proportional to the samples and spikes of the run, not to those recorded before.
=#

# ---- a run ----------------------------------------------------------------------------------------------------------------------

"""
    _open_records!(pm, nsteps, duration)

Before a run of `nsteps` steps: size the buffers of the original populations as the serial simulation does for `duration` (ms), extend those that
would overflow during the run, and point the dense records of the slices to their rows.
"""
function _open_records!(pm::PartitionedModel, nsteps::Int, duration)
    foreach(i -> _check_same_monitors(pm, i), eachindex(pm.pops))
    _drop_cleared_spikes!(pm)                            # a cleared record can be told until its buffer is allocated again
    foreach(pop -> _follow_records!(pop, ClockReading(pm.parts[1].time), get_time(pm.parts[1].time)), pm.pops)
    _allocate_records!(pm.pops, (), (), pm.dt, duration)
    for (i, pop) in enumerate(pm.pops), variable in pm.monitors[i]
        variable.dense && _ensure_samples!(pop, variable.key, pm.parts[1].time, nsteps)
        for (part, rows) in zip(pm.parts, variable.rows)
            rows === nothing || _open_rows!(part.P[i], pop, variable, rows)
        end
    end
    for part in pm.parts, (i, log) in part.firelogs
        log.end_time = get(pm.pops[i].records[:end_time], :fire, NaN)
    end
    foreach(part -> _reserve_logs!(part, pm, nsteps), pm.parts)
    return nothing
end

# The slices were given the monitors of population `i` by `partition`.
function _check_same_monitors(pm::PartitionedModel, i::Int)
    _monitor_settings(pm.pops[i]) == pm.monitor_settings[i] || throw(ArgumentError(
        "run_partitioned!: the monitors of the population $(pm.pops[i].name) have changed since the call of `partition`"))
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
    before = get_step(T) - (get_time(T) == 0)            # a model at time 0 is sampled before its first step
    samples = fld(get_step(T) + nsteps, period) - fld(before, period)
    missing_samples = samples - meta[:allocated][key]
    missing_samples > 0 && _extend_dense!(pop.records, meta, key, missing_samples)
    return nothing
end

# Prepare the record of `variable` in the slice `q`, which writes the rows `rows` of every sample.
function _open_rows!(q::AbstractPopulation, pop::AbstractPopulation, variable::MonitoredVariable, rows)
    (; key) = variable
    if variable.dense
        q.records[key] = _sample_rows(variable.role, pop.records[key], rows)
        for setting in (:allocated, :period)
            q.records[:meta][setting][key] = pop.records[:meta][setting][key]
        end
    else
        q.records[:sr][key] = pop.records[:sr][key]
    end
    q.records[:start_time][key] = NaN                    # first sample of this run
    q.records[:end_time][key] = get(pop.records[:end_time], key, NaN)       # the sample at time 0 is not taken twice
    return nothing
end

# The rows `r` in all the samples of a buffer, whose last dimension is the time.
_sample_rows(::PerNeuron, buffer, r) = view(buffer, r, ntuple(_ -> Colon(), ndims(buffer) - 1)...)
_sample_rows(::PerNeuronColumn, buffer, r) = view(buffer, ntuple(_ -> Colon(), ndims(buffer) - 2)..., r, :)
_sample_rows(::Shared, buffer, r) = buffer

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

# Record the slices of a partition at the time `T`: dense variables into the rows of the original buffers, spikes into the logs. `first_sample`: the sample
# before the first step. The records of the original populations follow the clock once per run (`_open_records!`), those of the slices hold no time.
function _record_partition!(part::Partition, T::Time, first_sample::Bool = false)
    for p in part.P
        isempty(p.records) || _record!(p, T, first_sample)
        nothing                       # keeps the value of `_record!` from being boxed
    end
    for (i, log) in part.firelogs
        _log_spikes!(log, part.P[i], T, first_sample)
    end
    return nothing
end

# After a run: the samples taken by the partitions become part of the records of the original populations. The times of the `:fire` record
# are set here too, whether its spikes are merged now or later.
function _close_records!(pm::PartitionedModel)
    for (i, log) in first(pm.parts).firelogs             # all the partitions logged the same steps
        _extend_sample_times!(pm.pops[i], :fire, log.start_time, log.end_time)
    end
    for (i, pop) in enumerate(pm.pops), variable in pm.monitors[i]
        _close_variable!(pop, variable, [part.P[i].records for part in pm.parts])
    end
    clock = pm.parts[1].time                             # the time of the last recorded step
    foreach(pop -> _follow_records!(pop, ClockReading(clock), get_time(clock)), pm.pops)
    return nothing
end

# `records`: those of the slices. The partitions that record the variable took their samples at the same steps.
function _close_variable!(pop::AbstractPopulation, variable::MonitoredVariable, records)
    (; key, rows) = variable
    recording = findall(!isnothing, rows)
    one = records[first(recording)]
    if variable.dense
        pop.records[:meta][:allocated][key] = one[:meta][:allocated][key]
    else
        _append_samples!(pop.records[key], variable, [records[p][key] for p in recording], rows[recording])
        foreach(p -> empty!(records[p][key]), recording)
    end
    _extend_sample_times!(pop, key, one[:start_time][key], get(one[:end_time], key, NaN))
    return nothing
end

# Samples that are not columns of an array: each is put together from its parts, `samples[k][s]` being the rows `rows[k]` of sample `s`.
function _append_samples!(record::Vector, variable::MonitoredVariable, samples, rows)
    (; role, count) = variable
    role isa Shared && return append!(record, only(samples))
    for s in eachindex(first(samples))
        part = first(samples)[s]
        whole = similar(part, role isa PerNeuron ? (count, size(part)[2:end]...) : (size(part)[1:(end-1)]..., count))
        foreach((samples_of_part, r) -> _rows(role, whole, r) .= samples_of_part[s], samples, rows)
        push!(record, whole)
    end
    return record
end

# The first run sets the start of a record, every run its end; `start` is `NaN` when nothing was sampled.
function _extend_sample_times!(pop, key::Symbol, start, stop)
    isnan(start) && return nothing
    start_time, end_time = _sample_times!(pop.records, :start_time), _sample_times!(pop.records, :end_time)
    isnan(get(start_time, key, NaN)) && (start_time[key] = start)
    end_time[key] = stop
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
    pm.nparts > 1 && _is_reset(pm) ? _take_reset!(pm) : _merge_logs!(pm)
    return nothing
end

function _merge_logs!(pm::PartitionedModel)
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

    # with a recorded subset the logs hold places in its list: ascending in a log only if the list is
    subset = first(logs).subset
    ascending = subset === nothing || subset.is_ascending

    times, neurons, n = _fire_slots!(pop.records[:fire], meta, meta[:allocated], total)
    next = ones(Int, length(logs))                       # position in `steps` of the first step of each log not yet merged
    buffer = MergeBuffer(in_order || !ascending ? 0 : pop.N, length(logs))
    merged = 0
    while merged < total
        step = minimum(k -> next[k] > length(logs[k].steps) ? typemax(Int64) : logs[k].steps[next[k]], eachindex(logs))
        start = n + merged + 1
        for (k, log) in enumerate(logs)
            if next[k] <= length(log.steps) && log.steps[next[k]] == step
                merged += _copy_step!(times, neurons, n + merged, log, next[k])
                next[k] += 1
            end
            buffer.ends[k] = n + merged                  # no entry if the log has no spike in this step
        end
        if !ascending
            sort!(view(neurons, start:(n+merged)))
        elseif !in_order
            _merge_runs!(neurons, buffer.spare, start, buffer.ends, length(logs))
        end
    end

    subset === nothing || map!(place -> subset.neurons[place], view(neurons, (n+1):(n+total)), view(neurons, (n+1):(n+total)))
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
