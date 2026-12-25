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
    components = _recorded_components(pm)
    _drop_cleared_spikes!(pm)                            # a cleared record can be told until its buffer is allocated again
    clock = ClockReading(pm.parts[1].time)
    foreach(component -> _follow_records!(component.original, clock, get_time(pm.parts[1].time)), components)
    _allocate_records!(pm.pops, pm.conns, pm.stims, pm.dt, duration)
    for (; original, variables, forms) in components, variable in variables
        variable.dense && _ensure_samples!(original, variable.key, pm.parts[1].time, nsteps)
        for (form, rows) in zip(forms, view(variable.rows, pm.processes.own))
            rows === nothing || _open_rows!(form, original, variable, rows)
        end
    end
    for part in pm.parts, (i, log) in part.firelogs
        log.end_time = get(pm.pops[i].records[:end_time], :fire, NaN)
    end
    foreach(part -> _reserve_logs!(part, pm, nsteps), pm.parts)
    return nothing
end

"""
    _recorded_components(pm) -> [(; original, variables, forms, settings)]

The components of the model: populations, connections and stimuli, with their `MonitoredVariable`s, their forms in the partitions and the
monitors that they had at the call of `partition`.
"""
function _recorded_components(pm::PartitionedModel)
    component(original, variables, forms, settings) = (; original, variables, forms, settings)
    out = NamedTuple[]
    for (i, pop) in enumerate(pm.pops)
        push!(out, component(pop, pm.monitors[i], Any[part.P[i] for part in pm.parts], pm.monitor_settings[i]))
    end
    for (k, c) in enumerate(pm.conns)
        push!(out, component(c, pm.conn_monitors[k], Any[part.C[k] for part in pm.parts], pm.conn_monitor_settings[k]))
    end
    for (k, s) in enumerate(pm.stims)
        push!(out, component(s, pm.stim_monitors[k], Any[part.S[k] for part in pm.parts], pm.stim_monitor_settings[k]))
    end
    return out
end

# The slices were given the monitors of the component `original` by `partition`.
function _check_same_monitors(original, settings)
    _monitor_settings(original) == settings || throw(ArgumentError(
        "run_partitioned!: the monitors of $(_owner_description(original)) have changed since the call of `partition`"))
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
function _ensure_samples!(pop, key::Symbol, T::Time, nsteps::Int)
    meta = pop.records[:meta]
    period = meta[:period][key]
    before = get_step(T) - (get_time(T) == 0)            # a model at time 0 is sampled before its first step
    samples = fld(get_step(T) + nsteps, period) - fld(before, period)
    missing_samples = samples - meta[:allocated][key]
    missing_samples > 0 && _extend_dense!(pop.records, meta, key, missing_samples)
    return nothing
end

# Prepare the record of `variable` in the slice `q`, which writes the rows `rows` of every sample.
function _open_rows!(form, pop, variable::MonitoredVariable, rows)
    (; key) = variable
    q = _recorder_of(form, key)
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
# before the first step. The records of the original components follow the clock once per run (`_open_records!`), those of the slices hold no time.
# The connections and stimuli record themselves after their update in the steps (the loop of the serial simulation does it); only the sample before the
# first step is taken here, for all the components, as `record_zero!` does.
function _record_partition!(part::Partition, T::Time, first_sample::Bool = false)
    for p in part.P
        isempty(p.records) || _record!(p, T, first_sample)
        nothing                       # keeps the value of `_record!` from being boxed
    end
    for (i, log) in part.firelogs
        _log_spikes!(log, part.P[i], T, first_sample)
    end
    first_sample && foreach(x -> _record_first_sample!(x, T), Iterators.flatten((part.C, part.S)))
    return nothing
end

_record_first_sample!(x, T::Time) = isempty(getfield(x, :records)) ? nothing : (_record!(x, T, true); nothing)

# After a run: the samples taken by the partitions become part of the records of the original populations. The times of the `:fire` record
# are set here too, whether its spikes are merged now or later.
function _close_records!(pm::PartitionedModel)
    for (i, log) in first(pm.parts).firelogs             # all the partitions logged the same steps
        _extend_sample_times!(pm.pops[i], :fire, log.start_time, log.end_time)
    end
    components = _recorded_components(pm)
    remote = _records_of_other_processes(pm, components)
    for (c, (; original, variables, forms)) in enumerate(components), variable in variables
        records = Vector{Any}(undef, pm.nparts)
        records[pm.processes.own] = [_recorder_of(form, variable.key).records for form in forms]
        for (p, held) in remote
            records[p] = get(held, (c, variable.key), nothing)
            variable.dense && records[p] !== nothing && _write_rows!(original, variable, records[p], variable.rows[p])
        end
        _close_variable!(original, variable, records)
        # a view of the whole buffer must not travel with the partition to the other processes (`_in_one_process`); the next run makes it again
        _nprocesses(pm) > 1 && variable.dense && foreach(record -> record[variable.key] = Float32[], records[pm.processes.own])
    end
    clock = pm.parts[1].time                             # the time of the last recorded step
    foreach(component -> _follow_records!(component.original, ClockReading(clock), get_time(clock)), components)
    return nothing
end

# The samples that the partitions of the other processes took in this run: partition => ((position of the component, variable) => record). The records have
# the entries that `_close_variable!` reads. Collective.
function _records_of_other_processes(pm::PartitionedModel, components)
    (_nprocesses(pm) == 1 || all(component -> isempty(component.variables), components)) && return Pair{Int,Dict{Tuple{Int,Symbol},Any}}[]
    own = map(enumerate(pm.processes.own)) do (k, p)
        held = Dict{Tuple{Int,Symbol},Any}()
        for (c, (; original, variables, forms)) in enumerate(components), variable in variables
            variable.rows[p] === nothing && continue
            (; key) = variable
            records = _recorder_of(forms[k], key).records
            left = variable.dense ? records[:meta][:allocated][key] : 0
            samples = variable.dense ? Array(_samples_of_run(records[key], original.records[:meta][:allocated][key], left)) : records[key]
            held[(c, key)] = Dict{Symbol,Any}(:meta => Dict(:allocated => Dict(key => left)), key => samples, :start_time => Dict(key => records[:start_time][key]),
                                              :end_time => Dict(key => get(records[:end_time], key, NaN)))
        end
        p => held
    end
    processes = _allgather_objects(pm.processes.transport, own)
    return reduce(vcat, (parts for (q, parts) in enumerate(processes) if q != _process(pm.processes.transport)))
end

# The samples of a dense buffer that were written since `before` were free, when `left` are.
_samples_of_run(buffer, before::Integer, left::Integer) = selectdim(buffer, ndims(buffer), (size(buffer, ndims(buffer))-before+1):(size(buffer, ndims(buffer))-left))

# Samples of a partition of another process, written into its rows of the original buffer. Before `_close_variable!`, which counts them.
function _write_rows!(original, variable::MonitoredVariable, records, rows)
    (; key, role) = variable
    buffer = _sample_rows(role, original.records[key], rows)
    _samples_of_run(buffer, original.records[:meta][:allocated][key], records[:meta][:allocated][key]) .= records[key]
    return nothing
end

# `records`: those of the forms of the component in the partitions. The partitions that record the variable took their samples at the same steps.
function _close_variable!(pop, variable::MonitoredVariable, records)
    (; key, rows) = variable
    recording = findall(!isnothing, rows)
    one = records[first(recording)]
    if variable.dense
        pop.records[:meta][:allocated][key] = one[:meta][:allocated][key]
    else
        _append_samples!(pop.records[key], variable, [records[p][key] for p in recording], rows[recording], pop)
        foreach(p -> empty!(records[p][key]), recording)
    end
    _extend_sample_times!(pop, key, one[:start_time][key], get(one[:end_time], key, NaN))
    return nothing
end

# Samples that are not columns of an array: each is put together from its parts, `samples[k][s]` being the rows `rows[k]` of sample `s`.
function _append_samples!(record::Vector, variable::MonitoredVariable, samples, rows, component)
    (; role, count) = variable
    role isa Shared && return append!(record, only(samples))
    # the number of neurons of the whole component, not that of the slice that recorded it
    role isa NeuronCount && return append!(record, fill(get_model_field(component, variable.key, component.records[:meta][:var_map], Time()), length(only(samples))))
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
and empty the logs. A run does it at its end unless it is called with `merge = false`, and `gather!` does it too. The samples of the other variables are written into the
original records during the run and need no merge. Spikes whose record was cleared (`clear_records!` on the original population) are
discarded, as the rest of the record. Spikes of partitions that are out of date or failed (see [`run_partitioned!`](@ref)) are an `ArgumentError`.
"""
function merge_records!(pm::PartitionedModel)
    is_empty(part) = all(((_, log),) -> isempty(log.neurons), part.firelogs)
    pm.status === :ready && all(is_empty, pm.parts) && return nothing
    _check_is_current(pm, "merge_records!")
    _is_reset(pm) ? _take_reset!(pm) : _merge_logs!(pm)
    return nothing
end

function _merge_logs!(pm::PartitionedModel)
    _drop_cleared_spikes!(pm)
    isempty(first(pm.parts).firelogs) && return nothing                # the same in all partitions
    all_logs = _from_all_partitions(part -> part.firelogs, pm)
    for (i, pop) in enumerate(pm.pops)
        logs = FireLog[log for firelogs in all_logs for (k, log) in firelogs if k == i]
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
