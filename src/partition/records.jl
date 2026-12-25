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
would overflow during the run, and point the dense records of the slices to their rows. The partitions of the other processes write into buffers of their own, with room
for the samples of this run, which go to process 1 at its end.
"""
function _open_records!(pm::PartitionedModel, nsteps::Int, duration)
    components = _recorded_components(pm)
    opened = _broadcast_object(pm.processes.transport, _holds_model(pm) ? _open_originals!(pm, components, nsteps, duration) : nothing)
    for (c, (; original, variables, forms)) in enumerate(components), variable in variables
        settings = opened.variables[(c, variable.key)]
        for (form, rows) in zip(forms, view(variable.rows, pm.processes.own))
            rows === nothing && continue
            buffer = !variable.dense ? nothing : _holds_model(pm) ? _sample_rows(variable.role, original.records[variable.key], rows) :
                     _buffer_of_rows(variable.role, settings, rows)
            _open_rows!(form, variable, settings, buffer)
        end
    end
    for part in pm.parts, (i, log) in part.firelogs
        (; is_cleared, end_time, allocated) = opened.fire[i]
        is_cleared && _clear_log!(log)
        log.end_time = end_time
        _reserve_log!(log, allocated ÷ pm.nparts, nsteps)
    end
    return nothing
end

# Prepare the records of the original components for a run. Returns what the partitions, also those of other processes, have to know of them: the state of the record of
# every variable, by the position of its component, and that of the spikes of every population.
function _open_originals!(pm::PartitionedModel, components, nsteps::Int, duration)
    is_cleared = map(_is_fire_cleared, pm.pops)          # can be told until the buffer is allocated again
    clock = ClockReading(pm.parts[1].time)
    foreach(component -> _follow_records!(component.original, clock, get_time(pm.parts[1].time)), components)
    _allocate_records!(pm.pops, pm.conns, pm.stims, pm.dt, duration)

    states = Dict{Tuple{Int,Symbol},Any}()
    for (c, (; original, variables)) in enumerate(components), variable in variables
        (; key, dense) = variable
        dense && _ensure_samples!(original, key, pm.parts[1].time, nsteps)
        records = original.records
        buffer = dense ? (; allocated = records[:meta][:allocated][key], period = records[:meta][:period][key], size = size(records[key])) : (;)
        states[(c, key)] = (; sr = records[:sr][key], end_time = get(records[:end_time], key, NaN), buffer...)
    end
    fire = map(pm.pops, is_cleared) do pop, is_cleared
        :fire in get(pop.records, :data, ()) || return (; is_cleared, end_time = NaN, allocated = 0)
        (; is_cleared, end_time = Float64(get(pop.records[:end_time], :fire, NaN)), allocated = Int(get(pop.records[:meta][:allocated], :fire, 0)))
    end
    return (; variables = states, fire)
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

# Whether the `:fire` record of a population was cleared by the user (`clear_records!`, or `clear_monitor!` and `monitor!`), with which the spikes not yet merged are to be
# forgotten. Every run allocates at least one slot in its buffer, so an empty buffer means that it was cleared since.
_is_fire_cleared(pop) = !(haskey(pop.records, :fire) && !isempty(pop.records[:fire][:times_buf]))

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

# Prepare the record of `variable` in a slice. The record of the original component is in the state `settings`; `buffer` takes the samples, if they are dense.
function _open_rows!(form, variable::MonitoredVariable, settings, buffer)
    (; key) = variable
    q = _recorder_of(form, key)
    if variable.dense
        q.records[key] = buffer
        q.records[:meta][:allocated][key] = settings.allocated
        q.records[:meta][:period][key] = settings.period
    else
        q.records[:sr][key] = settings.sr
    end
    q.records[:start_time][key] = NaN                    # first sample of this run
    q.records[:end_time][key] = settings.end_time        # the sample at time 0 is not taken twice
    return nothing
end

# The rows `r` in all the samples of a buffer, whose last dimension is the time.
_sample_rows(::PerNeuron, buffer, r) = view(buffer, r, ntuple(_ -> Colon(), ndims(buffer) - 1)...)
_sample_rows(::PerNeuronColumn, buffer, r) = view(buffer, ntuple(_ -> Colon(), ndims(buffer) - 2)..., r, :)
_sample_rows(::Shared, buffer, r) = buffer

# Buffer for the rows `r` alone, with room for as many samples as are free in that of the original component.
function _buffer_of_rows(role, settings, r)
    sizes = settings.size[1:(end-1)]                     # of a sample
    rows = role isa PerNeuron ? (length(r), sizes[2:end]...) : role isa PerNeuronColumn ? (sizes[1:(end-1)]..., length(r)) : sizes
    return Array{Float32}(undef, rows..., settings.allocated)
end

# Room for `expected` more spikes, the share of a partition of those that the buffer of the population expects.
function _reserve_log!(log::FireLog, expected::Int, nsteps::Int)
    # more capacity, so that the loop does not allocate; the lengths are unchanged
    reserve!(x, n) = sizehint!(x, length(x) + n; shrink = false)
    reserve!(log.neurons, expected)
    foreach(x -> reserve!(x, min(expected, nsteps + 1)), (log.steps, log.times, log.last))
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
    components = _recorded_components(pm)
    remote = _records_of_other_processes(pm, components)
    _holds_model(pm) || return _empty_records!(pm, components)

    for (i, log) in first(pm.parts).firelogs             # all the partitions logged the same steps
        _extend_sample_times!(pm.pops[i], :fire, log.start_time, log.end_time)
    end
    for (c, (; original, variables, forms)) in enumerate(components), variable in variables
        records = Vector{Any}(undef, pm.nparts)
        records[pm.processes.own] = [_recorder_of(form, variable.key).records for form in forms]
        for (p, held) in remote
            records[p] = get(held, (c, variable.key), nothing)
            variable.dense && records[p] !== nothing && _write_rows!(original, variable, records[p], variable.rows[p])
        end
        _close_variable!(original, variable, records)
    end
    clock = pm.parts[1].time                             # the time of the last recorded step
    foreach(component -> _follow_records!(component.original, ClockReading(clock), get_time(clock)), components)
    return nothing
end

# In process 1, the samples that the partitions of the other processes took in this run: partition => ((position of the component, variable) => record). The records
# have the entries that `_close_variable!` reads. Collective.
function _records_of_other_processes(pm::PartitionedModel, components)
    none = Pair{Int,Dict{Tuple{Int,Symbol},Any}}[]
    (_nprocesses(pm) == 1 || all(component -> isempty(component.variables), components)) && return none
    own = _holds_model(pm) ? none : [p => _samples_to_send(components, k, p) for (k, p) in enumerate(pm.processes.own)]
    processes = _gather_objects(pm.processes.transport, own)
    return processes === nothing ? none : reduce(vcat, processes)
end

# The samples of the `k`-th partition of this process, which is partition `p` of the model.
function _samples_to_send(components, k::Int, p::Int)
    held = Dict{Tuple{Int,Symbol},Any}()
    for (c, (; variables, forms)) in enumerate(components), variable in variables
        variable.rows[p] === nothing && continue
        (; key) = variable
        records = _recorder_of(forms[k], key).records
        left = variable.dense ? records[:meta][:allocated][key] : 0
        samples = variable.dense ? Array(_samples_of_run(records[key], size(records[key], ndims(records[key])), left)) : records[key]
        held[(c, key)] = Dict{Symbol,Any}(:meta => Dict(:allocated => Dict(key => left)), key => samples, :start_time => Dict(key => records[:start_time][key]),
                                          :end_time => Dict(key => get(records[:end_time], key, NaN)))
    end
    return held
end

# The samples of this process have been sent.
function _empty_records!(pm::PartitionedModel, components)
    for (; variables, forms) in components, variable in variables, (form, rows) in zip(forms, view(variable.rows, pm.processes.own))
        rows === nothing && continue
        records = _recorder_of(form, variable.key).records
        variable.dense ? (records[variable.key] = Float32[]) : empty!(records[variable.key])
    end
    return nothing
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
    _share_clock!(pm)
    is_empty(part) = all(((_, log),) -> isempty(log.neurons), part.firelogs)
    _nprocesses(pm) == 1 && pm.status === :ready && all(is_empty, pm.parts) && return nothing
    _in_agreement(() -> _check_is_current(pm, "merge_records!"), pm.processes.transport)
    _or_abort(() -> _is_reset(pm) ? _take_reset!(pm) : _merge_logs!(pm), pm.processes.transport)
    return nothing
end

# With several processes the logs go to process 1. They are emptied in all of them.
function _merge_logs!(pm::PartitionedModel)
    isempty(first(pm.parts).firelogs) && return nothing                # the same in all partitions
    all_logs = _from_all_partitions(part -> part.firelogs, pm)
    if all_logs !== nothing
        for (i, pop) in enumerate(pm.pops)
            logs = FireLog[log for firelogs in all_logs for (k, log) in firelogs if k == i]
            isempty(logs) || _is_fire_cleared(pop) || _append_spikes!(pop, logs, _in_order(pm.slices[i]))
        end
    end
    foreach(part -> foreach(((_, log),) -> _clear_log!(log), part.firelogs), pm.parts)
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
