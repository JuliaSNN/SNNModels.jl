#=
Records of a partitioned run. The slices record like ordinary populations; `merge_records!` moves their samples into the records of the
original populations, in the layout of a serial run.

Inputs    the monitors of the original populations; after a run, the records of the slices.
Outputs   `_mirror_monitors!`, `merge_records!`.
=#

# ---- monitors of the slices -----------------------------------------------------------------------------------------------------

# Set on the slice `q` the monitors of the original population `p`.
function _mirror_monitors!(p::AbstractPopulation, q::AbstractPopulation)
    haskey(p.records, :data) || return nothing
    for key in p.records[:data]
        haskey(p.records[:indices], key) && throw(ArgumentError(
            "partition: the monitor of $key on a subset of the neurons of $(p.name) is not supported"))
        key === :fire ? _mirror_fire_monitor!(p, q) : _mirror_variable_monitor!(p, q, key)
    end
    return nothing
end

function _mirror_fire_monitor!(p, q)
    rate = get(p.records[:meta][:monitor_rate], :fire, nothing)
    rate === nothing ? monitor!(q, :fire) : monitor!(q, :fire; monitor_rate = rate * Hz)
    return nothing
end

function _mirror_variable_monitor!(p, q, key::Symbol)
    settings = (sr = p.records[:sr][key], monitor_time = get(p.records[:meta][:monitor_time], key, nothing))
    # variable of a struct field, e.g. `g` of `synvars_d1`: recorded under a composed name, mapped to (field, variable)
    nested = get(p.records[:meta][:var_map], key, nothing)
    nested === nothing ? monitor!(q, [key]; settings...) : monitor!(q, [nested[2]], nested[1]; settings...)
    return nothing
end

# ---- merge ----------------------------------------------------------------------------------------------------------------------

"""
    merge_records!(pm::PartitionedModel)

Move the samples recorded by the partitions into the records of the original populations, in the layout of a serial run: `:fire` events
by ascending time and neuron, dense variables with the slices stacked along the neuron axis. Samples of previous runs are kept, the
records of the partitions are emptied.
"""
function merge_records!(pm::PartitionedModel)
    for (i, pop) in enumerate(pm.pops)
        haskey(pop.records, :data) || continue
        locals = [part.P[i] for part in pm.parts]
        for key in pop.records[:data]
            key === :fire ? _merge_fire!(pop, locals, pm.slices[i]) : _merge_dense!(pop, locals, key)
            _merge_sample_times!(pop, locals, key)
        end
    end
    return nothing
end

function _merge_sample_times!(pop, locals, key::Symbol)
    recorded(field) = filter(!isnan, [get(q.records[field], key, NaN32) for q in locals])
    starts, ends = recorded(:start_time), recorded(:end_time)
    if !isempty(starts) && isnan(get(pop.records[:start_time], key, NaN32))      # the first run sets the start
        pop.records[:start_time][key] = minimum(starts)
    end
    isempty(ends) || (pop.records[:end_time][key] = maximum(ends))
    return nothing
end

# Number of events written in a `:fire` record; the buffers have unwritten slots at their end.
_written_events(p) = length(p.records[:fire][:times_buf]) - get(p.records[:meta][:allocated], :fire, 0)

function _merge_fire!(pop, locals, slices)
    times, neurons = Float32[], Int[]
    for (q, r) in zip(locals, slices)
        record = q.records[:fire]
        written = 1:_written_events(q)
        append!(times, view(record[:times_buf], written))
        append!(neurons, view(record[:neurons_buf], written) .+ (first(r) - 1))
        q.records[:meta][:allocated][:fire] = length(record[:times_buf])         # emptied
    end

    # stable sort by time: within a step the events keep the order of the slices, i.e. ascending neurons
    order = sortperm(times; alg = MergeSort)
    record = pop.records[:fire]
    previous = 1:_written_events(pop)
    record[:times_buf] = vcat(record[:times_buf][previous], times[order])
    record[:neurons_buf] = vcat(record[:neurons_buf][previous], neurons[order])
    pop.records[:meta][:allocated][:fire] = 0
    return nothing
end

# The dimensions of a dense record are (neuron, inner dimensions..., time); `allocated` counts the unwritten columns.
function _merge_dense!(pop, locals, key::Symbol)
    meta = pop.records[:meta]
    get(meta[:mode], key, :legacy) === :dense || throw(ArgumentError("merge_records!: record $key is not a dense record"))
    buffers = [q.records[key] for q in locals]
    nd = ndims(first(buffers))
    nd >= 2 || throw(ArgumentError("merge_records!: record $key has no neuron axis"))

    columns = size(first(buffers), nd)
    unwritten = first(locals).records[:meta][:allocated][key]
    shape = (sum(size(b, 1) for b in buffers), size(first(buffers))[2:nd-1]...)

    # samples of the previous runs, then the columns of this run
    old = pop.records[key]
    keeps_old = old isa AbstractArray && ndims(old) == nd && size(old)[1:nd-1] == shape
    nold = keeps_old ? size(old, nd) - get(meta[:allocated], key, 0) : 0
    merged = Array{Float32}(undef, shape..., nold + columns)
    nold > 0 && (selectdim(merged, nd, 1:nold) .= selectdim(old, nd, 1:nold))

    first_row = 1
    for buffer in buffers
        rows = first_row:(first_row+size(buffer, 1)-1)
        selectdim(selectdim(merged, nd, (nold+1):(nold+columns)), 1, rows) .= buffer
        first_row = last(rows) + 1
    end

    pop.records[key] = merged
    meta[:allocated][key] = unwritten
    meta[:snapshot_size][key] = shape
    for q in locals
        q.records[:meta][:allocated][key] = columns                              # emptied
    end
    return nothing
end
