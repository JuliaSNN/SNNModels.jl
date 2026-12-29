#=
Slices of the connections of rate units. As for the synapses, a partition stores the connections that end on its own neurons.

Inputs    a connection, what the partition knows of its whole presynaptic population (a proxy with the spikes, or a `ValueBoard`), and the slice of its
          postsynaptic population.
Outputs   `_slice_synapse` for these connections, `_value_readers`; `LocalRateSynapse` with `_take_weights!` and `_update_columns!`.

The additions into a neuron are made in ascending order of the presynaptic neuron, as in the serial loop: the sums are rounded in the same way.
=#

# Slice of `c` onto the neurons `r`, with its weights. `references`: the vectors that it reads and writes, by field. `keep`: its connections in `c`.
function _slice_rate_connection(c, layout::PartitionLayout, post, r::NeuronList; references...)
    matrix, keep = _restrict_csc(c.colptr, c.I, c.W, r)
    cut = Cut(length(c.g), r; synapses = keep, nsynapses = length(c.W))
    targets = Dict{Symbol,Any}(c.targets..., :post => post.id)
    slice = _slice_component(layout, c, cut, "connection $(c.name)"; colptr = Vector{Int32}(matrix.colptr), I = Vector{Int32}(matrix.rowval),
                             targets, references...)
    _check_target_type(c, slice, references[:g])
    return slice, keep
end

# The slice must hold the target itself: a field of another type (a `Vector` where the target is a row view of the receptor matrix) makes the constructor
# copy it, and the input would not reach the population. This happens only when `c.g` was replaced after the construction.
function _check_target_type(c, slice, target)
    slice.g === target && return nothing
    throw(ArgumentError(
        "partition: connection $(c.name): the field `g` has the type $(typeof(c.g)), the target of the population is a $(typeof(target)): it was replaced " *
        "after the construction, so that the input would not reach the population. Build the connection again onto the target"))
end

# Target variable of `c` in the slice `post`; an `Identity` counts the connections that write to it.
function _target_in_slice(c, post)
    sym, comp = _target_symbols(post, c.targets[:sym])
    _check_named_target(c, post, sym, comp)
    return first(synaptic_target(Dict{Symbol,Any}(), post, sym, comp))
end

# The proxy holds the spikes of the whole presynaptic population.
_slice_synapse(c::SpikeRateSynapse, layout::PartitionLayout, proxy::Identity, post, r::NeuronList, delay) =
    first(_slice_rate_connection(c, layout, post, r; fireJ = proxy.fire, rI = post.r, g = _target_in_slice(c, post)))

_slice_synapse(c::RateSpikeSynapse, layout::PartitionLayout, rates::ValueBoard, post, r::NeuronList, delay) =
    first(_slice_rate_connection(c, layout, post, r; rJ = first(rates.values), g = _target_in_slice(c, post)))

# ---- RateSynapse and its weight update -----------------------------------------------------------------------------------------

"""
    LocalRateSynapse

Form of a [`RateSynapse`](@ref) in a partition. `rows` are the connections onto the neurons of the partition, which transmit the rates.

The weight update of a presynaptic neuron sums over all its postsynaptic neurons, in the order of the storage, hence over all partitions; those of two
presynaptic neurons are independent. The columns are therefore divided among the partitions, not the rows: `columns` is a synapse on the storage of the whole
connection (`W` and `I` are common to all partitions) in which all the columns are empty except those that this partition updates, with the function of the
serial simulation. The partitions meet between the transmission and the update (`_loop_in_step!`), and take the new weights of their rows, at the positions
`positions` of the whole, after the exchange of the next step.
"""
mutable struct LocalRateSynapse{ST<:RateSynapse} <: AbstractConnection                   # mutable: passed by reference, as `ValueReader`
    const id::String
    const name::String
    param::RateSynapseParameter
    const rows::ST
    const columns::ST
    const positions::Vector{Int}
    const targets::Dict
    const records::Dict
end

forward!(c::LocalRateSynapse, param::RateSynapseParameter) = forward!(c.rows, param)
plasticity!(::LocalRateSynapse, ::RateSynapseParameter, dt::AbstractFloat, T::Time) = nothing        # `_update_columns!`

# `W`: weights of the whole connection, common to the partitions; `updated`: the columns that this one updates.
function _slice_rate_synapse(c::RateSynapse, layout::PartitionLayout, rates::ValueBoard, post, r::NeuronList, W, updated::UnitRange{Int})
    rows, positions = _slice_rate_connection(c, layout, post, r; rJ = first(rates.values), rI = post.r, g = _target_in_slice(c, post))
    colptr = clamp.(c.colptr, c.colptr[first(updated)], c.colptr[last(updated)+1])
    columns = _construct_with_keywords(typeof(rows); c.name, rows.param, colptr, c.I, W, c.rI, rJ = first(rates.values), rows.g)
    return LocalRateSynapse(randstring(12), c.name, rows.param, rows, columns, positions, rows.targets, Dict())
end

# ---- records of a connection that learns ------------------------------------------------------------------------------------------
# The variables of the rows are recorded in the step, as those of any connection. The weights are the whole of them, `columns.W`, which the partitions have
# updated together: they are recorded after the meeting that follows the update (`_record_learned_weights!`).

_recorder_of(c::LocalRateSynapse, key::Symbol) = key === :W ? c.columns : c.rows
_record_in_step!(c::LocalRateSynapse, T::Time, start::ClockReading, first_sample::Bool = false) = _record_in_step!(c.rows, T, start, first_sample)
function _record_first_sample!(c::LocalRateSynapse, T::Time)
    _record_first_sample!(c.rows, T)
    _record_first_sample!(c.columns, T)
    return nothing
end

# Whether a weight of a connection that learns is sampled at the step of the clock `T`, with the rule of the recorder: the same answer in all the partitions.
function _weights_sampled(learning, T::Time)
    for c in learning
        records = c.columns.records
        isempty(records) && continue
        meta = records[:meta]
        for key in records[:data]
            dense = get(meta[:mode], key, :legacy) === :dense
            sampled = dense ? get_step(T) % meta[:period][key] == 0 : record_step(T, records[:sr][key])
            sampled && return true
        end
    end
    return false
end

# Weights of the rows, after the updates that all the partitions have made since the last call.
@noinline function _take_weights!(c::LocalRateSynapse)
    W, whole, positions = c.rows.W, c.columns.W, c.positions
    @inbounds for k in eachindex(W, positions)
        W[k] = whole[positions[k]]
    end
    return nothing
end

# The converse, after a `perturbation!`, which is given the rows: every partition writes the weights of its own.
function _put_weights!(c::LocalRateSynapse)
    view(c.columns.W, c.positions) .= c.rows.W
    c.param = c.rows.param
    return nothing
end

# `param`: the parameter of `c`, read by the caller (see `_step_population!`).
@noinline function _update_columns!(c::LocalRateSynapse, param, dtr, T::Time)
    plasticity!(c.columns, param, _step_dt(c.columns, dtr[]), T)
    return nothing
end

"""
    _balanced_columns(colptr, nparts) -> Vector{UnitRange{Int}}

Contiguous ranges of the columns, some of them possibly empty, with similar numbers of connections.
"""
function _balanced_columns(colptr, nparts::Integer)
    ncolumns, nsynapses = length(colptr) - 1, Int(colptr[end]) - 1
    # last column whose connections start before the share of the partitions up to `p`
    last_of(p) = p == nparts ? ncolumns : clamp(searchsortedlast(colptr, nsynapses * p ÷ nparts), 0, ncolumns)
    bounds = accumulate(max, [0; [last_of(p) for p in 1:nparts]])
    return [(bounds[p]+1):bounds[p+1] for p in 1:nparts]
end

# ---- readers of a partition ----------------------------------------------------------------------------------------------------

# Fields of the slices `C` of the connections `conns` that hold the values of whole populations; `board_of`: position of a population => board.
function _value_readers(conns, C, board_of, index)
    readers = ValueReader[]
    for (c, q) in zip(conns, C)
        c isa RateReader || continue
        pre, post = board_of[index[c.targets[:pre]]], get(board_of, index[c.targets[:post]], nothing)
        if q isa LocalRateSynapse
            push!(readers, ValueReader{:rJ}(q.rows, pre), ValueReader{:rJ}(q.columns, pre), ValueReader{:rI}(q.columns, post))
        else
            push!(readers, ValueReader{:rJ}(q, pre))
        end
    end
    return readers
end

# What the gather and the checks read: the connections stored by a partition.
_stored_rows(c) = c
_stored_rows(c::LocalRateSynapse) = c.rows
