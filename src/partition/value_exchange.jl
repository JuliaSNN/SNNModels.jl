#=
Exchange of values between partitions: one number per neuron, needed by the connections that read the rates of a population.

Purpose   every partition writes the values of its own neurons in a vector of the whole population, which all the partitions read.
Inputs    the declared field (`SendsValues`) of the slices of a population, at every step.
Outputs   `ValueBoard`; `ValueWriter`, `ValueReader` (a partition that writes in it, a connection that reads it); `_post_values!` and `_read_values!`,
          called before and after the partitions meet; `_value_boards`: which populations are exchanged.

Which values a connection reads: in a step of the serial loop all populations are integrated before the first connection runs, and no connection changes a
rate. The connections of step `t`, and the weight update of `RateSynapse`, therefore read the rates of the same step `t`. The partitions post after the
integration and read after the barrier, as for the spikes of this step. There is no delay to hide a later exchange: `:in_step` mode only.
=#

# The names of the fields are type parameters, and the writers and readers are mutable: a step then calls functions compiled for the types of its
# arguments, which are passed by reference, and allocates nothing. They are not inlined in the loop, which does not know these types.

"""
    ValueBoard{field}(source, only_plastic, values)

Values of the field `field` of the population at the position `source` in the model, for all its neurons. The two vectors `values` are used in turn: the
partitions that are late still read those of the last step while the others write. `only_plastic`: they are read by a learning rule only, and are not
exchanged by `sim!`.
"""
struct ValueBoard{field,VFT<:AbstractVector}
    source::Int
    only_plastic::Bool
    values::NTuple{2,VFT}
end

function ValueBoard(source::Integer, p::AbstractPopulation, field::Symbol, only_plastic::Bool)
    x = getfield(p, field)
    return ValueBoard{field,typeof(x)}(Int(source), only_plastic, (copy(x), copy(x)))
end

"""
    ValueWriter(board, neurons, vector)

The part of a `ValueBoard` that a partition writes: the values of its neurons `neurons`. `vector` is the one that the slice of the population holds in the sent
field when the partition is built: the connections hold it too, and the population must not replace it (`_check_sent_vectors`).
"""
mutable struct ValueWriter{BT<:ValueBoard,NT<:NeuronList,VT<:AbstractVector}
    const board::BT
    const neurons::NT
    const vector::VT
end

_board_field(::ValueBoard{field}) where {field} = field

# Values of this step, held by the slice `p`, into buffer `b`.
@noinline function _post_values!(p::AbstractPopulation, writer::ValueWriter{<:ValueBoard{field}}, b::Int, plastic::Bool) where {field}
    (; board, neurons) = writer
    (plastic || !board.only_plastic) && (view(board.values[b], neurons) .= getfield(p, field))
    return nothing
end

# The population puts no other vector in the sent field during a run. The connections of the serial loop hold the vector of the construction, so that a
# replaced one is never read by them, while the partitions post the values of the field of the moment: the results would differ without a message.
# Checked at the end of a run, once per population: nothing is checked in a step.
function _check_sent_vectors(part)
    for (source, writer) in part.writers
        population, field = part.P[source], _board_field(writer.board)
        getfield(population, field) === writer.vector && continue
        error("partition: the update of the $(_describe(population)) puts another vector in its field `$field`, which the partitions exchange and the " *
              "connections hold since the construction: update it in place (`p.$field .= ...`, not `p.$field = ...`). The results are not those of the " *
              "serial simulation: discard them")
    end
    return nothing
end

"""
    ValueReader{field}(connection, board)

The field `field` of `connection` is the vector of values of a whole population, taken from `board`: at every step it is set to the buffer of the step.
"""
mutable struct ValueReader{field,CT<:AbstractConnection,BT<:ValueBoard}
    const connection::CT
    const board::BT
end
ValueReader{field}(connection::CT, board::BT) where {field,CT,BT} = ValueReader{field,CT,BT}(connection, board)

@noinline function _read_values!(reader::ValueReader{field}, b::Int, plastic::Bool) where {field}
    (; connection, board) = reader
    (plastic || !board.only_plastic) && setfield!(connection, field, board.values[b])
    return nothing
end

# ---- which populations are exchanged -------------------------------------------------------------------------------------------

# Field of the population `p` that the connection `c` reads.
function _sent_field(p::AbstractPopulation, layout::PartitionLayout, c)
    layout.sends isa SendsValues && return layout.sends.field
    throw(ArgumentError(
        "partition: connection $(c.name) ($(nameof(typeof(c)))) reads the rates of the $(_describe(p)) ($(nameof(typeof(p)))), whose layout does not say that " *
        "it sends them: declare `sends = SNNModels.SendsValues(:r)` in its `partition_layout`"))
end

"""
    _value_boards(pops, layouts, conns, index) -> Vector{ValueBoard}

One board per population whose values are read by a connection: those of the presynaptic neurons, and of the postsynaptic ones for a rule that sums over
them (`RateSynapse`). Empty in a model without such connections, whose steps then do nothing for it.
"""
function _value_boards(pops, layouts, conns, index)
    only_plastic = Dict{Int,Bool}()                      # position of the population => read by learning rules only
    fields = Dict{Int,Symbol}()
    for c in conns
        c isa RateReader || continue
        pre, post = index[c.targets[:pre]], index[c.targets[:post]]
        fields[pre], only_plastic[pre] = _sent_field(pops[pre], layouts[pre], c), false
        _learns(c) || continue
        fields[post] = _sent_field(pops[post], layouts[post], c)
        get!(only_plastic, post, true)
    end
    return ValueBoard[ValueBoard(i, pops[i], fields[i], only_plastic[i]) for i in sort!(collect(keys(fields)))]
end
