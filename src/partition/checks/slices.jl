#=
Comparison of a slice with the part of the original that it must hold.

Purpose   a slice is built by the constructor of its type. A constructor that changes its fields, e.g. a method of `snn_kw_finalize` that normalises a
          vector, acts a second time on the values of the slice: the difference is refused.
Inputs    a slice, the original, the layout and the `Cut` from which it was made.
Outputs   `_check_slice`, which throws an `ArgumentError` naming the component and the field.

The values are compared with those of the original, not with the arguments of the constructor, which may have been changed in place. `NaN` equals `NaN`, and
0.0 is not -0.0.
=#

"""
    _check_slice(layout, x, part, cut, what; skipped = ())

Compare the fields of `part` with the part `cut` of the fields of `x`, except those of `skipped`.
"""
function _check_slice(layout::PartitionLayout, x, part, cut::Cut, what::String; skipped = ())
    for (f, role) in pairs(layout.roles)
        f in skipped || _check_part(role, getfield(x, f), getfield(part, f), cut, "$what.$f")
    end
    return nothing
end

_check_part(layout::PartitionLayout, x, y, cut::Cut, what) = _check_slice(layout, x, y, cut, what)
_check_part(role::Constant, x, y, cut::Cut, what) = _check_slice(role.layout, x, y, cut, what)
_check_part(role::FieldRole, x, y, cut::Cut, what) = _is_part(role, x, y, cut) ? nothing : throw(ArgumentError(
    "partition: $what: the value of the slice is not that of its neurons in the original. The constructor changes this field (`snn_kw_finalize`, or an " *
    "inner constructor), and would change it again in every partition: compute the value before the construction, and pass it to the constructor"))

# ---- one field -----------------------------------------------------------------------------------------------------------------

_is_part(::Union{Rebuilt,Scratch,FedSpikes}, x, y, cut::Cut) = true          # made by the constructor, or by `_slice_field` for a spike list
_is_part(::Union{Shared,PerPre}, x, y, cut::Cut) = _same_value(x, y)
_is_part(::NeuronCount, x, y, cut::Cut) = y == length(cut.neurons)

_is_part(role::PerNeuronRole, x, y, cut::Cut) = _same_value(x, y)             # one value for all neurons
_is_part(role::PerNeuronRole, x::NamedTuple, y::NamedTuple, cut::Cut) =
    keys(x) == keys(y) && all(k -> _is_part(role, x[k], y[k], cut), keys(x))
_is_part(role::PerNeuronRole, x::AbstractArray, y::AbstractArray, cut::Cut) =
    _neuron_dim(role, x) == cut.N ? _same_entries(_rows(role, x, cut.neurons), y) : _same_value(x, y)
_is_part(role::PerNeuronRole, x::Indexed, y::Indexed, cut::Cut) =
    _same_value(x.table, y.table) && _same_entries(view(x.index, cut.neurons), y.index)

_is_part(::PerNeuronSlots, x::AbstractVector, y::AbstractVector, cut::Cut) =
    isempty(x) ? isempty(y) : _same_entries(view(reshape(x, cut.N, :), cut.neurons, :), reshape(y, length(cut.neurons), :))

function _is_part(::Union{PerSynapse,PerSynapseOrCommon}, x::AbstractVector, y::AbstractVector, cut::Cut)
    # The value of a single synapse may be stored twice, in the whole as in a slice (see `_slice_field`). Otherwise another length is: not stored, or one value.
    length(x) == cut.nsynapses || (length(x), cut.nsynapses) == (2, 1) || return _same_value(x, y)
    n = length(cut.synapses)
    return length(y) >= n && _same_entries(view(x, cut.synapses), view(y, 1:n))
end

# The array types may differ (a view and an array), the elements not.
_same_entries(x, y) = eltype(x) === eltype(y) && size(x) == size(y) &&
    (isbitstype(eltype(x)) ? all(((a, b),) -> isequal(a, b), zip(x, y)) : all(k -> _same_value(x[k], y[k]), eachindex(x, y)))
