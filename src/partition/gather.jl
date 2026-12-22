#=
State of the partitions written back into the original model, and per-synapse arrays in the order of the original synapses.
=#

# ---- per-synapse arrays ---------------------------------------------------------------------------------------------------------

# Per-synapse array of connection `k` in the CSC order of the unsliced synapse: columns by presynaptic neuron and, within a column, the
# partitions in order. `getter(synapse)` returns the array of a partition.
function _merge_per_synapse(pm::PartitionedModel, k::Integer, getter::F) where {F}
    synapses = [part.C[k] for part in pm.parts]
    arrays = [getter(c) for c in synapses]
    merged = similar(first(arrays), 0)
    sizehint!(merged, sum(length, arrays))
    for j in 1:(length(first(synapses).colptr)-1), (c, array) in zip(synapses, arrays)
        append!(merged, view(array, c.colptr[j]:(c.colptr[j+1]-1)))
    end
    return merged
end

"""
    merged_weights(pm::PartitionedModel, k) -> Vector

Current weights of the `k`-th connection of the model, in the order of the weights of the unsliced synapse (columns by presynaptic neuron,
ascending postsynaptic index within a column).
"""
merged_weights(pm::PartitionedModel, k::Integer) = _merge_per_synapse(pm, k, c -> plasticity_value(c, :W))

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

"""
    _rule_field_kinds(param, Npre) -> Dict{Symbol,Symbol}

Whether each vector of the state of the plasticity rule `param` has one entry per presynaptic neuron (`:pre`), per postsynaptic
neuron (`:post`), or neither (`:other`). Read from a probe built with two sizes that differ.
"""
function _rule_field_kinds(param, Npre::Integer)
    # a rule with one parameter per presynaptic neuron accepts only the real `Npre`
    Npost = Npre + 17
    probe = plasticityvariables(param, Npre, Npost)
    kind(x) = !(x isa AbstractVector) ? :other : length(x) == Npre ? :pre : length(x) == Npost ? :post : :other
    return Dict(f => kind(getfield(probe, f)) for f in fieldnames(typeof(probe)))
end

function _gather_rule!(c::SpikingSynapse, pm::PartitionedModel, k::Integer, group::Symbol)
    vars = getfield(c, group)
    vars isa NoVariables && return nothing
    kinds = _rule_field_kinds(group === :LTPVars ? c.LTPParam : c.STPParam, length(c.colptr) - 1)

    for f in fieldnames(typeof(vars))
        x = getfield(vars, f)
        (x isa AbstractVector && f !== :Wcur) || continue           # `Wcur`: scratch of `vSTDPParameter`
        values = [getfield(getfield(part.C[k], group), f) for part in pm.parts]
        if kinds[f] === :pre
            x .= first(values)                                      # the same in every partition
        elseif kinds[f] === :post
            x .= reduce(vcat, values)
        elseif length(x) == length(c.W)
            x .= _merge_per_synapse(pm, k, q -> getfield(getfield(q, group), f))
        elseif length(first(values)) == length(x)
            x .= first(values)
        end
    end
    return nothing
end

function _gather_connection!(c::SpikingSynapse, pm::PartitionedModel, k::Integer)
    c.W .= _merge_per_synapse(pm, k, q -> q.W)
    length(c.ρ) == length(c.W) && (c.ρ .= _merge_per_synapse(pm, k, q -> q.ρ))
    _gather_rule!(c, pm, k, :LTPVars)
    _gather_rule!(c, pm, k, :STPVars)
    return nothing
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

# ---- whole model ----------------------------------------------------------------------------------------------------------------

function _check_gather(c)
    c isa Turnover && throw(ArgumentError(
        "gather!: the partitions rewire their own synapses (turnover), the structure of the original synapse cannot be rebuilt"))
    c isa SpikingSynapse && c.param isa SpikingSynapseDelayParameter && throw(ArgumentError(
        "gather!: synapse $(c.name) has a delay; its spikes in flight are held in the partitions"))
    return nothing
end

"""
    gather!(pm::PartitionedModel) -> pm

Write the state of the partitions into the original populations and connections (neuron state, weights, plasticity variables), set the
clock of the model and the random stream of the caller, so that the model can be continued with `sim!` / `train!` or saved. Not
supported, with an `ArgumentError`: models with delayed synapses or with turnover.
"""
function gather!(pm::PartitionedModel)
    foreach(_check_gather, pm.conns)
    for (i, pop) in enumerate(pm.pops)
        _gather_population!(pop, [part.P[i] for part in pm.parts])
    end
    for (k, c) in enumerate(pm.conns)
        _gather_connection!(c, pm, k)
    end
    update_time!(pm.time, pm.parts[1].time)
    copy!(Random.default_rng(), pm.parts[1].rng)
    return pm
end
