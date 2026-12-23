#=
Structural turnover (`RandomTurnover`) in a partitioned model.

A turnover event moves synapses from one postsynaptic neuron to any other, hence between partitions, and its draws depend on the whole
synapse. At an event the workers meet, one of them assembles the whole synapse in a private copy and runs the rule of the serial
simulation on it, with the random stream of the model; then every partition cuts its part again. The events are known in advance from the
clock, so all other steps run without this. `:in_step` mode only: in `:block` mode the partitions are at different steps.

Inputs    the turnover rules of a model, and at an event the slices of their synapses.
Outputs   `WholeTurnover` (a rule with its private synapse), `_is_event`, `_run_turnover!` (one event).
=#

"""
    WholeTurnover

A turnover rule of the model, acting on a private copy of its whole synapse. `connection`, `synapse`: positions of the rule and of its
synapse in the connections of the model; `period`: steps between two events; `slices`: neurons of every partition in the postsynaptic
population; `rng`: the random stream after the last event. The original synapse is not modified.
"""
struct WholeTurnover
    connection::Int
    synapse::Int
    period::Int
    slices::Vector{NeuronList}
    rule::Turnover
    rng::Random.Xoshiro
end

"""
    TurnoverSlot

Place of a turnover rule in the connections of a partition; it does nothing. The events are run by `_run_turnover!`.
"""
struct TurnoverSlot{PT<:TurnoverParam} <: AbstractMetaPlasticity
    id::String
    name::String
    param::PT
    targets::Dict
    records::Dict
end

forward!(::TurnoverSlot, ::TurnoverParam) = nothing
plasticity!(::TurnoverSlot, ::TurnoverParam, dt::AbstractFloat, T::Time) = nothing

_slice_metaplasticity(c::Turnover, layout::PartitionLayout, synapses, post, r::AbstractVector{Int}) =
    TurnoverSlot(randstring(12), c.name, c.param, _meta_targets(post, synapses), Dict())

# An event moves the synapses in the storage. The values per synapse of the rules of the library are made again (`_reset_synapse_state!`); how those of a
# rule of the user should move is not known.
function _check_turnover_rules(conns, conn_layouts)
    for c in conns
        c isa Turnover || continue
        k = findfirst(x -> x === c.synapse, conns)
        k === nothing && continue                             # refused by `_check_wiring`

        c.synapse.param isa SpikingSynapseReceptorParameter && throw(ArgumentError(
            "partition: the rule $(c.name) (Turnover) acts on the multi-receptor synapse $(c.synapse.name), which cannot be rewired"))
        for group in (:LTPParam, :STPParam, :LTPVars, :STPVars)
            _is_library_type(getfield(c.synapse, group)) && continue
            roles = conn_layouts[k].roles[group].roles
            field = findfirst(role -> role isa Union{PerSynapse,PerSynapseOrCommon}, roles)
            field === nothing || throw(ArgumentError(
                "partition: synapse $(c.synapse.name): `$group.$field` holds one value per synapse, and the rule $(c.name) (Turnover) moves the " *
                "synapses: not supported by the partition runner"))
        end
    end
    return nothing
end

# ---- private copy of the synapse ------------------------------------------------------------------------------------------------

# Synapse with the structure, weights, efficacies and delays of `c` and no rule: what a turnover event reads and writes.
function _bare_copy(c::SpikingSynapse)
    param = c.param isa SpikingSynapseDelayParameter ? _delay_parameter(copy(c.param.delaytime)) : c.param
    return SpikingSynapse(; name = c.name, param, VFT = typeof(c.W), VIT = typeof(c.I), GT = typeof(c.g),
                          rowptr = copy(c.rowptr), colptr = copy(c.colptr), I = copy(c.I), J = similar(c.J, 0), index = similar(c.index, 0),
                          W = copy(c.W), ρ = copy(c.ρ), fireI = c.fireI, fireJ = c.fireJ, v_post = c.v_post, g = c.g)
end

# The turnover rules of the model, in order. `slices[i]`: slices of population `i`; `index`: population id => position.
function _whole_turnovers(conns, slices, index, dt)
    turnovers = WholeTurnover[]
    for (k, c) in enumerate(conns)
        c isa Turnover || continue
        synapse = _bare_copy(c.synapse)
        rule = Turnover(; VFT = typeof(c.pre), MFT = typeof(c.p), ST = typeof(synapse), name = c.name, param = c.param, synapse,
                        pre = c.pre, post = c.post, p = c.p, p_rewire = copy(c.p_rewire), p_values = copy(c.p_values))
        position = findfirst(x -> x === c.synapse, conns)
        period = _turnover_period(c.param, _step_dt(c, dt))
        push!(turnovers, WholeTurnover(k, position, period, slices[index[c.targets[:post]]], rule, copy(Random.default_rng())))
    end
    return turnovers
end

# ---- an event -------------------------------------------------------------------------------------------------------------------

_is_event(turnover::WholeTurnover, T::Time) = get_step(T) % turnover.period == 0

"""
    _run_turnover!(turnover, parts, mine, barrier, dt)

Turnover event, called by every worker with its partitions `mine`, when the connections before the rule have run in this step. The
worker of the first partition runs the rule between two meetings; before the first one the partitions write to their synapses, after the
second one they only read the whole synapse.
"""
function _run_turnover!(turnover::WholeTurnover, parts, mine, barrier::PartitionBarrier, dt)
    for p in mine
        sync_weights!(parts[p].C[turnover.synapse])      # deferred weight updates belong to the synapses before they move
    end
    barrier_wait!(barrier)

    if first(mine) == 1
        _rewire_whole!(turnover, parts, dt)
    end
    barrier_wait!(barrier)

    for p in mine
        _cut_again!(parts[p].C[turnover.synapse], turnover.rule.synapse, turnover.slices[p])
        copy!(parts[p].rng, turnover.rng)                # all partitions have consumed the draws of the event
    end
    return nothing
end

# Assemble the whole synapse from the partitions and run the serial rule on it, with the stream of the model.
function _rewire_whole!(turnover::WholeTurnover, parts, dt)
    whole = turnover.rule.synapse
    _assemble!(whole, [part.C[turnover.synapse] for part in parts], turnover.slices)

    copy!(Random.default_rng(), parts[1].rng)
    plasticity!(turnover.rule, turnover.rule.param, _step_dt(turnover.rule, dt), parts[1].time)
    copy!(turnover.rng, Random.default_rng())

    # the delays in steps are needed by every partition: computed once
    whole.param isa SpikingSynapseDelayParameter && _delay_steps!(whole.param, dt, length(whole.fireI))
    return nothing
end

# Write into the arrays of `whole` the synapses of the partitions: structure, weights, efficacies and delays. Their number is constant, so
# the arrays keep their size.
function _assemble!(whole::SpikingSynapse, synapses, neurons)
    order = _column_order(synapses, neurons)
    copyto!(whole.colptr, _merge_colptr(synapses))
    _merge_targets!(whole.I, synapses, neurons, order)
    _merge_columns!(whole.W, synapses, [c.W for c in synapses], order)

    stored = !all(c -> isempty(c.ρ), synapses)
    stored ? _merge_columns!(whole.ρ, synapses, [c.ρ for c in synapses], order) : empty!(whole.ρ)
    if whole.param isa SpikingSynapseDelayParameter
        delays = whole.param.delaytime
        common = findfirst(c -> length(c.param.delaytime) == 1, synapses)      # one entry: the delay of all synapses
        common === nothing ? _merge_columns!(delays, synapses, [c.param.delaytime for c in synapses], order) :
                             _assign!(delays, synapses[common].param.delaytime)
    end
    return whole
end

# Replace the synapses of the slice `c` by those of `whole` that end on the neurons `r`, in the arrays of `c`. The objects that refer to `c`
# stay valid, and the increments in flight stay in its ring buffer, which belongs to the postsynaptic neurons and does not change size.
function _cut_again!(c::SpikingSynapse, whole::SpikingSynapse, r::NeuronList)
    transposed = has_transpose(c) || needs_transpose(c)
    n = count(i -> i in r, whole.I)
    _cut_columns!(resize!(c.I, n), c.colptr, whole, r, whole.I, i -> _local_index(r, i))
    _cut_columns!(resize!(c.W, n), c.colptr, whole, r, whole.W)
    _cut_columns!(resize!(c.ρ, isempty(whole.ρ) ? 0 : n), c.colptr, whole, r, whole.ρ)
    if c.param isa SpikingSynapseDelayParameter
        _cut_delays!(c.param.delaytime, c.colptr, whole, r, whole.param.delaytime, n)
        _cut_delays!(c.param.delaysteps, c.colptr, whole, r, whole.param.delaysteps, n)
    end

    _count_rows!(c.rowptr, c.I)
    if transposed
        _column_index!(resize!(c.J, n), c.colptr)
        _transpose_index!(resize!(c.index, n), c.colptr, c.I, c.rowptr)
    end
    invalidate_chunk_ptr!(c.chunkptr)
    _reset_synapse_state!(c, c.LTPVars)
    return c
end

# Copy into `dest` the entries of the per-synapse array `x` of `whole` whose target is in `r`, changed by `convert`, and set the column pointers.
function _cut_columns!(dest, colptr, whole, r::NeuronList, x, convert::F = identity) where {F}
    isempty(dest) && isempty(x) && return dest                      # an array that is not stored
    n = 0
    colptr[1] = 1
    @inbounds for j in 1:(length(colptr)-1)
        for s in whole.colptr[j]:(whole.colptr[j+1]-1)
            whole.I[s] in r && (dest[n+=1] = convert(x[s]))
        end
        colptr[j+1] = n + 1
    end
    return dest
end

# In-place form of the slice of a `PerSynapseOrCommon` field: one value is common to all synapses, and is stored twice for a slice with
# one synapse out of several delays.
function _cut_delays!(dest, colptr, whole, r::NeuronList, x, n::Int)
    length(x) <= 1 && return _assign!(dest, x)
    _cut_columns!(resize!(dest, n), colptr, whole, r, x)
    n == 1 && push!(dest, dest[1])
    return dest
end

# State per synapse of a rule after a rewiring: the weights have just been synchronised, nothing is deferred.
_reset_synapse_state!(c, vars) = nothing
function _reset_synapse_state!(c, vars::vSTDPVariables)
    isnan(vars.cache[1]) && return nothing               # the rule has not run yet
    fill!(resize!(vars.snap, length(c.W)), 0.0)
    sync_weights!(c)                                     # clamps the new weights at `Wmax`, as the serial rewiring does
    return nothing
end
