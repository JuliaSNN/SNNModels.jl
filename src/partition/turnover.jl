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
    slices::Vector{UnitRange{Int}}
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

_slice_metaplasticity(c::Turnover, synapses, post, r::UnitRange{Int}) =
    TurnoverSlot(randstring(12), c.name, c.param, _meta_targets(post, synapses), Dict())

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
        _cut_again!(parts[p].C[turnover.synapse], turnover.rule.synapse, turnover.slices[p], dt)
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

# Write into `whole` the synapses of the partitions: structure, weights, efficacies and delays.
function _assemble!(whole::SpikingSynapse, synapses, slices)
    colptr = _merge_colptr(synapses)
    I = _merge_targets(synapses, slices)
    W = _merge_columns(synapses, [c.W for c in synapses])
    _set_sparse_storage!(whole, _rowptr_int32(I, length(whole.rowptr) - 1), colptr, I, _column_index(colptr), W)

    _assign!(whole.ρ, _merge_efficacy(synapses))
    whole.param isa SpikingSynapseDelayParameter && (whole.param.delaytime = _merge_delaytime(synapses))
    return whole
end

# Replace the synapses of the slice `c` by the rows `r` of `whole`. The objects that refer to `c` stay valid, and the increments in flight
# stay in its ring buffer, which belongs to the postsynaptic neurons and does not change size.
function _cut_again!(c::SpikingSynapse, whole::SpikingSynapse, r::UnitRange{Int}, dt)
    weights, keep = _restrict_csc(whole.colptr, whole.I, whole.W, r)
    colptr, I, W = _csc_int32(weights)
    _set_sparse_storage!(c, _rowptr_int32(I, length(r)), colptr, I, _column_index(colptr), W)
    invalidate_chunk_ptr!(c.chunkptr)

    _assign!(c.ρ, whole.ρ[isempty(whole.ρ) ? (1:0) : keep])
    if c.param isa SpikingSynapseDelayParameter
        c.param.delaytime = _slice_delay_values(whole.param.delaytime, keep)
        c.param.delaysteps = _slice_delay_values(whole.param.delaysteps, keep)
    end
    _reset_synapse_state!(c, c.LTPVars)
    return c
end

# State per synapse of a rule after a rewiring: the weights have just been synchronised, nothing is deferred.
_reset_synapse_state!(c, vars) = nothing
function _reset_synapse_state!(c, vars::vSTDPVariables)
    isnan(vars.cache[1]) && return nothing               # the rule has not run yet
    fill!(resize!(vars.snap, length(c.W)), 0.0)
    sync_weights!(c)                                     # clamps the new weights at `Wmax`, as the serial rewiring does
    return nothing
end
