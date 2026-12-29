#=
One step of a synapse with one transmission delay per pair.

Purpose   Every spike reaches each of its synapses at its own step, with the weight of this step and, with a short-term rule, the efficacy computed at its
          emission. The long-term rules then read the same arrivals (`arrivals_of_step`).

Inputs    the ring of spike lists of the delay parameter, filled for this step by `_store_emitted_spikes!`; the delays in steps.
Outputs   `_forward_arrival_events!` (one step), `arrivals_of_step` and `arrivals_before_delivery!` (what the rules read), `invalidate_arrivals!`.

State     the spike lists of the last `max(delaysteps) + 1` steps and the efficacies of these spikes (`spike_ring`, `efficacy_ring`). The queues (`ArrivalEvents`)
          follow from them: whoever changes the delays, the connectivity or the lists calls `invalidate_arrivals!`, and the next step makes the queues again. The
          spikes in flight then arrive through the new connectivity.
=#

# ---- which synapses -----------------------------------------------------------------------------------------------------------------------

# One delay is stored per synapse, unless one value is common to all. A synapse without connections has none: it may be a partition that gets some at the next
# turnover, and must then have the spikes in flight.
@inline _has_pair_delays(param) = false
@inline _has_pair_delays(param::SpikingSynapseDelayParameter) = length(param.delaytime) != 1

# Different delays, with a rule or with weights that something else changes (normalisation, scaling, turnover). With constant weights the increments are the same
# at emission and at arrival: they wait in a buffer, which is faster (`forward!` in spiking_synapse.jl).
@inline _uses_arrival_events(c::SpikingSynapse, param::SpikingSynapseDelayParameter) = _has_pair_delays(param) && (_is_plastic(c) || param.weights_change)

"""
    expect_weight_changes!(c)

Tell the synapse `c` that its weights will change while spikes are in flight, so that every spike is delivered with the weight at its arrival. Called by the
components that change weights: `SynapseNormalization`, `AggregateScaling`, `Turnover`. A synapse with a plasticity rule, or without different delays, does so anyway.
"""
expect_weight_changes!(c) = nothing
expect_weight_changes!(c::SpikingSynapse) = (c.param isa SpikingSynapseDelayParameter && (c.param.weights_change = true); nothing)

"""
    arrivals_of_step(f, c)

Call `f` with what reaches the synapses of `c` in this step: the list of the presynaptic neurons (`arriving_spikes`), or the queues `ArrivalEvents` of a synapse
with one delay per pair. The passes of `sparse_plasticity/STDP_kernels.jl` accept both. Valid in `plasticity!`, after the delivery.

`f` is called in each branch, with an argument of one type: a value that is either of the two is allocated in every step by Julia 1.13.
"""
@inline arrivals_of_step(f::F, c::AbstractSparseSynapse) where {F} = f(arriving_spikes(c))
@inline arrivals_of_step(f::F, c::SpikingSynapse) where {F} = _arrivals_of_step(f, c, c.param)
@inline _arrivals_of_step(f::F, c, param) where {F} = f(_arriving_spikes(c, param))
@inline _arrivals_of_step(f::F, c, param::SpikingSynapseDelayParameter) where {F} = _has_pair_delays(param) ? f(param.events) : f(_arriving_spikes(c, param))

"""
    arrivals_before_delivery!(f, c)

Call `f` with the arrivals of this step for a rule that acts on the weights before `forward!` delivers them (in `update_traces!`): as `arrivals_of_step`. With one delay per pair the
spikes of the step are put in the queues now, those with delay 0 are due at once, and `forward!` delivers what it finds. The short-term rule has run before.
"""
@inline arrivals_before_delivery!(f::F, c::AbstractSparseSynapse) where {F} = f(arriving_spikes(c))
@inline arrivals_before_delivery!(f::F, c::SpikingSynapse) where {F} = _has_pair_delays(c.param) ? f(_queue_step!(c, c.param)) : f(_arriving_spikes(c, c.param))

function _queue_step!(c, param)
    events, now = param.events, param.pos[1]
    table = _open_queues!(c, param, length(c.fireI))
    _queue_emitted!(events, now, c.colptr, table, param.delaysteps, param.spike_ring[now+1], _carried_efficacies(c, param, now + 1))
    events.queued = true
    return events
end

# ---- the queues ---------------------------------------------------------------------------------------------------------------------------

"""
    invalidate_arrivals!(c)

The delays, the connectivity or the spike lists of `c` have been changed: the queues of the spikes in flight are made again at the next step.
"""
invalidate_arrivals!(c) = nothing
invalidate_arrivals!(c::SpikingSynapse) = (c.param isa SpikingSynapseDelayParameter && (c.param.events.valid = false); nothing)

# Queues ready for the spikes of this step; returns the bounds of the chunks in every column (`nothing` for one chunk).
function _open_queues!(c, param, Npost::Int)
    events, nslots = param.events, length(param.spike_ring)
    table = _queues_are_split(c, Npost) ? chunk_ptr!(c.chunkptr, c.colptr, c.I, Npost, _BPC[]) : nothing
    table === nothing || c.chunkptr.sorted || (table = nothing)    # the chunks of a column need sorted targets
    nc, width = table === nothing ? (1, Npost) : (nchunks(Npost, _BPC[]), _bpc_eff(Npost, _BPC[]) * BATCH)

    if events.valid && (size(events.queues, 1), events.nchunks) == (nslots, nc) && (events.Npost, events.width) == (Npost, width)
        for ch in 1:nc
            _due(events, ch).n = 0                                 # the last step has read them
        end
    else
        _empty_queues!(events, nslots, nc)
        events.Npost, events.width, events.valid = Npost, width, true
        _queue_spikes_in_flight!(c, param, table)
    end
    events.threaded = nc > 1 && _threads_arrivals(c)
    return table
end

# Whether there are queues for each chunk of targets. For a plastic synapse this follows its decision between serial and threaded steps, which changes rarely
# (`gate_step!`): one queue costs less in serial steps, and at a change the spikes in flight are queued again. A synapse that decides in every step always has them.
@inline _queues_are_split(c, Npost::Int) =
    Threads.nthreads() > 1 && nchunks(Npost, _BPC[]) > 1 && (!_is_plastic(c) || c.chunkptr.threaded)

# Spikes of the past steps that have not arrived everywhere, the oldest first: the order in which they were queued at their emission.
function _queue_spikes_in_flight!(c, param, table)
    events, now, nslots = param.events, param.pos[1], length(param.spike_ring)
    for age in (nslots-1):-1:1
        slot = mod(now - age, nslots) + 1
        spikes, efficacies = param.spike_ring[slot], _carried_efficacies(c, param, slot)
        for ch in 1:events.nchunks
            _queue_spikes!(events.queues, ch, now, age, spikes, efficacies, c.colptr, table, param.delaysteps)
        end
    end
    return nothing
end

# A plastic synapse has one decision per step for all its kernels, another one that of its delivery alone, as in the other kernels.
@inline _threads_arrivals(c) = _is_plastic(c) ? c.chunkptr.threaded : _spike_ops(presynaptic_spikes(c), c.colptr) >= SYN_MIN_OPS[]

# ---- one step -----------------------------------------------------------------------------------------------------------------------------

function _forward_arrival_events!(c::SpikingSynapse, param::SpikingSynapseDelayParameter, Npost::Int)
    _start_drain!(param)
    events, now = param.events, param.pos[1]
    ρ, efficacies = _efficacy_or_nothing(c), _carried_efficacies(c, param, now + 1)
    # function barriers on the efficacies, `ρ` and the table
    if events.queued                                               # by the long-term rule
        _deliver_due!(events, c.g, c.W, ρ, c.I, efficacies)
        events.queued = false
    else
        table = _open_queues!(c, param, Npost)
        _queue_and_deliver!(events, now, c.g, c.W, ρ, c.I, c.colptr, table, param.delaysteps, param.spike_ring[now+1], efficacies)
    end
    param.drain[1] > 0 && _drain_buffer!(c.g, param)
    return _turn_spike_ring!(param)
end

function _queue_and_deliver!(events::ArrivalEvents, now, g, W, ρ, I, colptr, table, delaysteps, spikes, efficacies)
    events.slot = now
    queues = events.queues
    foreach_arrival_chunk(events) do ch, targets
        _queue_spikes!(queues, ch, now, 0, spikes, efficacies, colptr, table, delaysteps)
        _deliver_queue!(g, W, ρ, I, @inbounds(queues[now+1, ch]), efficacies)
    end
    return nothing
end

# the two parts of `_queue_and_deliver!`, for a rule that acts between them
function _queue_emitted!(events::ArrivalEvents, now, colptr, table, delaysteps, spikes, efficacies)
    events.slot = now
    queues = events.queues
    foreach_arrival_chunk((ch, targets) -> _queue_spikes!(queues, ch, now, 0, spikes, efficacies, colptr, table, delaysteps), events)
    return nothing
end
_deliver_due!(events::ArrivalEvents, g, W, ρ, I, efficacies) =
    foreach_arrival_chunk((ch, targets) -> _deliver_queue!(g, W, ρ, I, _due(events, ch), efficacies), events)

# without a short-term rule: the efficacy, if there is one, is a constant of the synapse
@inline function _deliver_queue!(g, W, ρ, I, queue, ::Nothing)
    @inbounds for k in 1:queue.n
        s = queue.synapse[k]
        g[I[s]] += _wρ(W, ρ, s)
    end
    return nothing
end
# The synapse takes the efficacy of the spike that arrives. A spike without one (see `_no_efficacy`) is delivered with the present efficacy of the synapse.
@inline function _deliver_queue!(g, W, ρ, I, queue, efficacies)
    @inbounds for k in 1:queue.n
        s, efficacy = queue.synapse[k], queue.efficacy[k]
        isnan(efficacy) || (ρ[s] = efficacy)
        g[I[s]] += W[s] * ρ[s]
    end
    return nothing
end

# ---- efficacy of the spikes in flight -------------------------------------------------------------------------------------------------------
# The short-term state `u`, `x` belongs to the presynaptic neuron and advances with the emitted spikes. The intervals between the arrivals at a synapse are
# those between the emissions, so the efficacies are the same; each travels with its spike, and a later spike does not change it.

# efficacy of a spike emitted in a step in which the short-term rule does not run (`sim!`, `set_STP!`)
_no_efficacy(::Type{FT}) where {FT} = FT(NaN)

@inline _efficacy_travels(c) = false
@inline _efficacy_travels(c::SpikingSynapse) = !(c.STPParam isa NoSTP) && _has_pair_delays(c.param)

# efficacies of the spikes in the list `slot` of the ring (1-based), `nothing` without short-term rule
@inline _carried_efficacies(c, param, slot) = c.STPParam isa NoSTP ? nothing : @inbounds param.efficacy_ring[slot]

# One value per spike of the list that has just been stored: none yet, the short-term rule writes them (`_send_efficacies!`).
function _open_efficacies!(param, slot, nspikes)
    ring, FT = param.efficacy_ring, eltype(param.delaytime)
    if length(ring) != length(param.spike_ring)                    # first step with a short-term rule: the spikes in flight have no efficacy
        resize!(ring, length(param.spike_ring))
        for k in eachindex(ring)
            ring[k] = fill(_no_efficacy(FT), length(param.spike_ring[k]))
        end
        param.events.valid = false                                 # the entries of the queues have none either
    end
    fill!(resize!(ring[slot], nspikes), _no_efficacy(FT))
    return nothing
end

# the efficacies `_ρ[j]` of the spikes of this step
function _send_efficacies!(param, spikes, _ρ)
    efficacies = param.efficacy_ring[param.pos[1]+1]
    @inbounds for k in eachindex(spikes)
        efficacies[k] = _ρ[spikes[k]]
    end
    return nothing
end

# Whether the step is one of the first of a partition that gets the presynaptic spikes late (`src/partition/arrival_state.jl`): its state is then already that of a
# later step.
@inline _waits_for_spikes!(c) = false
@inline _waits_for_spikes!(c::SpikingSynapse) = _waits_for_spikes!(c.param)
@inline _waits_for_spikes!(param::AbstractSpikingSynapseParameter) = false
@inline function _waits_for_spikes!(param::SpikingSynapseDelayParameter)
    param.idle > 0 || return false
    param.idle -= 1
    return true
end

# ---- changes ------------------------------------------------------------------------------------------------------------------------------

"""
    _with_new_rule(param; long_term::Bool, short_term::Bool)

Delay parameter of the synapse that `with_plasticity` builds with a new long-term and/or short-term rule. The spikes in flight are shared. A synapse with
different delays gets its own queues; the state of a new long-term rule has no traces per synapse yet, and the efficacies of another short-term rule are dropped.
"""
_with_new_rule(param; long_term, short_term) = param
function _with_new_rule(param::T; long_term, short_term) where {T<:SpikingSynapseDelayParameter}
    _has_pair_delays(param) || param.pair_traces || return param
    new = T((getfield(param, f) for f in fieldnames(T))...)
    new.events = typeof(param.events)()
    long_term && (new.pair_traces = false)
    short_term && (new.efficacy_ring = empty(param.efficacy_ring))
    return new
end

# The number of slots changes because the synapses were rewired: the spike lists, their efficacies and the pending increments move to rings of `nslots` slots,
# whose slot 0 is that of the next step.
function _move_in_flight!(param, nslots::Int)
    isempty(param.spike_ring) || _keep_recent!(param.spike_ring, param.pos[1], nslots)
    isempty(param.efficacy_ring) || _keep_recent!(param.efficacy_ring, param.pos[1], nslots)
    _keep_increments!(param, nslots)
    param.pos[1] = 0
    return nothing
end

# the most recent lists of a ring with present slot `pos`; the lists of the steps before the oldest one are empty
function _keep_recent!(ring, pos, nslots::Int)
    old, last = copy(ring), length(ring)
    resize!(ring, nslots)
    for slot in 0:(nslots-1)
        age = nslots - slot
        ring[slot+1] = age < last ? old[mod(pos - age, last)+1] : empty(old[1])
    end
    return nothing
end

# Columns of the buffer up to the last one that holds an increment, counted from the present step. The synapse that sent it may be gone, and with it the longest delay.
function _columns_in_flight(param)
    buffer, ncols = param.buffer, size(param.buffer, 2)
    size(buffer, 1) == 0 && return 0
    last = findlast(ahead -> any(!iszero, view(buffer, :, mod(param.pos[1] + ahead, ncols) + 1)), 0:(ncols-1))
    return something(last, 0)
end

# The pending increments move to a buffer of `nslots` columns, the first of which is that of the next step. None is lost: `nslots` covers the last column that
# holds one (`_columns_in_flight`).
function _keep_increments!(param, nslots::Int)
    old, ncols = param.buffer, size(param.buffer, 2)
    new = zeros(eltype(old), size(old, 1), nslots)
    if size(old, 1) > 0
        for ahead in 0:(min(ncols, nslots)-1)
            copyto!(view(new, :, ahead + 1), view(old, :, mod(param.pos[1] + ahead, ncols) + 1))
        end
    end
    param.buffer = new
    return nothing
end
