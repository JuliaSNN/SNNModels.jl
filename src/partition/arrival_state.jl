#=
Plastic synapses with one transmission delay per pair in partitions that exchange their spikes by blocks.

Purpose   With `exchange = :block` a partition gets a spike `D` steps after its emission and delays it by `D` steps less, so it arrives on time. All that the
          synapses do at an arrival (delivery, long-term rules, traces) is then the same as in the serial run. What belongs to the emission is `D` steps late:
          the short-term state of the presynaptic neurons, which advances with the emitted spikes when each pair has its own delay.

Inputs    the original synapses at the call of `partition`; the slices, the exchange buffers and the rules of the last run at `gather!`.
Outputs   `_shortened_delays` (delay parameter of the slices), `_start_late!` (short-term state of a slice), `_check_emission_rules_kept` (a change of mode or
          of `set_STP!` that the partitions cannot follow), `_check_block_monitors` (what they record late), `_advance_emissions!` (short-term state and efficacies at `gather!`).

In the frame of a slice every emission is `D` steps later than in the serial run:
  - at the start the time of the last spike of each neuron is moved by `D` steps, and the state does not relax during the first `D` steps (`idle`): the spikes of
    these steps are those of the time before the model was partitioned, which the state contains already;
  - at the end the time is moved back, and the last `D` steps, which the slices have not seen, are made on the whole synapse by the update of the rule.
=#

# ---- start: delays and state of the slices --------------------------------------------------------------------------------------------------

# Delay parameter of `c` for slices whose spikes come `D` steps late. The delays are shortened in whole steps: a delay in ms less `D` steps, rounded up again, could be
# one step longer. All slices have the ring slots of the longest delay of the whole synapse.
function _shortened_delays(c::SpikingSynapse, delaysteps, D::Int, dt)
    (; delaytime, weights_change, pair_traces) = c.param
    FT, ahead = eltype(delaytime), delaysteps .- D                  # `Int`: no delay is shorter than `D`, and all of them fit before the subtraction
    return _delay_parameter(FT[d * dt for d in ahead]; delaysteps = _steps_type(c.param).(ahead), dt = FT[dt], buffer = zeros(FT, 0, maximum(ahead; init = 0) + 1),
                            weights_change, pair_traces, idle = _efficacy_travels(c) ? D : 0)
end

_start_late!(c) = nothing
function _start_late!(c::SpikingSynapse)
    _efficacy_travels(c) && c.param.idle > 0 && (c.STPVars.last_spike .+= c.param.idle * _ms64(c.param.dt[1]))
    return nothing
end

# ---- what is refused ----------------------------------------------------------------------------------------------------------------------

# Whether the short-term state of the presynaptic neurons advances with the spikes that are emitted in a run (`plastic`: `train!`).
_follows_emissions(c, plastic::Bool) = false
_follows_emissions(c::SpikingSynapse, plastic::Bool) = plastic && _efficacy_travels(c) && any(c.STPVars.active)

# The spikes of the last `D` steps reach the partitions in the next run, but belong to the short-term rule as it was when they were emitted: running, or not (`sim!`,
# `set_STP!`). A slice has no record of that, so the rule must stay as it was in the last run, in all partitions.
function _check_emission_rules_kept(pm::PartitionedModel, plastic::Bool)
    (pm.exchange === :in_step || pm.nparts == 1 || isempty(pm.emission_rules)) && return nothing
    changed = [k for k in eachindex(pm.conns) if any(part -> _follows_emissions(part.C[k], plastic) != pm.emission_rules[k], pm.parts)]
    isempty(changed) && return nothing
    names, before = [pm.conns[k].name for k in changed], [pm.emission_rules[k] ? "on" : "off" for k in changed]
    throw(ArgumentError(
        "run_partitioned!: the synapse(s) $names have a short-term rule and a different delay for each pair. In the last run the rule was $before; this run " *
        "($(plastic ? "train!" : "sim!")) changes that. The rule belongs to the step in which a spike is emitted, which the partitions do not know with " *
        "exchange = :block for the spikes of the last $(pm.D) steps. Call `gather!`, then continue with the model itself or `partition` it again with " *
        "exchange = :in_step"))
end

"""
    _check_block_monitors(c)

Refuse the monitors of a connection that would record in partitions with `exchange = :block` something else than in the serial run: the spikes and the state of the
presynaptic neurons, which come late, and the delays, which are shorter.
"""
_check_block_monitors(c) = nothing
function _check_block_monitors(c::SpikingSynapse)
    variables = get(get(c.records, :meta, Dict()), :var_map, Dict())
    for key in get(c.records, :data, ())
        group, name = get(variables, key, (:none, key))
        name === :fireJ && _refuse_monitor(c, name, "with exchange = :block a partition gets the presynaptic spikes late")
        group === :param && _refuse_monitor(c, name, "with exchange = :block the delays of a partition are shorter by the exchange period")
        group === :STPVars && name in (:u, :x, :_ρ, :last_spike) && _efficacy_travels(c) && _refuse_monitor(c, name,
            "with a different delay for each pair the short-term state follows the emitted spikes, which a partition gets late with exchange = :block")
    end
    return nothing
end

# ---- end: short-term state and efficacies in flight of the whole synapse ----------------------------------------------------------------------

# Time of the clock `m` steps ago, as it was computed then.
_time_steps_ago(T::Time, m::Integer) = T.t0 + _elapsed(T.tt[1] - m - T.tt0, T.dt64, T.steps_per_ms)

# A time moved by `D` steps, without the rounding of the difference if it is on the grid of the present run: the time that the clock had at this step.
function _moved_back(T::Time, t::Float64, D::Int)
    isfinite(t) || return t
    moved = t - D * T.dt64
    on_grid = _time_steps_ago(T, round(Int, (T.t[1] - moved) / T.dt64))
    return abs(on_grid - moved) < 1e-6 * T.dt64 ? on_grid : moved
end

"""
    _advance_emissions!(pm, c, slice, lists, nslots)

Short-term state of `c`, which has just been copied from the slices, brought from the last spikes that they have seen to the end of the run, and the efficacies of the
spikes in flight. `lists`: the spikes of the last steps, at least those of the last period, the most recent first; `slice`: delay parameter of a slice; `nslots`:
number of slots of the ring of `c`.
"""
function _advance_emissions!(pm::PartitionedModel, c::SpikingSynapse, slice, lists, nslots::Int)
    _efficacy_travels(c) || return nothing
    param, vars, clock = c.param, c.STPVars, pm.parts[1].time
    vars.last_spike .= _moved_back.(Ref(clock), vars.last_spike, pm.D)

    FT = eltype(param.delaytime)
    resize!(param.efficacy_ring, nslots)
    slot(m) = mod(-1 - m, nslots) + 1                       # of the step `m` steps back, as the spike lists (`_store_spike_ring!`)
    for m in pm.D:(nslots-1)                                # known to the slices
        efficacies = _slice_ring_list(slice, slice.efficacy_ring, m - pm.D)
        param.efficacy_ring[slot(m)] = length(efficacies) == length(lists[m+1]) ? efficacies : fill(_no_efficacy(FT), length(lists[m+1]))
    end

    advances = !isempty(pm.emission_rules) && pm.emission_rules[findfirst(x -> x === c, pm.conns)]    # as in the run, whatever the switch is now
    dt = _step_dt(c, pm.dt)
    for m in pm.D-1:-1:0                                    # the last period, oldest step first
        spikes = lists[m+1]
        efficacies = fill(_no_efficacy(FT), length(spikes))
        m < nslots && (param.efficacy_ring[slot(m)] = efficacies)
        advances || continue
        t = _time_steps_ago(clock, m)
        _emit_efficacies!(vars, c.STPParam, spikes, last -> _rounded_interval(t, last, dt), t)
        efficacies .= view(vars._ρ, spikes)
        _relax_short_term!(vars, c.STPParam, dt)
    end
    return nothing
end
