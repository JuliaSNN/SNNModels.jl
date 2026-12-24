#=
Comparison of what a `perturbation!` does to the whole model with what it does to the partitions.

Purpose   a function that is declared local (`LocalPerturbation`) but reads other neurons, their number or their positions gives other results in partitions,
          without a message. It is applied to a copy of the whole model and to the partitions of this copy, which must then agree bit for bit.
Inputs    the calls of the run (`PerturbationCalls`), and the original model: during a run it keeps the state from before the first call.
Outputs   `_check_is_local`, which throws an `ArgumentError` that names the component and the field.

A small value, different for every neuron and synapse, is added to the state of the copy (`_spread_state!`): in a model that starts with one potential for all
the neurons, the mean over a slice would else be the mean over the population. A function that cannot deal with this state is given the original one.
=#

"""
    _check_is_local(calls, pm, t)

Compare the call of the function at the time `t` (ms) on copies. The random stream of the task is left as it is.
"""
function _check_is_local(calls::PerturbationCalls, pm::PartitionedModel, t::Float64)
    stream = copy(Random.default_rng())
    try
        whole = _copy_of_original(pm)
        _spread_state!(whole, pm)
        before = _what_must_stay(whole)
        fresh = _partitions_of_copy(whole, pm)

        accepted = try
            _call_on_copy!(calls, whole, pm, t)
            true
        catch e
            e isa InterruptException && rethrow()
            false
        end
        if !accepted                                     # the state from before the first call, which the run has gone through itself if `t` is 0
            whole = _copy_of_original(pm)
            before = _what_must_stay(whole)
            fresh = _partitions_of_copy(whole, pm)
            _call_on_copy!(calls, whole, pm, t)
        end
        _check_what_must_stay(whole, before, t)
        _compare_with_partitions!(calls, whole, fresh, pm.stim_slots, t)
    finally
        copy!(Random.default_rng(), stream)
    end
    return nothing
end

# ---- copies ---------------------------------------------------------------------------------------------------------------------

# The delays in steps are computed in the copy, as they are for the partitions.
function _copy_of_original(pm::PartitionedModel)
    P, C, S = modelcopy((pm.pops, pm.conns, pm.stims))
    for c in C
        delay = _delay_for_slices(c, pm.dt, 0)
        delay === nothing || (c.param = delay)
    end
    return (; P, C, S)
end

function _partitions_of_copy(whole, pm::PartitionedModel)
    (; P, C, S) = whole
    clock = deepcopy(pm.time)
    plan = _plan_partition(P, C, S, pm.slices; pm.dt, exchange = :in_step, D = 1, pm.streams, time = clock)
    return _split_model(plan)
end

function _call_on_copy!(calls::PerturbationCalls, whole, pm::PartitionedModel, t)
    S = AbstractStimulus[k == 0 ? EmptyStimulus() : whole.S[k] for k in pm.stim_slots]
    _call_on_copy!(calls, whole.P, whole.C, S, pm.dt, t)
    return nothing
end

function _call_on_copy!(calls::PerturbationCalls, P, C, S, dt, t)
    before = copy(Random.default_rng())
    calls.f(; P, C, S, t, dt, calls.start_time)
    _same_stream(before) || _refuse_perturbation_draws(t)
    return nothing
end

# ---- different values for all neurons and synapses -----------------------------------------------------------------------------

function _spread_state!(whole, pm::PartitionedModel)
    rng = Random.Xoshiro(20)
    foreach((p, layout) -> _spread_fields!(rng, layout, p, Int(p.N)), whole.P, pm.layouts)
    for (c, layout) in zip(whole.C, pm.conn_layouts)
        _is_transmitting(c) || continue
        _spread_weights!(rng, c.W)
        c isa SpikingSynapse || continue
        _spread_weights!(rng, c.ρ)
        foreach(f -> _spread_fields!(rng, layout.roles[f], getfield(c, f), length(c.fireI)), (:LTPVars, :STPVars))
    end
    for s in whole.S
        hasfield(typeof(s), :W) && _spread_weights!(rng, s.W)
    end
    return nothing
end

# The state that a run changes, not the parameters (`Constant`). An array of another size is not stored.
_spread_fields!(rng, role, x, N) = nothing
function _spread_fields!(rng, layout::PartitionLayout, x, N::Int)
    for (f, role) in pairs(layout.roles)
        _spread_fields!(rng, role, getfield(x, f), N)
    end
    return nothing
end
_spread_fields!(rng, role::PerNeuronRole, x::NamedTuple, N::Int) = foreach(y -> _spread_fields!(rng, role, y, N), values(x))
_spread_fields!(rng, role::PerNeuronRole, x::AbstractArray{<:AbstractFloat}, N::Int) =
    _neuron_dim(role, x) == N ? _spread_values!(rng, x) : nothing
_spread_fields!(rng, ::PerPre, x::AbstractArray{<:AbstractFloat}, N::Int) = _spread_values!(rng, x)

function _spread_values!(rng, x::AbstractArray{T}) where {T}
    for k in eachindex(x)
        isfinite(x[k]) && (x[k] += (abs(x[k]) / 16 + T(1 / 64)) * rand(rng, T))
    end
    return nothing
end

# The weights keep their sign, and those that are 0 stay so.
_spread_weights!(rng, W::AbstractVector{T}) where {T} = (foreach(k -> W[k] *= 1 + rand(rng, T) / 16, eachindex(W)); nothing)

# ---- what the function may not change ------------------------------------------------------------------------------------------

# Connectivity, and the arrays that the components hold, which other components hold too.
function _what_must_stay(whole)
    structure = [_is_transmitting(c) || hasfield(typeof(c), :colptr) ? (copy(c.I), copy(c.colptr)) : nothing for c in [whole.C; whole.S]]
    arrays = [Any[(f, getfield(x, f)) for f in fieldnames(typeof(x)) if getfield(x, f) isa AbstractArray] for x in [whole.P; whole.C; whole.S]]
    has_delay_steps = [_has_delay_steps(c) for c in whole.C]
    return (; structure, arrays, has_delay_steps)
end

# Whether the delays of `c` have been converted to steps; setting them again undoes it. A multi-receptor synapse without delays never has any.
_has_delay_steps(c) = c isa SpikingSynapse && hasfield(typeof(c.param), :dt) && !isnan(first(c.param.dt))

function _check_what_must_stay(whole, before, t)
    for (c, structure) in zip([whole.C; whole.S], before.structure)
        structure === nothing || (c.I, c.colptr) == structure ||
            _perturbation_error(t, "changes the connectivity of the $(_place_of(c)): stop the run, call `gather!`, change the model and call `partition` again")
    end
    for (x, arrays) in zip([whole.P; whole.C; whole.S], before.arrays), (f, array) in arrays
        getfield(x, f) === array || _perturbation_error(t, "puts another array in the field `$f` of the $(_place_of(x)), while other components keep the " *
                                                           "one that was there: change it in place (`x.$f .= ...`)")
    end
    for (c, had_delay_steps) in zip(whole.C, before.has_delay_steps)
        had_delay_steps && !_has_delay_steps(c) && _perturbation_error(t,
            "sets the delays of the synapse $(c.name) again, which drops the spikes in flight: not supported in partitions")
    end
    return nothing
end

_place_of(p::AbstractPopulation) = _describe(p)
_place_of(c::SpikingSynapse) = "synapse $(c.name)"
_place_of(c::AbstractConnection) = "connection $(_owner_name(c))"
_place_of(s::AbstractStimulus) = "stimulus $(_owner_name(s))"

# ---- comparison -----------------------------------------------------------------------------------------------------------------

# `whole`: the copy, after the call; `fresh`: the partitions of the copy from before the call; `stim_slots`: places of the stimuli, with the empty ones, in the
# model.
function _compare_with_partitions!(calls::PerturbationCalls, whole, fresh::PartitionedModel, stim_slots, t)
    # a parameter may have been replaced by one with other arrays
    layouts, conn_layouts = map(_population_layout_of, whole.P), map(_complete_layout, whole.C)
    index = Dict(p.id => i for (i, p) in enumerate(whole.P))
    sent = [copy(first(writer.board.values)) for (_, writer) in first(fresh.parts).writers]

    for (p, part) in enumerate(fresh.parts)
        view = PartitionView(part, stim_slots)
        _call_on_copy!(calls, view.P, view.C, view.S, fresh.dt, t)
        _check_presynaptic_vectors(view, part, sent, t)

        names = String[]
        for (i, pop) in enumerate(whole.P)
            neurons = _replica_of(part, i) === nothing ? fresh.slices[i][p] : (1:Int(pop.N))
            _differing_parts!(names, layouts[i], pop, view.P[i], Cut(pop.N, neurons), _describe(pop))
        end
        for (k, c) in enumerate(whole.C)
            c isa EmptySynapse && continue
            neurons = fresh.slices[index[c.targets[:post]]][p]
            _differing_connection!(names, c, view.C[k], conn_layouts[k], neurons)
        end
        for (k, s) in enumerate(whole.S)
            _differing_stimulus!(names, s, part.S[k], fresh.slices[index[s.targets[:post]]][p])
        end
        isempty(names) || _refuse_not_local(names, p, t)
    end
    return nothing
end

_refuse_not_local(names, p::Int, t) = _perturbation_error(t,
    "is declared local (`LocalPerturbation`), but what it does to the partition $p is not what it does to the same neurons of the whole model, in " *
    "$(join(first(names, 5), ", "))$(length(names) > 5 ? " and $(length(names) - 5) others" : ""). A local function gives every neuron and synapse a " *
    "value that depends on its own state and on the time, not on the other neurons, on their number `N` or on the position in the population. Run the function " *
    "with one partition")

# As `_check_slice`, but the names of all the fields that differ.
function _differing_parts!(names, layout::PartitionLayout, x, y, cut::Cut, what::String)
    _field_names(x) == _field_names(y) || return push!(names, what)
    for (f, role) in pairs(layout.roles)
        _differing_part!(names, role, getfield(x, f), getfield(y, f), cut, "$what.$f")
    end
    return names
end
_differing_part!(names, layout::PartitionLayout, x, y, cut::Cut, what) = _differing_parts!(names, layout, x, y, cut, what)
_differing_part!(names, role::Constant, x, y, cut::Cut, what) = _differing_parts!(names, role.layout, x, y, cut, what)
_differing_part!(names, role::FieldRole, x, y, cut::Cut, what) = _is_part(role, x, y, cut) ? names : push!(names, what)

function _differing_connection!(names, c, q, layout::PartitionLayout, r::NeuronList)
    # the state of a turnover rule is held by the rule on the whole synapse, in one partition
    c isa Turnover && return _same_value(c.param, q.param) ? names : push!(names, "$(_place_of(c)).param")
    synapses = _is_transmitting(c) ? findall(i -> i in r, c.I) : Int[]
    N = c isa AbstractNormalization ? _number_of_targets(c) : c isa SpikingSynapse ? length(c.fireI) : length(c.g)
    return _differing_parts!(names, layout, c, q, Cut(N, r; synapses, nsynapses = _is_transmitting(c) ? length(c.W) : 0), _place_of(c))
end

# ---- stimuli
# The form of a stimulus in a partition has other fields: the parameter, the weights and the state that `gather!` writes back are compared.

function _differing_stimulus!(names, s, q, r::NeuronList)
    _same_stimulus_parameter(s, q, r) || push!(names, "$(_place_of(s)).param")
    _same_stimulus_state(s, q, r) || push!(names, "$(_place_of(s)) (weights or state)")
    return names
end

_same_stimulus_parameter(s, q, r) = _same_value(s.param, q.param)
_same_stimulus_parameter(s::CurrentStimulus, q, r) = _same_entries(view(s.param.I_base, r), q.param.I_base) &&
    _same_entries(view(s.param.α, r), q.param.α) && _same_value(s.param.I_dist, q.param.I_dist)

_same_stimulus_state(s, q, r) = true
_same_stimulus_state(s::Union{PoissonStimulusLayer,SpikeTimeStimulus}, q, r) =
    _same_entries(view(s.W, findall(i -> i in r, s.I)), q.W) && s.fire == q.fire && _same_position(s, q)
_same_position(s, q) = true
_same_position(s::SpikeTimeStimulus, q) = (s.next_index, s.last_call) == (q.next_index, q.last_call)

# ---- vectors of the presynaptic populations
# A connection of a partition reads the spikes from a proxy, which is empty before the first step, and the rates from a board common to all partitions.

function _check_presynaptic_vectors(view::PartitionView, part::Partition, sent, t)
    read_only(vector, field) = for c in view.C
        hasfield(typeof(c), field) && getfield(c, field) === vector && _perturbation_error(t,
            "changes `$field` of the $(_place_of(c)): the vectors of the presynaptic population are read-only, change the population itself")
    end
    foreach(proxy -> any(proxy.fire) && read_only(proxy.fire, :fireJ), part.proxies)
    for ((_, writer), values) in zip(part.writers, sent)
        rates = first(writer.board.values)
        isequal(rates, values) || read_only(rates, :rJ)
    end
    return nothing
end
