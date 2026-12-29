#=
Calls of a `perturbation!` in a run with several partitions.

Purpose   before every step each partition calls the function with its pieces of the model, then brings in line what it holds in two places.
Inputs    a `PartitionedModel` at the start of a run and a `LocalPerturbation`.
Outputs   `PerturbationCalls` (`_perturbation_calls`: with the checks before the run), `_perturb_partitions!` (one step), `_check_original` (end of the run).

What a partition holds in two places, or reads once per run, and what is done about it:
- the parameter of a population, read once per run: read again after every call;
- a random population, updated on a copy of the whole of it (`Replica`): the function is given this copy, which is the same in all the partitions;
- the weights and the parameter of a `RateSynapse`, whose update divides the columns of one common array: the function is given the rows of the partition,
  which are written into the common array when all the partitions have made the call;
- the spikes of a presynaptic population, held by its proxy, and the rates that the partitions exchange: read-only, compared by `_check_is_local`;
- a parameter that two populations or stimuli share: a change of one of them alone is found by `_check_is_local`;
- the parameters, currents and weights of the original model: written by `gather!` (`gather_parameters.jl`).
=#

# ---- what the function is given -------------------------------------------------------------------------------------------------

"""
    PartitionView

The components of one partition as a `perturbation!` sees them, at their positions in the model, with the empty stimuli. `given` are the same objects, to find
one that is put in the place of another; `relays` the `Identity` populations whose update visits only the neurons that the stimuli have written, and
`relay_marks` the state of their inputs before a call.
"""
struct PartitionView
    P::Vector{AbstractPopulation}
    C::Vector{AbstractConnection}
    S::Vector{AbstractStimulus}
    given::Vector{Any}
    relays::Vector{Identity}
    relay_marks::Vector{NTuple{3,Int}}
end

function PartitionView(part::Partition, stim_slots)
    P = AbstractPopulation[_seen_population(part, i) for i in eachindex(part.P)]
    C = AbstractConnection[_stored_rows(c) for c in part.C]
    S = AbstractStimulus[k == 0 ? EmptyStimulus() : part.S[k] for k in stim_slots]
    relays = Identity[p for p in P if p isa Identity && _list_driven(p)]
    return PartitionView(P, C, S, Any[P; C; S], relays, fill((0, 0, 0), length(relays)))
end

_replica_of(part::Partition, i::Int) = isempty(part.random) || !(part.random[i] isa Replica) ? nothing : part.random[i]
_seen_population(part::Partition, i::Int) = (replica = _replica_of(part, i); replica === nothing ? part.P[i] : replica.population)

# ---- the calls of a run ---------------------------------------------------------------------------------------------------------

"""
    PerturbationCalls

A `perturbation!` in a run: the function `f`, the grid of the times, the time of the model at the start, and per partition what the function is given and its
fingerprint. `has_acted`: a partition has seen a change, after which nothing is compared any more. `original`: the original model, which must not change. `subnormals`: the mode of the calling thread for subnormal numbers, in which
the function runs, as in the serial loop (`flush_subnormals` holds for the steps).
"""
struct PerturbationCalls{F}
    f::F
    grid::Tuple{Float64,Float64}
    start_time::Float64
    views::Vector{PartitionView}
    fingerprints::Vector{Fingerprint}
    has_acted::Threads.Atomic{Bool}
    original::Fingerprint
    subnormals::Bool
end

_perturbation_calls(pm::PartitionedModel, ::Nothing) = nothing
function _perturbation_calls(pm::PartitionedModel, perturbation!)
    _check_captured_objects(perturbation!, pm)
    original = Fingerprint([pm.pops; pm.conns; pm.stims]; sampled = false)
    _remember!(original)
    views = [PartitionView(part, pm.stim_slots) for part in pm.parts]
    calls = PerturbationCalls(perturbation!, _time_grid(pm.dt), get_time(pm.time), views, [Fingerprint(view.given) for view in views],
                              Threads.Atomic{Bool}(false), original, get_zero_subnormals())
    _check_is_local(calls, pm, 0.0)
    _check_original(calls)
    return calls
end

"""
    _perturb_partitions!(calls, pm, mine, barrier, n)

Call the function for the partitions `mine` of a worker, before the step `n` (0, 1, ...) of the run.
"""
function _perturb_partitions!(calls::PerturbationCalls, pm::PartitionedModel, mine, barrier::PartitionBarrier, n::Int)
    learning = !isempty(first(pm.parts).learning)
    if learning
        # the other partitions have finished the last step: the common weights are complete, recorded, and nobody reads them
        barrier_wait!(barrier)
        foreach(p -> foreach(_take_weights!, pm.parts[p].learning), mine)
    end
    for p in mine
        _perturb_partition!(calls, pm, p, n)
    end
    if learning
        foreach(p -> foreach(_put_weights!, pm.parts[p].learning), mine)
        barrier_wait!(barrier)                           # the sample at time 0 and the update of the weights read those of all the partitions
    end
    return nothing
end

function _perturb_partition!(calls::PerturbationCalls, pm::PartitionedModel, p::Int, n::Int)
    part, view, fingerprint = pm.parts[p], calls.views[p], calls.fingerprints[p]
    t = _elapsed(n, calls.grid...)

    is_watched = !calls.has_acted[]                      # nobody has seen a change yet
    is_watched && _remember!(fingerprint)
    _mark_relays!(view)
    copy!(part.stream, Random.default_rng())
    _in_subnormal_mode(() -> calls.f(; view.P, view.C, view.S, t, pm.dt, calls.start_time), calls.subnormals)

    _same_stream(part.stream) || _refuse_perturbation_draws(t)
    _check_same_components(view, t)
    _check_relays(view, t)
    is_watched && _has_changed(fingerprint) && _check_first_change(calls, pm, n, t)

    _follow_changes!(part)
    return nothing
end

# The first partition that sees a change compares the call on copies of the original model; the others go on. The call before the first step (`n` = 0) was
# compared before the run.
function _check_first_change(calls::PerturbationCalls, pm::PartitionedModel, n::Int, t::Float64)
    seen_by_another = Threads.atomic_xchg!(calls.has_acted, true)
    seen_by_another || n == 0 || _check_is_local(calls, pm, t)
    return nothing
end

# What the partition reads once per run, or records from another object than the one that the function was given.
function _follow_changes!(part::Partition)
    _read_parameters!(part)
    get_time(part.time) > 0 && return nothing
    for (i, p) in enumerate(part.P)                      # the sample at time 0 is that of the slice; the later ones follow the update of the replica
        replica = _replica_of(part, i)
        replica === nothing || _copy_fields!(replica.copies, p, replica.population, replica.neurons)
    end
    return nothing
end

# ---- checks of every call -------------------------------------------------------------------------------------------------------

_perturbation_error(t, why) = throw(ArgumentError("perturbation!: at t = $t ms the function $why"))

_refuse_perturbation_draws(t) = _perturbation_error(t,
    "draws random numbers, but it is declared local (`LocalPerturbation`): the partitions would draw other numbers for their neurons than the serial run, or " *
    "the same ones for different neurons. Draw them before the run, or run with one partition")

function _check_same_components(view::PartitionView, t)
    (; P, C, S, given) = view
    unchanged = length(P) + length(C) + length(S) == length(given)
    k = 0
    for components in (P, C, S), x in components
        k += 1
        unchanged = unchanged && x === given[k]
    end
    unchanged || _perturbation_error(t, "puts another component in `P`, `C` or `S`: change the components in place")
    return nothing
end

# The sparse update of a relay visits the neurons that its stimuli have logged. Input, spikes or spike counts written by the function are not logged: whether
# they are ever read depends on the step at which the next update of all neurons happens, which is not the same in a partition.
_relay_state(p::Identity) = (count(!iszero, p.g), count(p.fire), count(!iszero, p.spikecount))

_mark_relays!(view::PartitionView) = isempty(view.relays) ? nothing : (map!(_relay_state, view.relay_marks, view.relays); nothing)
function _check_relays(view::PartitionView, t)
    for (p, mark) in zip(view.relays, view.relay_marks)
        _relay_state(p) == mark || _perturbation_error(t,
            "writes `g`, `fire` or `spikecount` of the $(_describe(p)) (`Identity`), whose update follows the neurons that its stimuli write and does not see " *
            "the others: give the input with a stimulus or a synapse")
    end
    return nothing
end

# ---- the original model --------------------------------------------------------------------------------------------------------

# A function that holds a population of the model reads or changes the original, not the partitions.
function _check_captured_objects(perturbation!, pm::PartitionedModel)
    held = Base.IdSet{Any}(Any[pm.pops; pm.conns; pm.stims; pm.time; pm.time.t; pm.time.tt])
    foreach(((x, _),) -> isempty(x) || push!(held, x), Fingerprint(copy(held); sampled = false).arrays)
    _contains(x -> !(x isa Sizeless) && x in held, perturbation!) && throw(ArgumentError(
        "perturbation!: the function holds an object of the original model (a component, one of its arrays, or the clock), which the partitions do not use and " *
        "which stays at the start of the run: read and change the model through the arguments `P, C, S` and `t`"))
    return nothing
end

# A change through a global variable is seen only when it is done.
function _check_original(calls::PerturbationCalls)
    _has_changed(calls.original) && throw(ArgumentError(
        "perturbation!: the original model has changed during the run, which the partitions do not see: the function must change the model through the arguments " *
        "`P, C, S`, not through a variable that refers to it. The results are not those of the serial simulation: discard them, and build the model again"))
    return nothing
end

# A parameter of a replica is recorded in the slice, which does not follow it.
function _check_replica_monitors(pops, layouts, streams::Symbol)
    for (pop, layout) in zip(pops, layouts)
        _needs_replica(layout, streams) || continue
        for (key, (field, _)) in get(get(pop.records, :meta, Dict()), :var_map, Dict())
            layout.roles[field] isa Constant && throw(ArgumentError(
                "run_partitioned!: the monitor of $key of the $(_describe(pop)) is not supported together with `perturbation!`: the population draws random " *
                "numbers, and its partitions record the parameter that it had at the start of the run"))
        end
    end
    return nothing
end
