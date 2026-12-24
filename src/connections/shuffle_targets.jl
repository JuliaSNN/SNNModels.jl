#=
Random permutation of the postsynaptic targets of a `SpikingSynapse`, e.g. to remove the structure of a trained connection and keep its weights.

Inputs    a synapse with any delays, receptors and plasticity rules, before or after a run; a random number generator.
Outputs   `shuffle_targets!`: the same synapse with other targets, whose arrays, index tables and spikes in flight agree with them.

The targets are drawn first, on a copy, so that a failure leaves the synapse as it was. The columns are then sorted again, and every array with one
entry per synapse moves in the same way.
=#

# ---- permutation of the synapses ------------------------------------------------------------------------------------------------

"""
    shuffle_targets!(c::SpikingSynapse; rng = Random.default_rng()) -> c

Permute the postsynaptic neurons of `c` at random among its synapses, in place. Every synapse keeps its presynaptic neuron, weight, efficacy, delay
and receptor, so the out-degrees and the output weights of the presynaptic neurons do not change; the in-degree of every postsynaptic neuron does not
change either, but which weights it receives does. A plastic synapse goes on learning on the new connectivity.

`shuffle!(c.I)` is not equivalent: the tables that lead from a postsynaptic neuron to its synapses would describe the old targets, and a
plasticity rule would change the weights of other synapses.

# Repeated pairs and autapses
- If no pair (postsynaptic, presynaptic) is stored more than once, none is afterwards. A multi-receptor synapse that has repeated pairs may get
  others. In a synapse with one receptor they are an `ArgumentError`: its rules and kernels take the pairs as distinct.
- A synapse of a population onto itself without autapses gets none. If it has autapses, or joins two populations, any target is allowed.

The targets are permuted uniformly, then every synapse that breaks these conditions exchanges its target with that of synapses drawn at random until
both are allowed. The result is therefore not exactly uniform over the permutations that satisfy the conditions; the difference grows with the density
of the connection. If no exchange is found, an `ArgumentError` is thrown and the synapse is unchanged. This can happen in a full or nearly full matrix, or
when the degrees leave few other arrangements; it depends on the draws, so that another `rng` may succeed.

# Spikes in flight
None is lost. Where they arrive depends on how the synapse stores them:
- one delay common to all synapses, a delay per synapse with a plasticity rule or with weights that something else changes
  (`expect_weight_changes!`), and every multi-receptor synapse: the spikes are stored, and the input arrives at the new targets;
- a delay per synapse and constant weights: the increments are stored by postsynaptic neuron and arrive at the old targets. The spikes emitted
  after the call go to the new ones.

# What does not follow
- The records of the variables of `c` (`monitor!(c, [:W])`) are by position in the storage: a row belongs to another synapse after the call.
- `SynapseNormalization` keeps the summed weight that every neuron had when it was built. Build it again to keep the new sums.
- The partitions of a model hold copies: call `gather!`, then this function, then `partition`.
- A plasticity rule of yours with one value per synapse in its parameters or state must declare it `SNNModels.PerSynapse()` (see
  [`partition_layout`](@ref)); a vector of this length that is not declared is an `ArgumentError`.

# Example
```julia
using SNNModels, Random
@load_units
E = IF(N = 400)
EE = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 2.0, σ = 0.5), LTPParam = STDPGerstner())
weights = sort(EE.W)
shuffle_targets!(EE; rng = Xoshiro(1))
sort(EE.W) == weights        # true
```
"""
function shuffle_targets!(c::SpikingSynapse; rng::Random.AbstractRNG = Random.default_rng())
    # all that can fail comes before the first change
    rule_values = _per_synapse_values_of_rules(c)
    targets = _draw_shuffled_targets(c, rng)

    # deferred updates (vSTDPParameter) use the state of the old targets: they are written into the weights, and nothing is left pending
    sync_weights!(c)

    order = _order_in_columns(c.colptr, targets)
    c.I .= view(targets, order)
    foreach(x -> _reorder_synapses!(x, order), (c.W, c.ρ, rule_values...))
    _reorder_transmission!(c.param, order)

    _rebuild_row_tables!(c)
    return c
end

export shuffle_targets!

# Synapse `order[s]` of the storage goes to position `s`: the columns stay where they are, sorted by target (equal pairs keep their order).
function _order_in_columns(colptr, targets)
    order = collect(Int32, eachindex(targets))
    for j in 1:(length(colptr)-1)
        column = view(order, colptr[j]:(colptr[j+1]-1))
        sort!(column; by = s -> @inbounds(targets[s]), alg = MergeSort)
    end
    return order
end

# A vector of another length is not stored (empty), or holds one value for all the synapses.
_reorder_synapses!(x::AbstractVector, order) = length(x) == length(order) ? copyto!(x, x[order]) : x

# ---- delays, receptors and spikes in flight -------------------------------------------------------------------------------------

_reorder_transmission!(::SpikingSynapseParameter, order) = nothing

# The delays in steps move with the delays, so that the tables stay valid and `forward!` does not make them again, which would empty the buffer. The
# spike lists hold presynaptic neurons and the buffer postsynaptic ones: neither depends on the positions of the synapses. The queues hold positions: they
# are made again from the spike lists.
function _reorder_transmission!(param::SpikingSynapseDelayParameter, order)
    _reorder_synapses!(param.delaytime, order)
    _reorder_synapses!(param.delaysteps, order)
    param.events.valid = false
    return nothing
end

function _reorder_transmission!(param::SpikingSynapseReceptorParameter, order)
    param.pending = _renumber_queues(param.pending, param.dsteps, order)       # with the delays of the old positions
    _reorder_synapses!(param.receptor, order)
    _reorder_synapses!(param.delaytime, order)
    _reorder_synapses!(param.dsteps, order)
    invalidate_chunk_ptr!(param.groups)
    return nothing
end

# Queues of the synapses in flight with the new positions. The chunks of a threaded run divide them by target, which has changed: they become one
# chunk, in the order of a serial run (older emissions, those with longer delays, first; then by presynaptic neuron, as the positions).
# `_pending_layout!` divides them again at the next step.
function _renumber_queues(pending, dsteps, order)
    isempty(pending) && return pending
    position = invperm(order)
    return [map(eachindex(first(pending))) do slot
        queue = reduce(vcat, [queues[slot] for queues in pending])
        sort!(queue; by = s -> (-dsteps[s], s))
        Int32[position[s] for s in queue]
    end]
end

# ---- state of the rules ---------------------------------------------------------------------------------------------------------

# Vectors with one value per synapse in the parameters and the state of the rules. Those of the library are the presynaptic traces with one delay per pair, and the
# snapshots of vSTDPParameter, which `sync_weights!` clears; a rule of a user declares its own.
function _per_synapse_values_of_rules(c::SpikingSynapse)
    traces = _traces_per_synapse(c)
    values = collect(AbstractVector, traces)
    for owner in (c.LTPParam, c.STPParam, c.LTPVars, c.STPVars)
        roles = partition_layout(owner).roles
        for f in fieldnames(typeof(owner))
            x, role = getfield(owner, f), get(roles, f, nothing)
            x isa AbstractVector && length(x) == length(c.W) > 1 && !any(trace -> trace === x, traces) || continue
            role isa Union{PerSynapse,PerSynapseOrCommon} && push!(values, x)
            role === nothing && _refuse_unknown_values(c, owner, f)
        end
    end
    return values
end

_refuse_unknown_values(c, owner, field) = throw(ArgumentError(
    "shuffle_targets!: $(nameof(typeof(owner))).$field of the synapse $(c.name) has as many entries as there are synapses: declare what it holds, e.g. " *
    "`SNNModels.partition_layout(::$(nameof(typeof(owner)))) = PartitionLayout(; roles = (; $field = SNNModels.PerSynapse()))`"))

# ---- random targets -------------------------------------------------------------------------------------------------------------

# What the pairs (postsynaptic neuron, presynaptic neuron) of a connection may not be.
struct PairRules
    no_repeats::Bool
    no_autapses::Bool
end

# Exchanges tried for one synapse. In a random matrix of density p about (1 - p)^2 of them are allowed.
const _EXCHANGE_ATTEMPTS = 10_000

# Permuted copy of `c.I`, in the order of the storage, whose pairs follow the rules that those of `c` follow.
function _draw_shuffled_targets(c::SpikingSynapse, rng)
    (; colptr, I) = c
    Npost = length(c.fireI)
    recurrent = haskey(c.targets, :pre) && isequal(c.targets[:pre], get(c.targets, :post, nothing))

    has_repeats = !isempty(_forbidden_pairs(I, colptr, Npost, PairRules(true, false)))
    has_autapses = recurrent && !isempty(_forbidden_pairs(I, colptr, Npost, PairRules(false, true)))
    has_repeats && !(c.param isa SpikingSynapseReceptorParameter) && throw(ArgumentError(
        "shuffle_targets!: the synapse $(c.name) stores a pair of neurons more than once, which only a multi-receptor synapse can do"))
    rules = PairRules(!has_repeats, recurrent && !has_autapses)

    targets = Random.shuffle!(rng, copy(I))
    for s in _forbidden_pairs(targets, colptr, Npost, rules)
        _exchange_target!(targets, colptr, s, rules, rng) || throw(ArgumentError(
            "shuffle_targets!: no other targets found for the synapse $(c.name), which has $(length(I)) synapses for $(Npost * (length(colptr) - 1)) " *
            "pairs of neurons: the connection is too dense to be shuffled without repeated pairs$(rules.no_autapses ? " and autapses" : "")"))
    end
    return targets
end

# Synapses that break a rule; of the synapses of a repeated pair, all but the first.
function _forbidden_pairs(targets, colptr, Npost::Int, rules::PairRules)
    forbidden = Int[]
    last_column = zeros(Int32, Npost)              # the last presynaptic neuron found with each target
    for j in 1:(length(colptr)-1), s in colptr[j]:(colptr[j+1]-1)
        i = targets[s]
        repeated = last_column[i] == j
        last_column[i] = j
        (rules.no_repeats && repeated || rules.no_autapses && i == j) && push!(forbidden, s)
    end
    return forbidden
end

# Give the synapse `s` the target of another one, and conversely, so that both pairs are allowed; whether it was possible. An exchange makes no
# forbidden pair, so that the synapses can be treated one after the other.
function _exchange_target!(targets, colptr, s::Int, rules::PairRules, rng)
    j = _column_of(colptr, s)
    _is_forbidden(targets, colptr, s, j, rules) || return true                 # an earlier exchange has solved it
    for _ in 1:_EXCHANGE_ATTEMPTS
        t = rand(rng, eachindex(targets))
        k = _column_of(colptr, t)
        if _can_target(targets, colptr, targets[t], j, rules) && _can_target(targets, colptr, targets[s], k, rules)
            targets[s], targets[t] = targets[t], targets[s]
            return true
        end
    end
    return false
end

# presynaptic neuron of the synapse `s`
_column_of(colptr, s) = searchsortedlast(colptr, s)
_targets_of(targets, colptr, j) = view(targets, colptr[j]:(colptr[j+1]-1))

_is_forbidden(targets, colptr, s, j, rules::PairRules) =
    (rules.no_autapses && targets[s] == j) || (rules.no_repeats && count(==(targets[s]), _targets_of(targets, colptr, j)) > 1)

# Whether a new synapse from the presynaptic neuron `j` onto `i` follows the rules.
_can_target(targets, colptr, i, j, rules::PairRules) =
    !(rules.no_autapses && i == j) && !(rules.no_repeats && count(==(i), _targets_of(targets, colptr, j)) > 0)
