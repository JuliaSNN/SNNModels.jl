#=
Exchange of spikes between partitions: every partition posts its own spikes in an outbox per source population, and reads the outboxes
of all partitions into its proxies.

Inputs    the spike lists of the slices of a population, at every step.
Outputs   `Outbox`; the proxy of a source population (`Identity` with a fed spike list), which holds the spikes of the whole population.

What the exchange relies on (note for developers; the loops are in `runner.jl`)
-------------------------------------------------------------------------------
All partitions are in one process and read the memory of the others. Nothing is copied or sent by the exchange itself: a partition writes, the workers meet, the
others read. An exchange between processes has to replace each of the following.

Data that one partition writes and others read during a run:
1. the outboxes (`ids`, `last`): in both modes;
2. the rates of whole populations (`ValueBoard`, `value_exchange.jl`): `:in_step` only;
3. the weights of a `RateSynapse` that learns, one array updated by columns, and its parameter after a `perturbation!`: `:in_step` only;
4. at a turnover event the whole synapse, assembled and rewired by the worker of the first partition, and the random stream after its draws: `:in_step` only;
5. the counts of the progress bar, read by the first worker, and the flag that a `perturbation!` has changed something: `:in_step` only.
Data of the original model written by all partitions: the dense records, each partition its own rows. The spikes to be recorded stay in a log per partition, and are
merged when the workers have ended, as are the clock and the state (`gather!`).

What a meeting (`barrier_wait!`) guarantees:
- everything written before it by any worker is visible to all after it (release and acquire on `round`), also plain arrays; no other synchronisation exists;
- nobody passes before all have arrived; all workers make the same number of meetings, because each decides from its own copy of the same clock whether a step has a
  turnover event, a sample of weights, or a weight update;
- two buffers are enough: the buffer of a step (or period) is written before one meeting and read between this one and the next, while the other is written. Which one is
  written follows from the number of periods completed (`pm.nblocks`), which is continued over runs, is not changed by a reset, and is the same for all workers.

What a period of `:block` needs: one meeting every `D` steps, with `D` not longer than any delay, and only the outboxes (1), complete for all `D` steps. The spikes of a
period are read in the next one, so that the last period of a run is still in the outboxes at its end: the next run or `gather!` takes it from there. A run is
therefore a whole number of periods.
What a step of `:in_step` needs more: one meeting between the integration and the connections of every step; a second one for a weight update of rate units, one for a
sample of these weights and two for a `perturbation!` in such a model; two for each turnover event.

Bounds: at most one spike per neuron and step, hence `D` entries per neuron in a buffer. The lists of a partition are ascending within a step.
Workers: a waiting worker spins without giving its thread to another task, so each needs a core of its own; a worker stays on its thread, to which the treatment of
subnormal numbers belongs. A failed worker is seen by the others at their next meeting.
=#

"""
    Outbox(neurons, D)

Spikes emitted by one partition for one source population, in two buffers used in turn (one is written while the other is read).
`ids[b]` holds the neurons that fired in `D` steps, as numbers of the whole population, in step order and ascending within a step;
`last[b][k]+1 : last[b][k+1]` are the entries of the `k`-th step. `neurons`: neurons of the partition in the population.
"""
mutable struct Outbox                     # mutable: passed by reference to a dynamically dispatched function, without a copy per step
    const ids::NTuple{2,Vector{Int32}}
    const last::NTuple{2,Vector{Int32}}
    const neurons::NeuronList
end

function Outbox(neurons::NeuronList, D::Integer)
    ids() = Vector{Int32}(undef, length(neurons) * D)     # at most one spike per neuron and step
    last() = zeros(Int32, D + 1 + 32)                     # 32 spare entries: the arrays of two partitions share no cache line
    return Outbox((ids(), ids()), (last(), last()), neurons)
end

# Post the first `nspikes` entries of the local list `idx` as step `k` of buffer `b`.
@inline function _post_spikes!(outbox::Outbox, b::Int, k::Int, idx::Vector{Int32}, nspikes::Int)
    ids, last = outbox.ids[b], outbox.last[b]
    n = Int(last[k])
    _write_neurons!(ids, n, idx, nspikes, outbox.neurons)
    last[k+1] = n + nspikes
    return nothing
end

# Post the spikes of this step of the local population `p`. Its own spike list is filled here and reused by the recorder.
function _post_population_spikes!(p::AbstractPopulation, outbox::Outbox, b::Int, k::Int)
    spikes = p.spikes
    spike_list!(spikes, p.fire)
    _post_spikes!(outbox, b, k, spikes.idx, spikes.n)
    return nothing
end

# ---- proxies --------------------------------------------------------------------------------------------------------------------

# Population that stands for the spikes of the whole population `pop` in a partition.
function _proxy(pop::AbstractPopulation)
    N = Int(pop.N)
    return Identity(; N = N, name = "proxy_" * pop.name, VFT = Vector{float_type(pop)}, spikes = fed_spike_index(N))
end

# Whether the connection `c` reads the flags `fire` of its proxy, and not only the list of the spikes. The flags cost two writes per spike of the whole network in
# every partition, at places that are in no cache in a large network. True for what is not known: a rule of a user, a monitor of `fireJ`.
_reads_flags(c) = true
_reads_flags(c::SpikingSynapse) = !(_reads_only_spike_list(c.LTPParam) && _reads_only_spike_list(c.STPParam)) || _is_monitored(c)
_reads_only_spike_list(rule) = _is_library_type(rule) && !(rule isa Union{iSTDPPotential,vSTDPDenseParameter})      # these call `arriving_flags`

# From now on write the flags of `proxy`, or leave them all false. The spikes of the last step are still in the list.
function _write_flags!(proxy::Identity, written::Bool)
    spikes, fire = proxy.spikes, proxy.fire
    fill!(fire, false)
    if written
        @inbounds for q in 1:spikes.n
            fire[spikes.idx[q]] = true
        end
    end
    return nothing
end

# Remove the spikes of the previous step: the flags are cleared where they were set, not over the whole population.
function _clear_proxy!(proxy::Identity, flagged::Bool)
    spikes, fire = proxy.spikes, proxy.fire
    if flagged
        @inbounds for q in 1:spikes.n
            fire[spikes.idx[q]] = false
        end
    end
    spikes.n = 0
    return nothing
end

# Spikes of step `k` of buffer `b` of all partitions, one partition after the other. The list is ascending, as in a serial run, if the slices
# follow one another in the population; otherwise `_sort_proxy!` sorts it. `flagged`: write the flags too (`_reads_flags`).
function _feed_proxy!(proxy::Identity, outboxes::Vector{Outbox}, b::Int, k::Int, flagged::Bool)
    _clear_proxy!(proxy, flagged)
    fire, idx = proxy.fire, proxy.spikes.idx

    n = 0
    @inbounds for outbox in outboxes
        ids, last = outbox.ids[b], outbox.last[b]
        before, nspikes = Int(last[k]), Int(last[k+1] - last[k])
        copyto!(idx, n + 1, ids, before + 1, nspikes)
        n += nspikes
    end
    if flagged
        @inbounds for q in 1:n
            fire[idx[q]] = true
        end
    end
    proxy.spikes.n = n
    return nothing
end

# Put the spikes that `_feed_proxy!` has just written in ascending order: those of each partition are an ascending run. The synapses then add the
# spikes to a neuron in the order of the serial run, which the rounding of the sums depends on.
function _sort_proxy!(proxy::Identity, outboxes::Vector{Outbox}, b::Int, k::Int, buffer::MergeBuffer)
    n = 0
    @inbounds for (p, outbox) in enumerate(outboxes)
        last = outbox.last[b]
        n += last[k+1] - last[k]
        buffer.ends[p] = n
    end
    _merge_runs!(proxy.spikes.idx, buffer.spare, 1, buffer.ends, length(outboxes))
    return nothing
end
