#=
Exchange of spikes between partitions: every partition posts its own spikes in an outbox per source population, and reads the outboxes
of all partitions into its proxies.

Inputs    the spike lists of the slices of a population, at every step.
Outputs   `Outbox`; the proxy of a source population (`Identity` with a fed spike list), which holds the spikes of the whole population.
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

# Remove the spikes of the previous step: the flags are cleared where they were set, not over the whole population.
function _clear_proxy!(proxy::Identity)
    spikes, fire = proxy.spikes, proxy.fire
    @inbounds for q in 1:spikes.n
        fire[spikes.idx[q]] = false
    end
    spikes.n = 0
    return nothing
end

# Spikes of step `k` of buffer `b` of all partitions, one partition after the other. The list is ascending, as in a serial run, if the slices
# follow one another in the population; otherwise `_sort_proxy!` sorts it.
function _feed_proxy!(proxy::Identity, outboxes::Vector{Outbox}, b::Int, k::Int)
    _clear_proxy!(proxy)
    fire, idx = proxy.fire, proxy.spikes.idx

    n = 0
    @inbounds for outbox in outboxes
        ids, last = outbox.ids[b], outbox.last[b]
        for q in (Int(last[k])+1):Int(last[k+1])
            j = ids[q]
            n += 1
            idx[n] = j
            fire[j] = true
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
