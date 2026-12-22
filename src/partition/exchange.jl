#=
Exchange of spikes between partitions: every partition posts its own spikes in an outbox per source population, and reads the outboxes
of all partitions into its proxies.

Inputs    the spike lists of the slices of a population, at every step.
Outputs   `Outbox`; the proxy of a source population (`Identity` with a fed spike list), which holds the spikes of the whole population.
=#

"""
    Outbox(Nlocal, D, offset)

Spikes emitted by one partition for one source population, in two buffers used in turn (one is written while the other is read).
`ids[b]` holds the global neuron indices of `D` steps, in step order; `last[b][k]+1 : last[b][k+1]` are the entries of the `k`-th
step. `offset` is the global index of the first neuron of the slice, minus 1.
"""
mutable struct Outbox                     # mutable: passed by reference to a dynamically dispatched function, without a copy per step
    const ids::NTuple{2,Vector{Int32}}
    const last::NTuple{2,Vector{Int32}}
    const offset::Int
end

function Outbox(Nlocal::Integer, D::Integer, offset::Integer)
    ids() = Vector{Int32}(undef, max(Nlocal * D, 1))      # at most one spike per neuron and step
    last() = zeros(Int32, D + 1 + 32)                     # 32 spare entries: the arrays of two partitions share no cache line
    return Outbox((ids(), ids()), (last(), last()), Int(offset))
end

# Post the first `nspikes` entries of the local list `idx` as step `k` of buffer `b`.
@inline function _post_spikes!(outbox::Outbox, b::Int, k::Int, idx::Vector{Int32}, nspikes::Int)
    ids, last = outbox.ids[b], outbox.last[b]
    n = Int(last[k])
    @inbounds for q in 1:nspikes
        ids[n+q] = idx[q] + outbox.offset
    end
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

# Spikes of step `k` of buffer `b` of all partitions. The slices are contiguous and read in order: the list is ascending, as in a
# serial run.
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
