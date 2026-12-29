#=
Queues of the synapses that a spike reaches, for a synapse with one transmission delay per pair.

Purpose   At its emission a spike is put in the queue of the arrival step of each of its synapses. In every step one queue is due: the delivery, the
          presynaptic pass of the rules and the increment of the presynaptic traces walk it.

Contents  `ArrivalQueue` (synapses due in one step), `ArrivalEvents` (all queues, and which one is due), `foreach_arrival_chunk`, `_queue_spikes!`.

Chunks    For threaded steps there is one set of queues per chunk of targets (see "Threaded weight passes" in `sparse_plasticity/STDP_kernels.jl`): a chunk owns the
          synapses that end on its targets. A serial step visits all chunks in turn.
Order     In a queue the spikes emitted earlier come first, then those of a presynaptic neuron with a lower index, then the synapses with a lower index. A target
          belongs to one chunk, so it receives its additions in this order for any number of chunks, threads and partitions.
=#

"""
    ArrivalQueue{VFT}()

Synapses that a spike reaches in one step: `synapse[1:n]` and, with a short-term rule, the efficacy that each spike carries, `efficacy[1:n]`. The vectors
keep the length of the longest queue so far, so that a step allocates only if more spikes are in flight than ever before.
"""
mutable struct ArrivalQueue{VFT}
    synapse::Vector{Int32}
    efficacy::VFT
    n::Int
end
ArrivalQueue{VFT}() where {VFT} = ArrivalQueue{VFT}(Int32[], VFT(), 0)

"""
    ArrivalEvents{VFT}()

Queues of a synapse with one delay per pair. All of it follows from the spike lists and the delays: it is made again when it is not `valid`, as after loading a
model (the queues that a file contains are not read).

- `queues::Matrix{ArrivalQueue}`: `queues[slot + 1, chunk]`; the slots are those of the ring of spike lists. Queues of chunks that are not in use are kept with
  their memory: a synapse near the limit between serial and threaded steps changes often.
- `nchunks::Int`: number of chunks in use.
- `slot::Int`: slot (0-based) of the queue that is due in this step, set by the delivery.
- `Npost`, `width`: number of targets, and targets per chunk.
- `threaded::Bool`: whether the kernels of this step run in threads.
- `valid::Bool`: whether the queues belong to the present delays, connectivity and chunks.
- `queued::Bool`: whether the spikes of this step are in the queues already, before the delivery (`arrivals_before_delivery!`).
"""
mutable struct ArrivalEvents{VFT}
    queues::Matrix{ArrivalQueue{VFT}}
    nchunks::Int
    slot::Int
    Npost::Int
    width::Int
    threaded::Bool
    valid::Bool
    queued::Bool
end
ArrivalEvents{VFT}() where {VFT} = ArrivalEvents{VFT}(Matrix{ArrivalQueue{VFT}}(undef, 0, 0), 0, 0, 0, 0, false, false, false)

# queue of chunk `ch` that is due in this step
@inline _due(events::ArrivalEvents, ch) = @inbounds events.queues[events.slot+1, ch]
Base.isempty(events::ArrivalEvents) = all(ch -> _due(events, ch).n == 0, 1:events.nchunks)

"""
    foreach_arrival_chunk(f, events)

Call `f(ch, targets)` for every chunk of targets, in threads or one after the other as decided for the step.
"""
@inline function foreach_arrival_chunk(f::F, events::ArrivalEvents) where {F}
    events.threaded && return foreach_chunk_c(f, events.Npost)
    nc = events.nchunks
    for ch in 1:nc
        f(ch, ((ch-1)*events.width+1):(ch == nc ? events.Npost : ch * events.width))
    end
    return nothing
end

# Room for `nslots` slots and `nchunks` chunks, all of them empty. Queues that exist are used again.
function _empty_queues!(events::ArrivalEvents, nslots::Int, nchunks::Int)
    old = events.queues
    if size(old, 1) != nslots || size(old, 2) < nchunks
        kept(k, ch) = k <= size(old, 1) && ch <= size(old, 2)
        events.queues = [kept(k, ch) ? old[k, ch] : eltype(old)() for k in 1:nslots, ch in 1:max(nchunks, size(old, 2))]
    end
    foreach(queue -> queue.n = 0, events.queues)
    events.nchunks = nchunks
    return nothing
end

# ---- filling ----------------------------------------------------------------------------------------------------------------------------

# The efficacies of a queue that was used without short-term rule have no room: both lengths count.
@inline _capacity(queue::ArrivalQueue, ::Nothing) = length(queue.synapse)
@inline _capacity(queue::ArrivalQueue, efficacy) = min(length(queue.synapse), length(queue.efficacy))

@inline function _push_arrival!(queue::ArrivalQueue, s, efficacy)
    n = queue.n + 1
    n > _capacity(queue, efficacy) && _grow!(queue, n, efficacy)
    @inbounds queue.synapse[n] = s
    efficacy === nothing || @inbounds(queue.efficacy[n] = efficacy)
    queue.n = n
    return nothing
end
@noinline function _grow!(queue::ArrivalQueue, n, efficacy)
    resize!(queue.synapse, max(16, 2n, length(queue.synapse)))
    efficacy === nothing || resize!(queue.efficacy, length(queue.synapse))
    return nothing
end

"""
    _queue_spikes!(queues, ch, now, age, spikes, efficacies, colptr, table, delaysteps)

Put the spikes of the list `spikes`, emitted `age` steps ago, in the queues of chunk `ch`. `now`: slot (0-based) of this step; `efficacies`: one per spike, or
`nothing`; `table`: bounds of the chunks in every column (`chunk_ptr!`), `nothing` for one chunk. Arrivals before this step are left out.
"""
@inline function _queue_spikes!(queues, ch, now, age, spikes, efficacies, colptr, table, delaysteps)
    nslots = size(queues, 1)
    @inbounds for k in eachindex(spikes)
        j = Int(spikes[k])
        efficacy = efficacies === nothing ? nothing : efficacies[k]
        for s in _grange(colptr, table, ch, j)
            ahead = Int(delaysteps[s]) - age
            ahead < 0 && continue
            slot = now + ahead
            slot >= nslots && (slot -= nslots)
            _push_arrival!(queues[slot+1, ch], s, efficacy)
        end
    end
    return nothing
end
