#=
Memory asked for in advance by the delivery of the spikes.

Purpose   The synapses of a spike are at an unpredictable place of `I` and `W`. In a network larger than the last cache the delivery of every spike starts with
          several reads from memory, one waiting for the other: the column pointers, then the targets and the weights. The spikes of the step are known, so the
          delivery asks for the synapses of the spikes to come while it adds those of the present one.
Inputs    the list of the arriving spikes, the position in it, the arrays of the synapse.
Outputs   `_prefetch_synapses!`: no effect on the results, only on the time.

It matters most in a partition, which holds a few synapses of every presynaptic neuron: each spike reads new lines of every array for a few additions.
=#

# Ask the processor to bring the cache line of the address `p`. A hint: it reads nothing and cannot fail, also for an address outside of an array.
@inline _prefetch(p::Ptr) = Base.llvmcall(("""
    declare void @llvm.prefetch.p0(ptr, i32, i32, i32)
    define void @entry(i64 %a) alwaysinline {
        %p = inttoptr i64 %a to ptr
        call void @llvm.prefetch.p0(ptr %p, i32 0, i32 3, i32 1)
        ret void
    }""", "entry"), Cvoid, Tuple{UInt64}, UInt64(p))

const _SPIKES_AHEAD = 8      # spikes between the request and the use of the synapses. 4 to 16 take the same time within 2 %

"""
    _prefetch_synapses!(first_of, last_of, address, I, W, spikes, q)

Called before the delivery of the spike `spikes[q]`: ask for the pointers of the column of the spike `2 _SPIKES_AHEAD` places later, and for the first and last
synapses of that `_SPIKES_AHEAD` places later. `first_of(j)`, `last_of(j)`: first and last synapse of the column `j`; `address(j)`: where they are stored.
"""
@inline function _prefetch_synapses!(first_of::F, last_of::L, address::A, I::Vector, W::Vector, spikes, q::Int) where {F,L,A}
    n = length(spikes)
    @inbounds if q + 2 * _SPIKES_AHEAD <= n
        _prefetch(address(spikes[q+2*_SPIKES_AHEAD]))
    end
    @inbounds if q + _SPIKES_AHEAD <= n
        j = spikes[q+_SPIKES_AHEAD]
        a, b = Int(first_of(j)), Int(last_of(j))
        if a <= b
            _prefetch(pointer(I, a)); _prefetch(pointer(I, b))
            _prefetch(pointer(W, a)); _prefetch(pointer(W, b))
        end
    end
    return nothing
end

# the whole column `j`, or the part of the chunk `ch` of targets (`ptr`: table of `chunk_ptr!`)
@inline _prefetch_column!(colptr::Vector, I::Vector, W::Vector, spikes, q::Int) =
    _prefetch_synapses!(j -> @inbounds(colptr[j]), j -> @inbounds(colptr[j+1]) - 1, j -> pointer(colptr, j), I, W, spikes, q)
@inline _prefetch_subcolumn!(ptr::Matrix, ch, I::Vector, W::Vector, spikes, q::Int) =
    _prefetch_synapses!(j -> @inbounds(ptr[ch, j]), j -> @inbounds(ptr[ch+1, j]) - 1, j -> pointer(ptr, (Int(j) - 1) * size(ptr, 1) + ch), I, W, spikes, q)

# arrays of another kind have no address to ask for
@inline _prefetch_column!(colptr, I, W, spikes, q::Int) = nothing
@inline _prefetch_subcolumn!(ptr, ch, I, W, spikes, q::Int) = nothing
