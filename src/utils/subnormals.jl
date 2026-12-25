# Flush-to-zero during `sim!` / `train!`. A state decaying by a multiplicative or forward-Euler step never reaches 0: it
# ends in the subnormal range, where x86 arithmetic is about 100x slower. With flush-to-zero a would-be subnormal result
# is 0, so the variable stops at a small normal value; arithmetic above `floatmin` is unchanged.
#
# The mode belongs to the thread, not to the task, and a waiting task can continue on another thread, whose mode it would
# change for the code of others. So the mode is on only while a step computes: it is switched on at the start of each step and of
# each chunk of a parallel loop, and off at their end and before the calling thread waits for the chunks.

"""
    with_flush_subnormals(f, flush::Bool = true)

Run `f()` with flush-to-zero (`set_zero_subnormals(true)`) on the calling thread and in the parallel loops (`foreach_chunk`) of `f`,
then restore the previous mode. `flush = false` runs `f()` in the present mode. `f` must not wait for other tasks, since the mode is a
property of the thread. `sim!` and `train!` run each step in it (keyword `flush_subnormals`).
"""
@inline function with_flush_subnormals(f::F, flush::Bool = true) where {F}
    flush || return f()
    old = get_zero_subnormals()
    set_zero_subnormals(true)
    try
        return f()
    finally
        set_zero_subnormals(old)
    end
end

# Run `f()` with the flush mode `flush`, on or off: what the workers of a partitioned run do between two steps in the mode of the caller.
function _in_subnormal_mode(f::F, flush::Bool) where {F}
    old = get_zero_subnormals()
    set_zero_subnormals(flush)
    try
        return f()
    finally
        set_zero_subnormals(old)
    end
end

# Chunk of a parallel loop started in the flush mode (`foreach_chunk`). Without `try`: an error in a chunk ends the run.
@inline function _flushed_chunk(f::F, args::Vararg{Any,K}) where {F,K}
    old = get_zero_subnormals()
    set_zero_subnormals(true)
    f(args...)
    set_zero_subnormals(old)
    return nothing
end
