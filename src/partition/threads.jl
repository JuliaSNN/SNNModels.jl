#=
Threads of the workers of a partitioned run.

Purpose   call a function on several threads at once, each call on a thread that it does not leave and that no other run uses, and stop all of them when one
          of them, or the task that waits for them, is interrupted.
Inputs    the function, the number of calls, and how to stop them.
Outputs   `_on_threads`; `_place_of_thread` (number of a thread in the pool); `_let_others_run!` (a pause in the loop of a worker).

Why not `Threads.@threads :static`: it runs one loop at a time in the whole process and is an error in a second task or inside another threaded loop. Here two
runs in two tasks share the threads: a run takes the threads that it needs together, or waits until they are free, so two runs never wait for one another.

Interrupts (Ctrl-C). Julia throws the `InterruptException` in the task that is on the first thread, when this thread runs Julia code. With `julia -t 4` this
is the calling task, which waits on a thread of its own (the interactive one); with `julia -t 4,0` it is the calling task or a worker. In every case `stop` is
called, and the exception goes on to the caller only after all the calls have ended: nothing writes into the model afterwards.

The workers do not wait for anything, so that no other task would run on their threads: not the one that called them, if it is on such a thread, nor `exit()`. Each of
them therefore runs a waiting task about every 0.1 s.
=#

# Threads that run a worker, by their number (`Threads.threadid()`), and the condition that they become free.
const _BUSY_THREADS = Set{Int}()
const _THREADS_FREED = Threads.Condition()

const _WAKE_UP_PERIOD = 0.1       # s: a thread that sleeps does not see an interrupt

# Whether the task, or the one that started it, is a worker. The tasks that a worker starts inherit it.
const _IN_WORKER = ScopedValue(false)

# When a worker has last let other tasks run, and the mode of its thread for subnormal numbers before the run. `Pause()`: never.
mutable struct Pause
    next::UInt64                  # ns
    subnormals::Bool
end
Pause() = Pause(typemax(UInt64), false)
Pause(subnormals::Bool) = Pause(time_ns() + round(UInt64, 1e9 * _WAKE_UP_PERIOD), subnormals)

@inline function _let_others_run!(pause::Pause)
    pause.next == typemax(UInt64) || time_ns() < pause.next || _pause!(pause)
    return nothing
end
# The other workers wait for this one meanwhile. After a task that took long the next pause comes later, so that the pauses of a worker take a tenth of the run at most.
@noinline function _pause!(pause::Pause, run_others = _run_waiting_tasks)
    start = time_ns()
    _in_subnormal_mode(run_others, pause.subnormals)                   # the mode belongs to the thread, not to the task
    now = time_ns()
    pause.next = now + max(round(UInt64, 1e9 * _WAKE_UP_PERIOD), 10 * (now - start))
    return nothing
end

# Not `yield()`: a task that is bound to its thread goes to the queue of this thread, which is read before that of the tasks that may run anywhere, and would go on at once.
# Here the thread takes tasks from the common queue until one that was put there last has run. If there is an interactive thread (Julia has one by default), it ends the
# pause after about 1 ms: the worker is then the next task of its thread, and goes on when the task that the thread has just taken ends or waits.
# The worker must not wait for a `Timer` itself: this needs the event loop, which may belong to the thread of a worker that waits for this one.
function _run_waiting_tasks()
    done = Base.Event()
    Threads.@spawn :default notify(done)
    Threads.nthreads(:interactive) > 0 && Threads.@spawn :interactive (done.set || sleep(0.001); notify(done))
    wait(done)
    return nothing
end

# `f()` in this task, which does not leave its thread if `f` waits: what is set for the thread is then put back on the same one.
function _on_this_thread(f)
    task = current_task()
    was_sticky = task.sticky
    task.sticky = true
    try
        return f()
    finally
        task.sticky = was_sticky
    end
end

# Number of the current thread among those that run workers, from 1.
_place_of_thread() = Threads.threadid() - first(Threads.threadpooltids(:default)) + 1

# Take `n` threads of the default pool, that of the caller last; waits until they are free.
function _take_threads!(n::Int)
    pool, own = collect(Threads.threadpooltids(:default)), Threads.threadid()
    n <= length(pool) || throw(ArgumentError("$n workers need as many Julia threads (have $(length(pool)))"))
    sort!(pool; by = thread -> thread == own)            # stable: the others keep their order
    lock(_THREADS_FREED)
    try
        while true
            free = filter(!in(_BUSY_THREADS), pool)
            if length(free) >= n
                taken = first(free, n)
                union!(_BUSY_THREADS, taken)
                return taken
            end
            wait(_THREADS_FREED)
        end
    finally
        unlock(_THREADS_FREED)
    end
end

function _free_threads!(threads)
    lock(_THREADS_FREED) do
        setdiff!(_BUSY_THREADS, threads)
        notify(_THREADS_FREED)
    end
    return nothing
end

"""
    _on_threads(f, n; stop = () -> nothing)

Call `f(k)` for `k` in `1:n` at the same time, each on a thread that it does not leave, and return when all calls have ended. If the calling task is interrupted, it
calls `stop()`, which has to make the calls end, waits for them, and throws the exception. Exceptions of the calls are thrown together (`CompositeException`).

If the threads are used by another run, the call waits for them. From inside a call of `f`, or from a task started there, it is an `ArgumentError`, because it would wait for itself.
"""
function _on_threads(f, n::Int; stop = () -> nothing)
    _IN_WORKER[] && throw(ArgumentError(
        "a run on several threads was started from inside another one (by a function of the model, a `perturbation!` or a `trigger!`), whose threads it would " *
        "wait for: use `parallel = :off` or one worker there"))
    threads = _take_threads!(n)
    # an idle thread keeps its last task, and a task what its function holds: `f` is let go at the end, so that the model of a finished run can be freed
    held = Ref{Any}(f)
    try
        ended, alarm = Threads.Atomic{Int}(0), _alarm(current_task())
        call(k) = begin
            try
                with(() -> held[](k), _IN_WORKER => true)
            finally
                Threads.atomic_add!(ended, 1) == n - 1 && close(alarm)
            end
            return nothing                               # the task would keep the value too
        end
        tasks = [Task(() -> call(k)) for k in 1:n]
        interrupt = _start_and_wait!(tasks, threads, ended, alarm, stop)
        interrupt === nothing || throw(interrupt)
        failed = filter(istaskfailed, tasks)
        isempty(failed) || throw(CompositeException(map(TaskFailedException, failed)))
    finally
        held[] = nothing
        _free_threads!(threads)
    end
    return nothing
end

# What the calling task waits for. The main task, which gets the Ctrl-C, is woken up periodically. A task that may run on any thread is not: between the alarm and the
# moment when a thread takes it, it could not be stopped with `schedule(task, exception; error = true)`, which puts a task that is already in the queue there again.
_alarm(caller::Task) = caller.sticky ? Timer(_WAKE_UP_PERIOD; interval = _WAKE_UP_PERIOD) : Timer(1e9)

# Start `task` on `thread`, which it does not leave, as `Threads.@threads :static` does.
function _start_on_thread!(task::Task, thread::Int)
    task.sticky = true
    ccall(:jl_set_task_tid, Cint, (Any, Cint), task, thread - 1) == 1 || error("a task could not be placed on the thread $thread")
    return schedule(task)
end

# Start the tasks and wait until all have ended; returns the first exception thrown in this task meanwhile, or `nothing`. The last one closes `alarm`, which wakes
# this task up; until then the alarm of the main task does so periodically, so that the thread sees an interrupt.
function _start_and_wait!(tasks, threads, ended, alarm::Timer, stop)
    n, interrupt = length(tasks), nothing
    try
        # an interrupt between two starts would leave tasks that never end: it is thrown after the last one
        disable_sigint(() -> foreach(_start_on_thread!, tasks, threads))
    catch e
        interrupt = e
        stop()
    end
    while ended[] < n
        try
            wait(alarm)
        catch e
            e isa EOFError && ended[] == n && break      # closed: the calls have ended
            interrupt === nothing && (interrupt = e)
            stop()
        end
    end
    foreach(task -> wait(task; throw = false), tasks)
    return interrupt
end
