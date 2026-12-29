#=
Several perturbations of one model (`perturbation_tests`), on one or several threads.

Purpose   every condition is a run of a copy of the model, as `perturbation_test`. The threads divide the network of one condition after the other
          (`distribute = :network`), or run several conditions at the same time (`:conditions`), with the same results.
Inputs    a model, the duration, and the conditions: names with a `trigger!` and a `perturbation!`.
Outputs   `perturbation_tests`: the perturbed models, or their records in the archive of the model. `ConditionError`: what a condition has thrown.

What the runs of several conditions at the same time have in common, and what is done about it:
- the random stream belongs to the task: every condition starts it from a state of its own, which is drawn before anything runs;
- the treatment of subnormal numbers belongs to the thread: a condition stays on one thread (`_on_threads`);
- the setting of the threaded loops (`neurons_per_thread`) is global: it is set once for all, to 0 with `parallel = n`;
- the terminal: the first of the conditions that run at the same time shows its bar;
- the original model is only read while the conditions run, and its archive is written between two groups of them, by the caller;
- the objects that `trigger!` and `perturbation!` hold are not copied: this is left to the user, and is in the docstring.
=#

# ---- conditions ----------------------------------------------------------------------------------------------------------------

struct PerturbationCondition
    name::String
    trigger!::Any
    perturbation!::Any
end

"""
    ConditionError

Thrown by [`perturbation_tests`](@ref) for the first condition that failed: its name `condition`, and the exception with its trace `cause` (a
`CapturedException`; `cause.ex` is the exception).
"""
struct ConditionError <: Exception
    condition::String
    cause::CapturedException
end
function Base.showerror(io::IO, e::ConditionError)
    print(io, "perturbation_tests: the condition \"$(e.condition)\" failed: ")
    showerror(io, e.cause)
end

_conditions_error(why) = throw(ArgumentError("perturbation_tests: $why"))

function _read_conditions(conditions::Union{NamedTuple,AbstractVector})
    entries = conditions isa NamedTuple ? collect(Any, pairs(conditions)) : conditions
    read = map(_read_condition, entries)
    names = [condition.name for condition in read]
    allunique(names) || _conditions_error("the condition \"$(first(filter(n -> count(==(n), names) > 1, names)))\" is given more than once")
    return PerturbationCondition[read...]
end
_read_conditions(conditions) = _conditions_error(
    "the conditions must be a NamedTuple or a vector of pairs `name => (; trigger!, perturbation!)`, got a $(nameof(typeof(conditions)))")

_read_condition(entry) = _conditions_error("the conditions must be pairs `name => (; trigger!, perturbation!)`, got $(repr(entry))")
function _read_condition((name, functions)::Pair)
    name isa Union{Symbol,AbstractString} || _conditions_error("the name of a condition must be a string or a symbol, got $(repr(name))")
    functions isa NamedTuple || _conditions_error("the condition \"$name\" must be a NamedTuple `(; trigger!, perturbation!)`, got $(repr(functions))")
    unknown = setdiff(keys(functions), (:trigger!, :perturbation!))
    isempty(unknown) || _conditions_error("the condition \"$name\" has the unknown keys $(join(unknown, ", ")): it may have `trigger!` and `perturbation!`")
    return PerturbationCondition(String(name), get(functions, :trigger!, nothing), get(functions, :perturbation!, nothing))
end

# ---- options -------------------------------------------------------------------------------------------------------------------

# Keywords of `sim!` and `train!` that are the same for all the conditions. The clock is that of every copy.
const _KEYWORDS_OF_CONDITIONS = (:dt, :pbar, :flush_subnormals, :exchange, :streams, :D, :pin)

function _check_keywords_of_conditions(kwargs)
    unknown = setdiff(keys(kwargs), _KEYWORDS_OF_CONDITIONS)
    isempty(unknown) || _conditions_error("unknown keywords $(join(unknown, ", ")). Every condition starts from a copy of the model and of its clock; its " *
                                          "`trigger!` and `perturbation!` are given in `conditions`")
    return nothing
end

"""
    _serial_conditions(model, conditions, nparts; dt, exchange, streams, D) -> Vector{Bool}

Which conditions run on one thread with `distribute = :network`, because the partitions support the model or their `perturbation!` not. One warning names all
the reasons.
"""
function _serial_conditions(model, conditions, nparts::Int; dt = 0.125f0, exchange = :in_step, streams = :replay, D = :auto, _...)
    _check_exchange(exchange)
    _check_streams(streams)
    P, C, S = _args_model((), model)
    model_refusals = Refusals()
    plan = _plan_partition(P, C, S, _aligned_slices(P, nparts, 16); dt = float_type(model.time)(dt), exchange, D, streams, model.time, refusals = model_refusals)

    reasons = copy(model_refusals.messages)
    is_serial = map(conditions) do condition
        refusals = Refusals()
        _examine_perturbation!(refusals, condition.perturbation!, plan)
        append!(reasons, "condition \"$(condition.name)\": " .* refusals.messages)
        !_all_accepted(refusals) || !_all_accepted(model_refusals)
    end
    isempty(reasons) || _warn_serial(reasons, nparts, all(is_serial) ? "the conditions run" : "some conditions run")
    return is_serial
end

# One random stream per condition, from numbers of the stream of the caller. No mode and no number of threads changes them.
_streams_of_conditions(n::Int) = [Random.Xoshiro(rand(UInt64, 4)...) for _ in 1:n]

# ---- runs ----------------------------------------------------------------------------------------------------------------------

# Run one condition on a copy of the model, with the random stream `stream`; returns the copy, or what has been thrown.
function _run_condition(model, simtime, condition::PerturbationCondition, stream; perturbation! = condition.perturbation!, kwargs...)
    copy!(Random.default_rng(), stream)
    trigger! = something(condition.trigger!, Returns(nothing))
    try
        return perturbation_test(model, simtime; trigger!, perturbation!, kwargs...)
    catch e
        e isa Union{InterruptException,WorkerAborted} && rethrow()
        return ConditionError(condition.name, CapturedException(e, catch_backtrace()))
    end
end

# Results of `run(k, is_stopped)` for the conditions `group`: here, or each on a thread of its own, which it does not leave. After an interrupt `is_stopped[]`
# is true, and the conditions that still run end at their next step.
function _run_group(run, group)
    results, is_stopped = Vector{Any}(undef, length(group)), Threads.Atomic{Bool}(false)
    if length(group) == 1
        results[1] = run(only(group), is_stopped)
    else
        stop() = (is_stopped[] = true; nothing)
        _throw_first_failure() do
            _on_threads(length(group); stop) do i
                try
                    results[i] = run(group[i], is_stopped)
                catch                                   # an interrupt in the task of a condition; its other errors are results
                    stop()
                    rethrow()
                end
            end
        end
    end
    return results
end

# The `perturbation!` of a condition that runs at the same time as others: it also ends the run after an interrupt.
function _stoppable(perturbation!, is_stopped)
    function call(; kwargs...)                              # with a name: Julia 1.13.5 reads `function (; kwargs...)` as `function (kwargs...)`
        is_stopped[] && throw(WorkerAborted())
        perturbation! === nothing || perturbation!(; kwargs...)
        return nothing
    end
    return call
end

# Put the records of the copies in the archive of the model, in order, up to the first condition that failed.
function _archive_group!(model, conditions, results)
    for (condition, result) in zip(conditions, results)
        result isa ConditionError && throw(result)
        try
            _flush_perturbation!(model, result, condition.name)
        catch e
            throw(ConditionError(condition.name, CapturedException(e, catch_backtrace())))
        end
    end
    return nothing
end

# A function of its own, so that nothing refers to the copies of a group when the next one starts.
_run_and_archive!(run, model, conditions, group) = _archive_group!(model, conditions[group], _run_group(run, group))

function _run_and_return(run, conditions, groups)
    models = Any[]
    for group in groups, result in _run_group(run, group)
        result isa ConditionError && throw(result)
        push!(models, result)
    end
    return NamedTuple{Tuple(Symbol(condition.name) for condition in conditions)}(Tuple(models))
end

"""
    perturbation_tests(model, simtime, conditions; parallel = :off, distribute = :network, add_records = false, train = true, kwargs...)

Run several perturbations of `model` for `simtime` ms, each on a copy of the model in its present state, as [`perturbation_test`](@ref) does for one.

# Arguments
- `conditions`: a `NamedTuple` or a vector of pairs `name => (; trigger!, perturbation!)`. `trigger!(copy)` is applied once before the run,
  `perturbation!(; P, C, S, t, dt, start_time)` is called before every step. Both may be left out: `(;)` is the model without a perturbation. The names are strings or
  symbols; one given twice, and any other key, is an `ArgumentError`.

# Keywords
- `parallel = :off`: one condition after the other on one thread. With a number `n`, `n` threads are used (`julia -t n`; fewer is an `ArgumentError`) as
  `distribute` says.
- `distribute = :network`: one condition after the other, each split into `n` partitions as with [`sim!`](@ref)`(...; parallel = n)`. A `perturbation!` must be a
  [`LocalPerturbation`](@ref); the conditions whose function is not, or all of them if the partitions do not support the model, run on one thread, and one
  warning names them and the reasons.
- `distribute = :conditions`: up to `n` conditions at the same time, each on one thread. Any `perturbation!` is accepted. A group of `n` conditions ends before the
  next one starts.
- `add_records = false`: return the perturbed models. With `true` the records of every condition go to the archive of `model` under its name, in the order given, as
  repeated calls of `perturbation_test(...; add_records = name)` do ([`perturbation_windows`](@ref)), and `nothing` is returned.
- `train = true`: with plasticity (`train!`), otherwise `sim!`.
- `dt`, `pbar`, `flush_subnormals`, `neurons_per_thread`, and for `:network` `exchange`, `streams`, `D`, `pin`: as for [`sim!`](@ref). With `:conditions` the bar is that of the
  first of the conditions that run at the same time.

# Which one to choose
`:conditions` has no exchange between the threads, but needs the memory of `n` copies of the model: with `add_records = true` at most `n` exist at once, with
`:network` one, and its partitions. Without `add_records` all the perturbed models are kept, in both cases. The threads of the partitions may be pinned to one core each
during a run (`pin`); those of `:conditions` are not pinned, the system places them.

# Random numbers
Every condition has a random stream of its own, also for the draws of its `trigger!`, made from numbers of the stream of the caller before anything runs: two
conditions, also with the same functions, have different noise. The results do not depend on `parallel` and `distribute` and are equal bit for bit (up to the
rounding of small slices, and with the default options, see [`partition`](@ref)). The stream of the caller goes on at the same point in every case, also after an
error: `Random.seed!` before the call gives the same results again.

# What the conditions have in common
The copies share nothing with one another or with the model, which must not be changed during the call. The functions of a model (e.g. the rate of a
`PoissonVariable`) are copied with the values that they hold. Not copied are:
- the objects that `trigger!` and `perturbation!` hold: with `:conditions` the functions run at the same time, so that a counter, a work array or a generator that two
  conditions use needs a lock, or one object per condition;
- global variables, which any of these functions may use.

# Errors
A condition that throws ends the call with a [`SNNModels.ConditionError`](@ref) that names it and shows the original exception, also if others fail: that of the first
one in the order given. An interrupt (Ctrl-C) stops all conditions before the call ends. With `add_records = true` the conditions before it are in the archive, it and those after it are not, whatever the mode. With `:conditions` those
that run at the same time go on to their end first.

# Example
```julia
using SNNModels
@load_units
E = IF(N = 1000)
input = Stimulus(PoissonLayer(10Hz; N = 1000), E, :ge; conn = (p = 0.1, μ = 2.0))
model = compose(; E, input)
monitor!(E, :fire)
sim!(model, 100ms)

conditions = [
    "control" => (;),
    "no input" => (; trigger! = m -> set_active!(m.stim.input, false)),
    "hyperpolarised" => (; perturbation! = LocalPerturbation((; P, t, _...) -> (t < 50 && (P[1].v .-= 0.1f0)))),
]
results = perturbation_tests(model, 100ms, conditions; train = false)      # `parallel = 3, distribute = :conditions` with `julia -t 3`
spiketimes(results.control.pop.E)

perturbation_tests(model, 100ms, conditions; train = false, add_records = true)
perturbation_windows(E, :fire, "no input")
```
"""
function perturbation_tests(model, simtime, conditions; parallel = :off, distribute::Symbol = :network, add_records::Bool = false, train::Bool = true,
                            neurons_per_thread = nothing, kwargs...)
    conditions = _read_conditions(conditions)
    _check_keywords_of_conditions(kwargs)
    distribute in (:network, :conditions) || _conditions_error("distribute must be :network or :conditions, got $(repr(distribute))")
    nthreads = parallel === :off ? 1 : _number_of_partitions(parallel, neurons_per_thread)
    at_once = distribute === :conditions ? nthreads : 1
    _check_state_is_whole(model.time, "perturbation_tests")

    # the setting of the threaded loops is global: it is not changed while the conditions run
    with_neurons_per_thread(neurons_per_thread) do
        splits = distribute === :network && nthreads > 1
        is_serial = splits ? _serial_conditions(model, conditions, nthreads; kwargs...) : trues(length(conditions))
        streams = _streams_of_conditions(length(conditions))
        groups = collect(Iterators.partition(eachindex(conditions), at_once))

        function run(k, is_stopped)
            perturbation! = at_once == 1 ? conditions[k].perturbation! : _stoppable(conditions[k].perturbation!, is_stopped)
            return _run_condition(model, simtime, conditions[k], streams[k]; train, perturbation!, kwargs..., parallel = is_serial[k] ? :off : nthreads,
                                  pbar = get(kwargs, :pbar, false) && k in first.(groups))
        end
        # the conditions that run in this task use its stream, and the start of other tasks moves it
        caller_rng = copy(Random.default_rng())
        try
            add_records || return _run_and_return(run, conditions, groups)
            foreach(group -> _run_and_archive!(run, model, conditions, group), groups)
            return nothing
        finally
            copy!(Random.default_rng(), caller_rng)
        end
    end
end

export perturbation_tests
