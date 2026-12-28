#=
Keyword `parallel` of `sim!` and `train!`: the serial call, run on several threads.

Purpose   split the model (`partition`), run it, and write the state back (`gather!`), so that nothing but the time of the run tells it from a serial one. A
          model that the partitions do not support is run serially, after one warning that names all that prevents it.
Inputs    the arguments of `sim!` / `train!`.
Outputs   `_run_parallel!`, which returns the clock as the serial function does.

Whether the model can be split is decided before anything is changed or a random number is drawn, by the checks of `partition` (`_plan_partition`) and by the
construction of the partitions, which only reads the model (`_split_model`). What comes after it is not guarded: an error during the run or `gather!` is an error
of the call.
=#

function _run_parallel!(plastic::Bool, P, C, S, dt::AbstractFloat, duration::Real, time::Time, perturbation!, pbar::Bool, neurons_per_thread, flush::Bool,
                        parallel; exchange::Symbol, streams::Symbol, D, pin)
    exchange === :auto || _check_exchange(exchange)
    _check_pin(pin)
    _check_streams(streams)
    nsteps = _number_of_steps(dt, duration)
    follows_advice = parallel === :auto || parallel isa ModelAdvice
    if follows_advice
        only_in_step = pbar || perturbation! !== nothing
        (; parallel, exchange, D, streams, neurons_per_thread) =
            _follow_advice(parallel, (; P, C, S, time), dt, plastic, nsteps; exchange, D, streams, neurons_per_thread, only_in_step)
    end
    exchange === :auto && (exchange = :in_step)
    nparts = follows_advice && parallel == 1 ? 1 : _number_of_partitions(parallel, neurons_per_thread)      # 1: the serial loop, or the threaded loops
    serial() = _run!(plastic ? _train_step! : _sim_step!, P, C, S, dt, duration, time, perturbation!, pbar, neurons_per_thread, flush)
    (nparts == 1 || nsteps == 0) && return serial()
    _check_state_is_whole(time, "sim!/train!")

    with_neurons_per_thread(neurons_per_thread) do
        refusals = Refusals()
        plan = _plan_partition(P, C, S, _aligned_slices(P, nparts, 16); dt, exchange, D, streams, time, refusals)
        _examine_perturbation!(refusals, perturbation!, plan)
        D === :auto && plan !== nothing && (plan = (; plan..., D = _longest_divisor(nsteps, plan.D)))      # the longest period that divides the run
        pm = _all_accepted(refusals) ? _examine(() -> _split_model(plan), refusals, :construction) : nothing
        if !_all_accepted(refusals)
            _warn_serial(refusals.messages, nparts)
            return serial()
        end

        _warn_inexact_slices(plan.pops, plan.slices)
        run_partitioned!(pm, nsteps; plastic, duration, pbar, perturbation!, pin, flush_subnormals = flush)
        gather!(pm)
        return time
    end
end

# ---- arguments ------------------------------------------------------------------------------------------------------------------

# The options of a run for `parallel = :auto` or an advice. The keywords that the user has set are kept, but `streams` is that of a given advice. `only_in_step`: whether the run has something that `:block` refuses.
function _follow_advice(parallel, network, dt, plastic::Bool, nsteps::Int; exchange::Symbol, D, streams::Symbol, neurons_per_thread, only_in_step::Bool)
    _bpc_value(neurons_per_thread) > 0 && throw(ArgumentError(
        "parallel = :auto, or an advice, chooses between partitions and the threaded loops: it cannot be used together with neurons_per_thread > 0"))
    parallel isa ModelAdvice && (streams = parallel.streams)
    serial = (; parallel = 1, exchange, D, streams, neurons_per_thread)
    nsteps == 0 && return serial
    _check_state_is_whole(network.time, "sim!/train!")
    D === :auto || (exchange = _check_given_period(network, dt, nsteps, streams, exchange, D, only_in_step))      # before the measurement
    advice = parallel isa ModelAdvice ? parallel : _automatic_advice(network, dt, plastic, nsteps, streams)
    advice === nothing && return serial
    advice.neurons_per_thread > 0 && return (; serial..., advice.neurons_per_thread)
    advice.parallel == 1 && return serial
    exchange === :auto || return (; serial..., exchange, advice.parallel)

    period = only_in_step ? 1 : _longest_period(network, dt, nsteps, streams)
    return period > 1 ? (; parallel = advice.parallel, exchange = :block, D = period, streams, neurons_per_thread) :
           (; parallel = advice.parallel, exchange = :in_step, D, streams, neurons_per_thread)
end

# The exchange mode for a period `D` given together with `parallel = :auto` or an advice.
function _check_given_period(network, dt, nsteps::Int, streams::Symbol, exchange::Symbol, D, only_in_step::Bool)
    (D == 1 || exchange === :in_step) && return exchange === :auto ? :in_step : (_exchange_period(network.C, exchange, D, dt); exchange)
    only_in_step && throw(ArgumentError(
        "D = $D is a period of exchange = :block, which does not support `pbar` and `perturbation!`: run without `D`, or without them"))
    choice = with_neurons_per_thread(() -> _examine_choice(network, dt, streams, 1), 0)
    choice.exchange === :block || return :block                       # the run is serial, with a warning that says why
    _exchange_period(network.C, :block, D, dt)
    nsteps % D == 0 || throw(ArgumentError("D = $D: the run has $nsteps steps, which must be a multiple of the period; without `D` it is chosen"))
    return :block
end

# The longest period of `:block` that divides the run in whole periods; 1 if the model, in its present state, refuses `:block`.
function _longest_period(network, dt, nsteps::Int, streams::Symbol)
    choice = with_neurons_per_thread(() -> _examine_choice(network, dt, streams, 1), 0)
    return choice.exchange === :block ? _longest_divisor(nsteps, choice.D) : 1
end

function _number_of_partitions(parallel, neurons_per_thread)
    parallel === :auto && throw(ArgumentError(
        "parallel = :auto is not available here, only in `sim!` and `train!`: give a number, e.g. that of `advise(model)`, or :off for the serial run"))
    parallel isa Integer && !(parallel isa Bool) || throw(ArgumentError(
        "parallel must be :off or a number of partitions, got $(repr(parallel))"))
    parallel >= 1 || throw(ArgumentError("parallel = $parallel: the number of partitions must be at least 1"))
    parallel <= Threads.nthreads() || throw(ArgumentError(
        "parallel = $parallel needs as many Julia threads, but there are $(Threads.nthreads()): start Julia with `julia -t $parallel`"))

    _bpc_value(neurons_per_thread) > 0 && throw(ArgumentError(
        "parallel = $parallel cannot be used together with neurons_per_thread > 0: the partitions replace the threaded loops. Use one of them " *
        "(`neurons_per_thread = 0` switches the threaded loops off for this run)"))
    return Int(parallel)
end

# ---- what is not supported -----------------------------------------------------------------------------------------------------

# A function that is not declared local needs the whole model at every step. `plan`: `nothing` if the model has been refused.
function _examine_perturbation!(refusals::Refusals, perturbation!, plan)
    perturbation! === nothing && return nothing
    _is_local(perturbation!) || push!(refusals.messages,
        "`perturbation!`: it needs the whole model before every step, unless it acts neuron by neuron and is declared so: `LocalPerturbation(f)`")
    plan === nothing || _examine(() -> _check_replica_monitors(plan.pops, plan.layouts, plan.streams), refusals, :replica_monitors)
    return nothing
end

# `what` runs on one thread for the `reasons`, which are messages of the checks.
function _warn_serial(reasons::Vector{String}, nparts::Int, what = "the run uses")
    texts = [replace(reason, r"^(condition \".*?\": |)(partition|run_partitioned!): " => s"\1") for reason in reasons]
    @warn "parallel = $nparts: $what a single thread, because the partitions do not support:" * join("\n- " .* texts)
    return nothing
end
