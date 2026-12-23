#=
Keyword `parallel` of `sim!` and `train!`: the serial call, run on several threads.

Purpose   split the model (`partition`), run it, and write the state back (`gather!`), so that nothing but the time of the run tells it from a serial one. A
          model that the partitions do not support is run serially, after one warning that names all that prevents it.
Inputs    the arguments of `sim!` / `train!`.
Outputs   `_run_parallel!`, which returns the clock as the serial function does.

Whether the model can be split is decided before anything is changed or a random number is drawn, by the checks of `partition` (`_plan_partition`). What comes
after it is not guarded: an error during the construction, the run or `gather!` is an error of the call.
=#

function _run_parallel!(plastic::Bool, P, C, S, dt::AbstractFloat, duration::Real, time::Time, perturbation!, pbar::Bool, neurons_per_thread, flush::Bool,
                        parallel; exchange::Symbol, streams::Symbol, D)
    nparts = _number_of_partitions(parallel, neurons_per_thread)
    _check_exchange(exchange)
    _check_streams(streams)
    nsteps = _number_of_steps(dt, duration)
    serial() = _run!(plastic ? _train_step! : _sim_step!, P, C, S, dt, duration, time, perturbation!, pbar, neurons_per_thread, flush)
    nparts == 1 && return serial()

    with_neurons_per_thread(neurons_per_thread) do
        refusals = Refusals()
        plan = _plan_partition(P, C, S, _aligned_slices(P, nparts, 16); dt, exchange, D, streams, time, refusals)
        _examine_perturbation!(refusals, perturbation!, plan)
        if !_all_accepted(refusals)
            _warn_serial(refusals.messages, nparts)
            return serial()
        end

        _warn_inexact_slices(plan.pops, plan.slices)
        _run_and_gather!(_split_model(plan), nsteps; plastic, duration, pbar, perturbation!, flush_subnormals = flush)
        return time
    end
end

function _run_and_gather!(pm::PartitionedModel, nsteps::Int; kwargs...)
    up_to_date = filter(!_is_older_than_partitions, pm.pops)
    try
        run_partitioned!(pm, nsteps; kwargs...)
        gather!(pm)
    catch
        # the partitions are lost with this call: `save_model` must not ask for a `gather!` of them. A model marked before the call belongs to other partitions
        _unmark_older_than_partitions!(up_to_date)
        rethrow()
    end
    return nothing
end

# ---- arguments ------------------------------------------------------------------------------------------------------------------

function _number_of_partitions(parallel, neurons_per_thread)
    parallel === :auto && throw(ArgumentError(
        "parallel = :auto is not available: give the number of partitions, e.g. parallel = 4, or :off for the serial run"))
    parallel isa Integer && !(parallel isa Bool) || throw(ArgumentError(
        "parallel must be :off or a number of partitions, got $(repr(parallel))"))
    parallel >= 1 || throw(ArgumentError("parallel = $parallel: the number of partitions must be at least 1"))
    parallel <= Threads.nthreads() || throw(ArgumentError(
        "parallel = $parallel needs as many Julia threads, but there are $(Threads.nthreads()): start Julia with `julia -t $parallel`"))

    chunk = neurons_per_thread === nothing ? _BPC[] : neurons_per_thread
    0 < chunk < Inf && throw(ArgumentError(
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
