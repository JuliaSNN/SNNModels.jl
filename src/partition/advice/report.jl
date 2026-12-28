#=
The text of an advice.

Inputs    the measured and predicted durations, what the model allows, what the program may use.
Outputs   the sentences of `ModelAdvice.messages` (`_thread_messages`, `_process_messages`, `_limit_messages`), and the printed report.
=#

_time_text(ms) = ms >= 1000 ? "$(round(ms / 1000; sigdigits = 3)) s" : "$(round(ms; sigdigits = 3)) ms"
_threads_text(n) = n == 1 ? "1 thread" : "$n threads"

# The noise of the whole network, drawn in every partition, takes longer than what more threads save.
function _noise_message(replay::Timing, independent::Timing, now::Timing, exchange::Symbol)
    take = independent.measured ? "take" : "should take about"
    predicted = independent.measured ? "" : " (predicted)"
    keywords = now.mode === :partitions ? "With the present threads: `parallel = $(now.threads), exchange = :$exchange, streams = :independent`. " : ""
    return "The random input limits the partitions: with `streams = :replay`, the default, each of them draws the random numbers of the whole network, to give the spikes " *
           "of the serial run. With `streams = :independent`, $(_threads_text(independent.threads)) $take $(_time_text(independent.ms)) per simulated second" *
           "$predicted instead of $(_time_text(replay.ms)) with $(_threads_text(replay.threads)). The spikes are then others, with the same statistics. $keywords" *
           "`advise(model; streams = :independent)` gives the advice for it."
end

# Is the number of threads of this Julia the right one? `now`: the best with the threads that it has; `best`: the best on this node; `condition`: for which it holds.
function _thread_messages(now::Timing, best::Timing, timings, machine::Machine, condition = "")
    place = first(machine.places)
    messages, have, usable = String[], place.threads, _usable(place)
    have > place.physical && push!(messages,
        "Julia has $(_threads_text(have)), but the process may use only $(place.physical) core(s): threads that share a core wait for one another. Start Julia " *
        "with at most `-t $(place.physical)`, or give the process more cores (SLURM: `--cpus-per-task`).")

    if !best.measured
        cores = best.threads > place.physical ? " and give the process as many cores, it may use $(place.physical) (SLURM: `--cpus-per-task=$(best.threads)`)" : ""
        push!(messages, "$(_threads_text(have)) $(have == 1 ? "is" : "are") too few$condition: $(best.threads) should take about $(_time_text(best.ms)) per simulated second " *
                        "instead of $(_time_text(now.ms)) (predicted). Start Julia with `-t $(best.threads)`$cores.")
    elseif now.threads < usable
        most = argmax(t -> t.threads, filter(t -> t.mode !== :neurons_per_thread, timings))
        compared = most.threads > now.threads ? ": $(_time_text(now.ms)) per simulated second, against $(_time_text(most.ms)) with $(most.threads)" : ""
        push!(messages, "$(_threads_text(have)) are more than this model needs$condition: $(_threads_text(now.threads)) $(now.threads == 1 ? "is" : "are") enough$compared.")
    elseif have <= place.physical
        push!(messages, "$(_threads_text(have)) $(have == 1 ? "is" : "are") the right number for this model on this node$condition.")
    end
    now.mode === :neurons_per_thread && push!(messages, "The threaded loops of `neurons_per_thread` are faster than partitions for this model.")
    return messages
end

# Are several processes worth it? `other`: the best runs with `streams = :independent`, if they are clearly faster; a second node is then estimated for them.
function _process_messages(study, chosen, other, together, machine::Machine)
    (; choice, steps_per_second) = study
    messages, n = String[], length(machine.places)
    machine.launched > n && push!(messages,
        "This program was started in $(machine.launched) MPI processes, but `advise` was called for one: each process would run the whole model. Call `advise` and " *
        "`partition` in all of them with `transport = mpi_transport()`.")
    n > 1 && return append!(messages, _measured_process_messages(together, study, machine))
    best = something(other, chosen).best
    condition = other === nothing ? "" : " (with `streams = :independent`)"

    if !isempty(choice.refused)
        push!(messages, "The model cannot be divided among MPI processes, since it cannot be partitioned.")
    elseif best.mode !== :partitions || 2best.threads <= machine.node_cores
        push!(messages, "MPI is not needed$condition: $(_threads_text(best.threads)) fit in one process, the node has $(machine.node_cores) cores.")
    else
        # half the work on each node, and an exchange between them in every period
        exchanges = steps_per_second / choice.D
        shortest, longest = (best.ms / 2 + exchanges * cost for cost in _NODE_EXCHANGE_MS)
        verdict = _WORTH_IT * longest < best.ms ? "is worth a try" : shortest < best.ms ? "may or may not help" : "would make it slower"
        push!(messages, "MPI$condition: a second node $verdict, $(_time_text(shortest)) to $(_time_text(longest)) per simulated second instead of $(_time_text(best.ms)) " *
                        "(estimate: half of the time, and $(round(Int, exchanges)) exchanges of $(first(_NODE_EXCHANGE_MS)) to $(last(_NODE_EXCHANGE_MS)) ms). " *
                        "Within a node use threads.")
    end
    return messages
end

function _measured_process_messages(together, study, machine::Machine)
    messages, n = String[], length(machine.places)
    crowded = _crowded_hosts(machine)
    isempty(crowded) || push!(messages, "The processes on $(join(crowded, ", ")) have more threads than cores: start fewer processes per node, or Julia with fewer threads.")
    machine.exchange_us > 1000 && push!(messages,
        "An exchange between the processes takes $(round(machine.exchange_us / 1000; digits = 1)) ms, usual is less than 0.2 ms: bind every process to cores of its own in " *
        "the options of the MPI launcher.")
    isempty(together) && push!(messages, "The model cannot be run in $n processes with one partition per thread: use one process.")
    for all in together
        alone = argmin(t -> t.ms, all.streams === study.streams ? study.timings : [first(study.timings); study.independent.timings])
        verdict = _WORTH_IT * all.ms < alone.ms ? "are worth it" : "are not worth it"
        condition = length(together) > 1 ? " with `streams = :$(all.streams)`" : ""
        push!(messages, "The $n processes $verdict$condition: $(_time_text(all.ms)) per simulated second with $(_threads_text(all.threads)) in all, against " *
                        "$(_time_text(alone.ms)) with $(_threads_text(alone.threads)) in one process.")
    end
    length(_hosts(machine)) == 1 && push!(messages, "All processes are on one node: one process with as many threads needs less memory.")
    return messages
end

# What limits the number of partitions, if it is not the number of cores.
function _limit_messages(P, choice, machine::Machine)
    largest = isempty(choice.counts) ? 1 : last(choice.counts)
    (isempty(choice.refused) && 2largest <= machine.node_cores) || return String[]
    smallest = argmin(p -> p.N, P)
    return ["At most $largest partition(s) are considered: the population $(smallest.name) has $(smallest.N) neurons, and in slices of fewer than $_EXACT_LENGTH the " *
            "results could differ from the serial run by rounding."]
end

# ---- the report -----------------------------------------------------------------------------------------------------------------------------

_how(a::ModelAdvice) = a.neurons_per_thread > 0 ? "neurons_per_thread = $(a.neurons_per_thread)" : a.parallel == 1 ? "one thread" :
                       "$(a.parallel) partitions, exchange = :$(a.exchange)"

Base.show(io::IO, a::ModelAdvice) = print(io, "ModelAdvice(", _how(a), ")")

function Base.show(io::IO, ::MIME"text/plain", a::ModelAdvice)
    delay = isnan(a.smallest_delay) ? "" : ", smallest delay $(round(a.smallest_delay; digits = 4)) ms"
    println(io, "Advice for $(a.neurons) neurons, $(a.synapses) synapses$delay, dt = $(round(a.dt; digits = 6)) ms, $(a.plastic ? "with" : "without") plasticity")
    _show_machine(io, a.machine)

    println(io, "\nWall time of one simulated second")
    for t in a.timings
        what = t.mode === :serial ? "serial" : t.mode === :partitions ? "$(t.threads) partitions" * (t.processes > 1 ? " in $(t.processes) processes" : "") :
               "neurons_per_thread = $_CHUNK, $(_threads_text(t.threads))"
        t.streams === :independent && (what *= ", streams = :independent")
        println(io, "  ", rpad(what, 52), lpad(_time_text(t.ms), 10), t.measured ? "" : "  predicted")
    end

    println(io, "\nPartitions")
    if !isempty(a.refused)
        println(io, "  not possible:")
        foreach(reason -> println(io, "  - ", reason), a.refused)
    elseif a.exchange === :block
        println(io, "  exchange = :block, every $(a.D) step(s): the smallest delay")
    else
        println(io, "  exchange = :in_step, because :block is not possible:")
        foreach(reason -> println(io, "  - ", reason), a.no_block)
    end

    println(io, "\nAdvice")
    foreach(message -> println(io, "  - ", message), a.messages)
    options = a.neurons_per_thread > 0 ? "; neurons_per_thread = $(a.neurons_per_thread)" : a.parallel == 1 ? "" :
              "; parallel = $(a.parallel), exchange = :$(a.exchange)" * (a.streams === :replay ? "" : ", streams = :$(a.streams)")
    print(io, "\nWith the present threads: ", a.plastic ? "train!" : "sim!", "(model, duration", options, ")")
end

function _show_machine(io::IO, m::Machine)
    place = first(m.places)
    println(io, "\nAvailable")
    println(io, "  Julia   ", _threads_text(place.threads), " on ", place.host)
    println(io, "  cores   $(place.physical) for this process, $(m.node_cores) in the node ($(m.sockets) socket(s))")
    m.slurm === nothing || println(io, "  SLURM   job $(m.slurm.job): $(m.slurm.nodes) node(s), $(m.slurm.tasks) task(s) of $(m.slurm.cpus_per_task) core(s)")
    n = length(m.places)
    text = n > 1 ? "$n processes on $(length(_hosts(m))) node(s), $(round(m.exchange_us; digits = 1)) µs per exchange, $(m.mpi)" :
           m.launched > 0 ? "started by a launcher in $(m.launched) process(es)" : isempty(m.mpi) ? "one process, the package MPI is not loaded" : "one process, $(m.mpi)"
    println(io, "  MPI     ", text)
    n > 1 && foreach(q -> println(io, "          process $q: $(m.places[q].host), $(_threads_text(m.places[q].threads)), $(m.places[q].physical) core(s)"), 1:n)
    return nothing
end
