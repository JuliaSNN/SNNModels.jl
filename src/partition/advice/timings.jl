#=
Duration of a model with several numbers of threads: measured on copies, and predicted for what cannot be measured.

Purpose   the best number of threads depends on the network, on its activity and on the processor: `advise` measures it. For more threads than this Julia has, a
          curve is used that was fitted to measured runs and is adjusted to those of this model.
Inputs    a network `(; P, C, S, time)`, the options of a run.
Outputs   `Timing`; `_time_serial`, `_time_partitions`, `_time_threaded_loops`; `_predicted_ms`.

Every measurement starts from the state of the model, with its random stream, and covers the same steps: all of them simulate the same spikes.
=#

"""
    Timing

Wall time `ms` of one simulated second, in ms, with a number of `threads` (all processes together) in `processes` processes. `mode` is `:serial`, `:partitions` or
`:neurons_per_thread`; `measured` is `false` for a prediction. `streams`: the random numbers of the partitions, as in [`partition`](@ref).
"""
struct Timing
    mode::Symbol
    threads::Int
    processes::Int
    ms::Float64
    measured::Bool
    streams::Symbol
end
Timing(mode, threads, processes, ms, measured) = Timing(mode, threads, processes, ms, measured, :replay)

# What all measurements have in common. The first `start` steps (compilation, first use of the memory) are not timed, the following `steps` are.
struct Trial{F<:AbstractFloat}
    dt::F
    plastic::Bool
    start::Int
    steps::Int
end

_duration_of(steps::Int, dt) = _elapsed(steps, _time_grid(dt)...)
_ms_per_second(wall, trial::Trial) = 1e6 * wall / _duration_of(trial.steps, trial.dt)       # `wall` in s, the duration in ms

# `f(copy)` on a copy of the network, from the random stream of the caller, which is as before afterwards.
function _on_copy(f, network)
    stream = copy(Random.default_rng())
    try
        return f(modelcopy(network))
    finally
        copy!(Random.default_rng(), stream)
    end
end

# Wall time (s) of the timed steps of the serial loop, with the threaded loops of `neurons_per_thread` if it is not 0.
function _wall_of_loop(network, trial::Trial, neurons_per_thread::Int = 0)
    (; dt, plastic, start, steps) = trial
    step! = plastic ? _train_step! : _sim_step!
    return _on_copy(network) do net
        run(n) = _run!(step!, net.P, net.C, net.S, dt, _duration_of(n, dt), net.time, nothing, false, neurons_per_thread, true)
        run(start)
        @elapsed run(steps)
    end
end

_time_serial(network, trial::Trial) = Timing(:serial, 1, 1, _ms_per_second(_wall_of_loop(network, trial), trial), true)
_time_threaded_loops(network, trial::Trial, neurons_per_thread::Int) =
    Timing(:neurons_per_thread, Threads.nthreads(:default), 1, _ms_per_second(_wall_of_loop(network, trial, neurons_per_thread), trial), true)

# Collective with several processes; those without the model give `nothing`.
function _time_partitions(network, trial::Trial, nparts::Int; exchange, D, streams, transport::PartitionTransport = OneProcess())
    (; dt, plastic) = trial
    workers = min(cld(nparts, _nprocesses(transport)), Threads.nthreads(:default))
    function run_twice(net)
        pm = net === nothing ? partition(nothing, nparts; dt, exchange, D, streams, transport) :
             partition(net.P, net.C, net.S, nparts; dt, exchange, D, streams, net.time, transport)
        run_partitioned!(pm, trial.start; plastic, workers)
        return run_partitioned!(pm, trial.steps; plastic, workers)
    end
    wall = network === nothing ? run_twice(nothing) : _on_copy(run_twice, network)
    return Timing(:partitions, nparts, _nprocesses(transport), _ms_per_second(wall, trial), true, streams)
end

# ---- prediction -----------------------------------------------------------------------------------------------------------------------------
# Time of one simulated second with p partitions: S/p + c (m S (1 - 1/p) + g n p^e), with S the serial time and n the number of steps.
#   m   part that more threads do not make shorter (the memory of the node is shared)
#   g   µs per step for the exchange and for the wait for the slowest partition; it grows with p
#   c   how this model differs from the reference: the median ratio of its measured to its expected excess over S/p, 1 without a measurement
# m, g and e: least squares of the logarithm of the time, 131 runs with `:block` (7 kinds of network, 1000 to 1 000 000 neurons, 2 to 32 threads, delay 0.8 and 1 ms,
# Xeon E5-2698 v4). The curve is 9 % off these same runs (root mean square), at most 27 %; it has not been compared with runs on another processor.
const _SHARED_PART = 0.047
const _EXCHANGE_COST = (block = (0.6, 0.4), in_step = (0.8, 0.5))          # (g, e)

function _expected_excess(serial_ms, p::Int, steps_per_second, exchange::Symbol)
    g, e = _EXCHANGE_COST[exchange]
    return _SHARED_PART * serial_ms * (1 - 1 / p) + g * steps_per_second / 1e3 * p^e
end

# With few threads the excess is a small difference of two durations, and can come out as zero: many threads would then be promised a perfect scaling.
const _SMALLEST_FACTOR = 0.5

function _model_factor(serial_ms, measured, steps_per_second, exchange::Symbol)
    ratios = [(t.ms - serial_ms / t.threads) / _expected_excess(serial_ms, t.threads, steps_per_second, exchange) for t in measured if t.threads > 1]
    return isempty(ratios) ? 1.0 : max(_SMALLEST_FACTOR, median(ratios))
end

_predicted_ms(serial_ms, p::Int, steps_per_second, exchange::Symbol, factor) =
    p == 1 ? Float64(serial_ms) : serial_ms / p + factor * _expected_excess(serial_ms, p, steps_per_second, exchange)

# With `streams = :replay` every partition draws the random numbers of the whole network. `_repeated_ms` is the time R of these draws in one simulated second: p partitions
# with `:replay` take R (1 - 1/p) longer than with `:independent`. It is measured on the same numbers of partitions with both. If Julia has a single thread, two
# partitions run on it one after the other, and the difference is the noise that is drawn twice.
function _repeated_ms(replay, independent)
    differences = [(r.ms - i.ms) / (1 - 1 / r.threads) for r in replay for i in independent if r.threads == i.threads]
    return isempty(differences) ? 0.0 : max(0.0, median(differences))
end

# Whether partitions with `streams = :replay` and with `:independent` differ.
_has_private_noise(network) =
    any(x -> _any_layout(node -> node.draws isa PrivateDraws, partition_layout(x)), Iterators.flatten((network.P, network.S)))

# Duration of an exchange between two nodes, in ms: shortest and longest of the measured networks (10 000 to 100 000 neurons, delay 0.8 ms, 40 Gb/s Ethernet, wait
# included).
const _NODE_EXCHANGE_MS = (0.05, 0.17)
