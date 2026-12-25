# Threading tuner: chooses `neurons_per_thread` and `SYN_MIN_OPS` by timing a copy of the model.
#
# Inputs : a model (NamedTuple from `compose`), the candidate values, the length of the timed runs.
# Outputs: a vector of named tuples, one per candidate pair, and (with `set = true`) the two settings of the session.
using Statistics: median

# A candidate must be faster than a preferred one by more than this fraction to replace it (noise guard).
const TUNER_TOLERANCE = 0.03

# A timed run lasts at least this many seconds: shorter runs (small networks) are dominated by timer and scheduling noise.
const TUNER_MIN_PASS_SECONDS = 0.02

# Threshold values of the tuner: `Inf` (and anything above `typemax(Int)`) means no synapse is threaded.
_ops_value(x::Integer) = x < 0 ? throw(ArgumentError("syn_min_ops must be >= 0")) : Int(x)
_ops_value(x::AbstractFloat) = isnan(x) || x < 0 ? throw(ArgumentError("syn_min_ops must be >= 0")) :
                               (x >= typemax(Int) ? typemax(Int) : round(Int, x))

# ---------------------------------------------------------------------------------------------------------------------------------
# Candidates

# One entry per (neurons_per_thread, syn_min_ops) pair. Threading off is a single entry: the threshold has no effect then.
# A chunk size that leaves every population in one chunk threads nothing and is the same run as threading off: it is dropped.
function _tuner_candidates(npt_candidates, ops_candidates, Ns)
    ops = unique(_ops_value.(ops_candidates))
    bpcs = unique(_bpc_value.(npt_candidates))
    cands = NamedTuple{(:bpc, :ops),Tuple{Int,Int}}[(bpc = 0, ops = typemax(Int))]
    for bpc in bpcs, o in ops
        bpc == 0 || maximum(nchunks.(Ns, bpc)) == 1 || push!(cands, (bpc = bpc, ops = o))
    end
    return cands
end

# Preference order when timings are within the tolerance: threading off, then the larger threshold, then the larger chunk.
_preference_key(c) = (c.bpc != 0, -c.ops, -c.bpc)

# ---------------------------------------------------------------------------------------------------------------------------------
# Timing

# Run `steps` steps of `work` under candidate `c`; `train` selects `train!` (plasticity) over `sim!`. Returns us per step.
function _time_candidate!(work, c, duration, steps, dt, train)
    SYN_MIN_OPS[] = c.ops
    run! = train ? train! : sim!
    return (@elapsed run!(work, duration; dt = dt, neurons_per_thread = c.bpc * BATCH)) / steps * 1e6
end

"""
    set_optimal_neurons_per_thread!(model; candidates = [128, 256, 512, 1024, 2048, Inf], syn_min_ops = [1000, 3000, 8000],
                                    steps = 200, repeats = 5, warmup = 1000, dt = 0.125f0, train = false,
                                    set = true, verbose = true)

Choose the threading settings `neurons_per_thread` and `SNNModels.SYN_MIN_OPS[]` (synaptic operations per step above which
a synapse is threaded) by timing a copy of `model` (`modelcopy`; `model` is not touched).

Every pair of `candidates` (`Inf` = threading off, always timed, once) and `syn_min_ops` is timed (a chunk size that leaves
every population in one chunk threads nothing and is skipped); `syn_min_ops` also accepts a
single value, which keeps the threshold fixed (`Inf` keeps all synapses serial). The best chunk size depends on whether the
spike delivery is threaded, hence the joint grid. The copy first runs `warmup` steps serially so that activity develops, then
the timed runs of `steps` steps (more, if that would last under 20 ms) are interleaved: repeat 1 of all candidates, then repeat 2,
and so on, and each candidate is
reported with the median over `repeats`. `train = false` times `sim!`; `train = true` times `train!`, which also runs the
plasticity and its kernels (they use the same threshold) and is the right choice for plastic networks.

The chosen pair is the first in the order threading off, larger threshold, larger chunk whose time is within 3 % of the
fastest, so noise does not pick a setting. With `set = true` both globals are set to it (when it is threading
off, the threshold keeps its value); with `set = false`, or if an error
occurs, both keep their values. Runs in other tasks are not affected while it measures. Returns a vector of named tuples
`(neurons_per_thread, syn_min_ops, nchunks, us_per_step, speedup)`; `nchunks` is the largest over the populations, `speedup`
is relative to threading off, `syn_min_ops` is `Inf` for threading off. With one Julia thread nothing is measured and
threading stays off. The optimum depends on the machine, the thread count and the model; call it on a representative state
of the model, since the timed activity is that of the copy after the warm-up.
"""
function set_optimal_neurons_per_thread!(model; candidates = [128, 256, 512, 1024, 2048, Inf], syn_min_ops = [1000, 3000, 8000],
                                         steps = 200, repeats = 5, warmup = 1000, dt = 0.125f0, train = false,
                                         set = true, verbose = true)
    haskey(model, :pop) && !isempty(model.pop) || throw(ArgumentError("set_optimal_neurons_per_thread!: the model has no populations to time"))
    if Threads.nthreads() == 1
        verbose && @info "one Julia thread: threading stays off"
        set && set_neurons_per_thread!(0)
        return [(neurons_per_thread = 0, syn_min_ops = Inf, nchunks = 1, us_per_step = NaN, speedup = 1.0)]
    end

    Ns = [Int(p.N) for p in values(model.pop)]
    cands = _tuner_candidates(candidates, syn_min_ops isa Number ? [syn_min_ops] : syn_min_ops, Ns)   # threading off is always in

    # the timed runs have their own settings: those of the session change only at the end, with `set = true`
    times = _with_run_settings() do
        work = modelcopy(model)
        run! = train ? train! : sim!

        # Warm-up: serial, lets the activity develop and compiles the serial path
        warmup > 0 && run!(work, warmup * dt; dt = dt, neurons_per_thread = 0)

        # Length of a timed run: `steps`, or more if a serial run of that length is shorter than the noise floor
        serial_us = _time_candidate!(work, cands[1], steps * dt, steps, dt, train)
        steps = max(steps, ceil(Int, TUNER_MIN_PASS_SECONDS * 1e6 / serial_us))
        duration = steps * dt

        # One untimed pass per candidate: compiles it and builds its chunk tables
        for c in cands
            _time_candidate!(work, c, duration, steps, dt, train)
        end

        # Timed passes, interleaved so that every candidate sees the same stretch of the trajectory
        samples = [Float64[] for _ in cands]
        for _ in 1:repeats, (i, c) in enumerate(cands)
            push!(samples[i], _time_candidate!(work, c, duration, steps, dt, train))
        end
        return median.(samples)
    end

    us = times
    off = us[findfirst(c -> c.bpc == 0, cands)]
    rows = [(neurons_per_thread = c.bpc * BATCH, syn_min_ops = c.bpc == 0 ? Inf : (c.ops == typemax(Int) ? Inf : c.ops),
             nchunks = maximum(nchunks.(Ns, c.bpc)), us_per_step = us[i], speedup = off / us[i]) for (i, c) in enumerate(cands)]

    # Choice: the most preferred candidate within the tolerance of the fastest
    fastest = minimum(us)
    near = [i for i in eachindex(cands) if us[i] <= fastest * (1 + TUNER_TOLERANCE)]
    best = near[argmin([_preference_key(cands[i]) for i in near])]

    if verbose
        @info "threading tuning ($(Threads.nthreads()) threads, $(train ? "train!" : "sim!"), $steps steps, median of $repeats, warm-up $warmup steps)"
        for (i, r) in enumerate(rows)
            println("  npt ", lpad(r.neurons_per_thread == 0 ? "off" : string(r.neurons_per_thread), 5),
                    "  syn_min_ops ", lpad(r.neurons_per_thread == 0 ? "-" : string(r.syn_min_ops), 6),
                    "  chunks ", r.nchunks, "  ", round(r.us_per_step, digits = 2), " us/step  x", round(r.speedup, digits = 2),
                    i == best ? "   <- chosen" : "")
        end
    end

    if set
        set_neurons_per_thread!(rows[best].neurons_per_thread)
        # threading off says nothing about the threshold: keep it, so that threading switched on later by hand is not left serial
        cands[best].bpc == 0 || (SYN_MIN_OPS[] = cands[best].ops)
    end
    return rows
end
export set_optimal_neurons_per_thread!
