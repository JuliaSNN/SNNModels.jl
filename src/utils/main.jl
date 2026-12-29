
"""
    train!(P::Vector{<:AbstractPopulation}, C::Vector{<:AbstractConnection} = [EmptySynapse()],
           S::Vector{<:AbstractStimulus} = [EmptyStimulus()];
           dt = 0.125ms, duration = 10ms, time = Time(), perturbation! = nothing, pbar = false, parallel = :off)
    train!(; model, duration = 10ms, dt = 0.125ms, pbar = false, perturbation! = nothing)
    train!(model::NamedTuple, duration = 1s; kwargs...)
    train!(args...; model, kwargs...)

Simulate a network with plasticity for `duration` (ms) with time step `dt` (ms).

`train!` is the only entry point that applies plasticity. Each step runs:
1. `update_time!` (the clock advances by `dt` first);
2. for every stimulus: `stimulate!`, `record!`;
3. for every population: `update_traces!`, `integrate!`, `plasticity!`, `record!`;
4. for every connection: `update_traces!`, `forward!`, `plasticity!`, `record!`.
The spike list of a population (`spike_index`) is built once per step and shared by its connections and recorder.
A step that throws is a fatal error: discard the run. A model whose partitions have run since the last [`gather!`](@ref) is an `ArgumentError`: its state is in them.

A component given twice (e.g. in `model` and as an extra argument) and a connection whose presynaptic population is not in the run are an
`ArgumentError` before the first step.

`sim!` runs the same sequence without `update_traces!` and `plasticity!`, so weights and STP
variables only change under `train!` (long-term STDP/iSTDP/vSTDP rules, short-term
plasticity, metaplasticity components).

# Arguments
- `model`: a NamedTuple built with `compose`; its populations, connections and stimuli
  (stimulus groups are unpacked) are simulated and `model.time` is advanced.
- `args...`: extra components (or vectors of them) added to those of `model`.
- `dt = 0.125ms`: time step (converted to the precision of `time`; each component gets it in its own precision).
- `duration = 10ms` (vector and keyword forms) or `1s` (positional model form): simulated time. The run has
  `duration / dt` steps; if this is not a whole number, the last whole step (`sim!` and `train!` count alike). The part of `duration`
  shorter than `dt` is not simulated and not carried to the next call: use durations that are multiples of `dt`. An `ArgumentError` is
  thrown before the first step if `duration` is not finite, or if the step counter or the `Float64` time of the clock cannot hold the run.
- `time = Time()`: clock of the vector form. A clock that is earlier than at the last step of the components (the default at a second call,
  or after `reset_time!`) shifts the times they store, so that past events keep their age: see [`reset_time!`](@ref).
- `perturbation!`: optional function called before every step as
  `perturbation!(; P, C, S, t, dt, start_time)`, with `t` the time (ms, `Float64`) since the start of the run (`0`, `dt`, `2dt`, ...),
  `start_time` the model time at its start (`Float64`) and `dt` in the precision of the clock. Compare `t` with `Float64` times: a `Float32`
  threshold such as `k * 0.1f0` can lie just above the time it names and act one step later. [`LocalPerturbation`](@ref) declares a function that acts
  neuron by neuron, which a run with several partitions needs.
- `pbar = false`: show a progress bar with the running firing rates of the populations that
  record `:fire`.
- `neurons_per_thread = nothing`: chunk size of the threaded updates for this run (`nothing`: the current setting;
  `0` or `Inf` turns threading off). Runs in other tasks are not affected. See [`neurons_per_thread`](@ref).
- `flush_subnormals = true`: compute the steps with subnormal results flushed to zero, which avoids slow subnormal arithmetic
  in decaying variables; `false` keeps IEEE gradual underflow. See `SNNModels.with_flush_subnormals`.
- `parallel = :off`: run on one thread. With a number `n` the model is split into `n` partitions, run on as many threads (`julia -t n`), and put together
  again: `partition`, `sim!` or `train!` of the partitions, `gather!`. The state of the model, its clock and records, the random stream and the value returned
  are those of the serial run, up to the rounding of the last bit in small slices (see [`partition`](@ref)). Each call splits the model again: use long runs.
  If the partitions do not support a component, a monitor or the `perturbation!` (which must be a [`LocalPerturbation`](@ref)), one warning names all of
  them and the run is serial. More partitions than threads or neurons, `neurons_per_thread > 0`, or a wrong option are an `ArgumentError`.
  `parallel = :auto` chooses the number of threads (at most those of Julia) and the exchange, with the results of the serial run: a run of less than about 10 s stays serial,
  before a longer one the model is measured for some seconds, once for all the runs of its clock. [`advise`](@ref) makes the same measurements and says more, e.g. whether
  Julia should have more threads; `parallel = advice` follows its result, also its `streams`. A function declared [`LocalPerturbation`](@ref) that turns out not to be local is an error too.
- `exchange = :auto`, `streams = :replay`, `D = :auto`: options of [`partition`](@ref) for `parallel = n`; not used by a serial run. `exchange = :auto` is `:in_step` for a
  number `n`; with `parallel = :auto` or an advice it is `:block` where the model and the run allow it, and if `D` is given. `D = :auto` with `:block` is the longest period
  that divides the run. `:block` needs a model without spikes in flight: a second run of the same model is serial, with a warning. For runs in pieces keep the partitions
  (`pm = SNNModels.partition(model, n; dt, exchange = :block)`, then `sim!(pm, t)` as often as needed, and `gather!(pm)`). With another value of `streams` the
  results may differ from the serial run, as described there.
- `pin = :auto`: whether the threads of `parallel = n` are pinned to one core each, see [`run_partitioned!`](@ref); not used by a serial run.

Recording buffers are sized before the loop from `duration` (see `monitor!`). If the model
time is 0, a first sample of every record is taken before the first step.

# Returns
The `Time` object (vector form) or the model time in ms after the run (model forms).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
stim = SNN.Stimulus(SNN.PoissonFixed(rate = 2kHz), E, :ge)
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 0.5), LTPParam = SNN.STDPGerstner())
model = SNN.compose(; E, EE, stim)
SNN.train!(; model, duration = 100ms)
SNN.get_time(model.time)   # 100.0
```
"""
function train!(
    P::Vector{TP},
    C::Vector{TC} = [EmptySynapse()],
    S::Vector{TS} = [EmptyStimulus()];
    dt = 0.125ms,
    duration = 10ms,
    time = Time{_model_float(P)}(),
    perturbation! = nothing,
    pbar = false,
    neurons_per_thread = nothing,
    flush_subnormals::Bool = true,
    parallel = :off,
    exchange::Symbol = :auto,
    streams::Symbol = :replay,
    D = :auto,
    pin = :auto,
) where {TP<:AbstractPopulation,TC<:AbstractConnection,TS<:AbstractStimulus}
    dt = float_type(time)(dt)
    parallel === :off ||
        return _run_parallel!(true, P, C, S, dt, duration, time, perturbation!, pbar, neurons_per_thread, flush_subnormals, parallel; exchange, streams, D, pin)
    return _run!(_train_step!, P, C, S, dt, duration, time, perturbation!, pbar, neurons_per_thread, flush_subnormals)
end

# Loop of `sim!` / `train!` (keyword forms), over the integers `0:nsteps-1`. `dt` goes in a `Ref` (`dtr`): the per-component calls
# are dynamically dispatched and a float argument of a dynamic call would be boxed (allocated) per component and step.
function _run!(step!::F, P, C, S, dt::AbstractFloat, duration::Real, time::Time, perturbation!, pbar, neurons_per_thread,
               flush_subnormals::Bool) where {F}
    grid = _time_grid(dt)                         # decimal value of dt, steps in 1 ms
    nsteps = _step_count(duration, grid[1])
    _check_run(time, nsteps, grid...)             # step counter and clock can hold the run
    _check_run_components(P, C, S)                # nothing twice, every presynaptic population simulated
    _check_float32_times(S, grid[1])              # spike lists and intervals given in Float32
    _check_step_and_rates(P, S, grid[1])
    _check_state_is_whole(time, "sim!/train!")    # not in partitions that have run
    nsteps == 0 && return time                    # changes nothing, not even the buffers of the records
    _count_run!(time)
    _allocate_records!(P, C, S, dt, duration)
    step! === _sim_step! && foreach(bring_weights_up_to_date!, C)   # deferred weight changes (`vSTDPParameter`): `sim!` delivers `W`
    start_time = get_time(time)
    dtr = Ref(dt)
    _with_run_settings(neurons_per_thread) do
        run_loop! = pbar ? _run_pbar! : _run_loop!
        run_loop!(step!, P, C, S, dt, dtr, nsteps, grid, time, perturbation!, start_time, flush_subnormals)
    end
    foreach(_check_sums, P)
    return time
end

# Checks of a run with the time step `dt` (ms), serial or in partitions
function _check_step_and_rates(P, S, dt::Float64)
    foreach(p -> _check_time_step(p, dt), P)      # stability of the explicit schemes
    _check_rates(P, dt)                           # rates that are not finite, negative, or above one spike per step
    _check_rates(S, dt)
    return nothing
end

# Checks of the components of a run, however they were given (model, vectors, extra arguments)
function _check_run_components(P, C, S)
    for components in (P, C, S)
        seen = IdDict{Any,Nothing}()
        for c in components
            haskey(seen, c) && throw(ArgumentError(
                "the $(nameof(typeof(c))) `$(c.name)` is given twice and would be simulated twice per step; give it once, " *
                "e.g. not in the model and as an extra argument"))
            seen[c] = nothing
        end
    end
    simulated = Set{String}(p.id for p in P)
    for c in C
        c isa AbstractMetaPlasticity && continue
        id = hasproperty(c, :targets) ? get(c.targets, :fire, nothing) : nothing
        (id isa AbstractString && !(id in simulated)) && throw(ArgumentError(
            "the presynaptic population of the connection `$(c.name)` is not simulated: its last spikes (or rates) would be sent again at every step. " *
            "Add the population to the run or remove the connection (`remove_element`)."))
    end
    return nothing
end

# Warn if a sum kept over the whole run has reached the limit of its precision. Method: `Identity`.
_check_sums(::AbstractPopulation) = nothing

function _run_loop!(step!::F, P, C, S, dt, dtr, nsteps, grid, time, perturbation!, start_time, flush) where {F}
    for n in 0:(nsteps-1)
        # `t`: time since the start of the run, computed from the step number like the clock
        isnothing(perturbation!) || perturbation!(; P, C, S, t = _elapsed(n, grid...), dt = dt, start_time = start_time)
        with_flush_subnormals(() -> step!(P, C, S, dtr, time), flush)
    end
    return nothing
end

# Steps of the running mean of the firing rates shown by the progress bar
const PBAR_RATE_STEPS = 100

# Rates (Hz) of the populations that record `:fire`, shown by the progress bar: mean over the last `PBAR_RATE_STEPS` steps (exponential window; over all
# steps at the start of the run). `_run_pbar!` and the partitioned runs (`src/partition/progress.jl`) use the same two functions.
# `fraction`: fraction of the neurons that fired in the last step, the `n`-th of the run.
_pbar_rate(rate, fraction, dt, n::Int) = rate + (fraction / dt * s - rate) / min(n, PBAR_RATE_STEPS)

function _pbar_postfix!(iter, populations, rates, time)
    lines = ["$(p.name) rate =  $(round(rate, digits = 2))Hz\n" for (p, rate) in zip(populations, rates)]
    set_multiline_postfix(iter, join(push!(lines, "Time = $(round(get_time(time) / s, digits = 3))s")))
    return nothing
end

function _run_pbar!(step!::F, P, C, S, dt, dtr, nsteps, grid, time, perturbation!, start_time, flush) where {F}
    iter = ProgressBar(0:(nsteps-1), printing_delay = 0.1)
    recorded = [p for p in P if haskey(p.records, :fire)]
    rates = zeros(length(recorded))
    for n in iter
        isnothing(perturbation!) || perturbation!(; P, C, S, t = _elapsed(n, grid...), dt = dt, start_time = start_time)
        with_flush_subnormals(() -> step!(P, C, S, dtr, time), flush)
        for (k, p) in enumerate(recorded)
            rates[k] = _pbar_rate(rates[k], mean(p.fire), dt, n + 1)
        end
        _pbar_postfix!(iter, recorded, rates, time)
    end
    return nothing
end

function _args_model(args, model)
    pop = Vector{AbstractPopulation}([])
    syn = Vector{AbstractConnection}([])
    stim = Vector{AbstractStimulus}([])
    haskey(model, :pop) && append!(pop, model.pop)
    haskey(model, :syn) && append!(syn, model.syn)
    if haskey(model, :stim) 
        for s in model.stim 
            isa(s, AbstractStimulus) && push!(stim, s)
            isa(s, AbstractStimulusGroup) && append!(stim, s.elements)
        end
    end

    for arg in args
        if typeof(arg) <: AbstractPopulation
            push!(pop, arg)
        elseif typeof(arg) <: AbstractConnection
            push!(syn, arg)
        elseif typeof(arg) <: AbstractStimulus
            push!(stim, arg)

        elseif typeof(arg) <: Vector{AbstractPopulation}
            append!(pop, arg)
        elseif typeof(arg) <: Vector{AbstractConnection}
            append!(syn, arg)
        elseif typeof(arg) <: Vector{AbstractStimulus}
            append!(stim, arg)
        else
            error("Invalid argument type: $(typeof(arg))")
        end
    end
    return pop, syn, stim
end

function train!(args...; model = (time = Time(), name = "Model"), kwargs...)
    pop, syn, stim = _args_model(args, model)
    mytime = train!(pop, syn, stim; time = model.time, kwargs...)
    update_time!(model.time, mytime)
    return get_time(model.time)
end

train!(model::NamedTuple, duration::R = 1s; kwargs...) where {R<:Real} =
    train!(; model, duration, kwargs...)


function train!(
    P::Vector{TP},
    C::Vector{TC},
    S::Vector{TS},
    dt::AbstractFloat,
    T::Time,
) where {TP<:AbstractPopulation,TC<:AbstractConnection,TS<:AbstractStimulus}
    _check_state_is_whole(T, "train!")
    _count_run!(T)
    _train_step!(P, C, S, _dtarg(dt, Val(isconcretetype(TP) && isconcretetype(TC) && isconcretetype(TS))), T)
    return nothing
end

# Step argument of the five-argument `sim!`/`train!`: `dt` itself for concretely typed vectors (static dispatch), else a
# `Ref` (see `_run!`). `_dtval` reads either.
@inline _dtarg(dt, ::Val{true}) = dt
@inline _dtarg(dt, ::Val{false}) = Ref(dt)
@inline _dtval(d::Base.RefValue) = d[]
@inline _dtval(d::AbstractFloat) = d

# One `train!` step; every component gets `dt` in its own precision. Each component runs behind one dynamically dispatched
# function barrier taking the component, its `param` (read here: some populations have an abstractly typed `param`) and
# `dtr`, returning `nothing`, so nothing is boxed and the body is statically dispatched.
function _train_step!(P::Vector, C::Vector, S::Vector, dtr::Union{Base.RefValue{<:AbstractFloat},AbstractFloat}, T::Time)
    record_zero!(P, C, S, T)
    update_time!(T, _dtval(dtr))
    for s in S
        _train_component!(s, getfield(s, :param), dtr, T)
    end
    for p in P
        _train_component!(p, p.param, dtr, T)
    end
    for c in C
        _train_component!(c, c.param, dtr, T)
    end
    _retire_all_spikes!(P)
    return nothing
end

function _train_component!(s::AbstractStimulus, param, dtr, T)
    start = _step_start(T)
    follow_clock!(s, start, get_time(T))
    stimulate!(s, param, T, _step_dt(s, _dtval(dtr)))
    _record_in_step!(s, T, start)
    return nothing
end
function _train_component!(p::AbstractPopulation, param, dtr, T)
    dtp = _step_dt(p, _dtval(dtr))
    update_traces!(p, param, dtp, T)
    integrate!(p, param, dtp)
    _publish_spikes!(p)
    plasticity!(p, param, dtp, T)
    _record_in_step!(p, T, _step_start(T))
    return nothing
end
function _train_component!(c::AbstractConnection, param, dtr, T)
    dtc = _step_dt(c, _dtval(dtr))
    start = _step_start(T)
    follow_clock!(c, start, get_time(T))
    prepare_spikes!(c)
    update_traces!(c, param, dtc, T)
    forward!(c, param, dtc, T)
    plasticity!(c, param, dtc, T)
    _record_in_step!(c, T, start)
    release_spikes!(c)
    return nothing
end

# `dt` in the precision of the component (a no-op when they agree)
@inline _step_dt(c, dt::AbstractFloat) = convert(float_type(typeof(c)), dt)

@inline function record_zero!(P, C, S, T)
    get_time(T) > 0 && return nothing
    return _record_zero!(P, C, S, T)
end

function _record_zero!(P, C, S, T)
    for components in (P, C, S), c in components
        start = ClockReading(T)
        follow_clock!(c, start, start.time)
        _record_in_step!(c, T, start, true)
    end
end
##

"""
    sim!(P::Vector{<:AbstractPopulation}, C::Vector{<:AbstractConnection} = [EmptySynapse()],
         S::Vector{<:AbstractStimulus} = [EmptyStimulus()];
         dt = 0.125f0, duration = 10.0f0, pbar = false, time = Time(), perturbation! = nothing, parallel = :off)
    sim!(; model, duration = 10ms, dt = 0.125ms, pbar = false, perturbation! = nothing)
    sim!(model::NamedTuple, duration = 1s; kwargs...)
    sim!(args...; model, kwargs...)

Simulate a network without plasticity for `duration` (ms) with time step `dt` (ms).

Each step runs:
1. `update_time!` (the clock advances by `dt` first);
2. for every stimulus: `stimulate!(s, s.param, T, dt)`, `record!`;
3. for every population: `integrate!(p, p.param, dt)`, `record!`;
4. for every connection: `forward!(c, c.param, dt, T)`, `record!`.
The spike list of a population (`spike_index`) is built once per step and shared by its connections and recorder.
A step that throws is a fatal error: discard the run. A model whose partitions have run since the last [`gather!`](@ref) is an `ArgumentError`: its state is in them.

A component given twice (e.g. in `model` and as an extra argument) and a connection whose presynaptic population is not in the run are an
`ArgumentError` before the first step.

No plasticity is applied: `sim!` never calls `update_traces!` or `plasticity!`, so weights
and short-term plasticity variables stay constant even if a synapse carries an `LTPParam`
or `STPParam`. Use [`train!`](@ref) for plastic networks.

# Arguments
- `model`: a NamedTuple built with `compose`; its populations, connections and stimuli
  (stimulus groups are unpacked) are simulated and `model.time` is advanced.
- `args...`: extra components (or vectors of them) added to those of `model`.
- `dt = 0.125` ms: time step (converted to the precision of `time`; each component gets it in its own precision).
- `duration = 10` ms (vector and keyword forms) or `1s` (positional model form): simulated time. The run has
  `duration / dt` steps; if this is not a whole number, the last whole step (`sim!` and `train!` count alike). The part of `duration`
  shorter than `dt` is not simulated and not carried to the next call: use durations that are multiples of `dt`. An `ArgumentError` is
  thrown before the first step if `duration` is not finite, or if the step counter or the `Float64` time of the clock cannot hold the run.
- `time = Time()`: clock of the vector form. A clock that is earlier than at the last step of the components (the default at a second call,
  or after `reset_time!`) shifts the times they store, so that past events keep their age: see [`reset_time!`](@ref).
- `perturbation!`: optional function called before every step as
  `perturbation!(; P, C, S, t, dt, start_time)`, with `t` the time (ms, `Float64`) since the start of the run (`0`, `dt`, `2dt`, ...),
  `start_time` the model time at its start (`Float64`) and `dt` in the precision of the clock. Compare `t` with `Float64` times: a `Float32`
  threshold such as `k * 0.1f0` can lie just above the time it names and act one step later. [`LocalPerturbation`](@ref) declares a function that acts
  neuron by neuron, which a run with several partitions needs.
- `pbar = false`: show a progress bar with the running firing rates of the populations that
  record `:fire`.
- `neurons_per_thread = nothing`: chunk size of the threaded updates for this run (`nothing`: the current setting;
  `0` or `Inf` turns threading off). Runs in other tasks are not affected. See [`neurons_per_thread`](@ref).
- `flush_subnormals = true`: compute the steps with subnormal results flushed to zero, which avoids slow subnormal arithmetic
  in decaying variables; `false` keeps IEEE gradual underflow. See `SNNModels.with_flush_subnormals`.
- `parallel = :off`: run on one thread. With a number `n` the model is split into `n` partitions, run on as many threads (`julia -t n`), and put together
  again: `partition`, `sim!` or `train!` of the partitions, `gather!`. The state of the model, its clock and records, the random stream and the value returned
  are those of the serial run, up to the rounding of the last bit in small slices (see [`partition`](@ref)). Each call splits the model again: use long runs.
  If the partitions do not support a component, a monitor or the `perturbation!` (which must be a [`LocalPerturbation`](@ref)), one warning names all of
  them and the run is serial. More partitions than threads or neurons, `neurons_per_thread > 0`, or a wrong option are an `ArgumentError`.
  `parallel = :auto` chooses the number of threads (at most those of Julia) and the exchange, with the results of the serial run: a run of less than about 10 s stays serial,
  before a longer one the model is measured for some seconds, once for all the runs of its clock. [`advise`](@ref) makes the same measurements and says more, e.g. whether
  Julia should have more threads; `parallel = advice` follows its result, also its `streams`. A function declared [`LocalPerturbation`](@ref) that turns out not to be local is an error too.
- `exchange = :auto`, `streams = :replay`, `D = :auto`: options of [`partition`](@ref) for `parallel = n`; not used by a serial run. `exchange = :auto` is `:in_step` for a
  number `n`; with `parallel = :auto` or an advice it is `:block` where the model and the run allow it, and if `D` is given. `D = :auto` with `:block` is the longest period
  that divides the run. `:block` needs a model without spikes in flight: a second run of the same model is serial, with a warning. For runs in pieces keep the partitions
  (`pm = SNNModels.partition(model, n; dt, exchange = :block)`, then `sim!(pm, t)` as often as needed, and `gather!(pm)`). With another value of `streams` the
  results may differ from the serial run, as described there.
- `pin = :auto`: whether the threads of `parallel = n` are pinned to one core each, see [`run_partitioned!`](@ref); not used by a serial run.

Recording buffers are sized before the loop (see `monitor!`). If the model time is 0, a first
sample of every record is taken before the first step. Simulations can be continued by
calling `sim!` again: time and recordings continue from where they stopped.
Consecutive calls whose durations are multiples of `dt` give the same result as one call.

# Returns
The `Time` object (vector form) or the model time in ms after the run (model forms).

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
stim = SNN.Stimulus(SNN.PoissonFixed(rate = 2kHz), E, :ge)
model = SNN.compose(; E, stim)
SNN.monitor!(E, :fire)
SNN.sim!(; model, duration = 1s)
SNN.sim!(model, 500ms)          # continue for 500 ms
SNN.get_time(model.time)        # 1500.0
```
"""
function sim!(
    P::Vector{TP},
    C::Vector{TC} = [EmptySynapse()],
    S::Vector{TS} = [EmptyStimulus()];
    dt = 0.125f0,
    duration = 10.0f0,
    pbar = false,
    time = Time{_model_float(P)}(),
    perturbation! = nothing,
    neurons_per_thread = nothing,
    flush_subnormals::Bool = true,
    parallel = :off,
    exchange::Symbol = :auto,
    streams::Symbol = :replay,
    D = :auto,
    pin = :auto,
) where {TP<:AbstractPopulation,TC<:AbstractConnection,TS<:AbstractStimulus}
    dt = float_type(time)(dt)
    parallel === :off ||
        return _run_parallel!(false, P, C, S, dt, duration, time, perturbation!, pbar, neurons_per_thread, flush_subnormals, parallel; exchange, streams, D, pin)
    return _run!(_sim_step!, P, C, S, dt, duration, time, perturbation!, pbar, neurons_per_thread, flush_subnormals)
end

sim!(model::NamedTuple, duration::R = 1s; kwargs...) where {R<:Real} =
    sim!(; model, duration, kwargs...)

function sim!(args...; model = (time = Time(), name = "Model"), kwargs...)
    pop, syn, stim = _args_model(args, model)
    mytime = sim!(pop, syn, stim; time = model.time, kwargs...)
    update_time!(model.time, mytime)
    return get_time(model.time)
    # sim!(collect(model.pop), collect(model.syn), collect(model.stim); kwargs...)
end


function sim!(
    P::Vector{TP},
    C::Vector{TC},
    S::Vector{TS},
    dt::AbstractFloat,
    T::Time,
) where {TP<:AbstractPopulation,TC<:AbstractConnection,TS<:AbstractStimulus}
    _check_state_is_whole(T, "sim!")
    _count_run!(T)
    _sim_step!(P, C, S, _dtarg(dt, Val(isconcretetype(TP) && isconcretetype(TC) && isconcretetype(TS))), T)
    return nothing
end

# One `sim!` step (see `_train_step!` for the `Ref` and the function barrier)
function _sim_step!(P::Vector, C::Vector, S::Vector, dtr::Union{Base.RefValue{<:AbstractFloat},AbstractFloat}, T::Time)
    record_zero!(P, C, S, T)
    update_time!(T, _dtval(dtr))
    for s in S
        _sim_component!(s, getfield(s, :param), dtr, T)
    end
    for p in P
        _sim_component!(p, getfield(p, :param), dtr, T)
    end
    for c in C
        _sim_component!(c, getfield(c, :param), dtr, T)
    end
    _retire_all_spikes!(P)
    return nothing
end

function _sim_component!(s::AbstractStimulus, param, dtr, T)
    start = _step_start(T)
    follow_clock!(s, start, get_time(T))
    stimulate!(s, param, T, _step_dt(s, _dtval(dtr)))
    _record_in_step!(s, T, start)
    return nothing
end
function _sim_component!(p::AbstractPopulation, param, dtr, T)
    integrate!(p, param, _step_dt(p, _dtval(dtr)))
    _publish_spikes!(p)
    _record_in_step!(p, T, _step_start(T))
    return nothing
end
function _sim_component!(c::AbstractConnection, param, dtr, T)
    start = _step_start(T)
    follow_clock!(c, start, get_time(T))
    prepare_spikes!(c)
    forward!(c, param, _step_dt(c, _dtval(dtr)), T)
    _record_in_step!(c, T, start)
    release_spikes!(c)
    return nothing
end


function initialize!(; kwargs...)
    train!(; kwargs...)
end

#########

export sim!, train!
