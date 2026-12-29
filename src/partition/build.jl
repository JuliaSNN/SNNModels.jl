#=
Construction of a partitioned model (`partition`).

Inputs    the populations, connections and stimuli of a model, the number of partitions, the time step and the options of `partition`.
Outputs   `partition`, which returns a `PartitionedModel`; `ArgumentError` for a component or an option that the runner does not support.
=#

# ---- checks ---------------------------------------------------------------------------------------------------------------------

function _check_serial_threading()
    neurons_per_thread() > 0 && throw(ArgumentError(
        "partition: neurons_per_thread = $(neurons_per_thread()) > 0; the partitions replace the threaded loops, call " *
        "`set_neurons_per_thread!(0)` first"))
    return nothing
end

function _check_exchange(exchange::Symbol)
    exchange in (:in_step, :block) && return nothing
    throw(ArgumentError("partition: exchange must be :in_step or :block, got $(repr(exchange))"))
end

# The proxies of a population receive its spikes.
function _check_spikes(p, layout::PartitionLayout)
    layout.sends isa SendsSpikes && hasfield(typeof(p), :spikes) && hasfield(typeof(p), :fire) && return nothing
    throw(ArgumentError("partition: $(_describe(p)) ($(nameof(typeof(p)))) is the source of a synapse, but it does not send spikes: it needs the " *
                        "fields `fire` and `spikes` (`owned_spike_index(N)`)"))
end

# A synapse or stimulus must act on populations of the model, whose identifiers are `ids`.
function _check_ends(kind::String, x, ends, ids)
    for end_ in ends
        x.targets[end_] in ids || throw(ArgumentError(
            "partition: the $(end_)synaptic population of the $kind $(_owner_name(x)) is not in the model"))
    end
    return nothing
end

function _check_connection_in_model(c, ids)
    _check_connection(c)
    _is_transmitting(c) && _check_ends("connection", c, (:pre, :post), ids)
    return nothing
end

function _check_stimulus_in_model(s, P, ids)
    s isa EmptyStimulus && return nothing
    _check_stimulus(s)
    _check_ends("stimulus", s, (:post,), ids)
    _check_driven_neurons(s, P[findfirst(p -> p.id == s.targets[:post], P)])
    return nothing
end

function _check_has_populations(P)
    isempty(P) && throw(ArgumentError("partition: the model has no population, there is nothing to split"))
    return nothing
end

# A rule or an object that acts on synapses holds them; they must run too. Whether they are the same objects is checked on the partitions (`_check_wiring`).
function _check_synapses_in_model(c, C)
    (_is_transmitting(c) || c isa EmptySynapse) && return nothing
    all(id -> any(x -> _is_transmitting(x) && x.id == id, C), c.targets[:synapses]) || throw(ArgumentError(
        "partition: connection $(_owner_name(c)) ($(nameof(typeof(c)))) acts on a synapse that is not in the model"))
    return nothing
end

# What the connections must have to exchange spikes by blocks.
function _check_can_wait(C, dt)
    rates = [c.name for c in C if c isa RateReader]
    isempty(rates) || throw(ArgumentError(
        "partition: connection(s) $rates transmit rates, which have no delay: every partition needs the rates of the others in the step in which they are " *
        "computed, not supported with exchange = :block; use :in_step"))
    turnovers = unique(nameof(typeof(c.param)) for c in C if partition_layout(c).sends isa SendsReduction)
    isempty(turnovers) || throw(ArgumentError(
        "partition: $(join(turnovers, ", ")) moves synapses between partitions and needs them at the same step: not supported with " *
        "exchange = :block, use :in_step"))
    foreach(_check_block_monitors, C)
    undelayed = [c.name for c in C if _is_transmitting(c) && min_delay_steps((c,), dt) == 0]
    isempty(undelayed) || throw(ArgumentError(
        "partition: synapse(s) $undelayed have zero delay: in :block mode a spike cannot reach another partition in the step it is " *
        "emitted; use exchange = :in_step"))
    foreach(_check_no_spikes_in_flight, C)
    return nothing
end

# Exchange period in steps: 1 in `:in_step` mode; in `:block` mode at most the smallest delay.
function _exchange_period(C, exchange::Symbol, D, dt)
    if exchange === :in_step
        D === :auto || D == 1 || throw(ArgumentError("partition: exchange = :in_step exchanges at every step, D must be :auto or 1"))
        return 1
    end
    smallest = min_delay_steps(C, dt)
    smallest == typemax(Int) && (smallest = 1)       # no synapse: nothing to exchange
    period = D === :auto ? smallest : Int(D)
    1 <= period <= smallest || throw(ArgumentError(
        "partition: exchange period D = $period must be between 1 and the smallest delay ($smallest steps)"))
    return period
end

# ---- construction ---------------------------------------------------------------------------------------------------------------

"""
    partition(model::NamedTuple, nparts; dt, exchange = :in_step, D = :auto, streams = :replay, align = 16, assignment = nothing)
    partition(P, C, S, nparts; dt, time = Time(), kwargs...) -> PartitionedModel

Split a network into `nparts` partitions, to be run on as many threads with `sim!(pm, duration)` or `train!(pm, duration)`.

The populations, connections and stimuli are copied into the partitions: the original objects are not modified by a run, except their
records and their clock, and changing them after the call does not reach the partitions. [`gather!`](@ref) writes the state back; until then the original
model cannot be simulated, and once it has run by itself the partitions are out of date. The clock can
be reset between two runs (`reset_time!`), but not changed otherwise: see [`run_partitioned!`](@ref).

The name is not exported, since other packages export a function `partition` too: call `SNNModels.partition`.

The components must be separate objects, as their constructors make them: two populations or two synapses with the same `id` (e.g. a `deepcopy`), an array
or a mutable struct that two components hold and that a run may change, and a synapse or stimulus whose target vector was replaced after the
construction are refused (`ArgumentError` that names both). Parameters of the library may be shared by any number of components.

# One partition
With `nparts = 1` the serial loop of `sim!` / `train!` runs on the original objects, without copies, exchange or barrier: a run modifies
them. The result is that of the serial simulation for both values of `streams` and of `exchange` (`D` is not used), and does not differ
from that of several partitions with `streams = :replay`. Every component that the serial simulation accepts is accepted, but
`neurons_per_thread > 0` is refused as with several partitions (`ArgumentError`): one partition is one thread. The random stream
follows the same rules as with several partitions (see "Random numbers").

# Arguments
- `dt`: time step of the runs (ms).
- `exchange = :in_step`: the partitions exchange their spikes inside every step, between the integration and the connections; any delay
  is allowed. `:block`: they exchange them every `D` steps, for networks in which every synapse has a delay. The plasticity rules act when a spike
  arrives at the synapse, at least `D` steps after its emission, and see it on time. The duration of every run must be a multiple of `D` steps: otherwise it is an
  `ArgumentError`, which names the longest `D` for the run. See "Exchange by blocks".
- `D = :auto`: exchange period (steps) of `:block`, at most the smallest delay (the default).
- `streams = :replay`: the random input equals that of the serial run. `:independent`: private noise is drawn by each partition for its own
  neurons only, which is cheaper, but its values differ from the serial run (see "Random numbers").
- `align = 16`: the interior bounds of the slices are multiples of `align` neurons (halved for small populations). Not used with an `assignment`.
- `assignment = nothing`: every partition owns a contiguous slice of every population. Otherwise, the partition of every neuron: one vector of numbers
  in `1:nparts` per population, in the order of the populations, or a `NamedTuple` with a vector per name of population for a model made by
  [`compose`](@ref), which sorts the populations by name. Every partition needs at least one neuron of every population (see "Neurons of the partitions").
- `time`: clock of the model. Give the vector form the clock of the serial runs: it tells whether the model has run without its partitions.
- `transport`: [`mpi_transport`](@ref)`()` spreads the partitions over the processes of an MPI program. See "Several processes".

# Several processes
Every process runs the same program, and calls `partition` with the same arguments except the model: process 1 (rank 0) builds the model and gives it, the others give
`nothing`. Every process then holds the partitions of one contiguous range of `1:nparts` (as many as its share), which it runs on as many threads. The results do not
depend on the number of processes. The model is in the memory of process 1 only, which cuts the partitions a few at a time and sends them to the others.

The calls `partition`, `sim!`, `train!`, [`merge_records!`](@ref), [`merged_weights`](@ref) and [`gather!`](@ref) are collective: all processes must make them, in the same
order. The results are in process 1: after a run the records of the original populations, after `gather!` the whole model (process 1 then holds the partitions of all
processes too, for the time of the call), and the value of `merged_weights`, which is `nothing` in the others. What is done to the model between two runs
(`reset_time!`, `clear_records!`) is done in process 1. An `ArgumentError` in one process is thrown in all; an error during a run stops all processes. A function in
the parameters of the model, e.g. the rate of a `PoissonVariable`, must be defined in every process, not only where the model is built.

The processes exchange their spikes once per period, so `exchange = :block` is the mode to use; with `:in_step` they do it at every step. Connections of rate units, a
turnover rule, `perturbation!` and `pbar` are refused with an `ArgumentError`.

```julia
using SNNModels, MPI                   # mpirun -n 4 julia -t 8 script.jl
transport = mpi_transport()
model = MPI.Comm_rank(MPI.COMM_WORLD) == 0 ? build_model() : nothing
pm = SNNModels.partition(model, 32; dt = 0.125ms, exchange = :block, streams = :independent, transport)
train!(pm, 10s)
```

# Neurons of the partitions
An `assignment` places the neurons, for example those that are close in space or connected with short delays, without changing their numbers: the
connections, the records, `merged_weights` and `gather!` use those of the original populations. If the slices of a population do not follow one
another in ascending order, its spikes are merged at every step, so that each neuron adds its input in the order of the serial run; the merge is
repeated in every partition. The rows of a dense record that belong to different partitions then share cache lines. `pm.slices[i][p]` are the
neurons of population `i` in partition `p`.

# Agreement with the serial run
With `streams = :replay`, in `:in_step` and in `:block` mode, with and without plasticity, the results equal those of `sim!` / `train!` on
the original model bit for bit, if every slice starts on a multiple of 16 neurons and has at least 32 neurons. For an `assignment` the
condition is: at least 32 neurons per partition, in multiples of 16; if the size of the population is not a multiple of 16, its last neurons
beyond the last multiple are in the same partition, in addition to a multiple of 16.

Otherwise a warning names the populations. The compiler rounds the last bit of a neuron in some loops according to its place in the slice:
in the library, those of `SingleExpSynapse`, `CurrentSynapse` and `vSTDPParameter`, whose results may then differ from the serial run by rounding
errors. The other models of the library give the results of the serial run for any slices. An update of yours that is compiled with `@fastmath`
is subject to the same condition. The condition assumes vectors of at most 16 `Float32` (512 bits) and a processor with fused multiply-add.

# Exchange by blocks
Refused with an `ArgumentError` when `exchange = :block`: a synapse without delay, connections of rate units, a turnover rule, a model with spikes in
flight, and the monitors of what a partition does not hold as the serial run does: `fireJ` and the delays of a synapse, and, for a synapse with a
different delay for each pair, the state of its short-term rule (`u`, `x`, `_ρ`, `last_spike`). With such a synapse and rule all runs of the
partitioned model must have the same mode, `sim!` or `train!`, and `set_STP!` must not change on the partitions between two runs: the short-term state follows
the mode and the switch of the step in which a spike is emitted. If the short-term rule is off, the mode may change.
`gather!` writes the state of the serial run in all cases that are accepted, except that of a multi-receptor synapse. After a `reset_time!` between two runs, the
stored times of the last spikes (`last_spike`, `last_pre`, `last_post`) agree with those of the serial run up to the rounding of the clock, not in every bit; the
weights, traces and efficacies are the same.

# Random numbers
The stream of the model starts from the stream of the calling task at the call of `partition`, so `Random.seed!` before the call sets it.
Neither `partition` nor the runs change the stream of the caller; `gather!` sets it to the stream with which the model goes on. Two
models partitioned one after the other therefore receive the same random numbers, unless the caller seeds or draws in between.

Draws are of two kinds. Private noise belongs to one neuron: `PoissonStimulus`, `CurrentNoise`, `BalancedStimulus`, and the spikes of `PoissonPopulation`
and `InhomogeneousPoisson`. All others are common to the neurons: the spikes of a `PoissonLayer`, a rate function of `PoissonVariable` that draws, the one rate
of a `BalancedStimulus` with `same_input = true` (its spikes are private), `RandomTurnover` and `ActivityDependentTurnover`, and `VariablePoisson`, whose
neurons follow one random rate.

- `streams = :replay`: every partition holds a copy of the stream and makes all the draws of the serial simulation, using those of its own
  neurons. The results do not depend on `nparts` and equal the serial run. Every partition pays for the noise of the whole network. Use it
  to check a partitioned model against the serial one. A random population is updated whole in every partition, on a copy of it, at its place in the
  serial order of the draws; the partition then takes the state of its own neurons.
- `streams = :independent`: every partition draws the private noise of its own neurons only, from one stream per partition and per stimulus or
  population, derived from the stream of the model; the cost of the noise is divided among the partitions. Common draws stay on the common stream and
  are the same in all partitions: a population with common draws is updated whole in every one. The same seed and the same `nparts` give the same
  results, whatever the number of workers and of chunks. Another `nparts` gives other spikes with the same statistics; `nparts = 1` gives those of
  the serial run. If the model has private noise, the spikes of its layers and its turnover events also differ from the serial run, since the
  common stream does not contain the private draws; if it has none, the results equal the serial run as with `:replay`.

# Populations
All exported populations are supported except `HetRec`, whose somas read, inside the update, the dendrites of other neurons. The rate units (`Rate`, `SigmoidRate`,
`WilsonCowan`) are split as any other, with the connections `SpikeRateSynapse`, `RateSynapse` (and its weight update) and `RateSpikeSynapse`. Their rates are
exchanged in every step: a model in which they are read is not supported with `exchange = :block`, since rates have no delay. The FORCE connections (`FLSynapse`,
`PINningSynapse` and their sparse forms) are not supported: every step sums over all their neurons.

# Records
The monitors of the populations at the call of `partition` record in the original populations what the serial run records, also for a subset of the neurons
(`monitor!(E, [(:v, [3, 1])])`), for values common to all neurons, and for samples that are not `Float32`. The monitors of connections and stimuli record, with
the samples of the serial run (`component_monitors.jl`): the variables of the synapses (weights, efficacies, delays), of their plasticity rules (traces), of
the normalisation and scaling rules, and the vectors that a stimulus writes. An `ArgumentError` names a monitor that cannot be reproduced: work arrays and the
bookkeeping of an update (no meaning between two steps), several values per neuron in one vector, the structure of a synapse (its numbers are those of the slice),
`:fire` of a connection or stimulus, the state of a turnover rule, and a value per synapse of a connection that a turnover rule moves (the synapses change
partition). The monitors must not be changed after the call.

# Populations and rules of the user
A population or a plasticity rule that is not of the library is accepted if the meaning of its fields can be told; otherwise an
`ArgumentError` names the field to declare, see [`partition_layout`](@ref). A population that draws random numbers must declare whose they are.

# Parameters of the stimuli
Every partition has its own copy of the parameters, with the state they may hold (e.g. `PoissonVariable.variables`). The rate function
of a `PoissonVariable` is called once per step in every partition: it must keep its state in `variables`, not in global variables, and
must not read the network (a reference to the arrays of the network in the parameters is an `ArgumentError`).

# Example
```julia
using SNNModels
@load_units
E = IF(N = 1000)
EE = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 0.5))
input = Stimulus(PoissonLayer(10Hz; N = 1000), E, :ge; conn = (p = 0.1, μ = 2.0))
model = compose(; E, EE, input)
monitor!(E, :fire)
pm = SNNModels.partition(model, 4; dt = 0.125ms)
sim!(pm, 1s)                      # needs `julia -t 4`, or `workers = 1`
gather!(pm)                       # the model has the state after 1 s
```
"""
function partition(P::AbstractVector, C::AbstractVector, S::AbstractVector, nparts::Integer;
                   dt, exchange::Symbol = :in_step, D = :auto, streams::Symbol = :replay, align::Integer = 16, assignment = nothing,
                   time = Time{_model_float(P)}(), transport::PartitionTransport = OneProcess())
    make_plan() = _checked_plan(P, C, S, nparts; dt, exchange, D, streams, align, assignment, time)
    _nprocesses(transport) == 1 || return _partition_in_processes(() -> _holds_model(transport) ? make_plan() : _refuse_model(), transport, Int(nparts),
                                                                  _shared_options(nparts, dt, exchange, D, streams, align))
    nparts == 1 || return _split_model(make_plan())

    _check_streams(streams)
    _check_exchange(exchange)
    _check_state_is_whole(time, "partition")
    assignment === nothing || _assigned_neurons(P, nparts, assignment)
    return _unsplit_model(P, C, S, float_type(typeof(time))(dt), exchange, streams, time)
end

# The plan of a model with several partitions, for the arguments of `partition`.
function _checked_plan(P, C, S, nparts; dt, exchange, D, streams, align, assignment, time)
    dt = float_type(typeof(time))(dt)
    _check_streams(streams)
    _check_exchange(exchange)
    _check_state_is_whole(time, "partition")
    assigned = assignment === nothing ? nothing : _assigned_neurons(P, nparts, assignment)
    slices = assigned === nothing ? _aligned_slices(P, nparts, align) : assigned
    plan = _plan_partition(P, C, S, slices; dt, exchange, D, streams, time)
    _warn_inexact_slices(plan.pops, slices)
    return plan
end

function _aligned_slices(P, nparts, align)
    small = [p.name for p in P if 1 <= p.N < nparts]
    isempty(small) || throw(ArgumentError(
        "partition: fewer neurons than partitions ($nparts) in the population(s) $(join(small, ", ")): every partition needs at least one neuron of each. Use fewer partitions"))
    return Vector{NeuronList}[_slices(Int(p.N), nparts, align) for p in P]
end

"""
    _plan_partition(P, C, S, slices; dt, exchange, D, streams, time, refusals = nothing) -> NamedTuple

Check that the model can be split into the slices `slices[i][p]` (neurons of population `i` in partition `p`), and collect what the construction needs: the
components, their layouts, the monitors and the wiring. Nothing is built or changed, and no random number is drawn.

What the partitions do not support in the model is an `ArgumentError`; with a `Refusals` its messages are collected there, and the result is `nothing` if there
are any. A wrong option is an `ArgumentError` in both cases.
"""
function _plan_partition(P, C, S, slices; dt, exchange::Symbol, D, streams::Symbol, time, refusals::Union{Nothing,Refusals} = nothing)
    _check_serial_threading()
    pops = AbstractPopulation[p for p in P]
    conns = AbstractConnection[c for c in C]
    stims = AbstractStimulus[s for s in S if !(s isa EmptyStimulus)]

    # the components one by one
    ids = Set(p.id for p in P)
    _examine(() -> _check_has_populations(P), refusals, :populations)
    _examine(() -> _check_identifiers(P, C), refusals, :identifiers)
    foreach(c -> _examine(() -> _check_connection_in_model(c, ids), refusals, c), conns)
    foreach(c -> _examine(() -> _check_synapses_in_model(c, conns), refusals, c), conns)
    foreach(s -> _examine(() -> _check_stimulus_in_model(s, P, ids), refusals, s), stims)
    # delays written into a synapse since its last step: its traces must have their final form before they are cut
    foreach(c -> c isa SpikingSynapse && _is_plastic(c) && _is_accepted(refusals, c) && _examine(() -> _ensure_pair_traces!(c), refusals, c), conns)
    # the smallest delay is known only for connections that can be split; the other options are checked in any case
    exchange === :block && _all_accepted(refusals) && _examine(() -> _check_can_wait(conns, dt), refusals, :exchange)
    period = exchange === :in_step || _all_accepted(refusals) ? _exchange_period(conns, exchange, D, dt) : 1

    layouts = [_examine(() -> _population_layout_of(p), refusals, p) for p in pops]
    conn_layouts = [_examine(() -> _complete_layout(c), refusals, c) for c in conns]
    refusals === nothing || foreach((p, layout) -> _examine(() -> _check_construction(p, layout), refusals, p), pops, layouts)
    accepted, accepted_stims = filter(c -> _is_accepted(refusals, c), conns), filter(s -> _is_accepted(refusals, s), stims)
    for (p, layout) in zip(pops, layouts)
        _examine(() -> _check_random_population(p, layout, _inputs_of(p, accepted, accepted_stims), streams), refusals, p)
    end

    # their monitors, and the populations that send spikes: those with an outgoing synapse, or whose spikes are read by a rule that acts on the whole synapse
    index = Dict(p.id => i for (i, p) in enumerate(pops))
    monitors = [_examine(() -> _monitored_variables(p, layout, lists), refusals, p) for (p, layout, lists) in zip(pops, layouts, slices)]
    conn_monitors = [_examine(() -> _monitors_of_connection(c, layout, index, pops, slices, conns), refusals, c) for (c, layout) in zip(conns, conn_layouts)]
    stim_monitors = [_examine(() -> _monitors_of_stimulus(s, index, pops, slices), refusals, s) for s in stims]
    accepted = filter(c -> _is_accepted(refusals, c), accepted)
    sources = sort!(unique!(Int[[index[c.targets[:pre]] for c in accepted if c isa SpikeReader];
                                [index[c.targets[:post]] for c in accepted if _has_traces(c)]]))
    foreach(i -> _examine(() -> _check_spikes(pops[i], layouts[i]), refusals, pops[i]), sources)

    # what the components have in common, if each of them is accepted
    if _all_accepted(refusals)
        _examine(() -> _check_shared_objects(pops, layouts, conns, conn_layouts, stims, time), refusals, :shared_objects)
        _examine(() -> _check_turnover_rules(conns, conn_layouts), refusals, :turnover_rules)
    end
    boards = _all_accepted(refusals) ? _examine(() -> _value_boards(pops, layouts, conns, index), refusals, :rates) : nothing
    _all_accepted(refusals) || return nothing

    in_order = Bool[_in_order(slices[i]) for i in sources]
    return (; pops, conns, stims, stim_slots = _positions_of_stimuli(S), slices, layouts = Vector{PartitionLayout}(layouts),
            conn_layouts = Vector{PartitionLayout}(conn_layouts), monitors = Vector{Vector{MonitoredVariable}}(monitors),
            conn_monitors = Vector{Vector{MonitoredVariable}}(conn_monitors), stim_monitors = Vector{Vector{MonitoredVariable}}(stim_monitors), index, sources,
            in_order, boards, dt, exchange, D = period, streams, time)
end

# A population type of a user may have no constructor that builds a part of it, which `partition` finds when it builds the partitions.
function _check_construction(p, layout)
    _is_library_type(p) && return nothing
    stream = copy(Random.default_rng())
    try
        _slice_population(p, 1:1, layout)
    finally
        copy!(Random.default_rng(), stream)
    end
    return nothing
end

_monitors_of_connection(c, layout, index, pops, slices, conns) =
    _is_monitored(c) ? _connection_monitors(c, layout, _connection_owners(c, index, pops, slices, conns)) : MonitoredVariable[]
_monitors_of_stimulus(s, index, pops, slices) = _is_monitored(s) ? _stimulus_monitors(s, _stimulus_owners(s, index, pops, slices)) : MonitoredVariable[]

# Position, among the stimuli that are not empty, of every stimulus of the model; 0 for an empty one.
_positions_of_stimuli(S) = (n = 0; Int[s isa EmptyStimulus ? 0 : (n += 1) for s in S])

# The partitioned model of a plan (`_plan_partition`). The components of the model are only read. With several processes this is process 1, which sends the others what
# the partitions have in common, and then their partitions (`_receive_model`).
function _split_model(plan, transport::PartitionTransport = OneProcess())
    (; pops, conns, stims, slices, index, sources, dt, exchange, D, streams, time) = plan
    nparts = length(first(slices))
    group = ProcessGroup(transport, nparts, length(sources), D)
    common = (; nparts, exchange, streams, D, dt, plan.stim_slots, slices, sources, plan.in_order, plan.monitors, monitor_settings = map(_monitor_settings, pops),
              plan.conn_monitors, conn_monitor_settings = map(_monitor_settings, conns), plan.stim_monitors,
              stim_monitor_settings = map(_monitor_settings, stims), plan.layouts, plan.conn_layouts, time)

    # the constructors draw identifiers from the stream of the caller: it is saved first and restored at the end
    rng = copy(Random.default_rng())
    shift = exchange === :block ? D : 0
    parts, turnovers = try
        _or_abort(transport) do
            _broadcast_object(transport, common)
            cores = _worker_cores(group, _building_workers(group.own), :auto)
            network = (; plan..., delays = Dict(c.id => _delay_for_slices(c, dt, shift) for c in conns if _is_transmitting(c)),
                       updates = Dict(c.id => (W = copy(c.W), columns = _balanced_columns(c.colptr, nparts)) for c in conns if c isa RateSynapse))
            build(p) = _build_partition(network, p, dt, time, rng, streams)
            built = _build_on_workers(group.own, cores) do p
                part = build(p)
                p == 1 && _check_wiring(network, part)           # the same for all partitions
                part
            end
            _send_partitions(build, group)
            (built, _whole_turnovers(conns, slices, index, sources, first(built), dt))
        end
    finally
        copy!(Random.default_rng(), rng)
    end
    return _partitioned_model(common, group, parts, turnovers, pops, conns, stims)
end

# `common`: what is the same in all processes; `pops`, `conns`, `stims`: the components of the model, or their stand-ins (`processes.jl`).
function _partitioned_model(common, group::ProcessGroup, parts, turnovers, pops, conns, stims)
    (; nparts, exchange, streams, D, dt, stim_slots, slices, sources, in_order, layouts, conn_layouts, time) = common
    outboxes = [[Outbox(r, D) for r in slices[i]] for i in sources]
    return PartitionedModel(nparts, exchange, streams, D, dt, parts, pops, conns, stims, stim_slots, slices, sources, outboxes, in_order, turnovers,
                            common.monitors, common.monitor_settings, common.conn_monitors, common.conn_monitor_settings, common.stim_monitors,
                            common.stim_monitor_settings, layouts, conn_layouts, time, 0, Bool[], :ready, time.nruns, false, false, group)
end

# `build(p)` for the `partitions`, in their order. Every partition is built on the core on which a run with one worker per partition computes it: the system puts a
# page of memory next to the core that first writes it, and the memory of another socket is slower. Inside a worker of another run, which cannot wait for the
# threads, the calling thread builds all of them.
function _build_on_workers(build, partitions, cores::Vector{Int})
    n, workers = length(partitions), _building_workers(partitions)
    workers > 1 && !_IN_WORKER[] || return map(build, partitions)

    built = Vector{Any}(undef, n)
    assignment = _assign_partitions(n, workers)
    _throw_first_failure() do
        _on_threads(workers) do w
            affinity = _pin_worker!(w, cores)
            try
                for k in assignment[w]
                    built[k] = build(partitions[k])
                end
            finally
                _unpin_worker!(affinity)
            end
        end
    end
    return identity.(built)
end
_building_workers(partitions) = min(length(partitions), Threads.nthreads())

_is_monitored(x) = !isempty(get(x.records, :data, ()))

function partition(model::NamedTuple, nparts::Integer; dt, assignment = nothing, kwargs...)
    pop, syn, stim = _args_model((), model)
    return partition(pop, syn, stim, nparts; dt, time = model.time, assignment = _by_position(assignment, keys(model.pop)), kwargs...)
end

# Model with one partition: the original objects, run by the serial loop.
function _unsplit_model(P, C, S, dt::FT, exchange::Symbol, streams::Symbol, time) where {FT}
    _check_serial_threading()
    pops, conns, stims = AbstractPopulation[P...], AbstractConnection[C...], AbstractStimulus[S...]
    whole = Partition{FT}(1, pops, conns, stims, Identity[], time, copy(Random.default_rng()))
    return PartitionedModel(1, exchange, streams, 1, dt, [whole], pops, conns, stims, collect(eachindex(stims)),
                            Vector{NeuronList}[[1:Int(p.N)] for p in pops], Int[], Vector{Outbox}[], Bool[], WholeTurnover[],
                            Vector{MonitoredVariable}[], Dict{Symbol,Vector{Int}}[], Vector{MonitoredVariable}[], Dict{Symbol,Vector{Int}}[],
                            Vector{MonitoredVariable}[], Dict{Symbol,Vector{Int}}[], PartitionLayout[], PartitionLayout[], time, 0, Bool[], :ready, time.nruns, false, false,
                            ProcessGroup(OneProcess(), 1))
end

# Partition `p` of `network` (see `partition`: the parts of the model, the slices and what the partitions are cut from).
function _build_partition(network, p::Int, dt::FT, time, rng, streams::Symbol) where {FT}
    (; pops, stims, slices, layouts, monitors, conn_monitors, stim_monitors, index, sources, in_order, boards, conns) = network

    P = AbstractPopulation[_slice_population(pop, slices[i][p], layouts[i]) for (i, pop) in enumerate(pops)]
    logs = [_mirror_monitors!(P[i], pop, monitors[i], p, slices[i][p]) for (i, pop) in enumerate(pops)]
    firelogs = Pair{Int,FireLog}[i => log for (i, log) in enumerate(logs) if log !== nothing]
    proxies = Identity[_proxy(pops[i]) for i in sources]
    C = _build_connections(network, p, P, proxies)
    foreach((q, c, variables) -> _mirror_variables!(q, c, variables, p), C, conns, conn_monitors)

    S, noise = AbstractStimulus[], Pair{Int,Random.Xoshiro}[]
    for (k, (s, param)) in enumerate(zip(stims, _copy_parameters(stims)))
        stream = Random.default_rng()                    # task-local: the common stream during a step
        if streams === :independent && partition_layout(s).draws isa PrivateDraws
            stream = copy(rng)                           # its own state is set below
            push!(noise, k => stream)
        end
        i = index[s.targets[:post]]
        push!(S, _slice_stimulus(s, param, pops[i], P[i], slices[i][p], stream))
    end
    _seed_private_streams!(noise, rng, p)
    foreach((q, s, variables) -> _mirror_variables!(q, s, variables, p), S, stims, stim_monitors)
    random = _random_updates(pops, layouts, [lists[p] for lists in slices], rng, streams)

    clock = Time{FT}()
    update_time!(clock, time)                            # with the base of the time grid
    unchecked_draws = findall(_draws_unknown, layouts)
    merged_sources = [Int(pops[i].N) for (i, ordered) in zip(sources, in_order) if !ordered]
    merging = MergeBuffer(maximum(merged_sources; init = 0), length(slices[1]))
    writers = Pair{Int,ValueWriter}[board.source => ValueWriter(board, slices[board.source][p], getfield(P[board.source], _board_field(board))) for board in boards]
    readers = _value_readers(conns, C, Dict(board.source => board for board in boards), index)
    part = Partition{FT}(p, P, C, S, proxies, clock, copy(rng); noise, random, firelogs, unchecked_draws, merging, writers, readers)
    _seed_private_streams!(part.population_noise, rng, p, _population_seed)
    return part
end

# Connections of partition `p`, in the order of the model. The synapses are built first: the metaplasticity objects refer to them.
function _build_connections(network, p::Int, P, proxies)
    (; conns, conn_layouts, slices, index, sources, delays, boards, updates) = network
    proxy_of = Dict(i => proxy for (i, proxy) in zip(sources, proxies))

    board_of = Dict(board.source => board for board in boards)

    sliced = Dict{String,AbstractConnection}()
    for (c, layout) in zip(conns, conn_layouts)
        _is_transmitting(c) || continue
        pre, post = index[c.targets[:pre]], index[c.targets[:post]]
        if c isa RateSynapse
            (; W, columns) = updates[c.id]
            sliced[c.id] = _slice_rate_synapse(c, layout, board_of[pre], P[post], slices[post][p], W, columns[p])
        else
            source = c isa SpikeReader ? proxy_of[pre] : board_of[pre]
            sliced[c.id] = _slice_synapse(c, layout, source, P[post], slices[post][p], delays[c.id])
        end
    end
    return AbstractConnection[_build_connection(c, layout, sliced, network, p, P) for (c, layout) in zip(conns, conn_layouts)]
end

_build_connection(c::Union{SpikeReader,RateReader}, layout, sliced, network, p, P) = sliced[c.id]
_build_connection(::EmptySynapse, layout, sliced, network, p, P) = EmptySynapse()
function _build_connection(c, layout, sliced, network, p, P)
    post = network.index[c.targets[:post]]
    return _slice_metaplasticity(c, layout, [sliced[id] for id in c.targets[:synapses]], P[post], network.slices[post][p])
end
