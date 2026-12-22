#=
Types of the partitioned model and its construction from a model (`partition`).

Inputs    the populations, connections and stimuli of a model, the number of partitions, the time step and the options of `partition`.
Outputs   `Partition`, `PartitionedModel`.
=#

"""
    Partition

Model of one partition: the slices of the populations `P`, the synapses that end on them `C`, their stimuli `S`, one proxy per source
population, a private clock and a private copy `rng` of the random stream of the model. `noise` are the streams of the stimuli with private
noise (position in `S` => stream) with `streams = :independent`; it is empty with `:replay`.
"""
mutable struct Partition{FT<:AbstractFloat}
    id::Int
    P::Vector{AbstractPopulation}
    C::Vector{AbstractConnection}
    S::Vector{AbstractStimulus}
    proxies::Vector{Identity}
    time::Time{FT}
    rng::Random.Xoshiro          # copy of the random stream of the model; equal in all partitions after every step
    noise::Vector{Pair{Int,Random.Xoshiro}}
end

"""
    PartitionedModel

Result of [`partition`](@ref). `parts` are the partitions, `pops`, `conns` and `stims` the original objects (`stims` without the empty
stimuli), `slices[i][p]` the neurons of population `i` in partition `p`. `sources` are the indices of the populations that send spikes and
`outboxes[k][p]` the spikes of the `k`-th source emitted by partition `p`. `turnovers` are the structural rules, which act on whole
synapses. `D` is the exchange period in steps, `nblocks` the number of
periods completed, `time` the clock of the original model, `streams` the kind of random streams.
"""
mutable struct PartitionedModel{FT<:AbstractFloat}
    const nparts::Int
    const exchange::Symbol
    const streams::Symbol
    const D::Int
    const dt::FT
    const parts::Vector{Partition{FT}}
    const pops::Vector{AbstractPopulation}
    const conns::Vector{AbstractConnection}
    const stims::Vector{AbstractStimulus}
    const slices::Vector{Vector{UnitRange{Int}}}
    const sources::Vector{Int}
    const outboxes::Vector{Vector{Outbox}}
    const turnovers::Vector{WholeTurnover}
    const time::Time{FT}
    nblocks::Int
end

# ---- checks ---------------------------------------------------------------------------------------------------------------------

function _check_partition_request(C, S)
    neurons_per_thread() > 0 && throw(ArgumentError(
        "partition: neurons_per_thread = $(neurons_per_thread()) > 0; the partitions replace the threaded loops, call " *
        "`set_neurons_per_thread!(0)` first"))
    foreach(_check_connection, C)
    foreach(_check_stimulus, S)
    return nothing
end

# Every synapse and stimulus must act on populations of the model.
function _check_targets(P, C, S)
    ids = Set(p.id for p in P)
    check(kind, c, end_) = c.targets[end_] in ids || throw(ArgumentError(
        "partition: the $(end_)synaptic population of the $kind $(_owner_name(c)) is not in the model"))
    for c in C
        _is_transmitting(c) && (check("connection", c, :pre); check("connection", c, :post))
    end
    for s in S
        s isa EmptyStimulus || check("stimulus", s, :post)
    end
    return nothing
end

# Exchange period in steps: 1 in `:in_step` mode; in `:block` mode at most the smallest delay, which must not be zero.
function _exchange_period(C, exchange::Symbol, D, dt)
    if exchange === :in_step
        D === :auto || D == 1 || throw(ArgumentError("partition: exchange = :in_step exchanges at every step, D must be :auto or 1"))
        return 1
    elseif exchange === :block
        any(c -> c isa Turnover, C) && throw(ArgumentError(
            "partition: RandomTurnover moves synapses between partitions and needs them at the same step: not supported with " *
            "exchange = :block, use :in_step"))
        undelayed = [c.name for c in C if _is_transmitting(c) && min_delay_steps((c,), dt) == 0]
        isempty(undelayed) || throw(ArgumentError(
            "partition: synapse(s) $undelayed have zero delay: in :block mode a spike cannot reach another partition in the step it is " *
            "emitted; use exchange = :in_step"))
        smallest = min_delay_steps(C, dt)
        smallest == typemax(Int) && (smallest = 1)       # no synapse: nothing to exchange
        period = D === :auto ? smallest : Int(D)
        1 <= period <= smallest || throw(ArgumentError(
            "partition: exchange period D = $period must be between 1 and the smallest delay ($smallest steps)"))
        return period
    end
    throw(ArgumentError("partition: exchange must be :in_step or :block, got $(repr(exchange))"))
end

# ---- construction ---------------------------------------------------------------------------------------------------------------

"""
    partition(model::NamedTuple, nparts; dt, exchange = :in_step, D = :auto, streams = :replay, align = 16) -> PartitionedModel
    partition(P, C, S, nparts; dt, time = Time(), kwargs...)

Split a network into `nparts` partitions, to be run on as many threads with `sim!(pm, duration)` or `train!(pm, duration)`.

The populations, connections and stimuli are copied into the partitions: the original objects are not modified by a run, except their
records and their clock, and changing them after the call does not reach the partitions. [`gather!`](@ref) writes the state back.

# Arguments
- `dt`: time step of the runs (ms).
- `exchange = :in_step`: the partitions exchange their spikes inside every step, between the integration and the connections; any delay
  is allowed. `:block`: they exchange them every `D` steps, for networks in which every synapse has a delay; a plasticity rule sees the
  presynaptic spikes `D` steps late. The duration of every run must be a multiple of `D` steps (`ArgumentError` otherwise).
- `D = :auto`: exchange period (steps) of `:block`, at most the smallest delay (the default).
- `streams = :replay`: the random input equals that of the serial run. `:independent`: private noise is drawn by each partition for its own
  neurons only, which is cheaper, but its values differ from the serial run (see "Random numbers").
- `align = 16`: the interior bounds of the slices are multiples of `align` neurons (halved for small populations).
- `time`: clock of the model.

# Agreement with the serial run
With `streams = :replay`, in `:in_step` mode, and in `:block` mode without plasticity, the results equal those of `sim!` / `train!` on
the original model bit for bit, if every slice starts on a multiple of 16 neurons and has at least 32 neurons. With shorter slices, for
which a warning is given, some models differ by rounding errors.

# Random numbers
The stream of the model starts from the stream of the calling task at the call of `partition`, so `Random.seed!` before the call sets it.
Neither `partition` nor the runs change the stream of the caller; `gather!` sets it to the stream with which the model goes on. Two
models partitioned one after the other therefore receive the same random numbers, unless the caller seeds or draws in between.

Draws are of two kinds. Private noise belongs to one neuron: `PoissonStimulus`, `CurrentNoise`. All others are common to the neurons:
the spikes of a `PoissonLayer`, a rate function of `PoissonVariable` that draws, `RandomTurnover`.

- `streams = :replay`: every partition holds a copy of the stream and makes all the draws of the serial simulation, using those of its own
  neurons. The results do not depend on `nparts` and equal the serial run. Every partition pays for the noise of the whole network. Use it
  to check a partitioned model against the serial one.
- `streams = :independent`: every partition draws the private noise of its own neurons only, from one stream per partition and stimulus,
  derived from the stream of the model; the cost of the noise is divided among the partitions. Common draws stay on the common stream and
  are the same in all partitions. The same seed and the same `nparts` give the same results, whatever the number of workers and of chunks.
  Another `nparts` gives other spikes with the same statistics. If the model has private noise, the spikes of its layers and its turnover
  events also differ from the serial run, since the common stream does not contain the private draws; if it has none, the results equal the
  serial run as with `:replay`.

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
pm = partition(model, 4; dt = 0.125ms)
sim!(pm, 1s)                      # needs `julia -t 4`, or `workers = 1`
```
"""
function partition(P::AbstractVector, C::AbstractVector, S::AbstractVector, nparts::Integer;
                   dt, exchange::Symbol = :in_step, D = :auto, streams::Symbol = :replay, align::Integer = 16,
                   time = Time{_model_float(P)}())
    dt = float_type(typeof(time))(dt)
    _check_partition_request(C, S)
    _check_targets(P, C, S)
    _check_streams(streams)
    D = _exchange_period(C, exchange, D, dt)

    pops = AbstractPopulation[p for p in P]
    conns = AbstractConnection[c for c in C]
    stims = AbstractStimulus[s for s in S if !(s isa EmptyStimulus)]
    slices = [_slices(Int(p.N), nparts, align) for p in pops]
    _warn_inexact_slices(pops, slices)

    # source populations: those with an outgoing synapse
    index = Dict(p.id => i for (i, p) in enumerate(pops))
    sources = sort!(unique!(Int[index[c.targets[:pre]] for c in conns if _is_transmitting(c)]))
    outboxes = [[Outbox(length(r), D, first(r) - 1) for r in slices[i]] for i in sources]

    # the constructors draw identifiers from the stream of the caller: it is saved first and restored at the end
    rng = copy(Random.default_rng())
    shift = exchange === :block ? D : 0
    parts, turnovers = try
        network = (; pops, conns, stims, slices, index, sources, state = _network_state(pops, conns, time),
                   delays = Dict(c.id => _delay_for_slices(c, dt, shift) for c in conns if _is_transmitting(c)))
        built = [_build_partition(network, p, dt, time, rng, streams) for p in 1:nparts]
        (built, _whole_turnovers(conns, slices, index, dt))
    finally
        copy!(Random.default_rng(), rng)
    end
    return PartitionedModel(Int(nparts), exchange, streams, D, dt, parts, pops, conns, stims, slices, sources, outboxes, turnovers, time, 0)
end

function partition(model::NamedTuple, nparts::Integer; dt, kwargs...)
    pop, syn, stim = _args_model((), model)
    return partition(pop, syn, stim, nparts; dt, time = model.time, kwargs...)
end

# Partition `p` of `network` (see `partition`: the parts of the model, the slices and what the partitions are cut from).
function _build_partition(network, p::Int, dt::FT, time, rng, streams::Symbol) where {FT}
    (; pops, stims, slices, index, sources, state) = network

    P = AbstractPopulation[_slice_population(pop, slices[i][p]) for (i, pop) in enumerate(pops)]
    foreach(_mirror_monitors!, pops, P)
    proxies = Identity[_proxy(pops[i]) for i in sources]
    C = _build_connections(network, p, P, proxies)

    S, noise = AbstractStimulus[], Pair{Int,Random.Xoshiro}[]
    for (k, (s, param)) in enumerate(zip(stims, _copy_parameters(stims, state)))
        stream = Random.default_rng()                    # task-local: the common stream during a step
        if streams === :independent && _stimulus_draws(s, s.param) isa PrivateDraws
            stream = copy(rng)                           # its own state is set below
            push!(noise, k => stream)
        end
        i = index[s.targets[:post]]
        push!(S, _slice_stimulus(s, param, pops[i], P[i], slices[i][p], stream))
    end
    _seed_private_streams!(noise, rng, p)

    clock = Time{FT}(; t = copy(time.t), tt = copy(time.tt), dt)
    return Partition{FT}(p, P, C, S, proxies, clock, copy(rng), noise)
end

# Connections of partition `p`, in the order of the model. The synapses are built first: the metaplasticity objects refer to them.
function _build_connections(network, p::Int, P, proxies)
    (; conns, slices, index, sources, delays) = network
    proxy_of = Dict(i => proxy for (i, proxy) in zip(sources, proxies))

    sliced = Dict{String,SpikingSynapse}()
    for c in conns
        _is_transmitting(c) || continue
        pre, post = index[c.targets[:pre]], index[c.targets[:post]]
        sliced[c.id] = _slice_synapse(c, proxy_of[pre], P[post], slices[post][p], delays[c.id])
    end
    return AbstractConnection[_build_connection(c, sliced, network, p, P) for c in conns]
end

_build_connection(c::SpikingSynapse, sliced, network, p, P) = sliced[c.id]
_build_connection(::EmptySynapse, sliced, network, p, P) = EmptySynapse()
function _build_connection(c, sliced, network, p, P)
    ids = c.targets[:synapses]
    all(id -> haskey(sliced, id), ids) || throw(ArgumentError("partition: $(nameof(typeof(c))) acts on a synapse that is not in the model"))
    post = network.index[c.targets[:post]]
    return _slice_metaplasticity(c, [sliced[id] for id in ids], P[post], network.slices[post][p])
end
