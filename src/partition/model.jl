#=
Types of the partitioned model. They are built by `partition` (`build.jl`).

Inputs    the slices of the components of a model.
Outputs   `Partition`, `PartitionedModel`.
=#

"""
    Partition

Model of one partition: the slices of the populations `P`, the synapses that end on them `C`, their stimuli `S`, one proxy per source population, a
private clock and a private copy `rng` of the random stream of the model. `noise` are the streams of the stimuli with private noise (position in `S`
=> stream) with `streams = :independent`, `population_noise` those of the populations (position in `P` => stream); they are empty with `:replay`.
`random` tells how the numbers of every population are drawn (`_random_updates`), and is empty if none draws any. `firelogs` are the logs of the
recorded spikes (position in `P` => log). `unchecked_draws` are the positions in `P` of the populations that are taken to draw no random number
without a declaration: the stream is compared before (`stream`) and after their update. `merging` are the work arrays of the merge of the spikes.
`writers` are the values that the other partitions read (position in `P` => `ValueWriter`), `readers` the connections that read those of whole
populations (`value_exchange.jl`), `learning` those whose weights are updated by columns
(`LocalRateSynapse`). `params` are the parameters of `P`, read once per run (`_read_parameters!`). `flagged` tells for every proxy whether its flags are written in
this run, or only the list of its spikes (`_choose_flags!`). The only partition of a model that is not split holds the original
objects and has no proxies nor logs.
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
    population_noise::Vector{Pair{Int,Random.Xoshiro}}
    random::Vector{RandomUpdate}
    firelogs::Vector{Pair{Int,FireLog}}
    unchecked_draws::Vector{Int}
    stream::Random.Xoshiro
    merging::MergeBuffer
    writers::Vector{Pair{Int,ValueWriter}}
    readers::Vector{ValueReader}
    learning::Vector{LocalRateSynapse}
    params::Vector{Any}
    flagged::Vector{Bool}
end
function Partition{FT}(id, P, C, S, proxies, time, rng; noise = [], random = RandomUpdate[], firelogs = [], unchecked_draws = Int[],
                       merging = MergeBuffer(0, 0), writers = [], readers = ValueReader[]) where {FT}
    population_noise = Pair{Int,Random.Xoshiro}[i => stream for (i, stream) in enumerate(random) if stream isa Random.Xoshiro]
    return Partition{FT}(id, P, C, S, proxies, time, rng, noise, population_noise, random, firelogs, unchecked_draws, copy(rng), merging,
                         writers, readers, LocalRateSynapse[c for c in C if c isa LocalRateSynapse], Any[getfield(p, :param) for p in P],
                         fill(true, length(proxies)))
end

# At the start of a run: the flags of a proxy are written if a connection reads them, and for a `perturbation!`, which may read those of any connection.
function _choose_flags!(part::Partition, perturbed::Bool)
    for (k, proxy) in enumerate(part.proxies)
        needed = perturbed || any(c -> _holds_flags(c, proxy.fire) && _reads_flags(c), part.C)
        needed == part.flagged[k] && continue
        _write_flags!(proxy, needed)
        part.flagged[k] = needed
    end
    return nothing
end
_holds_flags(c, fire) = hasfield(typeof(c), :fireJ) && getfield(c, :fireJ) === fire
# the traces of a turnover rule, which reads the flags of both populations
_holds_flags(c::Turnover, fire) = c.synapse.fireJ === fire || c.synapse.fireI === fire

# An immutable parameter stored inside a population would be copied to the heap each time it is read from a population of unknown type.
function _read_parameters!(part::Partition)
    for (i, p) in enumerate(part.P)
        part.params[i] = getfield(p, :param)
    end
    for update in part.random
        update isa Replica && (update.param = getfield(update.population, :param))
    end
    return nothing
end

"""
    PartitionedModel

Result of [`partition`](@ref). `parts` are the partitions, `pops`, `conns` and `stims` the original objects (`stims` without the empty stimuli),
`stim_slots` the position in `stims` of every stimulus of the model (0 for an empty one),
`slices[i][p]` the neurons of population `i` in partition `p` (an ascending list: a range, or `ScatteredNeurons`). `sources` are the indices of the
populations that send spikes, `outboxes[k][p]` the spikes of the `k`-th source emitted by partition `p`, and `in_order[k]` tells whether its
partitions follow one another in the population, so that their spikes need no merge. `turnovers` are the structural rules, which act on whole
synapses. `monitors[i]` are the recorded variables of population `i`, `monitor_settings[i]` the monitors from which they come; `conn_monitors[k]` and
`stim_monitors[k]` (and their settings) are those of the `k`-th connection and stimulus. `layouts` and
`conn_layouts` are the completed layouts of the populations and of the connections (`partition_layout`), empty if the model is not split. `D` is the
exchange period in steps, `nblocks` the number of periods completed, `emission_rules` whether the short-term rule of each connection followed
the emitted spikes in the last run (`_follows_emissions`; empty before the first one),
`time` the clock of the original model, `streams` the kind of random streams.
`status`: `:ready`, `:running`, or `:failed` if a run was stopped by an error or an interrupt. `nruns`: the number of runs of the model (`time.nruns`) that the
partitions have seen (`correspondence.jl`), `has_run` whether they have made a step. `is_perturbed`: a `perturbation!` has run, which may have changed
the parameters too. `processes`: the processes that share the partitions; `parts` holds those of this one only, `parts[k]` being
partition `processes.own[k]`, while `slices`, `outboxes` and the rows of the monitors are those of all partitions. Only process 1 holds the original objects; in
the others `pops`, `conns` and `stims` are those of their first partition (`processes.jl`).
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
    const stim_slots::Vector{Int}
    const slices::Vector{Vector{NeuronList}}
    const sources::Vector{Int}
    const outboxes::Vector{Vector{Outbox}}
    const in_order::Vector{Bool}
    const turnovers::Vector{WholeTurnover}
    const monitors::Vector{Vector{MonitoredVariable}}
    const monitor_settings::Vector{Dict{Symbol,Vector{Int}}}
    const conn_monitors::Vector{Vector{MonitoredVariable}}
    const conn_monitor_settings::Vector{Dict{Symbol,Vector{Int}}}
    const stim_monitors::Vector{Vector{MonitoredVariable}}
    const stim_monitor_settings::Vector{Dict{Symbol,Vector{Int}}}
    const layouts::Vector{PartitionLayout}
    const conn_layouts::Vector{PartitionLayout}
    const time::Time{FT}
    nblocks::Int
    emission_rules::Vector{Bool}
    status::Symbol
    nruns::Int
    has_run::Bool
    is_perturbed::Bool
    const processes::ProcessGroup
end

_nprocesses(pm::PartitionedModel) = _nprocesses(pm.processes)

"""
    _from_all_partitions(f, pm) -> Vector

`f(part)` for all partitions, in their order. With several processes it is a collective call: all of them must make it. Process 1 gets copies of what the others hold,
the others get `nothing`.
"""
function _from_all_partitions(f, pm::PartitionedModel)
    own = [f(part) for part in pm.parts]
    _nprocesses(pm) == 1 && return own
    processes = _gather_objects(pm.processes.transport, own)
    return processes === nothing ? nothing : [x for objects in processes for x in objects]
end

# In process 1 the same model with all partitions in this process: copies of those of the others; `nothing` in the others. Collective.
function _in_one_process(pm::PartitionedModel{FT}) where {FT}
    held = _from_all_partitions(identity, pm)
    held === nothing && return nothing
    parts = Vector{Partition{FT}}(held)
    group = ProcessGroup(OneProcess(), pm.nparts)
    return PartitionedModel((f === :parts ? parts : f === :processes ? group : getfield(pm, f) for f in fieldnames(PartitionedModel))...)
end
