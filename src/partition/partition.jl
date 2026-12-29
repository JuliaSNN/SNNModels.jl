#=
Partitioned simulation of one network on several cores.

Purpose   `partition(model, nparts; dt)` splits a network into `nparts` smaller models that run at the same time and exchange their
          spikes and rates. Partition p owns some neurons of every population, a contiguous slice or any ascending list, and all the synapses that end
          on them, so every postsynaptic variable and every weight has one writer.
Inputs    the populations, connections and stimuli of a model (`compose`), and the time step.
Outputs   a `PartitionedModel`, run with `sim!` / `train!`. Records are merged into the original populations; `gather!` writes the
          final state back into the original model. With one partition the serial loop runs on the original model.

Every presynaptic population is represented in a partition by a proxy (`Identity` with a fed spike list of the full size): a synapse
`proxy -> local slice` is an ordinary `SpikingSynapse`, and the integrate, forward and plasticity functions run unchanged on the slices.

Connections that read rates get those of the whole population in the same way, one value per neuron and step (`value_exchange.jl`).

What is cut and how is declared per type (`partition_layout`, folder `layout/`): the role of every field, what the component sends to the other
partitions and whose random numbers it draws. The slices, `gather!` and the records read this description.

A function that changes the model before every step (`perturbation!`) is called by every partition with its own pieces, if it is declared to act neuron by
neuron (`LocalPerturbation`, folder `perturbation/`).

Two exchange modes (keyword `exchange`):
- `:in_step` (default). Serial order of a step: (A) stimuli, integration and spike detection of all populations; (B) all connections.
  The partitions run A, meet at one barrier, and run B with the spikes of this same step. Any delay is allowed, zero included.
- `:block`. The partitions meet every `D` steps, `D` <= smallest delay. The spikes of step t are read at step t + D, by synapses whose
  delay is shortened by `D`, so they arrive on time. The plasticity rules act when a spike arrives, so they need it no earlier.

The partitions can be spread over several processes (keyword `transport`, `transport.jl`): threads exchange inside a process, MPI between them.

Random numbers: every partition holds a copy of the stream of the model. By default (keyword `streams = :replay`) it consumes all the
draws of the serial step in the serial order, so the copies stay equal and the results do not depend on the number of partitions. With
`streams = :independent` the noise that is private to a neuron is drawn by its partition only, from another stream (`streams.jl`). The same holds
for the populations that draw random numbers (`random_populations.jl`).
=#

include("threads.jl")               # threads of the workers, and what an interrupt does
include("barrier.jl")               # spin barrier between the workers, pinning
include("neurons.jl")               # neurons of the partitions: contiguous slices and scattered lists
include("merging.jl")               # spikes and per-synapse arrays of the partitions in the order of the whole
include("exchange.jl")              # outboxes of the partitions and proxies of the source populations
include("layout/roles.jl")          # roles of a field, `PartitionLayout`, `partition_layout`
include("layout/inference.jl")      # roles of the fields that are not declared
include("layout/refusals.jl")       # text of the refusal of a field that is not declared
include("layout/dispatcher.jl")     # part of a field in a partition, and the whole field from its parts
include("layout/populations.jl")    # layouts of the populations of the library and of their parameters
include("layout/synapse_models.jl") # ... of the synaptic models
include("layout/connections.jl")    # ... of the connections and of the plasticity rules
include("layout/stimuli.jl")        # ... of the stimuli
include("layout/guards.jl")         # checks during a run of what was inferred
include("checks/refusals.jl")       # the refusals of the checks, thrown or collected
include("checks/identifiers.jl")    # two components with one identifier
include("checks/slices.jl")         # a slice that is not a part of the original
include("slicing.jl")               # slices of the populations
include("slicing_connections.jl")   # slices of the synapses and of the post-side metaplasticity
include("slicing_receptors.jl")     # slices of the multi-receptor synapses
include("value_exchange.jl")        # rates of whole populations, exchanged at every step
include("slicing_rates.jl")         # slices of the connections of rate units
include("streams.jl")               # private streams of the partitions
include("slicing_stimuli.jl")       # slices of the stimuli
include("private_stimuli.jl")       # stimuli with private noise per neuron
include("balanced_stimulus.jl")     # stimuli with fluctuating rates, per neuron or common
include("turnover.jl")              # structural turnover of the whole synapse
include("fire_log.jl")              # spikes of a slice for the `:fire` record
include("monitors.jl")              # which partition records what
include("component_monitors.jl")    # ... for connections and stimuli
include("random_populations.jl")    # populations that draw random numbers: replicas and private streams
include("checks/shared_objects.jl") # objects that two components have in common
include("checks/targets.jl")        # vectors of the populations that the connections and stimuli read and write
include("transport.jl")             # partitions in several processes
include("model.jl")                 # `Partition`, `PartitionedModel`
include("processes.jl")             # the model in process 1, its partitions in all
include("progress.jl")              # bar of a run, shown by one worker
include("clock.jl")                 # clock of the partitions, and a reset of the clock of the model
include("correspondence.jl")        # whether the partitions still belong to the state of the model
include("records.jl")               # records of a run: rows of the original buffers, logs of the spikes, `merge_records!`
include("build.jl")                 # `partition`: checks and construction
include("perturbation/declaration.jl")         # `LocalPerturbation`
include("perturbation/fingerprint.jl")         # whether a call has changed something
include("perturbation/call.jl")                # calls of a `perturbation!` by the partitions
include("checks/local_perturbation.jl")        # a function that is not local
include("runner.jl")                # `run_partitioned!`, `sim!`, `train!`
include("gather_parameters.jl")     # ... of what only a `perturbation!` changes
include("gather.jl")                # state of the partitions written back: `merged_weights`, `gather!`
include("arrival_state.jl")         # synapses with one delay per pair and a rule, with an exchange period
include("gather_block.jl")          # spikes in flight of an exchange period, put in the delay buffers of the synapses
include("advice/machine.jl")        # threads, cores, SLURM job and MPI processes of the program
include("advice/timings.jl")        # duration of a model with several numbers of threads, measured or predicted
include("advice/advice.jl")         # `advise`: which threads, processes and exchange mode for a model
include("advice/report.jl")         # ... and its text
include("parallel.jl")              # keyword `parallel` of `sim!` and `train!`
include("perturbation/conditions.jl")          # `perturbation_tests`: several perturbations, one after the other or at the same time

export advise, ModelAdvice, gather!, merged_weights, mpi_transport, partition_layout, PartitionedModel, PartitionLayout, run_partitioned!, merge_records!, min_delay_steps
# Not exported: packages that are used together with this one export the same name (`MLJ.partition`). Call `SNNModels.partition`.
public partition
