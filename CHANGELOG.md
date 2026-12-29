# SNNModels changelog

## 2.8.0 - 2026-12-29

One network can now run on several threads, and on several nodes with MPI, with the results of the serial run: `sim!(model, duration; parallel = 8)`, `SNNModels.partition`,
and `advise(model)`, which says how many threads and which options suit a model. **SNNModels now needs Julia 1.13.4 or later** (a fault of Julia 1.13.0 to 1.13.3 can corrupt the memory of a program); 2.7.3 is the last version for Julia 1.12. **The results of plastic models with delays change**: the plasticity rules follow the
arrival of the presynaptic spike at the synapse. Models without delays, and runs of `sim!` with delays, are as before, except for the entries marked below.

### Added: partitions (one network on several threads and MPI processes)

- **Partitioned simulation** (`partition`, `run_partitioned!`, `merge_records!`, `merged_weights`, `gather!`, `min_delay_steps`; `src/partition/`): a network is split into partitions that own a slice of every population and the synapses that end on it, and run on one thread each. `sim!(pm, duration)` and `train!(pm, duration)` run them. With the default exchange inside every step (`:in_step`) the results equal the serial run bit for bit if every slice starts on a multiple of 16 neurons (the default `align = 16`) and has at least 32 neurons; `:block` exchanges the spikes once per smallest delay. Random input (`PoissonStimulus`, `PoissonStimulusLayer`, `CurrentNoise`) and `RandomTurnover` make the draws of the serial run, so the results do not depend on the number of partitions. `gather!` writes the state back, and the model can be continued serially. The delays are rounded to steps with the step in the precision of each synapse, as the serial loop does, also in a model with a population of another precision (`Float64` clock): the delays of the partitions, those of a rewired synapse and the period of `:block` agree with the serial run. Unsupported components raise an `ArgumentError` that names them. `neurons_per_thread` is unchanged. Records are written by the partitions into the buffers of the original populations and the spikes are merged once per run, at a cost that does not depend on the samples of earlier runs. `partition(model, 1; dt)` runs the serial loop on the original model. The name `partition` is public but not exported, because `MLJ` exports a `partition` too: call `SNNModels.partition`.
- **Construction of the partitions on the cores that run them**: `partition` builds the partitions in parallel, each on the core of its worker, so that its memory is on the socket of that core. Results unchanged.
- **Partitions in several processes** (`partition(...; transport = mpi_transport())`, `src/partition/transport.jl`, `src/partition/processes.jl`, extension `ext/SNNModelsMPIExt.jl` loaded with `using MPI`): every MPI process runs the same program and runs a contiguous range of the partitions on its threads; the spikes are exchanged once per period with `exchange = :block`. Only process 1 builds and holds the model, the others give `nothing` to `partition` and receive their partitions. With `streams = :replay` the results are those of the serial run bit for bit, for any number of processes. Process 1 has the records after a run, the weights of `merged_weights`, and the whole model after `gather!`. An error in one process ends all of them. Refused with an `ArgumentError`: connections of rate units, turnover, `perturbation!`, `pbar`, a model in another process than the first, different options in one process, fewer partitions than processes. Tests: `test/partition/processes/` (skipped if `MPI` is not in the environment).
- **Random streams of a partitioned run**: `partition(...; streams = :replay)` (default) makes the draws of the serial run in every partition, for exact comparison with it. `streams = :independent` draws the noise that is private to a neuron (`PoissonStimulus`, `CurrentNoise`) in its partition only, from one stream per partition and stimulus derived from the stream of the model: the cost of the noise is divided among the partitions. Draws common to the neurons (`PoissonLayer`, `RandomTurnover`, a random rate of `PoissonVariable`) stay the same in all partitions. The results are then reproducible for a seed and a number of partitions, and have the statistics of the serial run but not its spikes. Test: `test/partition/independent_streams.jl`.
- **Declared layout of a component** (`partition_layout`, `PartitionLayout`; `src/partition/layout/`): one description per type says what every field holds (one entry per neuron, per presynaptic neuron, per synapse, a common value, ...), what the component sends to the other partitions and whose random numbers it draws. The slices of a partition, `gather!` and the records read it; all supported types of the library are declared. Populations, synaptic models and plasticity rules of a user are accepted by `partition`: the layout of a plain population is inferred by building it with other numbers of neurons, and a field that can be read in two ways, e.g. a parameter array with as many entries as neurons, raises an `ArgumentError` that names the type and the field to declare. During a run, a value inferred to be common that differs between the partitions, and random numbers that are not declared, are errors that name the population. `partition` does not guess where it can tell: it also refuses, naming the component and the field, an array, dictionary, set or tuple whose size follows the number of neurons without one row per neuron, a rule parameter with one value per synapse that is not declared, and a constructor that changes the fields of a slice again. The cases that cannot be detected are listed in the docstring of `partition_layout`. A parameter of a user that holds the state of a random population is followed in every partition. Tests: `test/partition/layout.jl`, `test/partition/checks/slices.jl`.
- **Checks of the wiring of a partitioned model** (`src/partition/checks/`), at construction only: two populations or synapses with one `id`, an array or mutable struct that two components hold in common and that a run may change, and a synapse, stimulus or rule whose target was replaced after the construction are `ArgumentError`s that name both components; the partitions gave wrong results without a message. Parameters and synaptic models of the library may be shared. Tests: `test/partition/checks/`.
- **The clock of a partitioned model** (`src/partition/clock.jl`) is the exact clock of 2.6.3: a partitioned run equals the serial one at any start time and for any `dt`, and the periodic rules and the samples keep their steps beyond 2^24 steps. `reset_time!` between two runs, on the model or on its clock, resets the partitions too, with the results of a serial simulation that is reset at the same point: stored spike times and records are shifted, spike lists start again. Any other time written by hand between two runs is an `ArgumentError` at the start of the next one, which says what to do (`gather!`, set the clock, `partition` again). A clock that is off the grid of its step (a start at 0.03 ms at dt = 0.1 ms) keeps the base of its grid, as in the serial loop, across runs, `gather!`, a new partition and a change of `dt`: recorded times and the stored spike times (`last_pre`, `last_post`) equal those of the serial run to the last bit. Test: `test/partition/clock.jl`.
- **Partitions of scattered neurons**: `partition(...; assignment)` gives the partition of every neuron, one vector per population (or a `NamedTuple` by the names of the populations of a model made by `compose`), for example to keep neighbouring neurons together. The neurons keep their numbers in the connections, the records, `merged_weights` and `gather!`. If the partitions of a population do not follow one another in ascending order, its spikes are merged by neuron at every step, without allocation, so that the additions into a neuron keep the order of the serial run. The results equal the serial run bit for bit; for `SingleExpSynapse`, `CurrentSynapse` and `vSTDPParameter`, whose loops are rounded according to the place of a neuron, this holds for at least 32 neurons per partition in multiples of 16 (see the docstring; a warning is given otherwise, and the measured differences are a few units in the last place). Without an `assignment` the slices are contiguous as before. Tests: `test/partition/scattered.jl`, `test/partition/neurons.jl`.
- **Random populations, relays and rate units in partitions**: `PoissonPopulation` (one rate or a rate per neuron), `InhomogeneousPoisson`, `VariablePoisson`, `Identity`, `Rate`, `SigmoidRate` and `WilsonCowan` can be partitioned. With `streams = :replay` every partition updates a copy of the whole random population on the common stream, at its place in the serial order of the draws, and keeps the state of its own neurons: the results equal the serial run bit for bit, also when the update changes between drawing per spike and per neuron, for a model that has already run, and after `gather!`. With `:independent` the spikes that are private to a neuron are drawn by its partition only, from one stream per partition and population; the streams of the stimuli are unchanged. `VariablePoisson`, whose neurons follow one random rate, stays common in both modes. A population of a user declares its draws in `partition_layout` and gets the same treatment, if it receives no input in the modes that need the copy (`ArgumentError` otherwise). `HetRec` is refused with the reason. Tests: `test/partition/random_populations.jl`, `independent_populations.jl`, `relay.jl`, and `every_population.jl`, which fails for an exported population type without a case.
- **Connections of rate units in partitions**: `SpikeRateSynapse` (spikes to rates), `RateSynapse` with its weight update, and `RateSpikeSynapse` (rates to spikes), with the results of the serial run bit for bit. The partitions exchange the rates that a connection reads in every step, `SNNModels.SendsValues(field)` in the layout of the population; a model without such connections does nothing for it. The update of `RateSynapse` sums over all the postsynaptic neurons: the partitions divide the presynaptic neurons, with one more meeting per step of `train!`. Not supported with `exchange = :block`, since rates have no delay. A connection whose target is the vector that a population sends (`SendsValues`) is an `ArgumentError` naming both; a population whose `integrate!` puts another vector in the sent field is an error at the end of the run, which says to update it in place. Tests: `test/partition/sent_values.jl`. The FORCE connections are refused: every step sums over all their neurons. A population of a user that defines only the form of `synaptic_target` without a name is an `ArgumentError` that says which method to define. Test: `test/partition/rate_connections.jl`.
- **Multi-receptor synapses in partitions**: a `SpikingSynapse` with a receptor and a delay per synapse is split as any other, with the results of the serial run bit for bit, also with spikes in flight and with `exchange = :block`. Test: `test/partition/multi_receptor.jl`.
- **`ActivityDependentTurnover` in partitions**: the activity of all synapses is compared once, on the whole synapse, and the result does not depend on the number of partitions: that of the serial run, bit for bit. Test: `test/partition/activity_turnover.jl`.
- **`BalancedStimulus` in partitions**: with `streams = :replay` every partition makes the draws of the serial run, whose results are equal bit for bit. With `:independent` it draws the input of its own neurons from its private stream; with `same_input = true` the one rate that all neurons follow stays common to the partitions. The targets may be vectors or row views of the receptor matrix (`:r1 ... :rn` of `AlphaCurrentSynapse`, `DoubleAlphaCurrentSynapse`), with `ge` and `gi` of different kinds or the same receptor; so may the target of `RateSpikeSynapse`. A connection whose `g` was replaced after the construction by an array of another type than its target is an `ArgumentError`: the input would not reach the population. Tests: `test/partition/balanced_stimulus.jl`, `rate_connections.jl`, `checks/targets.jl`.
- **Monitors in partitions**: subsets of the neurons (ascending, unsorted or repeated, for `:fire` and for the variables), values common to all neurons, and samples that are not stored as `Float32` columns (integers, `Float64`, some rows of a matrix) give the records of the serial run. Monitors that cannot be split are refused with the reason. Test: `test/partition/monitors.jl`.
- `partition` accepts monitors of matrices whose last dimension is the neurons (e.g. `:ports` of `DoubleAlphaCurrentSynapse`), and a partitioned run of `GLIF` and `ExtendedIF` allocates nothing per step.
- **`pbar = true` in partitions** (`sim!(pm, ...)`, `train!(pm, ...)`): the bar of the serial run, with the same running firing rates and time. The first worker shows it, the others count the spikes of their slices; without the bar a step pays one test. Not supported with `exchange = :block`, where the spikes of single steps are not at one place. The serial bar and the partitioned one use the same functions (`_pbar_update!`, `_pbar_postfix!`); the serial output is unchanged. Test: `test/partition/progress.jl`.
- **Monitors of connections and stimuli in partitions**: `monitor!` on a connection (weights `:W`, efficacies `:ρ`, delays, the vectors `:g`, `:v_post`, `:fireI`, `:fireJ`, the variables of its plasticity rules `:LTPVars` and `:STPVars`, its `param`) and on the state of a normalisation, an `AggregateScaling` or a stimulus (the vectors that it writes `:g`, `:I`, `:ge`, `:gi`, and the weights and next spike of the layers) is recorded as in the serial run: same samples, sample times and order of the rows, also for a subset of the synapses. The weights of a rate connection that learns are recorded after the update of the step. A population monitor of `:N` of a struct field (the number of neurons) is recorded as the whole population. Still refused, with the reason: structure fields (`I`, `J`, `colptr`, `index`), `:fire` of a connection or stimulus, the state of a turnover rule, per-synapse variables of a synapse that a turnover rule moves, and the work arrays of populations. Test: `test/partition/component_monitors.jl`.
- **`gather!` with `exchange = :block`**: the spikes of the last exchange period, which only the partitions hold, are put into the delay buffer (or the ring of spike lists, or the queues of a multi-receptor synapse) of the original synapses, so that the model continues serially with the results of an all-serial run. A model with spikes in flight can be partitioned again only with `exchange = :in_step`. With plasticity the weights of those spikes are the current ones. Tests: `test/partition/gather_block.jl`, `test/partition/gather_block_receptors.jl`.
- **`perturbation!` in partitions**: `sim!(pm, ...; perturbation!)` and `train!` call the function before every step, as the serial loop does (same `t`, `dt`, `start_time`). With one partition any function is accepted. With several, each partition calls it with its own neurons: it must be declared local with the new wrapper **`LocalPerturbation(f)`**, and `exchange` must be `:in_step`; other requests are an `ArgumentError` that says so. The results equal the serial run bit for bit, for changes of the state, the weights, the traces, the stimuli and the parameters, also of random populations and of rate connections that learn; `gather!` writes the changed parameters and weights of the stimuli back.
  A wrong declaration is caught by a comparison on copies of the model at the first call and at the first call that changes something (means over the neurons, lists of neuron numbers, the size of the population), a draw of a random number at every call, and a change of the original model through a captured or global variable. The docstring lists what is not caught. An exception in a worker is now thrown as itself, not as a `CompositeException`. Tests: `test/partition/perturbation.jl`, `test/partition/local_perturbation.jl`.
- **`parallel` keyword of `sim!` and `train!`** (every serial form, and `perturbation_test`): `sim!(model, 10s; parallel = 4)` partitions the model, runs it on four threads and gathers it; the model, its clock and records, the random stream and the value returned are those of the serial run. `exchange`, `streams` and `D` are passed to `partition`; `pbar`, `flush_subnormals` and a `LocalPerturbation` are honoured. `parallel = :off` is the default and unchanged; `:auto` and an advice are described below. If the partitions do not support something in the model (a component, a monitor, a `perturbation!` that is not declared local), one warning names all of it and the run is serial: this is decided by the checks of `partition` and by the construction of the partitions, before anything is changed or drawn. Wrong options and errors during the run are errors. `run_partitioned!` has the keyword `flush_subnormals`. Test: `test/partition/parallel.jl`.
- **`advise(model)`**: how to run a model, as a printed report and as a `ModelAdvice`. It runs copies of the model serially, with 2, 4, 8, ... partitions and with `neurons_per_thread`, for as many threads as Julia has, predicts the duration for more threads, and compares the threads of Julia, the cores of the process, the SLURM job and the MPI processes with what the model can use: too few threads, more than needed, more than cores; a second node; the reasons why a model cannot be partitioned or cannot use `:block`. With `transport = mpi_transport()` in all processes it measures a run of all of them. For a model with private noise it also compares the two kinds of random streams, since `streams = :replay` (the default, with the results of the serial run) repeats the noise of the whole network in every partition. Plastic network of 20 000 neurons with 1000 inputs each and a `PoissonStimulus` per population, on a node of 40 cores: 3.3 s per simulated second serially, 1.9 s at best with `:replay`, 0.19 s with `:independent`. `src/partition/advice/`, test: `test/partition/advice.jl`.
- **`parallel = :auto` and `parallel = advice`** of `sim!` and `train!` follow the advice, with the results of the serial run (an advice made for `streams = :independent` uses these streams). `:auto` runs serially if Julia has one thread or if the run is expected to take less than 10 s; otherwise it measures once per model and set of options and keeps the choice for the next calls. The default of the keyword `exchange` is `:auto`: `:in_step` for a number of partitions, as before, and `:block` where the model and the run allow it for `parallel = :auto` or an advice.
- **`perturbation_tests(model, simtime, conditions; parallel, distribute, add_records)`**: several perturbations of one model, given by name with a `trigger!` and a `perturbation!`, each on a copy of the model. The threads divide the network of one condition after the other (`distribute = :network`) or run several conditions at the same time (`:conditions`); the perturbed models, or their records in the archive of the model, are the same bit for bit in every case and for every number of threads. Every condition has a random stream of its own, made from that of the caller. An error is a `ConditionError` that names the condition. Test: `test/partition/perturbation_conditions.jl`.
- **`exchange = :block` with plasticity** gives the results of the serial run bit for bit, for all rules of the library, with a common delay or one per pair: a rule acts at the arrival of a spike, which is never earlier than the exchange. Refused with the reason: monitors of what a partition knows late or has changed (`:fireJ`, the variables of `:param`, and, for a short-term rule with one delay per pair, `u`, `x`, `_ρ`, `last_spike`); for such a synapse also `sim!` after `train!` or the reverse, and a change of `set_STP!` on the partitions, between two runs. Test: `test/partition/arrival_plasticity.jl`.
- **A model and its partitions know whether they belong together** (`src/partition/correspondence.jl`): the clock counts the runs of a model (new fields `nruns` and `is_in_partitions` of `Time`). Until `gather!` has brought the state back, `sim!`, `train!`, `partition`, `modelcopy`, `perturbation_test` and `save_model` of the original model are `ArgumentError`s that ask for it. Partitions of a model that has run without them, serially or in other partitions, are out of date: a run and `gather!` are `ArgumentError`s, also after `reset_time!`. After `gather!` the model is saved as a serial one; a loaded model can be partitioned and continued (the file holds no random stream, as for a serial run). `gather!` also merges the spikes of runs with `merge = false`. After a run that failed the partitions are refused, and the original model keeps the state from before the run. Tests: `test/partition/correspondence.jl`, `test/partition/save_load.jl`.
- **Threads of the partitioned runs** (`src/partition/threads.jl`): runs of several models may be started from several tasks and from threaded loops; each takes the threads that it needs or waits for them. Ctrl-C stops all workers at their next exchange, also with `julia -t n`, where the calling task is not on a thread of the workers, and the exception returns when the last one has ended. The workers let other tasks run about every 0.1 s, so that a run in a task of its own can be stopped with `schedule(task, InterruptException(); error = true)`. New option `pin = :auto` of `run_partitioned!`, `sim!` and `train!`: the workers are pinned to one core each only if they are at least half as many as the cores that the process may use, so that two processes with few workers do not share the first cores. More workers than cores give a warning. Test: `test/partition/threads.jl`.
- `partition` refuses a `BalancedStimulus` whose `N` is smaller than its population (an `ArgumentError` that names it): the serial run drives only the first `N` neurons, which the partitions did not reproduce (`BoundsError` with `streams = :replay`, all neurons driven with `streams = :independent`). Not changed: `SynapseNormalization`, `AggregateScaling` and `MetaPlasticity` (turnover) cannot be built on a `RateSynapse` even in a serial model (`AssertionError` / `FieldError` in their constructors).

### Changed: plasticity at the arrival of the spike, and delays (changes results)

- **RESULTS CHANGE / breaking: plasticity follows the arrival of the presynaptic spike at the synapse.** The transmission delay (`delay_dist`) delayed only the input: the plasticity rules used the presynaptic spike at its emission. The delay is now axonal for all of them, long-term (STDP, triplet, iSTDP, voltage-based) and short-term (Markram): with a delay `d` a synapse does what the undelayed rule does with the presynaptic spike train shifted by `d`, the postsynaptic spike counts at once, and the weight that is delivered is that of the arrival. Example: delay 5 ms, presynaptic spike at 20 ms, postsynaptic spike at 23 ms; the pair potentiated, now it depresses, since the spike arrives at 25 ms. There is no option for the old behaviour. Tests: `test/arrival/`.
  - *Who is affected*: every `train!` of a `SpikingSynapse` with a delay and a long-term rule. With a short-term rule and one common delay the input stays the same, but `ρ`, `u`, `x` change at the arrival; with one delay per pair a second spike no longer replaces the efficacy of a spike in flight.
  - *Also affected, with one delay per pair*: a synapse with `SynapseNormalization`, `AggregateScaling` or turnover (the weight of the arrival is delivered, not that of the emission), and the last bits of its input. With a common delay and a rule, the last bits of the input.
  - *Rewiring* (`update_sparse_matrix!`, turnover): spikes in flight arrive at the new targets if the synapse has a rule, a common delay, or weights that something else changes; at the old targets otherwise.
  - *Not affected*: models without delays (bit-identical), and `sim!` with delays when the weights and the structure do not change.
  - *Presynaptic traces with one delay per pair* (`tpre`, `r1`, `r2`, `tr_x`, `tr_y`, `x`) have one entry per synapse, in the order of `W`: what this synapse sees. Their monitors have as many rows. Memory: 4 bytes per synapse and trace (`Float32`), 8 for `vSTDPParameter`.
  - *Short-term rule with one delay per pair*: `u` and `x` advance when a spike is emitted, and the spike carries its efficacy. One emitted in `sim!` is delivered with the efficacy that the synapse has at the arrival. Long-term rules follow the mode of the arrival.
- **Rules of a user on a synapse with a delay** are an `ArgumentError` until they declare `SNNModels.sees_arrivals(::MyRule) = true`: their kernels must read `SNNModels.arriving_spikes(c)` or `arriving_flags(c)` instead of `c.fireJ`. They need one common delay. Without delay they work as before, except rules that call the internal passes (`_stdp_passes!`, `_add_passes!`, ...): the update functions now get the synapse as fourth argument, `f(w, i, j, s)`.
- **A change of `dt` with spikes in flight**: they are dropped if the new step changes the number of steps of any delay, also that of a synapse just removed, and arrive after the same number of steps otherwise. Before, with one delay per pair, they were kept whenever the longest delay had the same number of steps.
- **The longest delay of a `SpikingSynapse` is 65535 time steps** (6.5 s at `dt` = 0.1 ms, 655 ms at 0.01 ms): the delays in steps take 2 bytes per synapse instead of 4. A longer one is an `ArgumentError` that names the delay, `dt` and the limit, and leaves the synapse as it was. Results unchanged. Files of earlier versions are converted. Multi-receptor synapses keep 4 bytes.
- Files of earlier versions with spikes in flight of a plastic delayed synapse: these spikes are delivered as stored, but the rules do not see them; loading says so.
- `vSTDPDenseParameter`: the filters `u` and `v` of the postsynaptic potential, with and without `delay_uv`, no longer use `@turbo` or `@fastmath`. These rounded the vectorised part of the loop and its remainder differently, so the last bit of a neuron depended on its position and on the size of the population. RESULTS CHANGE: at most one unit in the last place of `u` and `v` per step; it can propagate to weights and spikes. Test: `test/partition/vstdp_dense_slices.jl`.
- `synaptic_turnover!` calls the sampling weight `p_new(post, pre)` only for the presynaptic neurons that have a synapse to rewire, in the course of the draws. RESULTS CHANGE for a `p_new` that draws random numbers or keeps a state between its calls; a `p_new` that always returns the same value for the same pair of neurons gives the same result as before.

### Fixed: plasticity and rewiring

- **`vSTDPParameter`: memory error after a rewiring, also without delays.** After `update_sparse_matrix!` with more synapses, reading the weights (`plasticity_value(syn, :W)`, a monitor, `sync_traces!`) or rewiring again before the next step read and wrote past the end of the snapshot vector: a `BoundsError` with bounds checks, no message without them. The vectors now follow the rewiring. Test: `test/arrival/vstdp.jl`.
- **Rewiring a synapse with delays lost or misplaced spikes in flight**: with one delay per pair when the longest delay changed or all remaining delays were equal, and with a common delay when all synapses were removed; a synapse added to a common delay could get a rounded one. The delays now stay one common value or one per pair, whatever the rewiring. A synapse created with one delay per pair gets the mean delay, 0 if none is left.
- An event of `RandomTurnover` or `ActivityDependentTurnover` that moves no synapse brings the deferred weights of `vSTDPParameter` up to date, as an event that moves some. RESULTS CHANGE, also without delays: the last bits of the weights after such an event.
- `AggregateScaling` on a synapse with one delay per pair announces to the synapse that its weights change also if the object was not made by its constructor, e.g. read from a file, as `SynapseNormalization` does. Test: `test/syn/aggregate_scaling_bounds.jl`.
- `plasticity!(c::AggregateScaling, param)` takes `Wmin` from `param` for the whole rescaling; it added the `Wmin` of `c.param` to the weights. `train!` passes `c.param`: its results are unchanged. Test: `test/syn/normalization_csc.jl`.

### Fixed: runs, records and progress bar

- `sim!` and `train!` with `neurons_per_thread` no longer wait for ever in a task that is bound to a thread, e.g. inside `Threads.@threads :static`: they run without threaded loops there, with the same results. Test: `test/sim/concurrent_runs.jl`.
- The files of `SNNsave` have format 4: SNNModels 2.7.3 and earlier say that a file is newer instead of continuing a model with spikes in flight with other results. Files of all earlier formats are read as before.
- `sim!` and `train!` for 0 steps (`duration` of 0 or negative) change nothing. With another `dt` than in the last run they deleted the samples of the dense records. Test: `test/partition/correspondence.jl`.

### Improved

- **Large networks run faster, with the same results.** The delivery of the spikes asks the memory for the synapses of the next spikes of the list before it reaches them (`src/utils/prefetch.jl`), in the serial loop, with `neurons_per_thread` and in partitions. A partition writes the flags `fire` of the spikes of the other partitions only if a rule, a monitor or a `perturbation!` reads them, and otherwise only the list of the spikes. Static network of 500 000 AdEx neurons with 100 inputs each on 16 threads, ms per simulated second: `:block` 5593 to 3817, `:in_step` 5766 to 3984, `neurons_per_thread` 7761 to 7038. Networks of about 10 000 neurons change by 3 % or less.
- **No allocation per step** in networks with delayed synapses that are plastic or have one delay per synapse: 48 bytes per synapse and step before, in `sim!` and `train!`. The call of the delay kernel had more signatures than the compiler resolves in advance. The same for plasticity rules with one common delay on Julia 1.13. Results unchanged.
- The dense recorder allocates nothing per sample for the variables of a population, also for a subset of the neurons and for the variables of a struct field (`:synvars`; about 270 bytes per sample before). Variables that are not stored as `Float32` columns (e.g. `:tabs`) still allocate at every sample. Records unchanged; `AdditiveNorm` and `AggregateScaling` reuse their buffers. Results unchanged.
- **`synaptic_turnover!`** (`RandomTurnover`, `ActivityDependentTurnover`) no longer builds a set of candidate targets per presynaptic neuron, nor the whole sparse matrix again: the memory of an event is proportional to the neurons and to the synapses that move. Same draws, same synapses, tested against the direct implementation (`test/syn/turnover_reference.jl`).

### Added: delays and rewiring

- **`shuffle_targets!(c::SpikingSynapse; rng)`**: permutes the postsynaptic targets of a synapse at random. Every synapse keeps its presynaptic neuron, weight, efficacy, delay and receptor, the in-degrees do not change, and no repeated pair or autapse is made if there was none.
  `shuffle!(c.I)` left `rowptr` and `index` with the old targets, so that a plasticity rule changed the weights of other synapses. Works with every delay, plasticity rule and multi-receptor synapse, also with spikes in flight, of which none is lost. A connection too dense to be shuffled is an `ArgumentError` and stays as it was. Tests: `test/syn/shuffle_targets.jl`, `test/partition/shuffle_targets.jl`.

## 2.7.3 - 2026-12-28

No change of the package code.

### Tests

- Julia 1.13: `test/pop/multicompartment_update_loop.jl` compares `Tripod` and `BallAndStick` with the `@fastmath` reference loops within the bounds used for other targets (4 ulp per stage, 3e-5 relative per step). Julia 1.13 compiles the reference
  loops in another order; on 1.12 the comparison is still bit for bit.

## 2.7.2 - 2026-12-28

### Fixed

- `bin_spiketimes` of an empty list of spike trains returns a matrix without rows (it threw a `BoundsError`).
- `bin_spiketimes` of a `NamedTuple` of populations requires `interval`: its default, `nothing`, always threw.
- `find_interval_indices` throws an `ArgumentError` with the reason when a bound is above all times.

### Documentation

- References of `IF`, `ExtendedIF`, `SigmoidRate`, `STDPConfavreux2025` and `Confavreux2025Synapse`; integration of the stimuli; spike threshold of the dendritic models.
  README: the kernel of `STDPMexicanHat` does not have a zero integral.

## 2.7.1 - 2026-12-25

### Fixed: analysis (changes results)

- **`is_attractor_state` depended on where the bumps lie on the ring.** Two opposite bumps of the same height could be returned as a single bump (51 neurons, bumps at 1 and 26: width 6.5 instead of `false_value`), and a bump centred on the first or last neuron was an error.
  The maxima are now counted on the closed ring: the answer is the same for every position.
  - *Who is affected*: results of `is_attractor_state` in every release. A profile with one bump away from the ends gives the same width as before.
- **`is_attractor_state` of a silent population, or of one with the same rate for all neurons, was an error.** It returns `(false_value, kde)`.

### Tests

- New or stricter tests: values of the units, `CV`, `merge_spiketimes`, `rolling_mean`, the kernels and targets of `analysis/targets.jl`, `STTC` without an interval, `remove_element` of a stimulus, several connections between two populations in `graph`, `FLSparseSynapse` against the dense equations, the excitatory and inhibitory charge of every synapse model, the delay line of `delay_uv` when it gets shorter, the serial step of `BallAndStick`, spike records of the old layout when the clock is set back.

## 2.7.0 - 2026-12-25

### Fixed: neurons and synapse models (changes results)

- **Single-exponential synapses lost part of their charge.** `SingleExpSynapse` and `CurrentSynapse` let a new input decay by one Euler step before it was used: the time integral of the conductance (current) after an input ``w`` was `w (τ - dt)` instead of `w τ`.
  The input now enters as the exact mean of its exponential over the step, and the decay is exact: the integral is `w τ` at any `dt`, also for `dt >= τ`, where the old update gave nothing or a negative conductance.
  - *By how much* (at `dt = 0.125` ms, new / old charge): `SingleExpSynapse` defaults 1.02 for excitation (`τe` = 6 ms) and **1.33 for inhibition** (`τi` = 0.5 ms); `CurrentSynapse` defaults 1.02 and 1.07 (`τi` = 2 ms); at `dt = 0.1` ms 1.02, 1.25 and 1.05.
  - *Who is affected*: every population with one of these two synapse models, in every release; `HetRec` uses `CurrentSynapse`.
  - *Recorded variables*: `ge` and `gi` show the mean of the step: a unit input appears as `τ/dt (1 - e^{-dt/τ})` (0.99 for 6 ms, 0.88 for 0.5 ms at 0.125 ms).
- **`IZ` and `ExtendedIF` lost the same part of the charge**: their conductances decayed before the membrane used them. They now decay after. New / old charge at `dt = 0.125` ms: `IZ` 1.026 (excitation, 5 ms) and 1.013 (inhibition, 10 ms), `ExtendedIF` 1.021 and 1.006.
  The other models (`DoubleExpSynapse`, `DoubleExpCurrentSynapse`, `Confavreux2025Synapse`, the alpha synapses, `HH`, `MorrisLecar`) have the exact charge and are unchanged. The receptors (`ReceptorSynapse`, `MultiReceptorSynapse`) are unchanged: their conductance is exact on the grid, and its sum over the steps is within `dt²/12 (1/τr - 1/τd)` of the integral.
- **`ReceptorSynapse` with a receptor list other than the four defaults.** The default index lists were `[1, 2]` and `[3, 4]` whatever the receptors: with fewer than four, the step wrote outside its arrays (memory corruption), and `[AMPA, GABA]` had its GABA receptor opened by glutamate; with other orders or more receptors some were driven by the wrong input or not at all.
  The lists now follow the `target` of the receptors. *Unchanged*: lists given explicitly, and four receptors in the order AMPA, NMDA, GABAa, GABAb.
- **A connection to a receptor group called `:he`, `:ge`, `:hi` or `:gi` of a `MultiReceptorSynapse` went to `:glu` or `:gaba`** when the synapse had both. The exact name is taken first; an alias that fits several groups is an error.
- **`ΔT = 0` in `AdEx`, `Tripod`, `BallAndStick` and `Multipod`** gave `NaN` at the first threshold crossing. It is now the integrate-and-fire limit: no exponential current below the threshold, and a spike as soon as the potential exceeds it. A negative `ΔT` removes the exponential term in the dendritic models too, as in `AdEx`.
- **Small `ΔT` in `Tripod`, `BallAndStick` and `Multipod`** (0.2 mV; in general a threshold more than about 106 `ΔT` below 0 mV) gave a `NaN` potential after some spikes, because the exponential overflowed in the first Heun stage. Its argument is limited to 64. All other results are bit-identical.
- **`GLIF`: refractory period of a half number of steps in `Float32`.** The default `t_ref = 3.75` ms at `dt = 0.1` ms was 37 steps in `Float32` and 38 in `Float64`; it is 38 in both (the interspike intervals are 0.1 ms longer). All populations now convert the refractory period with the same rule, `refractory_steps`; the other populations are unchanged.
- **The result of a neuron depended on the size of the population and on its place in it** (in the last bit), with `CurrentSynapse` in every population and `SingleExpSynapse` in `GLIF`, from 16 neurons on. Cause: `@fastmath` in the synapse loop, removed. Cost per step, single thread: within 5 % for 1000 neurons and more, 10 to 20 ns more per step for small populations (8 % for 100 neurons of `IF`).
- `convert_precision` of a receptor that is not one of the predefined ones computes `gsyn`, `α` and `1/τ` in the new precision instead of copying their rounded values (relative change below 1e-6).

### Fixed: plasticity (changes results)

- **`AggregateScaling`: the target sum `WT` grew without limit above `Wmax`, and fell without limit below the reachable sums** (changes results). Above `Wmax` the factor `1 - WT/Wmax` is negative and reversed the rule: a neuron
  above its target rate received more input. From `Wmax` on there is now no growth, and the decrease has the factor 1. `WT` stays at or above `n Wmin`, the smallest sum that the rescaling gives.
  - *Who is affected*: neurons whose input sum starts, or is set, at `Wmax` or above, and neurons that fire above their target rate until `WT` reaches `n Wmin`. Between `n Wmin` and `Wmax` the results are bit-identical.
  - *How to recognise the error*: a neuron with an input sum above `Wmax` and a rate above its target received more and more input (from 500 to 1706 in 5 s with the defaults); after a period above the target
    rate the input of a silent neuron did not grow for a long time (38 s after 5 s at ten times the target rate).
- **`SynapseNormalization` and `AggregateScaling` with negative weights** (changes results). The sums are now sums of absolute values and no weight changes its sign. `MultiplicativeNorm` left neurons with a negative sum
  unnormalized, and with mixed signs the factor could be negative or very large (weights 4 and -3.9 became -40 and 39). `AdditiveNorm` stops a weight at 0; a weight smaller than the offset became negative before.
  Results are bit-identical for non-negative weights, except `AdditiveNorm` where a weight would cross 0.
- **`set_LTP!(syn, false)` stopped the time of the rule** (changes results). After `set_LTP!(syn, true)` a spike before the pause was paired with one after it as if the pause had not taken place. The traces now decay during the
  time that `train!` runs with the rule off, the spikes of that time leave no trace, and the filters of the potential (vSTDP, `iSTDPPotential`) go on following it. The same for `u` and `x` of `MarkramSTPParameterTimestep` with `set_STP!`.
  `sim!` does not change the state of a rule, as before. No cost while a rule is on.
- **`vSTDPParameter` switched off with `set_LTP!` in `train!`** (changes results): spikes were transmitted without the potentiation since the last presynaptic spike. The current weight is transmitted. The same for `sim!` after `train!`,
  which now brings the weights up to date once, at the start of the run.
- **Delays given as a whole number of steps arrived one step late** (changes results) for 26 % of the delays above 2054 steps at `dt` = 0.02, 0.01 and 0.005 ms (from 41.08, 20.54 and 10.27 ms). The tolerance of the
  rounding now follows the precision of `Float32` at that number of steps. Same for multi-receptor synapses. Below 420 steps nothing changes.
- **Increments in flight were lost when `update_sparse_matrix!` removed the synapse with the longest delay** (changes results); they arrive at their step now.

### Fixed: `@update` (changes results)

- **`@update c x += 5` set `x` to 5.** `+=`, `-=`, `*=`, `/=` and `^=` were read as `=` by `@update` and `@update!`, without a message. They now combine the present value with the right-hand side, also in blocks, where a line sees the values of the lines before it.
  Any other form (`÷=`, `.=`, `b[1] = v`, `a => v`) is an `ArgumentError` when the macro is expanded. *Who is affected*: every configuration written with these operators had the bare right-hand side as value.
- **`@update` left the computed fields at their old values.** `@update cfg rec.g0 = 5` or a new `τr`, `τd` of a `Receptor` changed the field shown but not `gsyn`, `α` and `1/τ`, which the model uses: parameter scans over these fields had no effect. The same for `syn` of a `MultiReceptorSynapse` (receptor groups), `ds` of the dendritic parameters (`type`, `geometry`) and `rate` of the turnover rules (`τ`). Computed fields are now computed again; a value given explicitly (e.g. `gsyn = 3`) is kept, except that a new `g0` always sets `gsyn` (see `rebuild_parameter`).
- **`@update` of a `Float64` parameter object returned a `Float32` one**; it keeps the precision now, and so does `make_heterogeneous`, which always gave `Vector{Float32}`.

### Fixed: runs, threads and delays (changes results)

- **Runs at the same time in several tasks changed each other's `neurons_per_thread`.** The keyword of `sim!` and `train!` was written into a setting of the session: with threading and more than one run, spikes of a step could be delivered in part or twice, and the setting could stay on after the runs
  (1 to 3 of 400 runs with other spikes when all used the same value). Each run now has its own settings, read at its start, which other runs, `set_neurons_per_thread!` outside the run and `set_optimal_neurons_per_thread!` do not change. *Unchanged*: single runs, bit for bit.
  - `set_neurons_per_thread!` called by the `perturbation!` function of a run holds until the end of that run.
  - The flush-to-zero mode (`flush_subnormals`) had the same problem: the end of one run switched it off for the others, or left it on in the threads of the session. It is now on only while a step computes; `perturbation!` runs in the mode of the caller.
- **Multi-receptor `SpikingSynapse` with several delays: spikes in flight after a change of `neurons_per_thread`** that kept the number of chunks (e.g. 512 to 640 with 1024 targets) stayed in the queue of their old chunk, and two threads could add to one target. In a test with 300 000 synapses 65 % of the steps differed from the serial run; they are now equal, bit for bit. *Unchanged*: runs with one setting from start to end.
- **A connection whose presynaptic population is not simulated repeated the last spikes of that population at every step**, e.g. after `remove_element` of the population. `sim!` and `train!` now throw an `ArgumentError` that names the connection: add the population or remove the connection. This holds for rate connections too, whose source had a constant rate.
- **A component given twice to a run** (`sim!([E, E])`, `sim!(E; model)` with `E` in the model) was simulated twice per step. It is an `ArgumentError`, as is one object under two names in `compose`.

### Fixed: connectivity, weights and turnover (changes results)

- **`compute_connections` gave fewer connections than asked** (changes results). With `type = :gaussian` the mean probability is `ϵ p`, but probabilities above 1 at the centre of a narrow profile were
  cut in the draw and lost. The cut is now compensated: the top of the profile is flat at probability 1 and the profile is wider, so that the mean is `ϵ p`; a warning gives the fraction of pairs with probability 1.
  - *Who is affected*: calls with `ϵ p` above about `π σx σy / (Lx Ly)`. In a box of 0.936 x 0.464 mm: 0.10 obtained 0.095 and 0.395 obtained 0.19 at σ = 0.1 mm; 0.395 obtained 0.36 and 0.79 obtained 0.52 at σ = 0.2 mm; 0.79
    obtained 0.75 at σ = 0.4 mm.
  - *All `:gaussian` calls*: the probabilities were 1 % too low, (199/200)^2, because the two edges of the periodic box, which are the same place, were both counted in the mean of the profile.
  - *How to recognise it*: `maximum(P) > 1` in the returned `P`. `P` now holds the probabilities used for the draw, also for `:critical_distance` (it was 0).
  - An `ArgumentError` is thrown if `ϵ p` cannot be reached: above 1, or above the fraction of the box where the profile is not 0 (0.18 at σ = 0.05 mm and 0.61 at σ = 0.1 mm in the box above).
  - `:critical_distance`: a short-range or long-range probability above 1 is an `ArgumentError` that gives the largest possible `p` (the excess was lost). For `dc` above half of the shorter side of the box, the area of the short range is that of the disc
    on the periodic box (it was `π dc²`, larger than the real one).
  - An unknown `spatial.type` is an `ArgumentError` (it returned `nothing`). `grid_size` can be given in `Float64`.
- **`:LogNormal` weights with a negative `μ`** (changes results). `μ` is the mean of the logarithm, so a negative one means a median below 1. It was read as a sign: the weights were negative with the median `exp(|μ|)`. They are now positive with the median `exp(μ)`. For negative
  weights use the new keyword `sign = -1` of the connectivity, valid for every distribution. The other distributions keep the sign of `μ`.
- **`ActivityDependentTurnover` moved too many synapses** (changes results). All synapses at or below the `fraction`-quantile of the co-activity moved, with all their ties: 75 % instead of 10 % with half of the neurons silent, 100 % without activity.
  Exactly `round(fraction * n)` of the `n` synapses are now selected, those with the lowest co-activity, ties at random. The count without ties can differ by one from before.
- **Turnover created autapses** (changes results) in recurrent `SpikingSynapse`s, which are built without them. If a presynaptic neuron has fewer free targets than selected synapses, those with the lowest co-activity move (it was the first ones in storage order).
- **Turnover ignored the weight bounds of the long-term rule** (changes results for synapses with `Wmin`, `Wmax`). The new weights are drawn between the bounds.
- **Order of the connections** (changes results): `compose` puts the rules that act on whole synapses (`SynapseNormalization`, `AggregateScaling`, `Turnover`) after all synapses. They were sorted by name with them, so that a rule whose name comes before that of
  its synapse ran before the plasticity of the step.
- **A `delay_dist` with negative values is truncated at 0** (changes results), e.g. `Normal(1.0, 1.0)`. The negative draws were transmitted without delay (16 % of the synapses in this example, mean delay 1.08 ms); the mean delay is now 1.29 ms.
  A warning gives the fraction below 0 and the new mean. Give the distribution truncated, `truncated(Normal(1.0, 1.0); lower = 0)`, to avoid the warning. *Unchanged*: distributions without negative values, bit for bit. A distribution with only negative values is an `ArgumentError`.

### Fixed: stimuli and random numbers (changes results)

- **A current into an `Identity` population was lost** if a spike list or Poisson stimulus was connected to the same population (changes results).
- **Order of the stimuli** (changes results for models with several stimuli of the same name, e.g. the default `"Poisson"`): `compose` sorts them by name and key. Stimuli of the same name came in an order that changed when an unrelated component was added, and with it the
  random numbers of each stimulus at a fixed seed.
- **`compose` without `name` drew the name from the random stream of the simulation** (changes results of models composed without a name after `Random.seed!`), as `save_config` and `data2model` did. Names have their own source of randomness.
- **`sample_spikes` with bins that are not a whole number of `dt`** (changes results): the last fraction of every bin was dropped and the time axis shrank (bins of 1 ms with `dt = 0.3`: 10 % shorter, 10 % fewer spikes). A sub-step that overlaps several bins now has their mean rate. Results for whole ratios are
  unchanged.
- **`infer_spikes` never used the last sub-step of a bin** when the rounding of `dt` was unfavourable (10 ms bins with `dt = 0.1f0`: 99 of 100 sub-steps) (changes results in these cases). For other ratios the sub-steps are counted from the start of the interval.

### Fixed: analysis (changes results)

- **`compute_cross_correlogram`, `compute_covariance_density`: the lag had the opposite sign** of the documented one. It is `t2 - t1`: a second train that fires 10 ms after the first has its peak at +10 ms. *Changes results*: mirror old lags (`lags -> -lags`); autocorrelograms are unchanged.
- **`compute_covariance_density`: wrong chance level.** The expected number of pairs of two independent trains in a lag bin of width `Δ` is `λx λy Δ (T - |lag|)`. The function subtracted `λx λy n_bins Δ`, without the second factor `Δ` of the two counts
  (`λ Δ` each), and did not take into account that fewer bins overlap at long lags. *Changes results*: at `bin_width = 1ms` by the fraction `|lag| / T` of the chance level; at another `bin_width` the subtracted value was wrong by the factor `1 / bin_width` (in ms).
- **`FanoFactor`, `asynchronous_state`: one bin after the data was counted.** The elements of `interval` are now the bin edges, and only complete bins count: `0:100ms:1s` gives 10 bins (it gave 11, the last one empty if the data end at 1 s). *Changes results*: a regular train had the Fano factor 1 with 10 bins,
  it is now 0; for `n` bins the excess was about (mean count) / n. The synchrony index changes in the same way. `bin_spiketimes` still has one bin per element. An interval without a complete bin is an `ArgumentError`.
- **`average_firing_rate(spiketimes)` returned the matrix of the rates** (neurons x time); it returns one mean per neuron, over the bins between the edges, as documented. `is_attractor_state` uses the same mean: the last sample of the interval does not count any more (*changes results* slightly).
- **`firing_rate` was `NaN` for bins longer than 10 `τ`** of the kernel: it is the mean rate in each bin (`alpha_kernel`).
- **`firing_rate(populations)` without `interval`** made one time grid per population and returned the last one. All populations are on one grid, up to the last spike of all. *Changes results* for populations that stopped firing earlier (longer rates).
- **`subpopulations`: stimuli with the same name** (the default name of all Poisson stimuli) overwrote each other; the entry of a name now has the neurons of all of them.
- **`spatial_activity`**: `N = n` gave `n + 1` cells for some `n` (49, 98, ...), and neurons on the upper edge of the grid were in no cell; they belong to the last one. *Changes results* for neurons exactly on that edge.
- **`perturbation_record(obj, :fire, ...)`**: the spikes of the first and of the last perturbed step were taken from the run without perturbation. They come from the perturbed run, and spikes outside the requested `interval` are not returned any more. *Changes results* in these steps.

### Fixed: records (changes results)

- **Wrong time axis after `clear_records!(obj, sym)`** and **after a run with another `dt`**: the new samples kept the start time of the deleted ones. *Changes results*: the time axis (`record`, `interpolated_record`). The warning on a new `dt` says which samples are deleted; records stored as snapshots
  (`Float64` or integer variables) also start again, their samples were not evenly spaced.
- **Spikes of the last step before `reset_time!(model)` were recorded again** at time 0 when the records had been cleared. *Changes results*: the recorded spikes at time 0. The spikes are still delivered. For the same reason, flags `fire` set by hand before the first step are not recorded.

### Fixed: saved models

- **Models of different parameters shared a folder.** The name came from DrWatson's `savename`, which keeps 3 significant digits of a number and leaves out vectors, tuples, dictionaries, ...: `I = 100.01` and `I = 100.04` overwrote each other, and `load_model` and `load_or_run` returned the model of the other parameters.
  `SNNfolder` now gives a different folder to every `info`: the readable name as before if it holds all the values exactly, else with a hash of the values appended (`net-I=100.0-seed=3-1f0c...`). `save_config` and `write_config(...; name)` use the same names.
  - *Who is affected*: every project that saves models with parameters of more than 3 significant digits, or with parameters that are not numbers or strings. Compare `config.jl` in the folder with the parameters you expect.
  - *Existing folders* are found under their old name. Their parameters (in `config.jl`) are compared with the requested ones: a model of other parameters is not returned (warning), and not overwritten: the new one goes to the folder with the hash.
  - Files hold a fingerprint of `info` and `config`. Saving again for the same `info` with another `config` gives a warning.
- **`load_or_run` returned the model the first time and `(model = ..., config = ...)` later.** It always returns the stored entries. *Changes the first call*: use `.model`. It accepts `count` and `suffix`, and throws an `ArgumentError` if the stored model has another `config` than the one given.
- `config.jl` (`write_config`) is valid Julia for nested dictionaries, strings with quotes or `$`, matrices, empty containers and `Float32` numbers (`0.1f0`).
- `data2model` writes the format entry into the file.

### Fixed: models and weights

- `compose` with an argument that is not a component (`compose(; E, dt = 1)`) never returned; it is an `ArgumentError`.
- `connect!` with weight 0 creates the synapse.
- `matrix` works for the connections without row pointers (`RateSynapse`, `SpikeRateSynapse`, `RateSpikeSynapse`, FORCE-type); `connect!` and `update_sparse_matrix!` on them say that their synapses are fixed.
- `print_model` with names in Greek or other non-ASCII letters.
- `BallAndStick` accepts synapse models with different receptors on soma and dendrite, as `Tripod`. A connection onto a dendrite uses the receptor names of the dendrite: `(:glu, :d1)` was refused when the soma had an alpha synapse. Files with a `BallAndStick` of earlier versions load.
- `@update` works for `DoubleAlphaCurrentSynapse`, through the keywords of its constructor, and for heterogeneous parameters.
- `norm_synapse` lost its digits for almost equal time constants (error 1e-7/δ for a relative difference δ in `Float32`); it is accurate below δ = 1 %, and unchanged above.
- `rule = :PowerLaw` with a small `γ` threw an `InexactError`: the degree is limited before it is rounded.
- `Population(::HetRecParameter; ...)` ignored every keyword but `N`, e.g. `name`; it passes them to `HetRec`, and an unknown one is an error.

### Fixed: records and progress bar

- **A record of `:W` (or another per-synapse variable) when the number of synapses changed**: `DimensionMismatch` in the middle of the run, or, with one synapse left, its value copied to all the rows. A record with samples of another size is now an `ArgumentError` at the start of the run that names the variable and
  `clear_records!`; without samples the record takes the new size. Recorded synapse indices that do not exist any more are an `ArgumentError` too.
- `record` of a variable with a single sample gives a message that says how to read it.
- The progress bar (`pbar = true`) shows the firing rates in Hz, averaged over the last 100 steps (over all steps at the start of a run). The number was wrong by a factor that depended on `dt` and on the number of neurons (7.8 Hz for 1000 neurons that fire at 50 Hz, `dt = 0.125` ms), and populations with the same name shared one value.

### Changed: wrong input is an error

- **Errors at construction instead of `NaN` or silently wrong results**: a `Receptor` with `τr = 0`, `τd <= 0`, `τr = τd` or a negative `g0`; receptor index lists with an index outside `syn` or a receptor driven twice; capacitances, conductances and time constants that are not positive and negative refractory periods, in all neuron and synapse parameters
  (`τw = 0` of `IFParameter` and `τabs = 0` keep their meaning: no adaptation, no refractory period); an unknown field name in `make_heterogeneous` (it was ignored); `BallAndStick` with two dendrite lengths (the second was ignored) and `Tripod` with one; a receptor name the target does not have (`IF`, `AdEx`, `GLIF`).
- `NaN` weights are an `ArgumentError` in the constructors, `update_sparse_matrix!`, `connect!` and `update_weights!` (a random draw of `NaN` weights gave an empty connection).
- `neurons` of `PoissonStimulus` and `CurrentStimulus` can be a Boolean mask with one entry per neuron. A mask was read as the indices 0 and 1, and an index outside the population was accepted: the stimulus wrote outside the vectors of the population
  (wrong results or a crash). Both, and a mask of another length, are an `ArgumentError`. A neuron given twice receives two independent trains from `PoissonStimulus`, and is an error for `CurrentStimulus`.
- `indices`, `update_weights!`, `presynaptic` and `postsynaptic` accept masks and check the indices in the same way.
- `CurrentStimulus`: `I_base` and `α` of a `CurrentNoise` must have one entry per neuron. Shorter vectors, such as the empty default of `α`, were read beyond their end.
- `SpikeTimeStimulus` and `update_spikes!`: input neurons outside `1:N`, or lists of different lengths.
- Rates that are negative, infinite or `NaN`, at construction, in `set_variable!` or at the start of a run; a vector of rates longer than the population. A `PoissonVariable` whose function returns `NaN` or `Inf` stops the run (a negative value means no input).
- `RandomTurnover` and `ActivityDependentTurnover` without `rate` or `τ` (they rewired at every step), or with values that are not positive. A turnover rule on a multi-receptor synapse is refused when it is built; it threw after overwriting the synapse. On an empty synapse a rule does nothing
  (`ActivityDependentTurnover` threw).
- `set_optimal_neurons_per_thread!` with a model without populations, and `record` of a population without neurons or of a connection without synapses, say so.

### Fixed: plasticity

- `MarkramSTPParameterEvent` and `MarkramSTPParameterHet` gave `NaN` for `τF = Inf` or `τD = Inf` (no relaxation).
- `vSTDPParameter` read and wrote outside its snapshots when the weights were read, or materialised, after `update_sparse_matrix!` had added synapses and before the next step.
- `vSTDPParameter` with `dt` close to `τx`: the accumulator lost its digits within an epoch (weight change wrong by 67 % at `dt/τx` = 0.96 and `epoch = 25`). The epoch is shortened there; it is unchanged for `epoch = 10` and
  `dt/τx` below 0.9.
- Values that a component cannot use are an `ArgumentError` when it is built: `Wmin > Wmax` and time constants that are not positive in the plasticity rules, target rates that are not positive in `AggregateScalingParameter`
  (weights became `NaN`), a number of target rates other than the number of neurons in `AggregateScaling`, vectors of the wrong length in `MarkramSTPParameterHet`, and negative delays given explicitly. At the first step: `dt > τ` in the rules with
  Euler-integrated traces.

### Added: plasticity

- `set_delays!(syn, delays)` sets the transmission delays of a synapse, one for all or one per synapse, also between runs (the spikes in flight are dropped). A write to `syn.param.delaytime` after the first step has no effect; this is now said in the docstring.

### New warnings

- **Warning at the start of a run when `dt` is too large.** Short dendrites make the explicit scheme of `Tripod`, `BallAndStick` and `Multipod` unstable (human dendrite of 80 um or less at the default 0.125 ms): silent neurons fired, or became `NaN`. `sim!` and `train!` name the population, the dendrite, and the largest stable `dt` (function `largest_time_step`). They also warn when `dt` exceeds a time constant of a synapse model with forward Euler kinetics (`DoubleExpSynapse`, `DoubleExpCurrentSynapse`, `Confavreux2025Synapse`).
- A connection or stimulus whose population is not in the model gives a warning, also with `silent = true`.
- `monitor!` of a variable that is already recorded for other indices gives a warning (the new indices were ignored silently).
- Sources that fire at most once per step (`PoissonPopulation`, `VariablePoisson`, `HetRec`, Poisson layers, `sample_spikes`) warn once if `rate * dt > 1`.

### Documentation

- `Tripod`: with synaptic input the scheme is of first order (it was described as second order), with the size of the error; the exponential of the soma is `(1 + x/256)^256`, with the size of its effect; the largest time step.
- `BalancedParameter`: the standard deviation of the rate noise as a function of `dt`, and the initial transient (18 % more excitatory spikes in the first second).
- Turnover: the mean of the new weights is larger than `μ` because of the truncation (3.16 for `μ = 3`, 0.29 for `μ = 0.1`).
- `InhomogeneousPoisson` and `VariablePoisson`: the same two remarks (noise and `dt`, initial transient) as for `BalancedParameter`.
- `README.md`: the interface of `sim!`, `train!` and of new populations, connections and stimuli is the present one, with examples that the tests run.
- Docstrings of `AbstractAlphaSynapse`, `invalidate_chunk_ptr!` and `set_neurons_per_thread!`.

## 2.6.4 - 2026-12-23

### Fixed (RESULTS CHANGE)

- **`BalancedStimulus` and `RateSpikeSynapse` lost their input onto receptors that are views.** The receptors `:r1 ... :rn` of a population with `AlphaCurrentSynapse` or `DoubleAlphaCurrentSynapse` are views of the rows of one matrix
  (`receptor_matrix`). The target fields of these two components were typed `Vector`, which converted the view into a private copy: the component wrote into the copy, nothing reached the population and no message was given (the membrane potential stayed exactly constant).
  The target fields now have the type of the target (a type parameter `GT`; `GT` and `GIT` for the excitatory and inhibitory targets of `BalancedStimulus`), as `SpikingSynapse`, `PoissonStimulus`, `PoissonStimulusLayer` and `SpikeTimeStimulus` already had.
  - *Who is affected*: every model that connects a `BalancedStimulus` or a `RateSpikeSynapse` to a receptor `:r1 ... :rn` of a population with `AlphaCurrentSynapse` or `DoubleAlphaCurrentSynapse` (`GLIF`, `IF`, `AdEx`, `Tripod`, `BallAndStick`, `Multipod`, soma or dendrite). The input of these components was zero; it is now delivered.
  - *Since when*: the release that introduced the receptor matrix, for every such target (2.5.0 for `GLIF` with `AlphaCurrentSynapse`).
  - *Not affected*: targets that are plain vectors (`:ge`, `:gi`, `:glu`, `:gaba`, the receptors of `ReceptorSynapse` and `MultiReceptorSynapse`) give bit-identical results and no allocation. All other components that store a target (`SpikingSynapse`, `PoissonStimulus`, `Stimulus(PoissonLayer...)`, `SpikeTimeStimulus`, the rate connections, `CurrentStimulus`) already kept the memory of the population (checked by `Base.mightalias` for every kind of target in `test/syn/receptor_views.jl`).
  - *How to recognise it*: `Base.mightalias(stim.ge, population.receptors.r1)` is `false`; the potential of the population does not change under the stimulus.
  - *Files*: models saved by earlier versions with these two types still load (`io_upgrade.jl`); the loaded target is the vector of the saved population.

### Fixed

- **`ActivityDependentTurnover(; ...)` with keywords gave the parameter type `{Any}`** when the arguments had mixed types (the `Int` default of `rate`, `Float64` and `Float32` values): about 700 bytes allocated per step in `plasticity!` and a slower step. The keyword constructor now converts every field to `Float32`, as the neighbouring rule types do (`ActivityDependentTurnover{Float32}`);
  `ActivityDependentTurnover{Float64}(...)` and the positional form with an explicit type keep working. Results are bit-identical for arguments that were `Float32`; a `Float64` argument (e.g. `fraction = 0.2`, `μ = 2`) is rounded to `Float32`, which can change which synapse is rewired at the last digit.

## 2.6.3 - 2026-12-22

Correctness release: the simulation time and the step counter are exact for any run length. Results at `dt = 0.125` ms below 2097 s (35 min) are bit-identical
to 2.6.2, except for `Float64` spike lists with times off the grid of time steps (see "Changed types"); other long runs change, see below. Models that reset their clock and models with `AggregateScaling` change at any length. There is no option to
reproduce the old behaviour.

### Fixed (RESULTS CHANGE)

- **The simulation time was wrong in long runs.** The clock was a `Float32` sum of `dt`, which rounds at every step. It is now computed from the integer step counter, in `Float64`.
  - *Who is affected*: every run with a `dt` that is not a power of two (0.1, 0.05 ms, ...), and every run longer than 2^21 ms = 2097 s (35 min) at any `dt`, where the clock stopped.
    With `dt = 0.1` ms the time was off by 0.1 ms after 1 s, 1.4 ms after 10 s, 80 ms after 30 s, 1.3 s after 2 min and 12 s after 10 min of simulation; with `dt = 0.05` ms by 20 ms after 10 s and 69 s after 10 min.
    `Float64` models (`Time{Float64}`) had the rounding error of `Float64` only.
  - *What reads the clock*: event-driven short-term plasticity (`MarkramSTPParameter`, `MarkramSTPParameterHet`: the interval between spikes was wrong by 0.4 % at 10 s, 1.6 % at 40 s and 25 % from 524 s of
    simulation at 0.1 ms, and 0 after the clock stopped), `SpikeTimeStimulus` (spikes delivered at the wrong step, never after the clock stopped), `PoissonInterval` and `PoissonVariable`, `start_time` in `perturbation!`, the
    recorded spike times and the time axes of all records, and the analysis of long recordings (firing rates, ISI, CV, Fano factor, STTC).
  - *What does not*: the membrane dynamics, synaptic decay, transmission delays, STDP, iSTDP and vSTDP weights, `MarkramSTPParameterTimestep` and Poisson inputs of fixed rate use `dt` or step counts.
  - *Since when*: every release up to 2.6.2.
  - *How to recognise it*: `get_time(model)` differs from the simulated duration (12 s missing after 600 s at 0.1 ms), or does not advance.
- **Periodic operations at the wrong steps in long runs.** The step counter was read as `Float32`: above 2^24 steps neighbouring steps are rounded together, so an operation due every `n` steps ran several times in a row, or (odd `n`) was missed.
  - *Who is affected*: runs above 16 777 216 steps (28 min at 0.1 ms, 35 min at 0.125 ms, 14 min at 0.05 ms), in both precisions, with `SynapseNormalization`, `AggregateScaling`, `RandomTurnover`, `ActivityDependentTurnover`, or
    recorded variables (samples repeated or missing: the number of samples and the time axis did not match).
  - *Since when*: every release up to 2.6.2 that has these components.
  - *How to recognise it*: the number of samples of a record differs from the duration times the sampling rate; the summed weights are rescaled at consecutive steps.
- **`train!` with a `Float64` duration ran one step less than `sim!`** when `dt` is not a power of two (`train!(model, 100.0; dt = 0.1f0)`: 999 steps), and both lost a step for some `Float32` durations (2200 ms at 0.1 ms: 21 999 steps). Both now run `duration / dt` steps, or
  the last whole step if this is not an integer.
- **The sampling period of legacy records** (fields stored as snapshots: integer vectors, matrices with indices, `Float64` fields) was computed with `dt = 0.125` ms whatever the time step of the run: at 0.1 ms a 1 kHz record was sampled every 0.8 ms. It follows the `dt` of the run.
- **A reset of the clock changed the past.** The components kept the times stored before the reset, which then lay in the future. A reset (`reset_time!(model)`, `reset_time!(T)`, a write of an earlier time to `T.t[1]`, or the vector form
  of `sim!`/`train!` called again with a new clock, its default) now shifts them: an event at time `s` before a reset at time `r` is at `s - r <= 0` afterwards, and no interval changes.
  - *Event-driven short-term plasticity*: the first spike of every neuron after the reset got no recovery at all, whatever the time since its last spike: efficacies too low (depression) or too high (facilitation) until each neuron
    had fired once. *Who is affected*: every model with `MarkramSTPParameter` / `MarkramSTPParameterEvent` (since 1.7.1) or `MarkramSTPParameterHet` (since 1.7.2) that is trained, reset and trained again, e.g. a warm-up phase followed by `reset_time!`. `sim!` does not update these variables.
  - *Records that were not cleared at the reset* (all versions; perturbation stores since 2.0.2): the new spikes were appended after later ones, so `spiketimes(p; interval)`, `firing_rate` and the other statistics on an interval read a wrong part of
    the buffer; the time axis of sampled variables was wrong. The old data now lie at negative times and the new ones follow. A reset between two samples of a variable gives a warning (once
    per variable): the times of its samples are off by up to one sampling period for each such reset, and the errors add up.
  - *`SpikeTimeStimulus`* (all versions): spikes already delivered were never repeated, so the stimulus was silent after a reset. Its times are times of the model, as the intervals of `PoissonInterval`: the list now applies again.
    To skip spikes or to mute the stimulus after a reset, set `stim.next_index` after `reset_time!(model)`. After `reset_time!(T)`, or with a new clock, the list is taken from its start at the next step, whatever `next_index` holds.
- **`AggregateScaling` lost slow changes of the target weight `WT`**, a `Float32` sum of increments that do not decrease with `WT`. *Who is affected*: every model with `AggregateScaling`, since the first release. Without spikes `WT` did not move at all
  for `τe` above 16 s at `WT` = 100 and 2.6 s at `WT` = 200 (`Wmax` = 250, 0.1 ms; 20 s and 3.3 s at 0.125 ms), and 10 times (100 times) shorter `τe` when the rate is at 90 % (99 %) of its target. Below that the change of `WT` was off by a few percent up to a factor of 2; at the
  default `τe = 100ms` by 0.1 to 13 % over 100 s. `WT` is now a `Vector{Float64}`, recorded in the precision of the synapses as before.
- **`HetRec`: a neuron silent for 2^31 steps** (59.7 h at 0.1 ms, 74.6 h at 0.125 ms) became refractory for as long again: its counter `tabs` wrapped around. It stops at 0. Results before that time are unchanged; recorded values of `tabs` are 0 where they were negative.
- `modelcopy` and `perturbation_test` threw for a model with records stored as snapshots (integer variables, all variables of `Float64` populations).
- `update_spikes!(stim, stim.param, start_time)` (a stimulus updated with its own list) emptied the list; it shifts it.
- `sample_spikes` computes its times from the sub-step count instead of a `Float32` sum.

### Limits that are reported

No limit of a counter or of a time is passed silently any more.

- `ArgumentError` before the first step: a duration or a time step that is not a finite number, a duration whose steps do not fit an `Int64` (a duration of `Inf` or 1e30 ms never returned), a run that would exceed the step counter, a time so
  large that `Float64` does not separate the steps.
- `ArgumentError` at construction: more than 2^31 - 2 neurons in a spike list, or synapses in one connection. At the first step: a delay of more than 2^31 - 2 steps.
- One warning: a `Float32` spike list or interval bounds beyond the time where `Float32` separates the steps; the cumulative input `h` of a `Float32` `Identity` at 2^24.

### Changed types and defaults

- `get_time` returns `Float64` for every model precision; `t` and `start_time` in `perturbation!`, and the time given to the `rate` function of `PoissonVariable`, are `Float64`. A user function restricted to `t::Float32` must accept `Float64`.
- `get_step` returns an `Int` (was a `Float32`). `Time.t` is a `Vector{Float64}` and `Time.tt` a `Vector{Int64}`; `eltype(time.t)` no longer gives the precision of the model, use `float_type(time)`. `T.t[1]` and `T.tt[1]` can still be written: the clock continues from there. `get_interval` returns a `Float64` range with one point per step.
- `SpikeTimeParameter(...)` stores the spike times in `Float64` (the keyword form keeps the vector given); a `Float32` time is read as its decimal value (`10.3f0` is 10.3 ms). The stimulus always shares the parameter object given by the user, in both precisions. `PoissonInterval` stores its intervals in `Float64`.
  A `Float64` spike time is compared exactly with the clock: one that lies above the end of a step by less than the `Float32` rounding is now delivered in the next step, the first that ends at or after the spike (2.6.2 delivered it one step early, at any `dt`).
  A `Float32` time from 2^19 ms (9 min) on is no longer exact enough for steps of 0.1 ms and gives a warning.
- The delivery of a `SpikeTimeStimulus` reads the times of its list: writing to `stim.next_spike` alone (to postpone or mute) has no effect any more. Set `stim.next_index` to skip or repeat spikes (`-1`
  mutes the stimulus), before the first run, between two runs or after `reset_time!(model)`; or change the list.
- `t` in `perturbation!` and in the `rate` function of `PoissonVariable` being `Float64`, a comparison with a `Float32` threshold can change by one step: `0.3f0` is 0.300000012, so `t >= 0.3f0` holds from 0.4 ms at `dt = 0.1` ms. Use `Float64` thresholds.
- **SNNUtils 1.1.0 and earlier**: `time_in_interval` and `start_interval` take a `Float32` time only and throw a `MethodError` in the `rate` function of a `PoissonVariable`. Use the next release of SNNUtils, or call them with `Float32(t)`.
- `last_spike` of the short-term plasticity, `last_pre`/`last_post` of the STDP rules, recorded spike times, `start_time`/`end_time` of the records and the times of the perturbation stores (layout version 2) are `Float64`. A recorded spike takes 12 bytes instead of 8.
- **Spike times are `Float64` everywhere.** `Spiketimes` is now a constant alias of `Vector{Vector{Float64}}` (was `Vector{Vector{Float32}}`), and `spiketimes(p)`, `spiketimes_split`, `merge_spiketimes`, `isi`, `spikes_in_interval(s)`,
  `interval_standard_spikes`, `sample_spikes`, `sample_inputs`, `infer_spikes`, `infer_spiketimes`, `perturbation_record(p, :fire, ...)` and the `:fire` windows of a perturbation store return `Float64` times, exact for any run length: 8 instead of 4 bytes per spike.
  At `dt = 0.125` ms below 2097 s they are the same numbers as in 2.6.2.
  - *What to change*: a user function restricted to `Vector{Vector{Float32}}` should take `Spiketimes` (or `AbstractVector{<:AbstractVector{<:Real}}`), or be called with `spiketimes(Float32, p)`, which rounds (with a warning above 0.05 ms).
  - Every function on spike trains takes `Float32` and `Float64` trains. Functions that work in place (`shift_spikes!`, `relative_time!`, `interval_standard_spikes!`) keep the type of their argument.
  - A statistic of a population is the statistic of its `spiketimes(p)`. Statistics are computed in `Float64`: at `dt = 0.125` ms
    rates, bins, ISI, CV2, Fano factor and correlograms are unchanged, CV changes by less than 4e-7 (relative) and `STTC` by less than 1e-6 (absolute; the relative change can be larger where the coefficient is close to 0). `CV`, `ISI_CV` and `STTC` of two trains return `Float64`. The random numbers drawn by the generators are the same.
  - New keyword `origin` of `spiketimes`: times relative to a reference. New population methods of `ISI_CV`.
- Time axes (`interpolated_record`, `record`, `get_measure_interval`, `perturbation_record`) are `Float64`.
- **File format 3.** Files written by this version are refused by 2.5.0 to 2.6.2 with a readable message; earlier versions do not check and cannot read them. Files of earlier versions load here and continue; the clock starts from the stored time and step counter, which are not corrected.

### Tests

- `test/clock/`: exact time after 10^7 steps, past 2^21 ms and 24 h; periodic operations around 2^24, 2^25 and 2^26 steps; the same simulation started at 0, 600, 2100 and 86 400 s; chunks against one run; files of 2.5.0 and 2.6.1 (`test/data/clock/`);
  a reset against a run without one (plasticity, records, spike lists); limits of the counters, sums and times.
- `test/analysis/train_precision_test.jl`: statistics of a population against those of its trains, at 0 and at 24 h; types of the returned times; random numbers of the generators.
- `test/utils/modelcopy_records_test.jl`: copies of models with every kind of record.

## 2.6.2 - 2026-12-22

Patch release: performance fix for plastic synapses with `neurons_per_thread > 0`. No change of results: bit-identical for every setting and thread count.

### Improved

- **One threading decision per plastic synapse.** The delivery, the weight passes of the STDP rules and the short-term plasticity of a synapse with a rule used to count different operations against `SYN_MIN_OPS`
  (the delayed delivery added `Npost / 4` for its arrival pass, the weight passes did not), so at thresholds of 2000 to 3000 the delivery ran threaded and the weight passes serial, and the weights written by one
  core were read by the others. Now `prepare_spikes!` decides once per step and synapse, from the running mean (window of 32 steps) of the operations of the synapse, and every kernel reads the decision. The decision switches to
  threaded at 1.25 times `SYN_MIN_OPS[]` and back below 0.75 times, so it does not flip when the activity fluctuates around the threshold; it depends on the spikes only, never on time. `SYN_MIN_OPS[] = 0` threads every plastic
  synapse and `typemax(Int)` none. A synapse without plasticity keeps the rule of the operations of the step. The weight passes of vSTDP, vSTDPDense and `iSTDPPotential` are serial: only the delivery counts for the decision of their synapse.
  Against 2.6.1 with `neurons_per_thread = 512` (4 / 8 threads): AdEx with STDP, 10 000 neurons, 14 % / 9 % faster, with normalisation 13 % / 8 %; no network of the comparison (33 cases) is slower. The default
  threshold stays 3000.
- The state of the decision is kept in `ChunkPtr` (not part of the saved state: `upgrade_typemap` reads a stored `ChunkPtr` as an empty one, so files of 2.5.0 and 2.6.1 load, and files written by this version load in 2.6.1 with a JLD2 warning about the two dropped fields).

### Tests

- `test/threading_gate.jl`: decision rule (0, `typemax(Int)`, hysteresis, no flipping, restart after a serial run), the kernels of a plastic synapse take the side of the gate, no allocation, bit-identity when the side changes during a run, loading of models saved by 2.5.0 and 2.6.1 (`test/data/chunkptr/`).

## 2.6.1 - 2026-12-22

Patch release: faster threaded synapses, docstring and reference clean-up (issue #84) and new tests. No change of results.
Version 2.6.0 was not registered: updating from 2.5.0 brings the changes of both sections.

### Breaking changes (from 2.5.0)

- **`Poisson` is no longer exported.** Use `PoissonPopulation`, or `SNNModels.Poisson` (same type, deprecated).
- **`SpikingNeuralNetworks` 2.1.0 and earlier**: `SNN.Poisson(...)` raises an `UndefVarError` with this version. Use `SNN.SNNModels.PoissonPopulation`, or `SpikingNeuralNetworks` 2.2.0, which
  provides both names. The package itself loads.
- **Saved files**: a model with a `PoissonPopulation` saved with this version cannot be read by 2.5.0 and earlier. Older files load here.

### Improved

- **Threaded synapses start at 3000 operations per step** (`SNNModels.SYN_MIN_OPS[]`, was 8000; spikes times fan-out). With the old value the spike delivery of most networks stayed on one core.
  Only runs with `neurons_per_thread > 0` are affected; results are bit-identical for any value. With 4 threads the value 3000 gives the plastic networks their gain (AdEx with STDP, 50 000 neurons: 1360 ms per simulated second at 8000, 986 at 3000)
  and no measured network loses more than about 4 % against 8000; a threshold of 1000 is faster for LIF at 50 000 neurons (506, 496 and 369 ms at 8000, 3000 and 1000) but slower for small dense populations (8 populations: 1132, 1178 and 1327 ms; serial 1026 ms).
  Networks of 10 000 neurons and fewer gain little, and threading often does not pay there. `SNNModels.SYN_MIN_OPS[] = 8000` restores the old threshold.
- **`set_optimal_neurons_per_thread!` also chooses the synapse threshold.** The keyword `syn_min_ops = [1000, 3000, 8000]` lists the candidates (a single value keeps the threshold fixed), timed jointly with the `neurons_per_thread` candidates; every returned row has the new field `syn_min_ops`. Candidates are timed interleaved after a warm-up (`warmup`, in steps), and threading off and the larger threshold are preferred unless another candidate is faster by more than 3 %. `train = true` times `train!` instead of `sim!`, which includes the plasticity kernels. With `set = false`, or on an error, both settings keep their previous values.

### Tests

- `test/pop/adex_firing_patterns.jl`: behavioural test of the AdEx firing patterns of Gerstner et al., *Neuronal Dynamics*, Chapter 6.2 (tonic, adapting, initial burst, bursting, delayed, irregular, transient). The irregular and transient patterns need parameters that differ from the book's Table 6.1 (irregular: `u_r = -47.5 mV`; transient: a step of 52 to 56 pA for the table row); the deviations are documented in the test and in the SpikingNeuralNetworks tutorial. The book's transient row at 65 pA stays as `@test_broken`.

### Documentation

- `STDPConfavreux2025` and `Confavreux2025Synapse` cite Confavreux et al. (2025, bioRxiv, doi:10.1101/2025.05.28.656584); `BalancedParameter` cites Quaresima et al. (2025, J. Neurosci. 45(26):e1701242025); `STDPSymmetric` and `STDPAntiSymmetric` document the notation of Festa et al. against the code.
- Version-history and bug notes were removed from the docstrings in `src/` (issue #84); the docstrings describe the current behaviour only. The notes below were not recorded elsewhere in this changelog (the 2.1.0 to 2.2.0 notes, the soma clamp, the GABA defaults, the `PostSpike` defaults, the dendrite length bound, the dendrite presets, the receptor peak, `IZ`, `HH` and `Wmax` are already in their release sections; the 1.8.2 to 1.8.4 notes on `iSTDPRate`, `STDPGerstner`, `sparse_matrix` and the `CurrentStimulus` subset are in `README.md`). They describe the behaviour of 1.9.0 against 1.8.4, unless stated.
- `Tripod` and `TripodPaper` cite the published article (J. Physiol. 601:3265, doi:10.1113/JP283399) next to the preprint; the dendritic and somatic AMPA parameters cite Duarte and Morrison (2019, PLoS Comput. Biol. 15:e1006781) next to the 2017 preprint; `AggregateScaling` and `SynapseNormalization` cite the synaptic-scaling papers of Turrigiano; DOIs were added to the references of `AdEx`, `IZ`, `HH`, `MorrisLecar`, `WilsonCowan`, the short-term plasticity rules (`STP.jl`) and `STDPSymmetric`/`STDPAntiSymmetric`.
- `AdExParameter.ΔT`: a negative value removes the exponential term in `AdEx` only; `Tripod`, `BallAndStick` and `Multipod` always evaluate it, so `ΔT` must be positive there (documentation of the existing behaviour, no code change).

### History moved out of the docstrings

- Analysis: `average_firing_rate` on populations failed with an `UndefVarError`; `compute_cross_correlogram` and `compute_covariance_density` always threw; `FanoFactor` took `interval = nothing` by default and the population method built a tuple, both rejected (`interval` is now a required keyword); `st_order` on populations called an undefined function.
- Parameter types without an `Abstract*Parameter` supertype made `sim!`/`train!` fail with a `MethodError`: `IZParameter`, `MorrisLecarParameter`, `FLSynapseParameter`, `FLSparseSynapseParameter`, `PINningSynapse` and `PINningSparseSynapse` parameters. `IZ` and `MorrisLecar` also lacked the no-op `update_traces!`/`plasticity!` methods.
- `FLSparseSynapse`: the constructor always failed (`2rand(post.N) - 1`) and `forward!`/`plasticity!` used `colptr` without unpacking it.
- `IF`, `AdEx`: a single membrane value (e.g. `C` alone) was combined with the defaults, it is now an error; after construction the four membrane fields were independent (setting `τm` had no effect on `Tripod` and `BallAndStick`), they are now kept consistent.
- Short-term plasticity (Mongillo formulation): the spike was transmitted with the efficacy before the jump (``u^-``) and the depletion used ``u^+``; both use ``u^+`` now (RESULTS CHANGE: higher efficacy, e.g. 0.51 instead of 0.30 for the first spike with `U = 0.3`).
- `iSTDPPotential`: the postsynaptic potential trace started at 0 mV and potentiated inhibition during the first `τy` of every run; it starts at the postsynaptic potential.
- `AggregateScaling`: `y` and `W^T` were updated without `dt`, `y` counted spikes instead of a rate, `W^T` evolved under `sim!`, the rescaling gave a summed weight `W^T + (n - 1) Wmin`, the `N` field was 0 and the positional form had `Wmin = 0.05` (RESULTS CHANGE).
- `AdditiveNorm`: the offset was `(W0 - W1)/W1`, so the sum was not restored; `τ < dt/2` divided by zero; the constructor without `param` failed (RESULTS CHANGE).
- `RandomTurnover`: `train!` raised a `MethodError` (no `plasticity!` method) and `threshold` was unused; `synaptic_turnover!` had a one-argument default `p_new`, could draw negative weights and raised an error when fewer free targets than rewired synapses existed.
- `BalancedStimulus`: `same_input = false` threw `UndefVarError: randcache`; `same_input = true` added all draws to neuron 1; the per-neuron branch multiplied the rate by `N`; `Stimulus(param, post, sym)` used `sym` for both excitation and inhibition; a numeric `param` referred to an undefined type.
- `Confavreux2025Synapse`: the input was multiplied by `dt`, so a spike of weight `w` incremented the conductance by `w dt` (RESULTS CHANGE, factor 1/dt).
- Stimuli: `PoissonLayer` ignored `active` and its positional form required `N`; `next_neuron(::SpikeTimeStimulus)` returned `[]` while the last spike was pending and threw after it; `update_spikes!` did not sort the spikes and failed on an empty list; `StimulusGroup` accepted only Poisson parameters and took the compartment as a keyword; `neurons(::StimulusGroup)` returned a vector of vectors; `set_variable!` with a scalar on a Poisson parameter threw a broadcast error (the parameters were immutable).
- `interpolated_record`: the time axis spanned the first to the last `record!` call instead of the first to the last sample, and `τ` was ignored for `:fire`.
- IO: `load_or_run` saved under `savename(name, info)` and never found the file; `data2model` looked for a file that `SNNsave` does not write; `write_config` skipped only `models`, not `study`; the default filter of `read_folder` missed the files of `SNNsave`; `@update` and `@update!` with a single assignment threw an `UndefVarError`.
- `connect!` and `update_sparse_matrix!` did not resize `ρ` and the delays; `set_plasticity!`/`has_plasticity` raised a `FieldError` for `SpikingSynapse`.
- Spatial utilities: `periodic_distance` with a vector `grid_size` returned the L1 distance instead of the Euclidean one (RESULTS CHANGE); the spatial connectivity excluded `i == j` also when `pre != post`; `spatial_activity` dropped the last column of each time window.
- Graph utilities: the edge filter returned `[]` instead of empty vectors when nothing matched; `find_key_graph` referred to undefined names.

## 2.6.0 - 2026-12-08

The Poisson spike-source population is renamed `PoissonPopulation`. The exported name `Poisson` clashed with `Distributions.Poisson`: after `using Distributions, SpikingNeuralNetworks` the bare name was ambiguous. No numerical change.

### Changed

- **`PoissonPopulation`** (exported) is the type formerly named `Poisson`: same fields, type parameters, defaults (the default `name` is still `"Poisson"`) and results, bit for bit. `Population(::PoissonParameter; ...)` returns it. `PoissonParameter`, `PoissonHomoParameter` and `PoissonHetParameter` keep their names (they do not clash with anything in Distributions).
- **`Poisson` is deprecated and no longer exported.** `SNNModels.Poisson` is a deprecated binding of `PoissonPopulation` (`Base.@deprecate_binding`): it is the same type, so `SNNModels.Poisson(...)`, `::SNNModels.Poisson` and `isa` keep working, with a deprecation warning at the point of use. This is also the route for `SpikingNeuralNetworks`, which can alias `SNNModels.Poisson`. The bare name `Poisson` after `using SNNModels` now refers to `Distributions.Poisson` when that package is loaded, and is undefined otherwise; use `PoissonPopulation`.

### Improved

- **Saved files.** Files written by 2.5.0 and earlier, which store the type name `SNNModels.Poisson`, load as `PoissonPopulation` (entry in `upgrade_typemap`); the fixture `test/data/glif/model_v240.jld2` holds such a population (`test/utils/glif_io_test.jl`). Files written now store `SNNModels.PoissonPopulation`, so SNNModels 2.5.0 and earlier cannot read them.
- Tests of the new name, the alias (identity, dispatch, same seeded spikes, warning in a fresh session) and the export list: `test/pop/poisson_population.jl`.

## 2.5.0 - 2026-12-06

Heterogeneous `GLIF` and alpha-synapse parameters, the double-alpha synapse and multi-receptor connections, for networks of many populations with several receptors per target; and coupled rate and spiking networks (`SigmoidRate`, `RateSpikeSynapse`, explicit weight matrices for the rate connections).

### Improved

- **Heterogeneous `GLIF` parameters.** Every numeric field of `GLIFParameter` takes one of three forms: a scalar (compiled like 2.4.0,
  bit-identical results, the same step time within the noise), a vector with one entry per neuron, or `Indexed(table, index)` (one table
  row per parameter set, a `UInt8`/`UInt16` row map shared by the fields). The after-spike-current fields are tables with one column per
  current. New: `Cst`, `Indexed`, `compact_index`, `sample_rows`, `table_field`, `GLIFParameter(table_of_parameters, index)`,
  `refresh_coefficients!`. The per-step coefficients are computed once per table row (or neuron) and per `dt`; no allocation per step.
  Below 70 000 neurons an `Indexed` parameter is expanded per neuron for the coefficient stage, above it the stage reads the row table
  through the map (faster at large N, less memory).
- **`AlphaCurrentSynapse`: per-neuron or per-row time constants** (`τ` as a vector, a matrix `N x receptors` or an `Indexed` table), with
  the exact-mean coefficients computed once per row and receptor. The plain call `AlphaCurrentSynapse(τ = [...], names = ...)` is unchanged.
- **New synapse type `DoubleAlphaCurrentSynapse(; τ_fast, τ_slow, amp_slow, names, polarity)`**: ports of the `glif_psc_double_alpha` kind. One
  weight per port drives a fast and a slow alpha function (`amp_slow` times the weight); the three kinetics are per-port vectors, matrices
  `N x ports` or `Indexed` tables; exact-mean integration. Its port matrix `receptor_matrix(population)` (`n_ports x N`) is the buffer that
  connections write to; the buffers `:r1 .. :rn` are its rows.
- **Receptor polarity** (`AlphaCurrentSynapse` and `DoubleAlphaCurrentSynapse`: `polarity = [:exc, :inh, ...]`, `exc = ..., inh = ...` for the
  single-alpha one). A `SpikingSynapse` (also the multi-receptor form, per receptor) warns on weights of the opposite sign;
  `monitor!(E, [:syn_curr_exc, :syn_curr_inh])` records the two parts of `syn_curr`.
- **Multi-receptor `SpikingSynapse`**: one connection object per (presynaptic, postsynaptic) population pair that carries every receptor of the target, with a receptor
  index and a delay per synapse (`SpikingSynapse(pre, post; i, j, w, receptor, delaytime)`, or `receptor = ...` with a sparse `conn`). Repeated (post, pre) pairs stay separate synapses.
  Delays are queued by arrival step, so a step costs the synapses emitted and arriving and no pass over the receptor matrix; the sums equal those of one single-receptor object per receptor,
  bit for bit, also threaded. For 4371 neurons, 10 receptors, 53 delays and 4 Hz firing, one thread: 12 us per step for 1e6 synapses against 61 us for ten single-receptor objects; 361
  pair objects of 20k synapses cost 0.44 ms per step against 5.3 ms for 3610 objects (`validation/multi_receptor` of the JuliaSNN publication; indicative, the machine was loaded).
  No plasticity on these objects (an `ArgumentError`). Works on `AlphaCurrentSynapse` (receptor `k` is row `k`) and on `DoubleAlphaCurrentSynapse` (receptor `k` is port `k`).
- **`receptor_matrix(post)`**: the receptor buffers of `AlphaCurrentSynapse` and the ports of `DoubleAlphaCurrentSynapse` are the rows of one `n x N` matrix (the buffers `:r1 .. :rn` are views of its rows).
  `SpikingSynapse`, `PoissonStimulus`, `SpikeTimeStimulus` and `PoissonStimulusLayer` type their target variable separately from the weights, so they accept such a row.
- **Saved files.** Models written by 2.4.0 with GLIF populations load with the current types (`upgrade_typemap`, JLD2 function type map)
  and continue bit for bit (also the connections and stimuli of such files, which gained the type parameter `GT`); `SNNsave` writes a format entry and `SNNload` refuses a newer format with a readable error.

- **`SigmoidRate`** (with `SigmoidRateParameter`): rate units `τ dx/dt = -x + g + I`, `r = rmax / (1 + exp(-β (x - θ)))`, with `r` in kHz
  (library units), forward Euler, Float32 and Float64, deterministic initial state `x = 0`. Defaults `τ = 10ms`, `rmax = 100Hz`, `β = 1`,
  `θ = 4`. The logistic is computed as `(rmax/2)(1 + tanh(β (x - θ)/2))` so that the Float32 loop vectorises; exactly `rmax/2` at `θ`, exactly
  0 far below it. A spike of weight `W` delivered by `SpikeRateSynapse` makes `x` jump by `W/τ`; an excitatory-inhibitory Wilson-Cowan model is
  two `SigmoidRate` populations coupled by `RateSynapse` (voltage form, without the refractory factor). Invalid parameters (`τ`, `rmax`, `β`
  not positive, or any not finite) raise an `ArgumentError` (`test/pop/sigmoid_rate.jl`, Float64 entry in `test/pop/precision_populations.jl`).
- **`RateSpikeSynapse`** (exported): from a `SigmoidRate` population to any synaptic target of a spiking population (`IF` receptors, dendrites
  of `Tripod`/`Multipod`/`BallAndStick`, `Identity`), `g_i += dt Σ_j W_ij r_j`: the expected input of Poisson trains of rates `r_j` with
  per-spike weights `W_ij` (the weight of a `SpikingSynapse`). Deterministic: the target gets the mean of the Poisson input, not its
  fluctuations. Mean conductance of an `IF` target: `W r τe` in continuous time, `W r (τe - dt)` with `SingleExpSynapse` and `W r τre τde`
  with `DoubleExpSynapse` (forward Euler; tested in `test/syn/rate_connections.jl`). `conn` is a matrix or the `SpikingSynapse` connectivity
  `NamedTuple`; another presynaptic population raises an `ArgumentError`. A two-way coupled network is tested in `test/network/multiscale.jl`.
- `RateSynapse` and `SpikeRateSynapse` accept an explicit weight matrix `conn` (size `N_post x N_pre`; with `μ` or `p` an `ArgumentError`, of
  another size a `DimensionMismatch`). The random weights (`μ`, `p`) are drawn with the same calls as before.
- `SpikeRateSynapse` is exported (`SNNModels.SpikeRateSynapse` still works).
- The `WilsonCowan` docstring points to `SigmoidRate` for the excitatory-inhibitory Wilson-Cowan model (`WilsonCowan` itself is unchanged).
- The history notes in the docstrings of `RateSynapse` and `SpikeRateSynapse` (behaviour up to 1.8.4, a former Brian2 link) were removed; that
  history is in this changelog.

### Changed

- `GLIFParameter` has one type parameter per field (`GLIFParameter{FT,...}`); the keyword `VFT` of its constructor is dropped
  (`GLIFParameter(; FT = Float32)` sets the precision). Code that names the old type parameters needs the new ones; `@update` on a
  Float64 `GLIFParameter` rebuilds with the default `FT`, as before.
- `AlphaCurrentSynapse`, `AlphaCurrentSynapseVars` and `GLIF` have more type parameters and fields; `SpikingSynapse` and the three stimuli have the type parameter `GT` (target variable).

### Fixed

- `RateSynapse` and `SpikeRateSynapse` onto a Float64 population wrote into a Float32 copy of its input `g`: the coupling was missing, without
  an error. `SpikeRateSynapse` raised a `MethodError` with a Float64 step. Both now take the precision of their target (weights, parameter,
  aliased `g` and rates) and refuse mixed precisions with an `ArgumentError` naming both types. Results change only for Float64 rate networks
  (which had no coupling). Float32 rate models are bit-identical: weights of the random path against a copy of the old formula
  (`test/syn/rate_connections.jl`, T10), the `Rate`/`WilsonCowan` loops against copies of the old loops (`test/pop/ml_rate_update_loop.jl`),
  and SHA-1 digests of the state, weights and records of a `Rate`/`WilsonCowan`/`RateSynapse`/`SpikeRateSynapse` network after construction,
  200 ms of `sim!` and 50 ms of `train!` are identical between 2.3.1 and this version.

## 2.4.0

New model `GLIF` (the generalized leaky integrate-and-fire neurons of Teeter et al. 2018, the point models of the Allen Cell Types
Database, levels 1 to 5) and the synapse `AlphaCurrentSynapse`. Additive: existing models are unchanged (results identical).

### Improved

- **`GLIF`** with **`GLIFParameter`**: LIF, LIF-R, LIF-ASC, LIF-R-ASC and LIF-R-ASC-A, selected by the three mechanism flags of NEST
  `glif_psc` (`GLIFParameter(level)` sets them; other combinations are an error, as in NEST). The model is linear between spikes and is
  integrated exactly for an input held at its step mean: exponential step of the membrane, exact means of the after-spike currents and of
  the synaptic current over the step, exact spike and voltage threshold components (the voltage component follows the membrane whatever
  drives it, the synaptic current included). Reset from the voltage that crossed the threshold; refractory period with the state frozen and
  the decays over `t_ref` applied at the spike. Float32 and Float64, threaded chunks, no allocation. Spike times agree with NEST
  `glif_psc` (dt 0.1 ms) and with the Allen SDK as both step sizes shrink (`validation/glif` of the JuliaSNN publication).
  Cost per neuron and step (one thread, N = 10 000, Float32): 1.4 ns for level 1 and 2.0 ns for level 5 with one receptor, 6.2 ns for
  level 5 with the four BMTK receptors; IF with `CurrentSynapse` 1.0 ns (`bench/glif_bench.jl`).
- **`glif_parameter_from_allen`**, **`glif_parameter_from_nest`**, **`glif_synapse_from_nest`**: `GLIFParameter` from an Allen
  `neuron_config` dictionary (SI units, `coeffs` applied, the BMTK mapping) or from a NEST / BMTK `glif_psc` dictionary, and the
  receptors of its `tau_syn`. Dictionary input (no JSON dependency).
- **`AlphaCurrentSynapse`**: any number of current-based alpha-function receptors (`:r1 .. :rn` or names), selected by the connection
  (NEST `receptor_type` k is `:rk`), signed weights in pA, weight `w` peaks at `w` at `t = τ` (the NEST normalisation). Exact propagation
  and exact step-mean current. Works with every generalized IF population.

## 2.3.1

Faster synaptic normalization and event-driven vSTDP (epoch restart, per-synapse loops). Results identical.

### Improved

- `SynapseNormalization` (`MultiplicativeNorm`, `AdditiveNorm`) and `AggregateScaling` sum and update the weights in storage (CSC) order, without the
  transposed index. A `SynapseNormalization` step costs 1.3 to 1.5 ns per synapse on one thread, 3.6 times less than the row-wise gather through the
  transposed index at 4.6e6 synapses and 5.5 times less at 2.5e7 (`bench/normalisation_bench.jl`). Every sum receives its terms in the same order as
  the row-wise kernels: the weights are bit-identical (`test/syn/normalization_csc.jl` compares them with a copy of those kernels).
- `SynapseNormalization` is threaded with `neurons_per_thread > 0`: the sums are partitioned by postsynaptic range (sub-row pointers cached in
  `SpikingSynapse.chunkptr`, shared with the threaded `forward!`), the update by blocks of synapses; bit-identical for every thread count and
  setting. With 4 threads and `neurons_per_thread = 512` a step costs 0.7 ns per synapse, 1.8 to 2.2 times less than one thread; 2 threads gain
  nothing at 4.6e6 synapses. Off by default.
- `vSTDPParameter`: the materialisation of all synapses (epoch restart, `sync_weights!`, hence every `SynapseNormalization` step on a vSTDP
  synapse) zeroes the snapshots in the same pass and vectorises: 1.35 ns per synapse on one thread instead of 2.2 (4.6e6 and 1.28e7 synapses,
  Float32). With `neurons_per_thread > 0` it is split in blocks of presynaptic columns of about equal synapse counts: 0.57 ns per synapse at
  4.6e6 and 0.65 at 1.28e7 with 4 threads and `neurons_per_thread = 512`. A `MultiplicativeNorm` step on a vSTDP synapse of 4.6e6 synapses
  takes 12.1 ms instead of 16.5 on one thread and 6.4 ms instead of 14.2 with 4 threads (`bench/vstdp_rebase_bench.jl`). Bit-identical for
  every thread count and setting (`test/syn/vstdp_rebase.jl` compares with a copy of the old pass).
- `vSTDPParameter`: the per-synapse loops of `plasticity_value(syn, :W)` and of the presynaptic spikes (materialisation, depression)
  vectorise. One thread, 4.6e6 synapses (960 per presynaptic neuron), ns per synapse Float32 / Float64, old -> new: `plasticity_value`
  1.66 -> 1.37 / 1.92 -> 1.92; at 10 spikes per step, materialisation 1.90 -> 1.25 / 1.86 -> 1.44, depression 0.82 -> 0.47 / 1.01 -> 0.87.
  A `train!` step of 4800 AdEx neurons with vSTDP on E -> E (p = 0.2, about 4 Hz) takes 50.1 us instead of 51.8 (Float32), 64.6 instead
  of 65.9 (Float64) (`bench/vstdp_event_bench.jl`). Bit-identical (`test/syn/vstdp_ivdep.jl` compares with copies of the old loops, also
  over whole `train!` runs).

## 2.3.0

New model `Multipod` (a soma with 1 to 64 dendrites, the field names of `Tripod`), the voltage delay of the vSTDP filters and the nearest-spike
option of the triplet rule. Additive: existing models and rules are unchanged (results identical).

### Improved

- **`Multipod`**: AdEx soma (same `AdExParameter`, `PostSpike` and `Vspike` as `Tripod`) with `N_d` passive dendrites `d1..dN` (`1 <= N_d <= 64`) attached to the soma,
  each with its own length (and optionally diameter; `ds = [400um, 150um => 3um, ...]`); cable constants from `create_dendrite`. It is `Tripod` with
  the axial coupling taken over `N_d` dendrites: same equations, synapse machinery (`ReceptorSynapse`, `MultiReceptorSynapse`, or any five-argument synapse model; targets
  `:s`, `:d1..:dN` in `SpikingNeuralNetworks.SpikingSynapse`), spike, backpropagation and refractory rules, both schemes (`HeunScheme` default, `PaperScheme` with
  `ReceptorSynapse` only), Float32 and Float64. For `N_d = 2` it equals `Tripod` and `TripodPaper` bit for bit (`test/pop/multipod_tripod_equivalence.jl`,
  `test/pop/multipod_multireceptor.jl`). Constructors: `Multipod(; param = MultipodParameter(ds = [...]), ...)`, `Multipod{D}(; ...)`,
  `MultipodPaper(; N, lengths, physiology, d)`; `ndendrites(p)`. `DendNeuronParameter` accepts 1 to 64 dendrites (`Tripod` and `BallAndStick` raise an `ArgumentError`
  for more than 2).
- **Layout**: one concrete type per number of dendrites with named fields `d1..dN`, `v_d1..v_dN`, `synvars_d1..`, `receptors_d1..`; `SNNModels.Multipod1` to `Multipod8`
  exist at load, `declare_multipod(D)` (exported, `1 <= D <= 64`) defines more. `load_model`, `load_data` and `SNNload` declare the types stored in a file before reading
  it (needs JLD2 >= 0.6); other readers need `declare_multipod(D)` first, and `check_loaded_model` says so. Save/load in a fresh process, `monitor!`/`record`, threaded chunks,
  Float32/Float64, `change_plasticity` onto `:d<k>` are tested (`test/pop/multipod*.jl`). Per neuron cost: 1.035 x `Tripod` at `N_d = 2` (1 thread), about 3.4 ns per extra dendrite up to about 6 dendrites.
- **Dendrites switched off**: a dendrite of length 0 is isolated from the soma (`g_ax = 0`) and still integrated; `set_dendrite_length!(p, k, l; neurons, d)` sets it per neuron
  (`Tripod`, `Multipod`, `BallAndStick`); connecting a synapse to a compartment disconnected in some neurons logs a warning. To save time use a population with fewer dendrites.
- `vSTDPParameter` and `vSTDPDenseParameter` have the field `delay_uv` (default `0ms`): the low-pass filters `u` and `v` are driven by the postsynaptic potential `round(delay_uv / dt)`
  steps earlier (delayed filtering of the Clopath et al. 2010 reference implementation and of NEST `delay_u_bars`); the potentiation keeps the current potential
  (`test/syn/vstdp_delay.jl`).
- `STDPTriplet` has the field `nearest::Bool = false`: with `nearest = true` a spike sets the traces to 1 (nearest-spike interaction of Pfister & Gerstner 2006) instead of adding 1
  (`test/syn/stdp_triplet.jl`).
- Voltage-based rules on a dendrite: a `SpikingSynapse` onto a compartment of a `Tripod`, `Multipod` or `BallAndStick` filters and thresholds the potential of that compartment
  (documented in `vSTDPParameter`, tested in `test/syn/vstdp_tripod.jl`).
- Conventions and implementation notes of the plasticity rules (units, trace scaling, update order, bounds, fragilities) are collected in the documentation page *Plasticity: conventions and implementation notes*
  (https://juliasnn.github.io/SpikingNeuralNetworks.jl/dev/catalogue/plasticity_conventions/).
- JLD2 compat is `0.6`.

## 2.2.0

Receptor kinetics now integrated exactly (peak conductance = g0 at any dt; RESULTS CHANGE, migration rule below), plus the fixes
of the audit of the library (Izhikevich, HH, API, MetaPlasticity speed, thread safety of custom receptors).

### Fixed

- **Results change (receptor kinetics).** `ReceptorSynapse` and `MultiReceptorSynapse` (hence the soma and dendrites of `Tripod` and
  `BallAndStick`, and every point-neuron population with receptors) integrate the double-exponential conductance exactly over one
  step: `h += α w`, `g = e_d g + K h`, `h = e_r h`, with `e_d = exp(-dt/τd)`, `e_r = exp(-dt/τr)`, `K = (e_d - e_r)/α`,
  `α = 1/τr - 1/τd`. The peak conductance of a unit weight is now `g0` for any `dt` (on the time grid: at most slightly below, 1e-3 or
  less for the library receptors at `dt <= 0.2` ms), as in Brian2's exact integrator. Before, the update
  `g = E(-dt/τd) (g + dt h)` (exponential Euler, `E` = `exp64` by default) sampled the kernel as `c(dt)` times the exact one, so
  the peak was `c(dt) g0`:

  `c(dt, τr, τd) = α dt / (1 - exp(-α dt))`  (> 1; derivation in `test/syn/exact_receptor.jl`)

  | receptor (τr, τd in ms) | c at dt = 0.1 ms | c at dt = 0.125 ms |
  |:--|--:|--:|
  | AMPA (0.25, 2), `DuarteGluSoma` | 1.1852 | 1.2346 |
  | GABAa (0.3, 15), `MilesGabaSoma` | 1.1722 | 1.2180 |
  | NMDA (1, 100), `SomaReceptors` | 1.0503 | 1.0632 |
  | GABAb (30, 100) | 1.0012 | 1.0015 |
  | AMPA (0.26, 2), Tripod dendrite | 1.1766 | 1.2237 |
  | NMDA (8, 35), Tripod dendrite | 1.0048 | 1.0060 |
  | GABAa (4.8, 29), Tripod dendrite | 1.0087 | 1.0109 |
  | GABAb (30, 400) | 1.0015 | 1.0019 |

  **Migration.** A model tuned with 2.1.0 or earlier at time step `dt` and parameter `g0_old` had the peak `c(dt) g0_old`; the exact
  update with `g0_new = c(dt) g0_old` (per receptor, at the `dt` of the old runs; multiply, not divide) reproduces the old
  conductance traces (rtol 1e-5 in Float64, test `test/syn/exact_receptor.jl`). Keeping `g0` unchanged makes every synapse weaker
  by `1/c` (about 20 % for AMPA and GABAa at 0.125 ms, 5 % for NMDA, nothing for GABAb). The default `decay = 64` of 2.1.0 gave a
  peak 0.1-0.3 % below `c(dt) g0` (the power-law exponential shortens the time constants slightly), so for such runs the factor is
  approximate at that level. Models with `dt = 0.1 ms` and the Tripod defaults change by 17-18 % in the AMPA and somatic GABAa peak.
- `ReceptorSynapse` has the new field `exact::Bool = true`. `exact = false` selects the legacy update (with `decay`) and is used by
  `TripodSomaSynapsePaper`, `TripodDendSynapsePaper` and `TripodDendSynapsePaperMouse`, so `TripodPaper` / `PaperScheme` still reproduce
  the discrete update of the published code (peak `c(dt) g0`; the reference traces of the tests are unchanged). `decay` applies only to
  `exact = false`. `DoubleExpSynapse`, `DoubleExpCurrentSynapse` (forward Euler, unnormalised weights) and the other synapse models are
  not changed.

- `IZ`: the default conductances `ge`, `gi` were random with mean 40 and 200 (the nS scale of `HH`; `gi` often negative). The Izhikevich
  equation has no capacitance, so `ge` and `gi` are in 1/ms and the explicit synaptic step needs `dt * (ge + gi) < 2`; every `IZ`
  left at the default state diverged within a few steps (`v` down to -1e17 mV; a single regular-spiking neuron with `I = 10` reached
  -386 mV). They now start at zero (RESULTS CHANGE for `IZ` populations that relied on the random initial conductances). The stability
  condition is documented in `IZ`. Test: `test/pop/iz_stability.jl`.
- `HH`: the rate functions alpha_m, beta_m, alpha_n are 0/0 at v - Vt = 13, 40, 15 mV; a neuron with `v` exactly -50, -23 or -48 mV
  (default `Vt`) became `NaN`. The limit is now used there; every other step is bit-identical. Documented in `HH`: the forward-Euler step is
  stiff (`gn/Cm = 100`/ms) and needs `dt <= 0.02 ms`; `dt >= 0.04 ms` gives `NaN` (the `sim!` default of 0.125 ms does). A flat f-I
  curve at 11-12 Hz is not reproduced: with `dt = 0.01` the f-I curve of the Traub-Miles / Brette et al. (2007) model implemented here is
  monotonic (14 Hz at 50 pA to 262 Hz at 3 nA), the flat curve comes from `dt` too large. Test: `test/pop/hh_fi.jl`.
- Fix: the registry of predefined receptors (`_PREDEFINED`, filled by `_predefined`) was a shared `Vector` pushed to without a lock, so
  building receptors from several threads failed with `ConcurrencyViolationError: Vector can not be resized concurrently`. Writes and
  lookups are now guarded by a lock, and registering the same definition twice no longer grows the registry. Building `Tripod` and
  `Receptor` objects was and remains thread safe; only `_predefined` touched shared state.

### Improved

- `IF(N = Int32(10))` (any `Integer` population size) no longer fails in `synaptic_variables`/`synaptic_receptors`: the size is converted to `Int` once, in the generic methods of `AbstractSynapseParameter`.
- `firing_rate` of a silent population with a `neurons` subset (e.g. `neurons = 1:50`) no longer throws an incommensurate-range error: it returns zeros of shape `(length(neurons), length(interval))`.
- The positional `AggregateScalingParameter(N, rate; ..., Wmax = 250pF)` accepts `Wmax` (it was documented but threw a keyword error); code and docstring now agree.
- `record(p, sym)` on records that hold no samples (typically after `load_model`, which clears them) throws an `ArgumentError` that says so, lists the keys with samples and points to `load_data`, instead of a bare `KeyError`; a key that is not monitored at all lists the available record keys. `load_data` keeps the records, so `record` works on it.
- `monitor!` on a key that is already monitored now replaces the stored `sr`, `monitor_time` and (for `:fire`) `monitor_rate` when the call gives a different value, with an `@info` note listing old and new values; it used to keep the old settings silently. `monitor_time` and `monitor_rate` default to `nothing`, so only explicit values update; `sr` keeps its defaults (`1000Hz`, `200Hz` for arrays and NamedTuples), so a call without `sr` on a key monitored at another rate resets it to the default, and the note says so.
- `SynapseNormalization` (`MultiplicativeNorm`, `AdditiveNorm`): the normalization step was about 7x slower than the rest of the
  simulation (N = 2000, p = 0.1, 0.5 s with STDP: 3.3 s against 0.47 s without it; one step took 0.12 s and made 4.4 M allocations).
  The `synapses` field has an abstract element type, so the loops over the weights ran without type information; they now run in
  kernels called per synapse. The weights are bit-identical to the previous implementation (tested against the reference loops).
- Fix: `TripodParameter`, `BallAndStickParameter` and `DendNeuronParameter` rejected `Float64` (and `Int`) dendrite lengths in `ds`
  (`MethodError: Cannot convert Float64 to Union{Float32, Tuple}`). Any `Real` length is accepted and stored as `Float32`; `(min, max)`
  tuples are unchanged. The diameter `d` already accepted any `Real`.
- `Tripod` (documentation): the somatic potential undershoots after a burst (-130 mV after 46 spikes under 3 nA, -225 mV needs `w_s` of about 6 nA).
  This is the unbounded, reversal-free adaptation current of the AdEx model (`V_s` relaxes to `El - w_s/gl`), independent of `dt` and
  identical in `AdEx`; nothing is clipped. Explained in the `Tripod` docstring, pinned by `test/pop/tripod_adaptation.jl`.

## 2.1.0

Tripod / BallAndStick: soma-clamp fix (RESULTS CHANGE), dendrite diameter, fixed paper configurations, mouse synapses, and
`TripodPaper`, the configuration that reproduces the published Tripod code.

**Results change.** During the somatic back-propagating spike (`up`) and the absolute refractory period (`τabs`) the dendrites of
`Tripod` and `BallAndStick` only relaxed axially towards the clamped soma (forward Euler), without leak and without any synaptic
current, NMDA included. One somatic spike could therefore end an NMDA plateau. Both periods now integrate the full dendritic
derivative (leak, all synaptic currents, axial current to the clamped soma, external current) with the same Heun scheme as free
integration; the soma is held at its clamp value (`AP_membrane` during the back-propagation, `adex.Vr` during the refractory
period) in both stages, `w_s` stays frozen, and the dendrites still hold on the spike step itself. Free integration is unchanged
(same arithmetic, same speed, bit-identical to the reference loops of the tests). Measured effects:
  - paper Fig. 8 protocol (one NMDA event of weight 100 on d1, both dendrites 250 um, original parameters): plateau (time with
    V_d1 >= -60 mV) 28.7 ms in 2.0.3, 54.2 ms in 2.1.0 (the original code gives 58.4 ms with its own exp32 Mg block); 400 um: 67.2
    ms unchanged (no spike); 150 um: 13.2 -> 13.7 ms.
  - default `Tripod(N = 200)` under Poisson noise on d1, d2, soma (5 s, two seeds, `rate_net.jl` of the audit): mean rate 25.7 ->
    26.1 Hz at the intermediate drive (+1.5 %), 54.7 -> 55.8 Hz at the strongest (+2.1 %); default `BallAndStick`: changes below
    0.3 %. The effect grows with the NMDA drive and with the length of the clamped window (`up + τabs`, 2 ms by default).
  Results of Tripod/BallAndStick simulations with spikes are not reproducible bit for bit across 2.0.x and 2.1.0.

**Results change (GABA defaults).** The default somatic and dendritic GABA_A of Tripod/BallAndStick changed to the original Tripod
code (`aquaresima/tripod_neuron` at 8698e1a, `src/TripodNeuron.jl/src/model/synapses.jl:119` and `:124`): E_rev -70 -> -75 mV (soma
and dendrite), somatic τr 0.1 -> 0.3 ms; results change for models using the default synapses (`MilesGabaSoma`, `MilesGabaDend`,
`TripodSomaSynapse`, `TripodDendSynapse`, `TripodDendSynapseMouse`). Unchanged: τd and g0 of both, dendritic GABA_A τr 4.8 / τd 29 /
g0 0.27, dendritic GABA_B (-90 mV, 30, 400, 0.006), all NMDA and the dendritic AMPA. The somatic AMPA default (`DuarteGluSoma`) also follows the
original: τr 0.26 -> 0.25 ms. `TripodPaper` is unchanged (`PaperGabaSoma`, `PaperGabaDend` are now aliases of the defaults).
Standard network (`rate_net.jl`, seeds 7 / 8, soma-clamp-fixed 2.1.0 before -> with the GABA change): Tripod mu_e 0.15: 0.046 / 0.079 ->
0 / 0 Hz; 0.2: 26.34 / 25.81 -> 23.78 / 23.19 Hz (-10 %); 0.3: 55.75 / 55.91 -> 55.31 / 55.43 Hz (-0.8 %); BallAndStick 0.3: 13.90 /
14.19 -> 14.05 / 14.34; 0.4: 22.72 / 22.92 -> 23.10 / 23.32; 0.6: 34.99 / 35.09 -> 35.41 / 35.49 Hz (about +1 %). Tests that encoded the old
values: `precision_populations.jl` (receptor table of the default synapses).

Other changes (no change of results unless stated):
- Dendrite diameter: `d` (default `4um`) in `DendNeuronParameter`, `TripodParameter`, `BallAndStickParameter`, passed to
  `create_dendrite` (`g_ax` ~ d^2, `g_m` ~ d, `C` ~ d). The default reproduces 2.0 exactly.
- Fixed configurations of the paper as `ds` presets: `distal_distal` (400, 400 um), `proximal_proximal` (150, 150), `proximal_distal`
  (150, 400), `distal_proximal` (400, 150: the default of the published code, whose protocols stimulate d1), `soma_only`
  (both dendrites disconnected). **Renamed presets (behaviour change for the old names):** `proximal_distal` (random 150-400 um) is now
  `random_proximal_distal`, `proximal_proximal` (random 150-300 um) is now `random_proximal_proximal`; the old names give the fixed
  lengths above. `proximal` and `all_lengths` are unchanged.
- `create_dendrite`: the 500 um length bound (added without a documented reason in the 2025 import, probably a guard against a length
  given without unit) is replaced by a guard at 1000 um with a message about units; paper Fig. 3 uses 550 um dendrites.
- Mouse synapses: `DuarteGluDend` (dendritic AMPA E 0, tau_r 0.25, tau_d 2 ms, g0 0.73 nS; NMDA tau_r 0.99, tau_d 100 ms, g0 0.159 nS,
  as `DuarteGluDend` of the published code), `TripodDendSynapseMouse` (selected with `dend_syn =`; the default `dend_syn` of `Tripod`
  is unchanged), `MouseNMDA` (b 3.57, k -0.062, the mouse values printed in the paper; the published code does not use them and runs the
  mouse with the human block 3.36 / -0.077, which `TripodDendSynapseMouse` follows).
- NMDA block option `NMDAVoltageDependency(approx = 256)` (default unchanged): `32` is the `exp32` of the published code (block
  0.0225 at -70 mV instead of 0.0160), `64`, or `0` for the exact exponential; `EyalNMDA32` is predefined. Receptor decay option
  `ReceptorSynapse(decay = 64)` (default unchanged): `32`, `256`, `0`. New internal `exp32o` (inputs below -10 give exactly 0 as in
  the original).
- `TripodPaper(; N, physiology = :human | :mouse, config = :distal_proximal, d, VFT, kwargs...)`: a `Tripod` with the parameters of
  `aquaresima/tripod_neuron` at 8698e1a written out in its docstring (AdEx 281 pF / 40 nS / -70.6 / 2 / -50.4 / 4 / 80.5 / 144; spike
  test `V_s >= -50.4 mV` on the potential at the start of the step; 21 mV spike step, 20 mV for 9 steps, 21 refractory steps
  (`up = 1 ms`, `τabs = 2.1 ms` at dt 0.1 ms); initial state at E_L; GABAa -75 mV, soma AMPA tau_r 0.25 / GABAa 0.3 ms; exp32 Mg
  block and synaptic decay; dendritic synaptic current clamped to +-1500 pA). The integration is the split scheme of that code
  (`scheme = PaperScheme()`, new `Tripod` field, default `HeunScheme()`): external current as a kick, axial currents frozen over
  the step, dendrites two-stage with frozen axial current, forward-Euler `w`, soma two-stage with the new `w`, dendrites integrated
  against the stored soma potential during the clamp. Use `dt = 0.1ms` (a warning is issued once for another step). Predefined
  receptor sets of the original: `TripodSomaSynapsePaper`, `TripodDendSynapsePaper`, `TripodDendSynapsePaperMouse`. Against the original
  code on the audit protocols (dt 0.1 ms, identical inputs): subthreshold step and EPSP max |dV| < 1e-3 mV, 1200 pA step 15/15 spikes
  at identical times, frozen Poisson input 35/35 spikes at identical times, Fig. 8 plateaus 71.1 / 58.4 / 28.7 ms (400 / 250 / 150 um)
  identical to the original. Not implemented: `soma_only` routing of dendritic inputs to the soma, `ampa_equivalent`, `BAP_gax`
  (default 1 in the original, 2 only in a revision-figure script).
- Documentation fixes: `ReceptorSynapse`/`MultiReceptorSynapse` (the decay is the `exp64` approximation, not exact; the current uses the
  stage potentials of the Heun method in `Tripod`/`BallAndStick`), `Tripod` (Eq. 1 of the preprint has no g_L on the exponential
  term while the code and the model have it; `Vspike = adex.Vt` does not reproduce the original spike rule), references of the cable
  constants (Eyal et al. 2016, Dasika et al. 2007), of the receptors (Eyal et al. 2018, Miles et al. 1996, Duarte and Morrison) as given
  in the original code.
- Tests: `test/pop/tripod_21.jl` (all of the above, with small reference traces of the original code in `test/data`); the TripodPaper
  case in `threading_synapses.jl`; the reference loops of `multicompartment_update_loop.jl` follow the new clamped period (they were
  the bug-for-bug reference of the axial-only Euler step).
- Validation: `papers/JuliaSNN_publication/validation/tripod_audit` of the JuliaSNN repository (audit, `tripodpaper_check.jl`).
- Test suite: 78323 pass, 1 broken (the `@test_skip` of 2.0.3; 78092 + 1 before: +181 in `tripod_21.jl`, +50 TripodPaper cases in the threading test).

**New option `El_dend`.** `DendNeuronParameter`, `TripodParameter` and `BallAndStickParameter` take `El_dend = nothing`: the leak
reversal potential of the dendrites. `nothing` (default) keeps the behaviour of 1.9.0 and later (dendrites use the somatic `adex.El`,
bit-identical results); a number (mV) gives `create_dendrite(...; El = El_dend)`, so optimisation projects that sample the somatic `El`
can keep the dendritic leak fixed (the original Tripod fixes it at -70.6 mV). The value is read when the population is constructed
(`d1.El`, `d2.El`, `d.El`); changing `adex.El` of an existing population (e.g. `@update!`) moves the somatic leak and the adaptation
coupling `a (V_s - El)` but not the dendritic leak, with or without `El_dend`. `TripodPaper` now passes `El_dend = -70.6mV`, so its
dendritic leak stays at -70.6 mV even if the somatic `El` is changed through `kwargs`.

**Results change (default spike event, all neuron types).** The defaults of `PostSpike` changed: `τabs` 1 -> 2 ms, `τA` 10 -> 30 ms,
`AP_membrane` 10 -> 20 mV (`At = 0`, `up = 1 ms` unchanged), and the default `Vspike` of `Tripod` and `BallAndStick` (predicted-potential spike
detection threshold) changed from -10 to 0 mV, so the spike event is the same everywhere: detection at 0 mV, 20 mV clamp for 1 ms, 2 ms
absolute refractory period. Affects every `IF`, `AdEx`, `Tripod` and `BallAndStick` that relies on the default `PostSpike()` (the refractory
period of IF/AdEx doubles; `τA` matters only for `AdEx`/`Tripod`/`BallAndStick` with `At != 0`; `AP_membrane` and `Vspike` only for the
multicompartment models). The predictive rule is unchanged (`V + dt k2 >= Vspike`); with 0 mV it fires at most one step later than with -10 mV, and
no overflow of the exponential term was found before detection (strongly driven Tripod/BallAndStick, Float32 and Float64, all potentials
finite). `TripodPaper` is unchanged (own `PostSpike`, `Vspike = -50.4`, `PaperScheme`). Code that passes `τabs` explicitly (the published benchmark
harness) is unaffected. Measured, 2.1.0 before -> after (200 neurons, 5 s after 0.5 s, seeds 7 / 8):
  - `Tripod` (`rate_net.jl`, Poisson on d1, d2, soma) mu_e 0.2: 23.79 / 23.20 -> 23.04 / 22.48 Hz; mu_e 0.3: 55.32 / 55.44 -> 52.21 / 52.32 Hz.
  - `BallAndStick` mu_e 0.3: 14.06 / 14.37 -> 13.78 / 14.08 Hz.
  - `IF` (default `IFParameter`, 500 Poisson 15 Hz + 200 Poisson 8 Hz inputs, p = 0.2, mu 3 / 3 on ge / gi): rate 314.5 / 315.1 -> 237.6 / 238.1 Hz;
    mean ISI 3.18 -> 4.21 ms, CV 0.196 -> 0.152.
  - `AdEx` (default `AdExParameter`, same inputs on he / hi, mu 6 / 3): rate 102.9 / 103.1 -> 92.3 / 92.5 Hz; mean ISI 9.71 -> 10.83 ms, CV 0.638 -> 0.571.

## 2.0.3

Smaller `:fire` records, one allocation for a declared duration, provenance from outside the repository.

- `:fire` COO record: neuron ids are stored as `Int32` (`records[:fire][:neurons_buf]`), 8 instead of 12 bytes per
  spike. Spike times, `spiketimes`, `firing_rate` and `record(obj, :fire)` are bit-identical to 2.0.2 for the same
  simulation (checked on a seeded 500-neuron E/I network, 154,824 spikes, against the 2.0.2 code). `_allocate_fire!`
  throws an `ArgumentError` if `N > typemax(Int32)`.
- Files saved with 2.0.2 (`Int64` ids) load unchanged and are read as they are (the readers index with any integer
  type). The next `sim!`/`train!` (or a buffer growth) narrows the loaded buffer to `Int32` before writing to it, so
  a loaded model can continue recording. Nothing is converted at load time.
- `monitor!(...; monitor_time = T)` now sizes the `:fire` buffer at the first allocation, like the dense records:
  `monitor_rate * N * T` spike slots plus a 10 % margin (`monitor_rate` default 20 Hz). In 2.0.2 `:fire` ignored
  `monitor_time` and was sized from the first `sim!` call. For both `:fire` and dense records a later chunk now
  only needs room for its own duration, so a run split into many `sim!`/`train!` chunks allocates once (2.0.2: dense
  records with `monitor_time` extended at every chunk, as less than the whole phase was left). Geometric growth
  with its one warning remains the fallback when no `monitor_time` is given or the estimate is exceeded.
  `clear_records!` starts a new phase.
- `clear_monitor!(::NamedTuple)` skips `Time{Float32}` (`obj isa Time`), no more "Could not clear monitor for Time".
- `get_git_commit_hash(; dir = pwd(), warn = true)` runs git in `dir`. `write_config` (so `save_model`/`SNNsave`)
  records the commit of `commit_dir` if given, else of the active project directory, else of the working directory,
  else `"unknown"` with the warning; processes started outside the repository no longer lose provenance.

## 2.0.2

Compact storage of perturbation records (same change as 1.9.2).

- `perturbation_test(...; add_records = cond)` stored every window as its own `Dict("interval", "data")` under
  `records[:perturbation][var][cond][n]`. With 1,320 presentations x 13 conditions x several variables that is 17,160
  small objects per population and variable, JLD2 files of 35-41 GB and a load that peaked at 83 GB (SNN2AC_optim).
  The windows of one `(variable, condition)` now go to one ragged store: `PerturbationStore` (dense: `N x sum(T)`
  Float32 kept as a flat vector, CSR `offsets` with `length + 1` entries, `tstart`, `tend`, `ids`, `next_id`) or
  `PerturbationSpikeStore` (`:fire`: flat `times` and `neuron`, CSR `offsets`, `tstart`, `tend`, `ids`, `next_id`).
  Both are mutable structs with a `version` field (1) and the same fields in 1.9.2 and 2.0.2. See the docstrings.
- `perturbation_record` returns bit-identical values to the old layout (same window order, clipping, interpolation).
- New exports: `perturbation_windows(obj, var, cond)` (named tuples `(tstart, tend, data)`, data a read-only view,
  insertion order), `compact_perturbation_records!(model_or_obj)`, `PerturbationStore`, `PerturbationSpikeStore`.
  Code that read `entry["interval"]` / `entry["data"]` should call `perturbation_windows`; `store[n]` still returns
  such a dictionary (a copy).
- The old and the new layout never coexist in a working model. Records of the old layout (Dict per window) are not
  read, appended to or edited window by window: a flush, `perturbation_windows`, `perturbation_record` or
  `clear_perturbation_records!(...; n)` that meets one throws an `ArgumentError` naming object, variable and
  condition ("... are in the pre-1.9.2 layout (one Dict per window); convert them once with
  compact_perturbation_records! (then save the model again) ..."). Clearing a whole condition, variable or all
  records still works on old records. Nothing is converted automatically.
- `compact_perturbation_records!(model_or_obj)` is the required one-time migration of existing files: in place, one
  object and one variable at a time with `GC.gc()` between, each store checked bit by bit against the old
  dictionaries before they are dropped, idempotent, returns windows and bytes converted per variable. The old keys
  `n` (gaps allowed) become the `ids`, `next_id` becomes `maximum(n) + 1`; conditions it cannot store (3-D data,
  differing N) throw an `ArgumentError` naming object, variable, condition and `n`. Save the model again afterwards.
- Dense windows with more than two dimensions (matrix-valued variables, size `(N, D, T)`) are refused by the flush
  with an `ArgumentError` naming object, variable, condition and the number of dimensions. They could never be read
  before either (the old reader asserted `Matrix{Float32}`).
- Bug fix: window numbers were `length(dict) + 1`, so after `clear_perturbation_records!(...; n = 2)` of `{1,2,3}`
  the next flush overwrote window 3. Window numbers (`ids`) are now never reused, not even after every window was
  deleted (the empty store stays and keeps its `next_id`); `n` in `clear_*` is that number. Deleting window `n`
  physically removes its columns (dense) or spikes (`:fire`) and shifts the later `offsets`.
- Compatibility: files holding compact records need SNNModels >= 2.0.2 in every process that reads them
  (`perturbation_record` of 2.0.1 and earlier cannot read them). Stores carry a `version` field (1); readers and
  writers throw an `ArgumentError` for another value. Objects with 0 rows and windows with 0 columns work.
- A `:data` file written by 1.9.2 is still refused by `load_data` in 2.0 (its populations use the 1.9 layout); a store
  loaded without SNNModels makes JLD2 reconstruct it with the arrays accessible by field name.
- Not changed: a window of one sample (`T = 1`, e.g. `perturbation_test(model, 1ms)` at 1 kHz) makes
  `perturbation_record` throw an `ArgumentError` from Interpolations, as before.

## 2.0.1

Bug-fix release; STTC values change.

- `STTC` (#86): both trains are restricted to `[t0, t1]` before computing P and T, and T is the length of the union of the
  `[s-Δt, s+Δt]` windows clipped to `[t0, t1]` divided by `t1 - t0` (Cutts & Eglen 2014), without the `2Δt` extension.
  With 800 independent Poisson trains recorded for 6 s and `interval = 3s:5s`, `Δt = 50ms`, 2.0.0 gave |STTC| > 1 for 1-2 %
  of the pairs at 25 Hz and about 25 % at 50 Hz, with -Inf and NaN matrix means; now all values are finite and in [-1, 1].
  Independent 50 Hz trains over 10 s score 0.18 instead of 0.34; at 25 Hz over 60 s the mean is 0.002. A term with
  `P T = 1` is 1 (Elephant convention), so a train against itself gives 1 instead of NaN; trains without spikes in the
  interval give 0. STTC saturates when `Δt` times the rate is about 1 or more.
- `monitor!`: `monitor_rate` carries units like the other rates (`monitor_rate = 50Hz` sizes the spike buffer for 50 Hz;
  in 2.0.0 it sized it for 0.05 Hz). A plain number (above `1kHz` in library units) is an `ArgumentError`.

No other change.

## 2.0.0

Major release with breaking changes in the types of synapses, populations and stimuli, in random streams and in how
plasticity state is read. Packages that depend on SNNModels must move to 2: SNNUtils 1, SNNPlots 1,
SpikingNeuralNetworks 2, CalciumSpike 1. Models saved with 1.9.1 or earlier are refused at load time. Every change, its
consequences, the files it touches and its migration: `CHANGELOG_2.0.0.md`.

### Semantics
- Spikes move as index lists (`SpikeIndex`): scratch per connection, fed by `Identity` and the Poisson populations, and one
  list per integrate-and-fire population, opened after `integrate!` and closed at the end of the step. Custom components
  must not write `pop.fire` inside that window. A failed step is fatal: nothing closes the window after an exception
  (debugging: `SNNModels._retire_all_spikes!(P)`).
- Stimuli log the `Identity` neurons they write, so a stimulus-driven `Identity` updates sparsely (`release_input!`).
- Delays use a ring buffer and are rounded up to whole steps (`ceil(delay / dt)`); exact at `dt` such as 0.1 ms, where
  1.9.1 was often one step late. A common delay is stored once; without plasticity it delays the spike list, so `W` is
  read at arrival.
- Poisson stimuli and populations sample one random number per spike: same laws, different random streams.
- Plasticity state is stored lazily: direct reads of traces return stored values; use `plasticity_value`,
  `trace_values`, `sync_traces!`. Recorded `u`, `x` of the event Markram rules are now values at the sampling time.
- `vSTDPParameter` is event-driven with deferred weights (read `plasticity_value(syn, :W)`); the 1.9.1 rule is
  `vSTDPDenseParameter`. STDP weights differ from 1.9.1 by Float32 rounding.
- Plasticity rules are type parameters: `with_plasticity`, `without_plasticity`, `change_plasticity` install a rule of
  another type; `update_plasticity!` / `change_plasticity!` accept only the same type. `NoSTP()` resets the efficacy to 1.
- Precision follows the population type (`VFT = Vector{Float64}`); `float_type`, `convert_precision`, `Time{FT}`.
- `sim!` / `train!` flush subnormals to zero (`flush_subnormals = true`).
- Fixes: `Tripod` / `BallAndStick` use `param.physiology`; short state vectors raise `DimensionMismatch`; an out-of-range
  `indices[:fire]` is an `ArgumentError`; `compose` works with OrderedCollections 2.0.

### Structs, functions and files
- New type parameters and fields in `SpikingSynapse` (`J`, `index`, `ρ` empty until needed: `ensure_transpose!`,
  `efficacy`, `materialize_efficacy!`), `SpikingSynapseDelayParameter`, `SpikeTimeStimulus`, `PoissonStimulus`,
  `PoissonStimulusLayer`, `Identity`, the nine integrate-and-fire populations and the Poisson populations. Keyword
  construction is unchanged.
- Removed: `iSTDPTime` (could not run), the export of `convolve` (never defined), and files not loaded since 1.x
  (Multipod, IF_CANAHP, AdExMultiTimescale, `variable_inputs.jl`, `CaRule.jl`, `dump.jl`).
- New exports: `with_plasticity`, `without_plasticity`, `change_plasticity`, `plasticity_value`, `trace_values`,
  `sync_traces!`, `vSTDPDenseParameter`, `vSTDPDenseVariables`, `float_type`, `convert_precision`, `release_input!`,
  `check_loaded_model`, threading controls (`neurons_per_thread` and related, `foreach_chunk`, `ChunkPtr`).
- `load_model`, `load_data`, `SNNload` refuse files written with an older layout (`check_loaded_model`).
- 13 unused dependencies removed (Documenter among them); Polyester added.

### Performance (results unchanged unless stated above)
- Vectorised, branchless neuron and synapse loops, bit-identical to 1.9.1 in Float32: 1.3x to 9x per model.
- Event-driven and lazy plasticity at O(spikes); event vSTDP 50x faster than the dense rule at 1e4 synapses.
- Synapse arrays 29.2 to 9.2 bytes per synapse; no allocation per step; spike recording from the spike lists.
- Opt-in thread parallelism of the population updates (`neurons_per_thread`, off by default, bit-identical).
- Balanced E/I LIF network (K = 100, one core): 1.79 to 0.109 s per simulated second at N = 1e4, at the level of Auryn
  and Brian2 (cpp_standalone) in this benchmark. Peak RSS of the Julia process is about 800 MB.
