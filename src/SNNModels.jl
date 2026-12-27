"""
    SNNModels

Core library of the JuliaSNN ecosystem: neuron population models, synapse and receptor models,
connections with long- and short-term plasticity, metaplasticity, stimuli, recording, analysis
and input/output utilities.

A network is a `NamedTuple` assembled with `compose` (fields `pop`, `syn`, `stim`, `name`,
`time`) and simulated with `sim!` (no plasticity) or `train!` (plasticity active). Quantities
are plain `Float32` in the unit system loaded by `@load_units` (ms, mV, pA, pF, nS, cm).
Users normally load it through `SpikingNeuralNetworks`, which re-exports it as
`SNN.SNNModels`.
"""
module SNNModels

using DrWatson
import Dates: now
using JLD2
using LinearAlgebra
using SparseArrays
using UnPack
using Random
using Logging
using ProgressBars
using LoopVectorization
using ThreadTools
using Polyester
using Distributions
using Graphs, MetaGraphs

include("utils/macros.jl")
include("utils/unit.jl")
include("utils/structs.jl")
include("time/user_times.jl")
include("time/clock.jl")
include("time/set_back.jl")
include("utils/het.jl")
include("utils/neuron_ids.jl")
include("utils/exp_approx.jl")
include("utils/threading.jl")
include("utils/subnormals.jl")
include("utils/prefetch.jl")
include("populations/populations.jl")
include("connections/connections.jl")
include("stimuli/stimuli.jl")

include("utils/util.jl")
include("utils/copying.jl")
include("utils/io.jl")
include("utils/io_folders.jl")
include("utils/io_upgrade.jl")
include("utils/graph.jl")
include("utils/record.jl")
include("utils/main.jl")
include("utils/threading_tuner.jl")
include("utils/sparse_matrix.jl")
include("utils/spatial.jl")
include("utils/perturbation.jl")
include("time/records_set_back.jl")
include("partition/partition.jl")
include("analysis/spikes.jl")
include("analysis/populations.jl")
include("analysis/targets.jl")

end
