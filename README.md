<div align="center">
    <img src="https://github.com/JuliaSNN/SpikingNeuralNetworks.jl/blob/main/docs/src/assets/SNNLogo.svg" alt="SpikingNeuralNetworks.jl" width="200">
</div>

<h2 align="center"> Models, types, and functions for Julia SpikingNeuralNetworks.jl 
<p align="center">
    <a href="https://github.com/JuliaSNN/SNNModels.jl/actions">
    <img src="https://github.com/JuliaSNN/SNNModels.jl/workflows/CI/badge.svg"
         alt="Build Status">
  </a>
  <a href="https://juliasnn.github.io/SpikingNeuralNetworks.jl/dev/">
    <img src="https://img.shields.io/badge/docs-stable-blue.svg"
         alt="stable documentation">
  </a>
  <a href="https://opensource.org/licenses/MIT">
    <img src="https://img.shields.io/badge/License-MIT-yelllow"
       alt="bibtex">
  </a>

</p>
</h2>


# SNNModels

SNNModels needs Julia 1.13.4 or later (since version 2.8; version 2.7 runs on Julia 1.12). A fault of Julia 1.13.0 to 1.13.3 can corrupt the memory of a program.

The package is the Base package of [SpikingNeuralNetworks.jl](https://github.com/JuliaSNN/SpikingNeuralNetworks.jl). It contains model types and core functionalities for the SpikingNeuralNetworks.jl ecosystem.

## Documentation

The package defines models and parameters for `Population`, `Connection`, and `Stimulus`:

- `Population <: AbstractPopulation`
- `Connection <: AbstractConnection`
- `Stimulus <: AbstractStimulus`
- `PopulationParameter <: AbstractPopulationParameter`
- `ConnectionParameter <: AbstractConnectionParameter`
- `StimulusParameter <: AbstractStimulusParameter`
- `Spiketimes = Vector{Vector{Float64}}`.

Populations, connections, and stimuli are defined under the respective folders in `src`

Under `src/utils`, the package defines macros and functions that support the functionalities of the SpikingNeuralNetwork.jl ecosystem:

- `structs.jl` defines the abstract model types.
- `main.jl` defines the `sim!` and `train!` functions that run the network simulations. 
- `io.jl` defines functions to save and load models using `.jld2` format.
- `record.jl` implements the recording of the model's variables during simulation time.
- `macros.jl` implements useful macros to define model types and update parameter structs.
- `spatial.jl` defines functions to create spatial network arrangements.
- `unit.jl` defines convenient shortcuts for the unit system (ms, mV, pA, pF, nS, cm).
- `util.jl` defines `compose` and functions that inspect and change a model.
- `sparse_matrix.jl` defines functions to manipulate sparse matrix representations.

## Functioning

The library uses multiple dispatch to run models made of `AbstractPopulation`s, `AbstractConnection`s and `AbstractStimulus` objects.
A network is assembled with `compose` and simulated with `sim!` or `train!`, for a duration in ms:

```julia
using SNNModels
@load_units

E = IF(N = 100, name = "E")
EE = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 0.5), LTPParam = STDPGerstner())
noise = Stimulus(PoissonFixed(rate = 2kHz), E, :ge)

model = compose(; E, EE, noise)
monitor!(E, :fire)
sim!(model, 100ms)                                      # weights frozen
train!(model, 100ms)                                    # weights learn
```

`sim!` propagates spikes with frozen weights; `train!` also calls `update_traces!` and `plasticity!` (STDP, iSTDP, vSTDP, STP). A synapse with an
`LTPParam` does not learn under `sim!`. Both also take the vectors of the components, with keywords for the duration and the time step
(here with a new clock):

```julia
sim!([E], [EE], [noise]; duration = 100ms, dt = 0.125ms)
```

Every presynaptic population must be in the run with its connections, and every component is given once.

### Several threads and processes

One network runs on several threads with `parallel`: it is split into partitions, one per thread, and the results are those of the serial run.

```julia
advice = advise(model)                                  # measures copies of the model and prints what suits it
sim!(model, 10s; parallel = advice)
sim!(model, 10s; parallel = Threads.nthreads())         # or by hand: at most the threads of Julia (`julia -t 8`)
```

- `advise` says whether Julia has too few threads or more than the model needs, and whether several MPI processes are worth it. `parallel = :auto` does this inside
  the run, if the run is long enough.
- `exchange = :block` exchanges the spikes once per smallest delay instead of in every step. All synapses must have a delay
  (`delay_dist`). The period is chosen to divide the run; for `SNNModels.partition` every run must be a multiple of it, and `D = 8` sets it to 8 steps.
- `streams = :independent`: with random input to every neuron (`PoissonStimulus`, `CurrentNoise`), the default `:replay` repeats all the random numbers in every
  partition, to give the spikes of the serial run. With `:independent` each partition draws its own: faster, other spikes, the same statistics.

On several nodes, every MPI process builds its part of one model. Only the first process holds the model:

```julia
using SNNModels, MPI                                    # mpirun -n 2 julia -t 40 script.jl
transport = mpi_transport()
first_process = MPI.Comm_rank(MPI.COMM_WORLD) == 0
model = first_process ? build_model() : nothing         # `build_model`: a function of yours that returns a model
pm = SNNModels.partition(model, 80; dt = 0.125ms, exchange = :block, streams = :independent, transport)
sim!(pm, 10s)
gather!(pm)                                             # the state and the records are back in `model`
```

### New models

A component is a struct with the fields `id`, `name`, `param`, `records` and, for connections and stimuli, `targets`; populations also have `N` and, if
they spike, `fire`. In each step the library calls the methods below, first for the stimuli, then for the populations, then for the connections. `T` is the
clock (`get_time(T)`, in ms).

| Supertype | Under `sim!` and `train!` | Only under `train!` (after the first) |
|---|---|---|
| `AbstractStimulus` | `stimulate!(s, param, T, dt)` | |
| `AbstractPopulation` | `integrate!(p, param, dt)` | `plasticity!(p, param, dt, T)`: optional |
| `AbstractConnection` | `forward!(c, param, dt, T)`, or `forward!(c, param)` | `plasticity!(c, param, dt, T)` |

```julia
import SNNModels: AbstractPopulation, AbstractPopulationParameter, integrate!
import SNNModels: AbstractConnection, AbstractConnectionParameter, forward!, plasticity!
import SNNModels: AbstractStimulus, AbstractStimulusParameter, stimulate!

# a population of leaky integrators
Base.@kwdef struct LeakyParameter <: AbstractPopulationParameter
    τ::Float32 = 20ms
end
Base.@kwdef struct Leaky <: AbstractPopulation
    N::Int = 10
    id::String = "leaky"
    name::String = "Leaky"
    param::LeakyParameter = LeakyParameter()
    x::Vector{Float32} = zeros(Float32, N)              # state
    g::Vector{Float32} = zeros(Float32, N)              # input of the step
    records::Dict = Dict()
end
function integrate!(p::Leaky, param::LeakyParameter, dt::AbstractFloat)
    p.x .+= dt .* (p.g .- p.x) ./ param.τ
    p.g .= 0
end

# one-to-one connections with a Hebbian rule
Base.@kwdef struct OneToOneParameter <: AbstractConnectionParameter
    η::Float32 = 1f-3
end
Base.@kwdef struct OneToOne <: AbstractConnection
    pre::Leaky
    post::Leaky
    w::Vector{Float32} = ones(Float32, pre.N)
    id::String = "one_to_one"
    name::String = "OneToOne"
    param::OneToOneParameter = OneToOneParameter()
    targets::Dict = Dict(:fire => pre.id, :post => post.id)   # ids of the presynaptic and postsynaptic population
    records::Dict = Dict()
end
forward!(c::OneToOne, param::OneToOneParameter) = (c.post.g .+= c.w .* c.pre.x)
function plasticity!(c::OneToOne, param::OneToOneParameter, dt::AbstractFloat, T::Time)
    c.w .+= param.η .* dt .* c.pre.x .* c.post.x
end

# a constant input
Base.@kwdef struct DriveParameter <: AbstractStimulusParameter
    amplitude::Float32 = 1
end
Base.@kwdef struct Drive <: AbstractStimulus
    post::Leaky
    id::String = "drive"
    name::String = "Drive"
    param::DriveParameter = DriveParameter()
    targets::Dict = Dict(:post => post.id)
    records::Dict = Dict()
end
stimulate!(s::Drive, param::DriveParameter, T::Time, dt::AbstractFloat) = (s.post.g .+= param.amplitude)

A, B = Leaky(id = "A"), Leaky(id = "B")
AB, drive = OneToOne(pre = A, post = B), Drive(post = A)
sim!([A, B], [AB], [drive]; duration = 200ms)           # A.x and B.x approach 1
train!([A, B], [AB], [drive]; duration = 100ms)         # AB.w grows
```

## Plasticity rules

Long-term plasticity rules are passed to `SpikingSynapse` with the `LTPParam` keyword and run under `train!`.

| Rule | Description |
|---|---|
| `STDPGerstner` | additive pair STDP, all-to-all, signed amplitudes `A_pre`, `A_post` (default `A_post < 0`) |
| `STDPTriplet` | minimal triplet rule of Pfister & Gerstner (2006), all-to-all (Auryn `MinimalTriplet`) |
| `STDPWeightDependent` | soft-bound pair STDP of Gütig et al. (2003) (Auryn `STDPwd`) |
| `STDPConfavreux2025` | pair STDP with rate terms |
| `STDPMexicanHat`, `STDPSymmetric`, `STDPAntiSymmetric` | Mexican-hat kernel (net potentiation) / structured inhibition, kernels with zero integral at the defaults (Euler traces) |
| `iSTDPRate`, `iSTDPPotential` | inhibitory STDP of Vogels et al. (2011) |
| `vSTDPParameter`, `vSTDPDenseParameter` | voltage-based STDP of Clopath et al. (2010), event-driven (default, lazy weights: `plasticity_value(syn, :W)`) and clock-driven reference |

The trace-based pair and triplet rules are event-driven with Auryn's ordering (pre spike: LTD
from the postsynaptic trace over outgoing synapses; post spike: LTP from the presynaptic trace
over incoming synapses; traces read before the current step's spikes). They agree with Brian2
(2e-6) and Auryn (2e-7). Details: `src/connections/sparse_plasticity/STDP_kernels.jl`.

## Release notes: 1.8.4

- **Bug fix, `get_git_commit_hash`.** Outside a git repository (e.g. cluster jobs run from a
  copied directory) it threw, so `write_config` aborted the run. It now warns once and records
  `"unknown"`; `GIT_DIR`/`GIT_WORK_TREE` are still honoured.

## Release notes: 1.8.3

- **Bug fix, `CurrentStimulus` on a neuron subset.** With `CurrentNoise` and a `neurons` subset
  whose ids exceed `length(neurons)` (e.g. `neurons = 51:100` on a 100-neuron population), the
  random cache was indexed by neuron id and read past its end: wrong noise values without bounds
  checking, a `BoundsError` with it. `neurons = :ALL` was not affected.
- **Bug fix, `MultiReceptorSynapse(syn)`.** The positional constructor referenced undefined names;
  it now matches the keyword form `MultiReceptorSynapse(; syn)`.
- **Clean-up, `SomaNMDA`.** A first definition with `b = 3.57, k = -0.062` was always overridden by
  `NMDAVoltageDependency()` (`b = 3.36, k = -0.077`); the dead definition is removed. The effective
  value is unchanged.

## Release notes: 1.8.2

- **Bug fix, iSTDP.** In `iSTDPRate` (and the former `iSTDPTime`) the potentiation at a
  postsynaptic spike was applied to the wrong synapses (a `@turbo` loop with a reassigned loop
  variable). Affected: SNNModels 1.5.0 - 1.8.1 and SpikingNeuralNetworks.jl 1.0.0 onwards.
  Results obtained with these versions change; rerun simulations that used them.
- **Behaviour change, `STDPGerstner`.** The amplitudes `A_pre`/`A_post` were applied twice
  (effective `A^2`, sign lost). They are now applied once, and the default `A_post` is `-1e-4`.
- **New rules:** `STDPTriplet`, `STDPWeightDependent`.
- **Behaviour change, `sparse_matrix`.** Built directly in CSC form (no dense `Npost x Npre`
  matrix); seeded networks no longer reproduce earlier realisations (identical statistics);
  autapses are removed structurally. The old generator is `SNNModels.sparse_matrix_dense_legacy`.
- **Float32 by default, Float64 by the population type.** Synaptic data (weights, delays, STP `ρ`, plasticity state) take the
  precision of the target population at the constructor boundary: `Identity(N = 10, VFT = Vector{Float64})` or
  `IF(N = 10, VFT = Vector{Float64})` make everything built on them `Float64` (see `float_type`).
- Event-driven STDP is 18-83x faster than the clock-driven implementation (see `claude/performance.md`).
