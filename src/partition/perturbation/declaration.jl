#=
Declaration that a `perturbation!` acts neuron by neuron, so that every partition can call it on its own neurons.

Inputs    the function of the user.
Outputs   `LocalPerturbation`, a function with the same keywords, for the serial and the partitioned runs.
=#

"""
    LocalPerturbation(f)

Declare that `f`, a `perturbation!` of [`sim!`](@ref) or [`train!`](@ref), is local: what it does to a neuron, to a synapse or to a stimulus depends only on
the time and on the state of this neuron (for a synapse, of its postsynaptic neuron too). `LocalPerturbation(f)` is called as `f`, also in a serial run. A run
with several partitions accepts only such a function (`exchange = :in_step`; with `:block` it is an `ArgumentError`): every partition calls it before each step,
and before the sample at time 0, with the same `t`, `dt` and `start_time` as the serial loop. The results are those of the serial run.

# What the function is given
`P`, `C`, `S` hold the pieces of the partition, at the positions of the model: the slices of the populations, with their own `N`, the synapses that end on them,
and their stimuli. Give the changes for all the neurons, `p.v .= ...`: a list such as `p.v[1:50]` means other neurons in every partition. Two cases differ:
- a population that draws random numbers and is updated whole in every partition (`PoissonPopulation` and the others with `streams = :replay`) is given whole;
- the stimuli have types of their own with the fields `param`, the targets, and for a layer `W`: `set_active!`, `set_variable!`, `set_intervals!` work.
  A `BalancedStimulus` with `streams = :replay` is a `ReplayedBalancedStimulus`, without the state `r` and `noise` (the rate of its input): reading them is a
  `FieldError`; its `param`, `ge` and `gi` are there.
At the position of a turnover rule (`MetaPlasticity` with `RandomTurnover` or `ActivityDependentTurnover`) there is a `TurnoverSlot`, with `name` and `param` only:
the synapse that it rewires is at its own position in `C`, and the other fields of the rule (`synapse`, `p_rewire`, ...) are a `FieldError`.
The vectors of a presynaptic population in a connection (`fireJ`, `rJ`) are read-only. Change arrays in place (`p.v .= x`, not `p.v = x`); a parameter may be
replaced. The model is available through `P`, `C`, `S` only: the objects that the function captures are those of the original model, which stay at the start of
the run. The delays, the connectivity and the monitors cannot be changed.

# Errors
The declaration is checked during a run with several partitions; every one of these is an `ArgumentError`:
- at every call: a random number drawn from the default generator, a component put in the place of another one, input written into an `Identity` whose update
  follows its stimuli;
- at the first call, and at the first call that changes something: the function is applied to a copy of the whole model and to a copy of every partition,
  which must agree bit for bit; otherwise the error names the component and the field. The copies have the state of the original model at the start of the run,
  with small different values added to every neuron and synapse, so that a mean over the neurons shows also where all of them are equal;
- before the run, an object of the model that the function holds, and after it, a change of the original model.
An exception in `f` stops all the partitions and is thrown by the run.

# What is not detected
- a later change of another kind than the first one, e.g. a local change at 10 ms and a mean over the neurons at 20 ms;
- a first change that touches a few entries only: the function is compared when a change is seen, and of an array with more than 128 entries only a part is looked
  at. In a population this is the first neuron of the partition, its last one, and every 47th in between, starting at another one at every step: a change of all the
  neurons, of 47 neighbours or of `v[1:50]` is seen at once, one of a single neuron that is repeated at every step within 47 steps, and one that is made once may
  be missed. In a synapse, a rule or a stimulus it is the first value, the last one and about 16 in between (weights, traces): a change of all the values, or of
  those of most neurons, is seen;
- a dependence on other neurons that shows only in a state that the network reaches later (`any(p.fire)` in a network that is silent at the start);
- a counter, a flag or a generator of the function, or a global variable that it only reads;
- a change of the records.

# Several calls per step
The partitions call the function at the same time, from several threads, and a checked call runs it again on the copies. A log or a counter that the
function shares needs a lock or an atomic, and holds more entries than after a serial run. The two checks copy and partition the model, which takes the time and
the memory of a call of [`partition`](@ref); until the first change every call also compares a part of the state before and after it.

# Example
```julia
using SNNModels
@load_units
E = IF(N = 1000)
input = Stimulus(PoissonLayer(10Hz; N = 1000), E, :ge; conn = (p = 0.1, μ = 2.0))
model = compose(; E, input)

# hyperpolarise all neurons from 100 to 200 ms
hyperpolarise = LocalPerturbation((; P, t, _...) -> (100 <= t < 200 && (P[1].v .-= 0.1f0)))
pm = SNNModels.partition(model, 4; dt = 0.125ms)
sim!(pm, 300ms; perturbation! = hyperpolarise)      # as `sim!(model, 300ms; perturbation! = hyperpolarise)`
```
"""
struct LocalPerturbation{F}
    f::F
end
(q::LocalPerturbation)(; kwargs...) = q.f(; kwargs...)

export LocalPerturbation
