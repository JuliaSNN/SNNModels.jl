
@doc raw"""
    SpikingSynapseParameter()

Parameter of a `SpikingSynapse` without transmission delays (no fields). Selects the
`forward!` method that adds ``W_{ij}\,\rho_{ij}`` to the target in the same step in which
the presynaptic neuron fires.
"""
struct SpikingSynapseParameter <: AbstractSpikingSynapseParameter end

@doc raw"""
    SpikingSynapseDelayParameter(; delaytime)

Parameter of a `SpikingSynapse` with per-synapse transmission delays (not exported; built by
the `SpikingSynapse` constructor when `delay_dist` is given). Each delay is rounded up to whole
steps, `ceil(delay / dt)`, at the first `forward!` and whenever `dt` changes; a delay that equals a whole number of steps up to the rounding error of `Float32` is
that number of steps. To change the delays use [`set_delays!`](@ref): a write to `delaytime` after the first step has no effect until `dt` changes.
If a new `dt` changes the number of steps of any delay, the spikes in flight are
dropped; otherwise they arrive after the same number of steps. The delay of a removed synapse counts too, as long as an increment that it sent can be in `buffer`.

One delay common to all synapses: the spike lists of the last steps wait in a ring, and the list that arrives is delivered with the
weight ``W_{ij}`` and the efficacy ``\rho_{ij}`` of the arrival step; the plasticity rules read the same list (`arrival/spike_ring.jl`).
One delay per pair: a spike is put in the queue of the arrival step of each of its synapses, delivered with the weight of this step and with the efficacy
computed at its emission; the plasticity rules read the same queues (`arrival/arrival_events.jl`). Without plasticity rule, and if no normalisation, scaling or
turnover acts on the synapse, the weights are taken as constant while a spike is in flight: the increments ``W_{ij}\,\rho_{ij}``, evaluated at emission, wait in a
ring buffer indexed by arrival step. If such a synapse is rewired (`update_sparse_matrix!`), they still arrive at their old targets.
For weights that you change yourself during a run, call `SNNModels.expect_weight_changes!(c)`.

# Fields
- `delaytime::Vector{FT}`: delay of each synapse (ms) in the CSC order of `W`, or one value common to all synapses.
- `delaysteps::Vector{UInt16}`: the same in steps of the `dt` of the last `forward!`; empty after a rewiring, until the next `forward!`. The longest delay is 65535
  steps (6.5 s at `dt` = 0.1 ms, 655 ms at 0.01 ms); a longer one is an `ArgumentError` at the step that would use it.
- `buffer::Matrix{FT}`: `Npost x nslots` ring of pending increments, indexed from `pos` (one delay per pair and constant weights; no rows otherwise). `nslots` is
  `max(delaysteps) + 1`, or more if increments with a longer delay were pending when the synapse was rewired. It then stays so until the next rewiring or new `dt`.
- `dt::Vector{FT}`: the step `delaysteps` was computed for (`NaN` before the first `forward!`).
- `pos::Vector{Int}`: ring slot (0-based) of the current step.
- `spike_ring::Vector{Vector{Int32}}`: spike lists of the last `nslots` steps, this one included (empty if the increments wait in `buffer`).
- `drain::Vector{Int}`: steps left to deliver the increments of `buffer` after a change from the buffer to the spike lists.
- `stored::Bool`: whether the spikes of the present step are in the ring, which has not turned yet; `false` between two steps.
- `flags::Vector{Bool}`: scratch of `arriving_flags`.
- `efficacy_ring::Vector{Vector{FT}}`: efficacy of every spike in `spike_ring` (one delay per pair and a short-term rule).
- `weights_change::Bool`: whether something else than a plasticity rule changes the weights (`expect_weight_changes!`).
- `pair_traces::Bool`: whether the long-term rule has one presynaptic trace per synapse (one delay per pair).
- `idle::Int`: steps in which the short-term state does not advance yet, in a partition that gets the spikes late (`src/partition/arrival_state.jl`); 0 otherwise.
- `removed_delays::Vector{FT}`, `removed_steps::Vector{Int}`: delays (ms) of removed synapses whose increments can still be in `buffer`, and the number of steps
  until the last of them has arrived.
- `events::ArrivalEvents`: queues of the spikes in flight, which follow from the other fields (made again when a model is loaded).
"""
SpikingSynapseDelayParameter

const SpikeRing = Vector{Vector{Int32}}   # spike lists of the last steps (arrival/spike_ring.jl)
@snn_kw mutable struct SpikingSynapseDelayParameter{VFT = Vector{Float32}, VST = Vector{UInt16}, MFT = Matrix{Float32}, VPT = Vector{Int}} <: AbstractSpikingSynapseParameter
    delaytime::VFT
    delaysteps::VST = UInt16[]
    buffer::MFT = zeros(eltype(delaytime), 0, 1)
    dt::VFT = [eltype(delaytime)(NaN)]
    pos::VPT = [0]
    spike_ring::SpikeRing = Vector{Int32}[]
    drain::VPT = [0]
    stored::Bool = false
    flags::VBT = Bool[]
    efficacy_ring::Vector{VFT} = Vector{typeof(delaytime)}()
    weights_change::Bool = false
    pair_traces::Bool = false
    idle::Int = 0
    removed_delays::VFT = similar(delaytime, 0)
    removed_steps::VPT = Int[]
    events::ArrivalEvents{VFT} = ArrivalEvents{typeof(delaytime)}()
end

# Delay in steps of `dt`, rounded up. A delay given as `k * dt` in Float32 is off by up to `k * eps(Float32)` steps (half of it from the delay, half from `dt`);
# twice this is the tolerance, at least 1e-4 steps. Above 2^21 steps, where a Float32 delay does not resolve the steps any more, it stays at half a step. `Stored` is the type in which the steps are kept: a delay that
# it cannot hold is an error, as the conversion would make another delay of it. The result is an `Int`, for the arithmetic of the ring slots.
@inline function _delay_in_steps(::Type{Stored}, delay::Real, dt::AbstractFloat) where {Stored<:Integer}
    quotient = Float64(delay) / Float64(dt)
    tolerance = clamp(2 * quotient * eps(Float32), 1e-4, 0.5)
    steps = ceil(quotient - tolerance)
    # an `Int` limit: compared exactly with a float; the comparison is false for NaN
    steps <= Int(typemax(Stored)) || _refuse_long_delay(Stored, delay, dt, steps)
    return max(0, unsafe_trunc(Int, steps))
end
_delay_in_steps(delay::Real, dt::AbstractFloat) = _delay_in_steps(Int32, delay, dt)     # multi-receptor synapses

@noinline function _refuse_long_delay(::Type{Stored}, delay, dt, steps) where {Stored}
    count = isfinite(steps) && steps < typemax(Int) ? Int(steps) : steps
    throw(ArgumentError("a synaptic delay of $delay ms is $count steps of $dt ms: a delay has at most $(Int(typemax(Stored))) steps. Use a shorter delay or a longer time step."))
end

# type in which a synapse keeps its delays in steps
_steps_type(param::SpikingSynapseDelayParameter) = eltype(param.delaysteps)
_steps_type(param) = Int32

# A new time step that changes the delay in steps of a synapse: the arrival steps of the spikes in flight no longer exist.
function _drop_spikes_in_flight!(param::SpikingSynapseDelayParameter)
    empty!(param.spike_ring)
    empty!(param.efficacy_ring)
    param.buffer = zeros(eltype(param.buffer), size(param.buffer))
    _forget_removed_delays!(param)
    return nothing
end

# Whether every delay has the same number of steps with `dt` as with the last time step, so that the spikes in flight keep their arrival steps. The delays are
# those of the present synapses, also after a rewiring, and those of removed synapses with increments in flight, which arrive although the synapse is gone.
function _keeps_delay_steps(param::SpikingSynapseDelayParameter, dt::AbstractFloat)
    last_dt = param.dt[1]
    (isnan(last_dt) || last_dt == dt) && return true              # `NaN`: no step yet
    same_steps(delay) = _delay_in_steps(Int, delay, last_dt) == _delay_in_steps(Int, delay, dt)
    return all(same_steps, param.delaytime) && all(same_steps, param.removed_delays)
end

# The synapses have been rewired: their delays in steps are computed at the next step. `dt` stays, it is the time step of the spikes in flight.
_forget_delay_steps!(param::SpikingSynapseDelayParameter) = (empty!(param.delaysteps); nothing)

# Round the delays to steps of `dt` (up) and size the ring buffer; a no-op while `dt` and the delays are unchanged.
function _delay_steps!(param::SpikingSynapseDelayParameter, dt::AbstractFloat, Npost::Int)
    @unpack delaytime, delaysteps = param
    (param.dt[1] == dt && length(delaysteps) == length(delaytime)) && return nothing
    Stored = _steps_type(param)
    # before anything changes: a delay that does not fit leaves the synapse, with its spikes in flight, as it is
    isempty(delaytime) || _delay_in_steps(Stored, maximum(delaytime), dt)
    _keeps_delay_steps(param, dt) || _drop_spikes_in_flight!(param)
    resize!(delaysteps, length(delaytime))
    for s in eachindex(delaytime)
        delaysteps[s] = _delay_in_steps(Stored, delaytime[s], dt)
    end
    nslots = Int(isempty(delaysteps) ? 0 : maximum(delaysteps)) + 1
    # another longest delay, after a rewiring: what is in flight moves to rings of the new size
    if _has_pair_delays(param)
        nslots = max(nslots, _columns_in_flight(param))
        size(param.buffer, 2) == nslots && length(param.spike_ring) in (0, nslots) || _move_in_flight!(param, nslots)
    elseif size(param.buffer, 2) != nslots
        param.buffer = zeros(eltype(param.buffer), 0, nslots)                                     # rows: _delay_buffer!
    end
    param.events.valid = false
    param.pos[1] = clamp(param.pos[1], 0, nslots - 1)
    param.dt[1] = dt
    return nothing
end

# Delays given by the user: finite or not is checked with `dt` (`_delay_in_steps`), a negative one is an error here
function _check_delay_values(delays)
    k = findfirst(d -> !(d >= 0), delays)
    isnothing(k) || throw(ArgumentError(
        "synaptic delays must be non-negative: found $(delays[k]) ms"))
    return delays
end

@snn_kw mutable struct SpikingSynapse{
                VIT = Vector{Int32},
                VFT = Vector{Float32},
                SYNP <: AbstractSpikingSynapseParameter,
                LTPP <: LTPParameter,
                STPP <: STPParameter,
                LTPV <: PlasticityVariables,
                STPV <: PlasticityVariables,
                GT = Vector{Float32}
                } <: AbstractSpikingSynapse
    id::String = randstring(12)
    name::String = "SpikingSynapse"
    param::SYNP = SpikingSynapseParameter()
    LTPParam::LTPP = NoLTP()
    STPParam::STPP = NoSTP()
    LTPVars::LTPV = NoVariables()
    STPVars::STPV = NoVariables()
    rowptr::VIT # row pointer of sparse W
    colptr::VIT # column pointer of sparse W
    I::VIT      # postsynaptic index of W
    J::VIT      # presynaptic index of W
    index::VIT  # index mapping: W[index[i]] = Wt[i], Wt = sparse(dense(W)')
    W::VFT  # synaptic weight
    ρ::VFT  # short-term plasticity
    fireI::VBT # postsynaptic firing
    fireJ::VBT # presynaptic firing
    v_post::VFT
    g::GT   # target variable of `post`: a Vector, or the receptor matrix of a multi-receptor synapse
    targets::Dict = Dict()
    records::Dict = Dict()
    pre_spikes::SpikeIndex = SpikeIndex(length(fireJ)) # indices of the presynaptic spikes of the step
    post_spikes::SpikeIndex = SpikeIndex(length(fireI)) # indices of the postsynaptic spikes of the step
    chunkptr::ChunkPtr = ChunkPtr() # sub-row pointers for the threaded forward!/plasticity (built on first use)
end

@doc raw"""
    SpikingSynapse(pre, post, sym, comp = nothing; conn, delay_dist = nothing, dt = 0.125f0,
                   LTPParam = NoLTP(), STPParam = NoSTP(), name = "SpikingSynapse")

Sparse synapse that propagates the spikes of `pre` to the target variable `sym` (and
compartment `comp`) of `post`.

# Transmission
At every step (`forward!`, called by both `sim!` and `train!`), for every presynaptic neuron
``j`` with `pre.fire[j] == true` and every stored synapse ``(i, j)``:
```math
g_i \leftarrow g_i + W_{ij}\,\rho_{ij}
```
where ``g`` is the postsynaptic variable resolved by `synaptic_target(targets, post, sym, comp)`
(for generalized IF models the generic mapping of `get_synapse_symbol` sends `:ge`/`:he` to
the receptor array `:glu` and `:gi`/`:hi` to `:gaba`; other symbols are used as given), ``W_{ij}`` is the weight and ``\rho_{ij}`` the
short-term efficacy (1 without STP). The units of ``W`` are the units of the target variable
(e.g. nS for conductances, pA for current synapses); ``W`` is added once per spike, the
postsynaptic model then integrates the target.

With `delay_dist`, every synapse has a fixed delay ``d_{ij}`` (ms), rounded up to whole steps (see `SpikingSynapseDelayParameter`).
The delay is axonal: the presynaptic spike reaches the synapse ``d_{ij}`` after its emission, and the increment is added to ``g_i`` at
this arrival step.

# Plasticity and delays
The plasticity rules, long-term and short-term, see a presynaptic spike when it arrives at the synapse, and a postsynaptic spike at once.
With a delay ``d`` the synapse behaves as without delay for a presynaptic spike train shifted by ``d``: the pairing interval of STDP is
``t_{post} - (t_{pre} + d)``. The weight and the efficacy that are delivered are those of the arrival step, before the updates of this step.
With one delay per pair every synapse has its own presynaptic trace: `LTPVars.tpre` (`r1`, `r2`, `tr_x`, `tr_y`, `x` of the other rules) holds one value per synapse in the
order of `W`, what this synapse sees, instead of one per presynaptic neuron. A synapse created by `update_sparse_matrix!` starts with the trace 0; one that is moved to
another target keeps its trace. The state of a short-term rule stays that of the presynaptic neuron, at the emission of its spikes: a spike
emitted while the rule runs (`train!`) carries its efficacy to every synapse; one emitted while it does not run is delivered with the efficacy `ρ` that the synapse has
at the arrival.
A rule of your own must read the arriving spikes, see [`sees_arrivals`](@ref), and needs one common delay.

# Arguments
- `pre`, `post`: populations (`AbstractPopulation`).
- `sym::Symbol`: target conductance/current of `post` (e.g. `:ge`, `:gi`, `:he`, `:hi`, `:g`,
  or a receptor name); `comp`: compartment for multicompartment models (e.g. `:d1`, `:s`).
- `conn`: either a `NamedTuple` of `sparse_matrix` options (`p` or `ρ`, `μ`, `σ`, `dist`, `rule`,
  `γ`, `kmin`) or an explicit `Npost x Npre` matrix (dense or sparse, any element type).
- `delay_dist`: optional `Distribution`; one delay (ms) per synapse is drawn from it (stored once if all
  drawn delays are equal, e.g. `Dirac(d)`). At most 65535 time steps. A distribution with negative values is truncated at 0, with a warning
  if they are more than 0.1 %; give it truncated to avoid the warning, e.g. `truncated(Normal(1.0, 1.0); lower = 0)`. To give the delay of every pair, or to change the
  delays later, use [`set_delays!`](@ref).
- `dt`: unused (kept for backward compatibility).
- `LTPParam`: long-term plasticity rule (`STDPGerstner`, `STDPTriplet`, `STDPWeightDependent`,
  `iSTDPRate`, `vSTDPParameter`, ...). Applied only when the network is run with `train!`;
  `sim!` propagates spikes but never updates the weights.
- `STPParam`: short-term plasticity rule acting on the efficacy `ρ` (e.g. `MarkramSTPParameter`),
  also applied only by `train!`.
- `name`: name used in `print_model` and records.
- `receptor`: an integer, or a vector with one receptor index per stored entry of a sparse `conn`, makes a multi-receptor synapse (every
  synapse delivers to its own receptor of a target that stores its receptors as one matrix, see `receptor_matrix`); the edge-list form
  `SpikingSynapse(pre, post; i, j, w, receptor, delaytime)` has the same effect. No plasticity. See the multi-receptor method.

`LTPParam` and `STPParam` are keyword-argument (and field) names, not types: the abstract
rule types are `LTPParameter` and `STPParameter`.

# Fields
- `rowptr`, `colptr`, `I`, `J`, `index`, `W`: double sparse storage as returned by `dsparse`
  (CSC column pointers `colptr`, postsynaptic index `I` and presynaptic index `J` of every
  synapse, row pointers `rowptr` of the transposed matrix and the map `index` from row-major
  to CSC position); `W::Vector{FT}` holds the weights in CSC order.
  `J` and `index` are built only when something reads them (a rule that `needs_transpose`, `presynaptic`,
  `presynaptic_idxs`, `SynapseNormalization`, `AggregateScaling`); otherwise empty. Call
  `SNNModels.ensure_transpose!(c)` before reading them in user code.
- `ρ::Vector{FT}`: short-term efficacy per synapse, stored only with a short-term rule; otherwise empty (ρ = 1).
  Read it with `SNNModels.efficacy(c)`; call `SNNModels.materialize_efficacy!(c)` before writing to it.
- `fireI`, `fireJ`: references to `post.fire` and `pre.fire`.
- `g`, `v_post`: references to the target variable and to the membrane potential of the
  target compartment.
- `param`: `SpikingSynapseParameter` or `SpikingSynapseDelayParameter`.
- `LTPParam`, `STPParam`, `LTPVars`, `STPVars`: plasticity rules and their state.
- `targets::Dict`: ids of `pre`/`post`, target symbol, connection type.
- `records::Dict`: recorded variables.
- `pre_spikes`, `post_spikes`: `SpikeIndex` lists of the neurons of `pre`/`post` that fired in the current step,
  shared by `forward!` and the event-driven rules (the population's own list when it keeps one).
- `chunkptr::ChunkPtr`: cached sub-row pointers of the threaded kernels and the threading decision of the step (not saved).

# Threading
With `neurons_per_thread > 0` (see `set_neurons_per_thread!`) and more than one thread, `forward!` and the
event-driven STDP, iSTDP and STP updates are partitioned by postsynaptic range, with the chunks of the
postsynaptic population. Each target receives its additions in serial order, so results are bit-identical
for any number of threads. A synapse without plasticity runs serially in the steps with fewer than `SNNModels.SYN_MIN_OPS[]`
operations (spikes times fan-out). A plastic synapse has one decision per step for all its kernels (delivery, weight passes,
short-term plasticity): threaded when the running mean of its operations per step (window of 32 steps) reaches 1.25 times
`SYN_MIN_OPS[]`, serial again below 0.75 times; `0` threads all, `typemax(Int)` none. The per-step kernels of vSTDP and
`iSTDPPotential` are always serial, so only the delivery counts for the decision of such a synapse.

# Notes
- Precision: the synapse has the floating-point type `FT` of the target population (`float_type(post)`). `W`, `ρ`,
  delays and the plasticity rules and state are converted to it (`convert_precision`; a `Float32` rule keeps
  `Float32` values). A target population whose target variable and membrane potential differ in precision is an
  `ArgumentError`.
- Weights of the event-driven `vSTDPParameter` are updated lazily: read them with `plasticity_value(syn, :W)`.
- If `pre == post`, autapses are removed structurally (no stored zero-weight self synapses
  that plasticity could grow). With `rule = :Fixed` this lowers the in-degree by one for the
  neurons that had drawn themselves.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 400); I = SNN.IF(N = 100)
EI = SNN.SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 3.0))
IE = SNN.SpikingSynapse(I, E, :gi; conn = (p = 0.2, μ = 5.0), LTPParam = SNN.iSTDPRate(r = 5Hz))
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 2.0), delay_dist = SNN.SNNModels.Uniform(1ms, 3ms))
model = SNN.compose(; E, I, EI, IE, EE)
SNN.sim!(model; duration = 100ms)
```
"""
SpikingSynapse

function input_N(pre::AbstractPopulation)
    return pre.N
end

function output_N(post::AbstractPopulation)
    return post.N
end

function SpikingSynapse(
    pre::AbstractPopulation,
    post::AbstractPopulation,
    sym::Symbol,
    comp::Union{Symbol,Nothing} = nothing;
    conn::Connectivity,
    delay_dist::Union{Distribution,Nothing} = nothing,
    dt::AbstractFloat = 0.125f0,
    LTPParam::LTPParameter = NoLTP(),
    STPParam::STPParameter = NoSTP(),
    name::String = "SpikingSynapse",
    receptor::Union{Nothing,Integer,AbstractVector{<:Integer}} = nothing,
)
    # a receptor index per synapse: the multi-receptor synapse (multi_receptor_synapse.jl)
    if !isnothing(receptor)
        (LTPParam isa NoLTP && STPParam isa NoSTP) || throw(ArgumentError("a multi-receptor SpikingSynapse does not support plasticity"))
        conn isa NamedTuple && !(receptor isa Integer) && throw(ArgumentError(
            "a receptor vector is aligned with the stored entries of a sparse matrix: pass `conn` as a SparseMatrixCSC, or an integer `receptor`"))
        conn isa NamedTuple && (conn = sparse_matrix(output_N(pre), input_N(post), conn, Float32))
        return _receptor_synapse_from_matrix(pre, post, conn, receptor, delay_dist, name)
    end

    # get the presynaptic and postsynaptic firing
    fireI, fireJ = post.fire, pre.fire

    # get the conductance and membrane potential of the target compartment if multicompartment model
    targets = Dict{Symbol,Any}(
        :fire => pre.id,
        :post => post.id,
        :pre => pre.id,
        :type=>:SpikingSynapse,
    )
    @views g, v_post = synaptic_target(targets, post, sym, comp)

    # the precision of the synapse is that of the variable it writes into
    FT = _synapse_float_type(post, g, v_post)

    # set the synaptic weight matrix
    w = sparse_matrix(output_N(pre), input_N(post), conn, FT)
    # remove autapses if pre == post (structural removal, the matrix stays sparse)
    (pre == post) && remove_autapses!(w)
    # sparse storage in Int32 (`W` aliases the values of `w`); the transposed arrays `J`, `index` only if a rule reads them
    colptr, I, W = _csc_int32(w)
    _check_polarity(post, sym, W)
    rowptr = _rowptr_int32(I, size(w, 1))
    J, index = Int32[], Int32[]

    # set the paramter for the synaptic plasticity
    LTPParam = convert_precision(LTPParam, FT)
    STPParam = convert_precision(STPParam, FT)
    LTPVars = plasticityvariables(LTPParam, pre.N, post.N)
    STPVars = plasticityvariables(STPParam, pre.N, post.N)

    # short-term efficacy: stored only with a short-term rule (empty = 1 for every synapse, see `efficacy`)
    ρ = STPParam isa NoSTP ? FT[] : ones(FT, length(W))

    # Network targets

    if isnothing(delay_dist)
        param = SpikingSynapseParameter()
    else
        # delays have the precision of the synapse whatever the element type of `delay_dist`
        delaytime = FT.(_draw_delays(delay_dist, length(W)))
        # a delay common to all synapses is stored once (a new vector: `resize!` would keep the memory)
        length(delaytime) > 1 && allequal(delaytime) && (delaytime = delaytime[1:1])
        param = SpikingSynapseDelayParameter(; delaytime, VFT = Vector{FT}, MFT = Matrix{FT})
        _check_rules_with_delays(param, LTPParam, STPParam)
    end
    c = SpikingSynapse(;
            VFT = Vector{FT},
            GT = typeof(g),
            ρ = ρ,
            param = param,
            g = g,
            targets = targets,
            @symdict(rowptr, colptr, I, J, index, W, fireI, fireJ, v_post)...,
            LTPVars,
            STPVars,
            LTPParam,
            STPParam,
            name,
            pre_spikes = spike_index(pre),
            post_spikes = spike_index(post),
        )
    needs_transpose(c) && ensure_transpose!(c)
    _is_plastic(c) && _ensure_pair_traces!(c)
    return c
end

"""
    has_transpose(c::SpikingSynapse)
    ensure_transpose!(c::SpikingSynapse)

Whether the transposed index arrays `c.J`, `c.index` are present; build them in place if not.
Not thread-safe: call outside the threaded kernels.
"""
has_transpose(c::SpikingSynapse) = length(c.index) == length(c.W) && length(c.J) == length(c.W)

# whether a rule of `c` reads `J`/`index` (a constant per synapse type)
needs_transpose(c::SpikingSynapse) = needs_transpose(c.LTPParam) || needs_transpose(c.STPParam)
needs_transpose(c::AbstractConnection) = true
_has_rules(c::SpikingSynapse) = !(c.LTPParam isa NoLTP && c.STPParam isa NoSTP)

# Serial step guard of the rules: build `J`/`index` and `ρ` if a rule needs them and they are missing (e.g. a synapse
# loaded from a file or built with the keyword constructor). Must run before any threaded kernel.
_ensure_rule_arrays!(c) = c
function _ensure_rule_arrays!(c::SpikingSynapse)
    needs_transpose(c) && !has_transpose(c) && ensure_transpose!(c)
    c.STPParam isa NoSTP || length(c.ρ) == length(c.W) || materialize_efficacy!(c)
    _ensure_pair_traces!(c)
    return c
end

function ensure_transpose!(c::SpikingSynapse)
    has_transpose(c) && return c
    n = length(c.W)
    _column_index!(resize!(c.J, n), c.colptr)
    _transpose_index!(resize!(c.index, n), c.colptr, c.I, c.rowptr)
    return c
end

"""
    efficacy(c::SpikingSynapse)
    materialize_efficacy!(c::SpikingSynapse)

`c.ρ` is stored only with a short-term rule; otherwise it is empty and ρ = 1. `efficacy(c)` returns `c.ρ` when
stored, else a new vector of ones (writes to it have no effect). `materialize_efficacy!(c)` stores ones if needed and
returns `c.ρ`, whose values `forward!` then uses.
"""
efficacy(c::SpikingSynapse) = length(c.ρ) == length(c.W) ? c.ρ : ones(eltype(c.W), length(c.W))

function materialize_efficacy!(c::SpikingSynapse)
    length(c.ρ) == length(c.W) && return c.ρ
    fill!(resize!(c.ρ, length(c.W)), one(eltype(c.ρ)))
    return c.ρ
end

"""
    update_plasticity!(c::SpikingSynapse; LTP = nothing, STP = nothing)

Replace the long-term (`LTP`) and/or short-term (`STP`) plasticity rule of `c` by a rule of the
same type (e.g. other parameters) and re-create the corresponding state with `plasticityvariables`.
Arguments left to `nothing` are not changed. A rule of another type is an `ArgumentError`: the
rule types are type parameters of `SpikingSynapse`, use [`with_plasticity`](@ref) instead.
"""
function update_plasticity!(c::SpikingSynapse; LTP = nothing, STP = nothing)
    Npre, Npost = length(c.fireJ), length(c.fireI)
    FT = float_type(c)
    LTP = isnothing(LTP) ? nothing : convert_precision(LTP, FT)
    STP = isnothing(STP) ? nothing : convert_precision(STP, FT)
    isnothing(LTP) || sync_weights!(c)   # the state of the old rule is dropped: materialise its deferred weight updates
    if !isnothing(LTP)
        vars = plasticityvariables(LTP, Npre, Npost)
        _same_plasticity_types(c.LTPParam, LTP, c.LTPVars, vars) || throw(_plasticity_type_error("LTP"))
        c.LTPParam = LTP
        c.LTPVars = vars
        c.param isa SpikingSynapseDelayParameter && (c.param.pair_traces = false)     # the new state has one trace per neuron
    end
    if !isnothing(STP)
        vars = plasticityvariables(STP, Npre, Npost)
        _same_plasticity_types(c.STPParam, STP, c.STPVars, vars) || throw(_plasticity_type_error("STP"))
        c.STPParam = STP
        c.STPVars = vars
    end
    _ensure_rule_arrays!(c)
end

# The rule and its state are type parameters of SpikingSynapse: only a rule of the same type can be set in place.
_same_plasticity_types(p, q, v, w) = typeof(p) === typeof(q) && typeof(v) === typeof(w)
_plasticity_type_error(kind) = ArgumentError(
    "the $kind rule of a SpikingSynapse is a type parameter: the new rule has a different type, so it cannot be set in place. " *
    "Use `with_plasticity` to build a synapse with the new rule and replace the old one in the model.")

"""
    with_plasticity(c::SpikingSynapse; LTP = nothing, STP = nothing)
    without_plasticity(c::SpikingSynapse)

New `SpikingSynapse` with the connectivity, weights and delays of `c` and the long-term rule `LTP` and/or the short-term
rule `STP`, converted to the precision of `c`, with fresh state. A rule left to `nothing` is kept with its state;
`NoLTP()` / `NoSTP()` switch that part off; `without_plasticity(c)` switches both off. This is how a rule of another type
is installed (`update_plasticity!` and `change_plasticity!` accept only the current type); the caller replaces `c` by the
result in its model. `c` is not modified.

Switching on builds the arrays the new rules need (`J`/`index` for a rule that `needs_transpose`, `ρ` for a short-term
rule), reusing those of `c` when present. Switching off first writes back deferred weight updates (`sync_weights!`); the
result has the type, memory and per-step work of a synapse built without plasticity. With `STP = NoSTP()` the efficacy
is 1 again (to freeze `ρ` instead, keep the rule and call `set_STP!(c, false)`).

# What is shared
`W`, the connectivity, `g`, `v_post`, `fireI`, `fireJ`, `param` (delays and spikes in flight), `records`, `id`, `name`, the spike
lists, the chunk cache and any kept rule with its state are the same objects in `c` and in the result: use only one of the
two in a model, or `deepcopy(c)` first. A `SynapseNormalization` or `AggregateScaling` built on `c` keeps using `c`.

# Different delays per synapse
The result has its own `param`, which shares the delays and the spikes in flight, and its own presynaptic traces, one per synapse. If `c` had no rule, its spikes in flight
are delivered at their arrival, but a new long-term rule does not see them arrive: `c` keeps what they add to the target, not the spikes. Call
`SNNModels.expect_weight_changes!(c)` when `c` is built to keep the spikes, so that the rule sees them.

# Records
`:W`, `:ρ` and the population records continue across the switch. A rule variable continues if the new rule has it
(e.g. `:tpre` from `STDPGerstner` to `STDPWeightDependent`); otherwise its record stops (for `c` too, `records` is
shared) and stays readable. A stopped record is not reopened by a later switch.

# Replacing the synapse in a model
`model = compose(; pop = model.pop, syn = merge(model.syn, (; EE = EE2)), stim = model.stim, time = model.time)`, or
assign into a `Vector{AbstractConnection}`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100); E.I .= 300.0
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 0.5))
EE = SNN.with_plasticity(EE; LTP = SNN.STDPGerstner())
model = SNN.compose(; E, EE)
SNN.train!(; model, duration = 100ms)
EE = SNN.without_plasticity(model.syn.EE)                  # W frozen
model = SNN.compose(; pop = model.pop, syn = (; EE), time = model.time)
SNN.sim!(; model, duration = 100ms)
```
"""
function with_plasticity(c::SpikingSynapse; LTP = nothing, STP = nothing)
    _check_plasticity_allowed(c, LTP, STP)
    Npre, Npost = length(c.fireJ), length(c.fireI)
    FT = float_type(c)
    LTP = isnothing(LTP) ? nothing : convert_precision(LTP, FT)
    STP = isnothing(STP) ? nothing : convert_precision(STP, FT)
    isnothing(LTP) || sync_weights!(c)   # the state of the old rule is replaced: materialise its deferred weight updates
    fields = Dict{Symbol,Any}(f => getfield(c, f) for f in fieldnames(SpikingSynapse))
    fields[:VFT] = typeof(c.W)
    fields[:VIT] = typeof(c.I)
    fields[:GT] = typeof(c.g)
    fields[:param] = _with_new_rule(c.param; long_term = !isnothing(LTP), short_term = !isnothing(STP))
    if !isnothing(LTP)
        fields[:LTPParam] = LTP
        fields[:LTPVars] = plasticityvariables(LTP, Npre, Npost)
    end
    if !isnothing(STP)
        fields[:STPParam] = STP
        fields[:STPVars] = plasticityvariables(STP, Npre, Npost)
    end
    newLTP = isnothing(LTP) ? c.LTPParam : LTP
    newSTP = isnothing(STP) ? c.STPParam : STP
    # the lazy arrays go only to a synapse whose rules need them; the vectors of `c` are never resized or refilled
    needT = needs_transpose(newLTP) || needs_transpose(newSTP)
    if needT && has_transpose(c)
        fields[:J], fields[:index] = c.J, c.index          # shared, already built
    else
        fields[:J], fields[:index] = typeof(c.J)(), typeof(c.index)()   # fresh: filled below if needed, else released
    end
    if isnothing(STP)
        fields[:ρ] = c.ρ                                   # rule kept: its efficacy too, whatever its state
    elseif !(STP isa NoSTP)
        fields[:ρ] = length(c.ρ) == length(c.W) ? c.ρ : ones(eltype(c.W), length(c.W))
    else
        # switched off: efficacy 1 (empty), or stored ones if `ρ` is being recorded (the record continues with its value)
        fields[:ρ] = _records_key(c, :ρ) ? ones(eltype(c.W), length(c.W)) : typeof(c.ρ)()
    end
    new = SpikingSynapse(; fields...)
    needT && ensure_transpose!(new)                        # no-op when shared; fills the fresh vectors otherwise
    _is_plastic(new) && _ensure_pair_traces!(new)
    isnothing(LTP) || _close_rule_records!(new, :LTPVars)
    isnothing(STP) || _close_rule_records!(new, :STPVars)
    return new
end

# whether `key` is being sampled by the recorder of `c`
_records_key(c, key::Symbol) = haskey(c.records, :data) && key in c.records[:data]

# Stop sampling the recorded variables of `group` (:LTPVars or :STPVars) that the new rule state lacks; their samples stay readable.
function _close_rule_records!(new::SpikingSynapse, group::Symbol)
    records = new.records
    (haskey(records, :data) && haskey(records, :meta)) || return new
    var_map = get(records[:meta], :var_map, nothing)
    isnothing(var_map) && return new
    vars = getfield(new, group)
    filter!(records[:data]) do k
        m = get(var_map, k, nothing)
        isnothing(m) || m[1] !== group || hasproperty(vars, m[2])
    end
    return new
end

"""
    without_plasticity(c::SpikingSynapse)

`with_plasticity(c; LTP = NoLTP(), STP = NoSTP())`: a synapse with the weights of `c` frozen and no rule, with the type, memory
and per-step work of a synapse built without plasticity. See [`with_plasticity`](@ref).
"""
without_plasticity(c::SpikingSynapse) = with_plasticity(c; LTP = NoLTP(), STP = NoSTP())


@doc raw"""
    forward!(c::SpikingSynapse, param::SpikingSynapseParameter, dt, T)

For each presynaptic neuron ``j`` that fired, add ``W_{ij}\rho_{ij}`` to `c.g[i]` for all its
targets ``i`` (no delay).
"""
function forward!(c::SpikingSynapse, param::SpikingSynapseParameter, dt::AbstractFloat, T::Time)
    @unpack colptr, I, W, g = c
    spikes = presynaptic_spikes(c)
    Npost = length(c.fireI)
    ptr = _delivery_chunk_ptr(c, Npost, spikes, 0)
    # function barrier: the kernels are specialised on the efficacy (a vector, or `nothing` for ρ = 1) before any fork
    _forward_nodelay!(g, W, _efficacy_or_nothing(c), I, colptr, ptr, spikes, Npost)
end

function _forward_nodelay!(g, W, ρ, I, colptr, ptr, spikes, Npost)
    if ptr === nothing
        @inbounds for q ∈ eachindex(spikes) # loop on presynaptic neurons that fired
            _prefetch_column!(colptr, I, W, spikes, q)
            j = spikes[q]
            @inbounds @fastmath @simd for s ∈ colptr[j]:(colptr[j+1]-1)
                g[I[s]] += _wρ_fast(W, ρ, s)
            end
        end
    else
        # partition by postsynaptic range: chunk `ch` handles the entries of every spiking column whose post lies in its range
        foreach_chunk_c(Npost) do ch, rng
            _forward_chunk!(g, W, ρ, I, ptr, ch, spikes)
        end
    end
    return nothing
end

@inline function _forward_chunk!(g, W, ρ, I, ptr, ch, spikes)
    @inbounds for q ∈ eachindex(spikes)
        _prefetch_subcolumn!(ptr, ch, I, W, spikes, q)
        j = spikes[q]
        @inbounds @fastmath @simd for s ∈ ptr[ch, j]:(ptr[ch+1, j]-1)
            g[I[s]] += _wρ_fast(W, ρ, s)
        end
    end
end

# increment of synapse `s`: W ρ, or W when the efficacy is not stored (ρ = 1). `_wρ_fast` is the @fastmath variant of the
# undelayed kernels; the delayed kernels avoid @fastmath (see delay_kernels.jl).
@inline _wρ(W, ρ::AbstractVector, s) = @inbounds W[s] * ρ[s]
@inline _wρ(W, ::Nothing, s) = @inbounds W[s]
@inline _wρ_fast(W, ρ::AbstractVector, s) = @inbounds @fastmath W[s] * ρ[s]
@inline _wρ_fast(W, ::Nothing, s) = @inbounds W[s]
# delay (steps) of synapse `s`
@inline _dstep(d::AbstractVector, s) = @inbounds Int(d[s])
_efficacy_or_nothing(c) = isempty(c.ρ) ? nothing : c.ρ

_chunkptr(c::SpikingSynapse) = c.chunkptr
presynaptic_spikes(c::SpikingSynapse) = spike_list!(c.pre_spikes, c.fireJ)
postsynaptic_spikes(c::SpikingSynapse) = spike_list!(c.post_spikes, c.fireI)

# A plastic synapse (long- or short-term rule) has one gate per step: delivery, STDP and STP take the same side (see `gate_step!`).
@inline _is_plastic(c) = false
@inline _is_plastic(c::SpikingSynapse) = !(c.LTPParam isa NoLTP && c.STPParam isa NoSTP)

# Operations of one step of a plastic synapse, those of the kernels that can run threaded: the spikes times fan-out of the delivery
# and, when the rule threads its weight passes, of those passes. With a transmission delay the spikes of this step stand for those that arrive: the
# count decides only between serial and threaded kernels, which give the same results. A rule with serial passes (`_rule_threads`) adds nothing for them: they do not gain from the fork.
function _plastic_step_ops(c::SpikingSynapse)
    ops = _spike_ops(presynaptic_spikes(c), c.colptr)
    _rule_threads(c.LTPParam) && (ops += _spike_ops(postsynaptic_spikes(c), c.rowptr))
    return ops
end

@inline function _step_gate!(c::SpikingSynapse)
    cp = c.chunkptr
    if Threads.nthreads() == 1 || nchunks(length(c.fireI), _BPC[]) == 1
        gate_serial!(cp)
    else
        gate_step!(cp, _plastic_step_ops(c))
    end
    return nothing
end

function prepare_spikes!(c::SpikingSynapse)
    _arm!(c.pre_spikes)
    _arm!(c.post_spikes)
    _open_step!(c.param)
    _is_plastic(c) && _step_gate!(c)
    return nothing
end

# sub-row pointer table of the delivery of this step, or `nothing`: the gate of the step for a plastic synapse, the operations of the
# step (`ops0` more from the caller) against `SYN_MIN_OPS` for the others
@inline function _delivery_chunk_ptr(c::SpikingSynapse, Npost::Int, spikes, ops0::Int)
    _is_plastic(c) && return _plastic_chunk_ptr(c.chunkptr, Npost, c.colptr, c.I)
    return _syn_chunk_ptr(c.chunkptr, Npost, c.colptr, c.I, spikes, ops0)
end
release_spikes!(c::SpikingSynapse) = (_disarm!(c.pre_spikes); _disarm!(c.post_spikes))



@doc raw"""
    forward!(c::SpikingSynapse, param::SpikingSynapseDelayParameter, dt, T)

Delayed transmission: add ``W_{ij}\rho_{ij}`` to `c.g[i]` for the spikes that arrive in this step, from the list that arrives (one delay common to all synapses) or
from the queue of this step (one delay per pair). One delay per pair and constant weights: add each increment to the ring buffer of target ``i`` at its arrival step,
then add the arrivals of the current step to `c.g`. See `SpikingSynapseDelayParameter`.
"""
function forward!(c::SpikingSynapse, param::SpikingSynapseDelayParameter, dt::AbstractFloat, T::Time)
    @unpack colptr, I, W, g = c
    Npost = length(c.fireI)
    _delay_steps!(param, dt, Npost)
    if _use_spike_ring(c)                          # one common delay (delay_kernels.jl)
        _store_emitted_spikes!(c, param, dt)       # done by `update_traces!` in a plastic step
        return _forward_spike_ring!(c, param, Npost)
    elseif _uses_arrival_events(c, param)          # one per pair (arrival/arrival_events.jl)
        _store_emitted_spikes!(c, param, dt)
        return _forward_arrival_events!(c, param, Npost)
    end
    _delay_buffer!(c, param, Npost)
    @unpack delaysteps, buffer = param
    nslots = size(buffer, 2)
    pos = param.pos[1]
    spikes = presynaptic_spikes(c)
    # the arrival pass over the Npost targets counts as Npost / 4 operations
    ptr = _delivery_chunk_ptr(c, Npost, spikes, Npost >> 2)
    # function barrier on the efficacy (vector or `nothing`) and on `ptr` (matrix or `nothing`)
    _forward_delay!(g, W, _efficacy_or_nothing(c), I, colptr, ptr, spikes, Npost, delaysteps, buffer, pos, nslots)
    _count_removed_steps!(param)
    param.pos[1] = pos + 1 == nslots ? 0 : pos + 1
end

function _forward_delay!(g, W, ρ, I, colptr, ptr, spikes, Npost, delaysteps, buffer, pos, nslots)
    if ptr === nothing
        @inbounds for j ∈ spikes # loop on presynaptic neurons that fired
            for s ∈ colptr[j]:(colptr[j+1]-1)
                slot = pos + _dstep(delaysteps, s)
                slot >= nslots && (slot -= nslots)
                buffer[I[s], slot+1] += _wρ(W, ρ, s)
            end
        end
        # arrivals of this step
        @inbounds @simd for i ∈ axes(buffer, 1)
            g[i] += buffer[i, pos+1]
            buffer[i, pos+1] = 0
        end
    else
        # chunk `ch` owns the rows `rng` of the ring buffer (its targets): it adds the increments of its sub-rows and then the arrivals of its targets
        foreach_chunk_c(Npost) do ch, rng
            _delay_chunk!(g, W, ρ, I, ptr, ch, rng, spikes, delaysteps, buffer, pos, nslots)
        end
    end
    return nothing
end

@inline function _delay_chunk!(g, W, ρ, I, ptr, ch, rng, spikes, delaysteps, buffer, pos, nslots)
    @inbounds for j ∈ spikes
        for s ∈ ptr[ch, j]:(ptr[ch+1, j]-1)
            slot = pos + _dstep(delaysteps, s)
            slot >= nslots && (slot -= nslots)
            buffer[I[s], slot+1] += _wρ(W, ρ, s)
        end
    end
    @inbounds @simd for i ∈ rng
        g[i] += buffer[i, pos+1]
        buffer[i, pos+1] = 0
    end
end


"""
    set_delays!(c::SpikingSynapse, delays)

Set the transmission delays (ms) of a synapse that has delays, before or between runs: one number for all synapses, or a vector with one
delay per synapse in the CSC order of `c.W` (the order of `c.I`: by presynaptic, then postsynaptic neuron). This is the way to give every
pair its own delay: build the synapse with any `delay_dist`, e.g. `Dirac(1.0)`, then set the delays.

The spikes in flight are dropped; the new delays hold for the spikes from the next step on. Writing to
`c.param.delaytime` instead has no effect after the first step.

An `ArgumentError` is thrown for negative delays, for a vector of the wrong length, and for a synapse built without delays.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 100)
EE = SNN.SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 1.0), delay_dist = SNN.SNNModels.Dirac(1ms))
SNN.set_delays!(EE, 1ms .+ 2ms .* rand(length(EE.W)))
```
"""
set_delays!(c::SpikingSynapse, delays) = _set_delays!(c, c.param, delays)

_set_delays!(c, param::AbstractSpikingSynapseParameter, delays) = throw(ArgumentError(
    "this synapse was built without transmission delays: build it with `delay_dist`, e.g. `delay_dist = Dirac(1.0)`"))

function _set_delays!(c, param::SpikingSynapseDelayParameter, delays)
    new = _new_delays(c, delays)
    _drop_spikes_in_flight!(param)
    param.drain[1] = 0
    # the only synapse of a rule with one trace per synapse: a single value would be read as common to all, it is stored twice (see `_slice_field`)
    param.pair_traces && length(new) == 1 && (new = [new; new])
    # one common delay is stored once, unless the rule has one trace per synapse, which stays so
    param.delaytime = length(new) > 1 && allequal(new) && !param.pair_traces ? new[1:1] : new
    _forget_delay_steps!(param)
    param.dt[1] = NaN          # the steps are computed at the next `forward!`
    return c
end

# one delay per synapse, in the precision of the synapse
function _new_delays(c, delays)
    n = length(c.W)
    delays isa Real || length(delays) == n || throw(ArgumentError("set_delays!: $(length(delays)) delays for $n synapses"))
    _check_delay_values(delays)
    FT = eltype(c.param.delaytime)
    return delays isa Real ? fill(FT(delays), n) : Vector{FT}(delays)
end

export SpikingSynapse, set_delays!, update_plasticity!, with_plasticity, without_plasticity


# precision of a synapse onto `post`: the element type of the variable it writes into; it must be that of the membrane
# potential vector it reads (one precision per target population)
function _synapse_float_type(post, g, v_post)
    FT = eltype(g)
    FT <: AbstractFloat || throw(ArgumentError("the target variable of $(nameof(typeof(post))) has element type $FT, not a floating-point type"))
    (isempty(v_post) || eltype(v_post) === FT) || throw(ArgumentError(
        "the target population $(nameof(typeof(post))) mixes precisions: the target variable is $FT but the membrane potential is $(eltype(v_post)). " *
        "Build the population with a single floating-point type (see `float_type`)."))
    return FT
end
