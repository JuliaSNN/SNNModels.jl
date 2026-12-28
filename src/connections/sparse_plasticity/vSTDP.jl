#=
Voltage-based STDP (Clopath et al. 2010), two implementations of the same rule:

  vSTDPParameter / vSTDPVariables              event-driven; the weights are updated lazily.
  vSTDPDenseParameter / vSTDPDenseVariables    clock-driven reference, every synapse at every step.
=#

@doc raw"""
    vSTDPParameter(; A_LTD = 8e-4, A_LTP = 1.4e-3, θ_LTD = -70mV, θ_LTP = -49mV,
                     τu = 20ms, τv = 7ms, τx = 15ms, Wmax = 30pF, Wmin = 0.1pF, epoch = 10,
                     delay_uv = 0ms)

Voltage-based STDP of Clopath et al. (2010), event-driven. Depression is triggered by a presynaptic spike and
depends on a low-pass filtered postsynaptic potential; potentiation depends on a presynaptic trace, on the
instantaneous postsynaptic potential and on a second low-pass filter of it. Pass it as `LTPParam` to a
`SpikingSynapse` whose target has a membrane potential. State: `vSTDPVariables`. The clock-driven form of the
same rule is [`vSTDPDenseParameter`](@ref).

!!! warning "`syn.W` is not the current weight vector"
    The potentiation is applied lazily: read the weights with `plasticity_value(syn, :W)`, or call
    `sync_traces!(syn)` first. See "Reading the weights".

# Equations
With ``V_i`` the postsynaptic potential (`v_post`), ``u_i``, ``v_i`` its low-pass filters,
``x_j`` the presynaptic trace and ``[z]_+ = \max(z, 0)``:
```math
\begin{aligned}
τ_x \frac{dx_j}{dt} &= -x_j + \sum_k δ(t - t_j^k), \qquad
τ_u \frac{du_i}{dt} = -u_i + V_i(t - ε), \qquad
τ_v \frac{dv_i}{dt} = -v_i + V_i(t - ε),\\
Δw_{ij}^{LTD} &= -A_{LTD}\,[u_i - θ_{LTD}]_+ \quad \text{at each presynaptic spike of } j,\\
\frac{dw_{ij}^{LTP}}{dt} &= A_{LTP}\, x_j\, [v_i - θ_{LTD}]_+\, [V_i - θ_{LTP}]_+ .
\end{aligned}
```
A presynaptic spike increases ``x_j`` by ``1/τ_x`` (units 1/ms) and potentiation is a rate, integrated over
`dt`. The filtered potential ``v`` is compared with `θ_LTD`, the instantaneous one with `θ_LTP`.
The filters are driven by the potential delayed by ``ε`` = `delay_uv` (the delayed processing of the filtered
potentials of the ModelDB reference implementation of Clopath et al. 2010 and of NEST `delay_u_bars`; it is not
in the paper): ``D`` =
`round(delay_uv / dt)` steps (at least one when `delay_uv > 0`), the potential of step ``n - D`` drives the
update of step ``n``, and the delay buffer is filled with the current potential at the first step (or when
``D`` changes). `delay_uv = 0` drives the filters with the current potential.
Per step (the order of the dense rule): (1) forward Euler for ``x`` (this step's spikes included), (2) forward Euler
for ``u`` and ``v``, (3) LTD at the presynaptic spikes of the step, clamped at `Wmin`, then (4) the LTP increment
`dt * A_LTP * x * ...` on all outgoing synapses, clamped at `Wmax`. At the first call ``u`` and ``v`` are set to
the current postsynaptic potential.

# Event-driven evaluation
The filters ``u_i``, ``v_i`` and the drive ``g_i(n) = [v_i(n) - θ_{LTD}]_+ [V_i(n) - θ_{LTP}]_+`` are computed
every step (O(`Npost`)). Between presynaptic spikes ``x_j(n) = a_j q^n`` with ``q = 1 - dt/τ_x``, so the LTP
since the last presynaptic spike ``n_k`` of ``j`` is ``dt\,A_{LTP}\,a_j (K_i(n) - K_i(n_k - 1))`` with the
per-neuron accumulator ``K_i(n) = \sum_{m \le n} q^m g_i(m)``; each synapse keeps a snapshot of ``K_i``. The
weights are materialised

- at a presynaptic spike of ``j``, for its outgoing synapses, in `update_traces!` (before `forward!`, so the
  spike is transmitted with the current weight);
- for all synapses once per epoch (`epoch` times `τx`): the difference of ``K`` loses its digits when ``q^{-n}`` reaches about
  1e15 in `Float64` (35 `τx`), so ``K``, the snapshots and ``a_j`` are restarted every epoch. The epoch is shortened when ``dt`` is close
  to ``τ_x``, where ``q^n`` falls much faster than ``e^{-n\,dt/τ_x}``, so that ``q^{-n}`` stays below ``e^{26}``;
- on demand (`sync_traces!`, a change of `dt`, `τx`, `A_LTP`, `Wmax` or `epoch`).

`K`, the snapshots and `a_j` are `Float64` whatever the precision of the synapse; the weights, the filters and the
thresholds have the precision of the synapse.

# Transmission delays
A presynaptic spike counts from its arrival at the synapse: ``n_k`` is the step of the arrival, and the weight that the spike finds there is the current one. With one delay
per pair the spikes of a neuron reach its synapses in different steps: the amplitude ``a`` belongs to the synapse, like the snapshot of ``K``, and a synapse is materialised
at its own arrivals. The operations on a synapse are the same, so it equals, bit for bit, one with a delay common to all pairs.

# Bounds
LTD acts at presynaptic spikes, before the LTP of the same step, on the materialised weight,
and is clamped at `Wmin` there. The LTP increments are non-negative (`A_LTP >= 0` is enforced),
so clamping at `Wmax` once after the accumulation equals clamping at every step
(``\min(W_{max}, \min(W_{max}, a) + b) = \min(W_{max}, a + b)`` for ``b \ge 0``), including the
case where LTD has pushed the weight to `Wmin`: the clamp at `Wmin` is applied at the spike, the
accumulation afterwards only adds. The one difference: a weight that is initially above `Wmax` is
clamped by the dense rule at the end of the first step (a spike in the first step is transmitted with the initial weight) and by this rule at the
first materialisation of the synapse, which for a spike is before the transmission. The weights read with `plasticity_value(syn, :W)`, also the
recorded ones, are the clamped ones in both from the end of the first step.

# Switching the rule off
While the rule is off in `train!` (`set_LTP!(syn, false)`) `syn.W` holds the current weights; ``x`` decays without the spikes of that time, and ``u``
and ``v`` go on following the potential.

# Reading the weights
`syn.W` holds the weights as of the last materialisation of each synapse. The current weights are
[`plasticity_value`](@ref)`(syn, :W)` (a scratch vector, state unchanged; used by `monitor!`). Call
[`sync_traces!`](@ref)`(syn)` (materialises all synapses and restarts the epoch) before reading or modifying `syn.W`
directly (`save_model` does this). The trace `x` is stored as the amplitude ``a_j``; read it with
`plasticity_value(syn, :LTPVars, :x, t)`.
A run of `sim!` materialises the weights at its start and delivers the current ones. Only the single step `sim!(P, C, S, dt, T)` does not: in a loop
of your own call `sync_traces!(syn)` before it.

# Fields
- `A_LTD::FT = 8 * 10e-5pA / mV` (= 8e-4): LTD amplitude per mV.
- `A_LTP::FT = 14 * 10e-5pA / (mV * mV)` (= 1.4e-3): LTP amplitude per mV²; must be non-negative.
- `θ_LTD::FT = -70mV`: LTD threshold (also used for the filtered potential in the LTP term).
- `θ_LTP::FT = -49mV`: LTP threshold on the instantaneous potential.
- `τu::FT = 20ms`, `τv::FT = 7ms`, `τx::FT = 15ms`: time constants of ``u``, ``v``, ``x`` (`dt < τx` is required).
- `Wmax::FT = 30pF`, `Wmin::FT = 0.1pF`: weight bounds.
- `epoch::FT = 10`: restart interval of the accumulator in units of `τx` (`0 < epoch <= 25`).
- `delay_uv::FT = 0ms`: delay ``ε`` of the potential that drives ``u`` and ``v``.
- `active::VBT = [true]`: present in the parameter type; activation is controlled by the `active` field of
  `vSTDPVariables` (see `set_LTP!`).

# Precision
`FT = Float32` by default; the synapse converts the rule to its own precision (`convert_precision`). A rule built
with `Float32` fields keeps the `Float32` values: use `vSTDPParameter(FT = Float64, A_LTD = 8e-4)` for exact
`Float64` values.

# Cost
Per step O(`Npost`); per presynaptic spike O(fan-out); once per epoch and at every `sync_weights!` (e.g. every
`SynapseNormalization` step) O(nnz).

# Threading
The per-step updates are serial. The materialisation of all synapses (epoch restart, `sync_weights!`, `sync_traces!`)
is split in blocks of presynaptic columns with about equal numbers of synapses when `neurons_per_thread > 0` (the
chunks of the presynaptic population, at most 8; serial for small synapses); the results are the same for every
setting and thread count.

# Postsynaptic potential
``V_i`` is the membrane potential of the compartment the synapse targets: for a `Tripod` or
`BallAndStick` target `SpikingSynapse(pre, post, :glu, :d1; ...)` reads `post.v_d1`, so the rule
acts on the local dendritic potential (Bono & Clopath 2017); one synapse object has one pair of
filters ``u``, ``v`` per postsynaptic neuron. The visual-cortex fit of Clopath et al. (2010) is
`vSTDPParameter(A_LTD = 14e-5, A_LTP = 8e-5, θ_LTD = -70.6mV, θ_LTP = -45.3mV, τu = 10ms, τv = 7ms)` (values of
the NEST `clopath_synapse` example).

# References
Clopath, C., Büsing, L., Vasilaki, E. & Gerstner, W. (2010). Connectivity reflects coding: a
model of voltage-based STDP with homeostasis. Nature Neuroscience 13, 344-352. The default
parameter values are not referenced in the code.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.Poisson(N = 50, param = SNN.PoissonParameter(20Hz))
P = SNN.AdEx(N = 10, param = SNN.AdExParameter())
syn = SNN.SpikingSynapse(E, P, :ge; conn = (p = 0.2, μ = 1.0), LTPParam = SNN.vSTDPParameter())
SNN.train!(model = SNN.compose(; E, P, syn), duration = 200ms)
SNN.plasticity_value(syn, :W)      # current weights (syn.W is lazy)
```

See also: [Plasticity: conventions and implementation notes](https://juliasnn.github.io/SpikingNeuralNetworks.jl/dev/catalogue/plasticity_conventions/).
"""
vSTDPParameter

@snn_kw struct vSTDPParameter{FT = Float32} <: LTPParameter
    A_LTD::FT = 8 * 10e-5pA / mV
    A_LTP::FT = 14 * 10e-5pA / (mV * mV)
    θ_LTD::FT = -70mV
    θ_LTP::FT = -49mV
    τu::FT = 20ms
    τv::FT = 7ms
    τx::FT = 15ms
    Wmax::FT = 30.0pF
    Wmin::FT = 0.1pF
    epoch::FT = 10.0f0
    delay_uv::FT = 0ms
    active::VBT = [true]
end
needs_transpose(::vSTDPParameter) = false   # event vSTDP reads colptr, I, W only
_rule_threads(::vSTDPParameter) = false     # the per-step kernel is serial

"""
    vSTDPVariables(; Npre, Npost)

State of `vSTDPParameter`: `u`, `v` (filters of the postsynaptic potential), `x` (stored amplitudes ``a_j``, value
``a_j q^n``: read it with `plasticity_value`; one per presynaptic neuron, or per synapse with one transmission delay per
pair), `K` (accumulator per postsynaptic neuron), `snap` (snapshot of `K` per synapse), the scratch `Wcur` of `plasticity_value(syn, :W)`, the delay buffer of `delay_uv` (`vbuf`, `vslot`),
and step counters and cached constants (`steps`, `tick`, `matstep`, `pw`, `cache`). Lists `:x` and `:W` in
`lazy_variables`.
"""
vSTDPVariables

@snn_kw struct vSTDPVariables{VFT = Vector{Float32},VDT = Vector{Float64},VIT = Vector{Int},IT = Int} <: LTPVariables
    Npost::IT
    Npre::IT
    u::VFT = zeros(Npost)
    v::VFT = zeros(Npost)
    x::VDT = zeros(Npre)                  # STORED amplitude a_j (value = x * pw[1]); one per synapse with one delay per pair
    K::VDT = zeros(Npost)                 # accumulator sum_m q^m g_i(m) of the epoch
    snap::VDT = Float64[]                 # per synapse: K at the previous presynaptic spike (allocated at first use)
    Wcur::VFT = Float32[]                 # scratch of plasticity_value(syn, :W)
    pw::VDT = [1.0, 1.0]                  # q^steps, q^-steps
    steps::VIT = [0]                      # steps since the epoch start
    tick::VIT = [0]                       # steps since the start (counted at the end of plasticity!)
    matstep::VIT = [-1]                   # tick at which the presynaptic spikes were materialised (_EV_IDLE while the rule is off or in `sim!`)
    cache::VDT = fill(NaN, 9)             # dt, τx, A_LTP, Wmax, epoch, q, dt*A_LTP, epoch steps, 1/q
    vbuf::VFT = zeros(0)                  # delayed potential (delay_uv): D slots of Npost values
    vslot::VIT = [1, 0]                   # next slot of vbuf, number of slots D it was filled for
    active::VBT = [true]
    initialized::VBT = [false]
end

function plasticityvariables(param::T, Npre, Npost) where {T<:vSTDPParameter}
    param.A_LTP >= 0 || throw(ArgumentError("vSTDPParameter needs A_LTP >= 0 (the Wmax clamp commutes with the accumulation only for non-negative increments); use vSTDPDenseParameter for a negative A_LTP"))
    0 < param.epoch <= 25 || throw(ArgumentError("vSTDPParameter: epoch must be in (0, 25] (in units of τx; Float64 accumulator loses its digits after about 35 τx)"))
    param.τx > 0 || throw(ArgumentError("vSTDPParameter: τx must be positive"))
    return vSTDPVariables(Npre = Npre, Npost = Npost, VFT = _vft(param))
end

# the pending weight update and the trace amplitudes are stored, not values
lazy_variables(::vSTDPVariables) = (:x, :W)
_presynaptic_traces(::vSTDPVariables) = (:x,)

function current_value(v::vSTDPVariables, param, key::Symbol, t::Real)
    key === :x && return convert(typeof(v.u), v.x .* v.pw[1])
    key === :W && throw(ArgumentError("the weights are not a field of vSTDPVariables: read them with plasticity_value(syn, :W)"))
    return getfield(v, key)
end

sync_weights!(c, v::vSTDPVariables) = (isnan(v.cache[1]) || _ev_rebase!(c, v); nothing)

# done once, in the first step with the rule off or at the start of a run of `sim!`: `matstep`, set in every step with the rule on, marks it
const _EV_IDLE = -2
function bring_weights_up_to_date!(c, v::vSTDPVariables)
    (v.matstep[1] == _EV_IDLE || isnan(v.cache[1])) && return nothing
    sync_weights!(c, v)
    v.matstep[1] = _EV_IDLE
    return nothing
end

# After a rewiring that has materialised the weights before (K = 0): nothing is pending, the snapshots of the `nnz` synapses that there are now are 0. They must
# not wait for the next step: the weights can be read, or the synapse rewired or partitioned again, before it. No snapshots before the first step.
function _fit_deferred_state!(vars::vSTDPVariables, nnz::Int)
    isempty(vars.snap) && isnan(vars.cache[1]) && return nothing
    fill!(resize!(vars.snap, nnz), 0.0)
    resize!(vars.Wcur, nnz)
    return nothing
end

# restart of the epoch: materialise every synapse, a_j -> x_j(now), K = 0, snapshots = 0
function _ev_rebase!(c, vars::vSTDPVariables)
    @unpack colptr, I, W = c
    @unpack x, K, snap, pw, steps, cache = vars
    nnz = Int(colptr[end]) - 1
    dtA, Wmax, qp = cache[7], cache[4], pw[1]
    per_synapse = _has_pair_traces(c)      # one amplitude per synapse, not per column: one transmission delay per pair
    # blocks of columns (neurons_per_thread > 0): every weight, snapshot and amplitude has one writer, K is only read
    nc = _col_nchunks(length(colptr) - 1, nnz)
    if nc == 1
        _ev_rebase_block!(per_synapse, W, I, colptr, x, K, snap, dtA, Wmax, qp, 1:length(colptr)-1)
    else
        @batch for k in 1:nc
            _ev_rebase_block!(per_synapse, W, I, colptr, x, K, snap, dtA, Wmax, qp, _col_chunk(colptr, nc, k))
        end
    end
    length(snap) > nnz && fill!(view(snap, nnz+1:length(snap)), 0.0)   # stale tail (resized at the next step)
    fill!(K, 0.0)
    steps[1] = 0
    pw[1] = 1.0
    pw[2] = 1.0
    return nothing
end

_ev_rebase_block!(per_synapse::Bool, args::Vararg{Any,N}) where {N} = per_synapse ? _ev_rebase_pairs!(args...) : _ev_rebase_cols!(args...)

# Rebase of the columns `cols`: materialise their synapses and zero their snapshots in the same pass, rescale their
# amplitudes by q^n. W, snap and K are distinct arrays (`ivdep`): the loop vectorises with a gather of K, and every
# weight gets the same operations in the same order (no contraction), so the bits do not depend on the vectorisation.
function _ev_rebase_cols!(W, I, colptr, x, K, snap, dtA::Float64, Wmax::Float64, qp::Float64, cols)
    T = eltype(W)
    @inbounds for j in cols
        a = dtA * x[j]
        @simd ivdep for s in colptr[j]:(colptr[j+1]-1)
            W[s] = T(min(Float64(W[s]) + a * (K[I[s]] - snap[s]), Wmax))
            snap[s] = 0.0
        end
        x[j] = x[j] * qp
    end
    return nothing
end

# the same with one amplitude per synapse
function _ev_rebase_pairs!(W, I, colptr, x, K, snap, dtA::Float64, Wmax::Float64, qp::Float64, cols)
    T = eltype(W)
    isempty(cols) && return nothing
    @inbounds @simd ivdep for s in colptr[first(cols)]:(colptr[last(cols)+1]-1)
        W[s] = T(min(Float64(W[s]) + dtA * x[s] * (K[I[s]] - snap[s]), Wmax))
        snap[s] = 0.0
        x[s] = x[s] * qp
    end
    return nothing
end

# weights of the end of the last step: a scratch vector with the pending potentiation added and clamped (`ivdep`: Wcur,
# W, snap and K are distinct arrays and K is only read, as in `_ev_rebase_cols!`)
function current_weights(c, vars::vSTDPVariables)
    isnan(vars.cache[1]) && return c.W
    @unpack colptr, I, W = c
    @unpack x, K, snap, Wcur, cache = vars
    T = eltype(W)
    length(Wcur) == length(W) || resize!(Wcur, length(W))
    dtA, Wmax = cache[7], cache[4]
    if _has_pair_traces(c)                             # one amplitude per synapse
        @inbounds @simd ivdep for s in eachindex(W)
            Wcur[s] = T(min(Float64(W[s]) + dtA * x[s] * (K[I[s]] - snap[s]), Wmax))
        end
        return Wcur
    end
    @inbounds for j in 1:length(colptr)-1
        a = dtA * x[j]
        @simd ivdep for s in colptr[j]:(colptr[j+1]-1)
            Wcur[s] = T(min(Float64(W[s]) + a * (K[I[s]] - snap[s]), Wmax))
        end
    end
    return Wcur
end

# constants of the step; a change of dt, τx, A_LTP, Wmax or epoch materialises the weights first
function _ev_check!(c, vars::vSTDPVariables, param::vSTDPParameter, dt::AbstractFloat)
    ca = vars.cache
    if !(ca[1] == dt && ca[2] == param.τx && ca[3] == param.A_LTP && ca[4] == param.Wmax && ca[5] == param.epoch)
        isnan(ca[1]) || _ev_rebase!(c, vars)
        τx = Float64(param.τx)
        q = 1 - Float64(dt) / τx
        q > 0 || throw(ArgumentError("vSTDPParameter needs dt < τx"))
        ca[1] = dt; ca[2] = param.τx; ca[3] = param.A_LTP; ca[4] = param.Wmax; ca[5] = param.epoch
        ca[6] = q
        ca[7] = Float64(dt) * Float64(param.A_LTP)
        # `epoch` times τx, or less if q^-n would exceed e^26 before (dt close to τx): the digits of K are then not enough
        ca[8] = max(1.0, min(round(Float64(param.epoch) * τx / Float64(dt)), floor(-26 / log(q))))
        ca[9] = 1 / q
    end
    if length(vars.snap) != length(c.W)
        resize!(vars.snap, length(c.W)); fill!(vars.snap, 0.0)
        resize!(vars.Wcur, length(c.W))
        fill!(vars.K, 0.0)
        vars.steps[1] = 0; vars.pw .= 1.0
    end
    return nothing
end

# presynaptic spikes of the step: bring their outgoing weights to step n-1, take the snapshot of K,
# add the spike to the amplitude (x_j(n) includes it). `ivdep`: writes only at the loop index, K is only read.
function _ev_spikes!(c, vars::vSTDPVariables, param::vSTDPParameter, spikes)
    @unpack colptr, I, W = c
    @unpack x, K, snap, pw, cache = vars
    T = eltype(W)
    dtA, Wmax, qi, itx = cache[7], cache[4], cache[9], 1 / Float64(param.τx)
    qn = pw[2] * qi                       # q^-n of the current step
    @inbounds for j in spikes
        a = dtA * x[j]
        @simd ivdep for s in colptr[j]:(colptr[j+1]-1)
            k = K[I[s]]
            W[s] = T(min(Float64(W[s]) + a * (k - snap[s]), Wmax))
            snap[s] = k
        end
        x[j] += qn * itx
    end
    vars.matstep[1] = vars.tick[1]
    return nothing
end

# The same for the synapses that a spike reaches in this step, with one transmission delay per pair.
function _ev_spikes!(c, vars::vSTDPVariables, param::vSTDPParameter, arrivals::ArrivalEvents)
    @unpack I, W = c
    @unpack x, K, snap, pw, cache = vars
    dtA, Wmax, jump = cache[7], cache[4], pw[2] * cache[9] * (1 / Float64(param.τx))
    foreach_arrival_chunk((ch, targets) -> _ev_queue!(W, I, x, K, snap, _due(arrivals, ch), dtA, Wmax, jump), arrivals)
    vars.matstep[1] = vars.tick[1]
    return nothing
end

@inline function _ev_queue!(W, I, x, K, snap, queue::ArrivalQueue, dtA::Float64, Wmax::Float64, jump::Float64)
    T = eltype(W)
    @inbounds for n in 1:queue.n
        s = queue.synapse[n]
        k = K[I[s]]
        W[s] = T(min(Float64(W[s]) + dtA * x[s] * (k - snap[s]), Wmax))
        snap[s] = k
        x[s] += jump
    end
    return nothing
end

# LTD at the presynaptic spikes, clamped at Wmin. `ivdep`: writes only at the loop index, u is only read.
function _ev_ltd!(W, I, colptr, u, A_LTD, θ_LTD, Wmin, spikes)
    z = zero(eltype(W))
    @inbounds for j in spikes
        @simd ivdep for s in colptr[j]:(colptr[j+1]-1)
            w = W[s] - A_LTD * max(u[I[s]] - θ_LTD, z)
            W[s] = w < Wmin ? Wmin : w
        end
    end
    return nothing
end

_ev_ltd!(W, I, colptr, u, A_LTD, θ_LTD, Wmin, arrivals::ArrivalEvents) =
    foreach_arrival_chunk((ch, targets) -> _depress_arrivals!(W, I, u, _due(arrivals, ch), A_LTD, θ_LTD, Wmin), arrivals)

# number of steps of the delay `delay_uv` of the potential that drives u and v
@inline _uv_delay_steps(param, dt) = param.delay_uv > 0 ? max(1, round(Int, param.delay_uv / dt)) : 0

# Ring buffer of the delayed potential: D slots of Npost values. Returns the offset of the slot of
# this step (it holds the potential of D steps ago; the caller overwrites it with the current one)
# and advances the slot. At the first use, or when D changes (new dt or delay_uv), every slot is
# filled with the current potential.
function _uv_delay_slot!(vars, v_post, D::Int)
    @unpack vbuf, vslot = vars
    N = length(v_post)
    if vslot[2] != D || length(vbuf) != D * N
        resize!(vbuf, D * N)
        for k in 1:D
            copyto!(vbuf, (k - 1) * N + 1, v_post, 1, N)
        end
        vslot[1] = 1
        vslot[2] = D
    end
    k = vslot[1]
    vslot[1] = k == D ? 1 : k + 1
    return (k - 1) * N
end

function update_traces!(
    c::PT,
    param::vSTDPParameter,
    vars::vSTDPVariables,
    dt::AbstractFloat,
    T::Time,
) where {PT<:AbstractSparseSynapse}
    _ev_check!(c, vars, param, dt)
    arrivals_before_delivery!(arrivals -> _ev_spikes!(c, vars, param, arrivals), c)
    return nothing
end

"""
    plasticity!(c::AbstractSparseSynapse, param::vSTDPParameter, variables::vSTDPVariables, dt::AbstractFloat, T::Time)

One step of `vSTDPParameter` (see its docstring): filters and accumulator of the postsynaptic
neurons, LTD at the presynaptic spikes, restart of the epoch when due. The weights of the spiking
neurons were materialised by `update_traces!` (done here if `update_traces!` was not called).
"""
function plasticity!(
    c::PT,
    param::vSTDPParameter,
    vars::vSTDPVariables,
    arrivals,
    dt::AbstractFloat,
    T::Time,
) where {PT<:AbstractSparseSynapse}
    @unpack colptr, I, W, v_post = c
    @unpack u, v, K, pw, steps, tick, matstep, cache, initialized = vars
    @unpack A_LTD, θ_LTD, θ_LTP, τu, τv, Wmin = param
    z = zero(eltype(W))
    if !initialized[1]
        u .= v_post
        v .= v_post
        initialized[1] = true
    end
    _ev_check!(c, vars, param, dt)
    matstep[1] == tick[1] || _ev_spikes!(c, vars, param, arrivals)
    q, qi = cache[6], cache[9]
    pq = pw[1] * q
    pw[1] = pq
    pw[2] = pw[2] * qi
    D = _uv_delay_steps(param, dt)
    if D == 0
        # u and v driven by the current potential
        @inbounds @fastmath for i in eachindex(u)
            u[i] += dt * (-u[i] + v_post[i]) / τu
            v[i] += dt * (-v[i] + v_post[i]) / τv
            g = max(v[i] - θ_LTD, z) * max(v_post[i] - θ_LTP, z)
            K[i] += pq * Float64(g)
        end
    else
        # u and v driven by the potential of D steps ago; the LTP drive keeps the current one
        off = _uv_delay_slot!(vars, v_post, D)
        @unpack vbuf = vars
        @inbounds @fastmath for i in eachindex(u)
            Vd = vbuf[off+i]
            vbuf[off+i] = v_post[i]
            u[i] += dt * (-u[i] + Vd) / τu
            v[i] += dt * (-v[i] + Vd) / τv
            g = max(v[i] - θ_LTD, z) * max(v_post[i] - θ_LTP, z)
            K[i] += pq * Float64(g)
        end
    end
    _ev_ltd!(W, I, colptr, u, A_LTD, θ_LTD, Wmin, arrivals)
    tick[1] += 1
    steps[1] += 1
    steps[1] >= cache[8] && _ev_rebase!(c, vars)
    return nothing
end

# Rule switched off: the filters follow the potential, x_j = a_j q^n decays through q^n, K does not grow. The weights are up to date
# (`bring_weights_up_to_date!`): K and the snapshots are 0.
function idle_step!(c, param::vSTDPParameter, vars::vSTDPVariables, dt::AbstractFloat)
    @unpack x, pw, steps, cache, initialized = vars
    initialized[1] || return nothing
    _ev_check!(c, vars, param, dt)
    _idle_filters!(vars, param, c.v_post, dt)
    pw[1] *= cache[6]
    pw[2] *= cache[9]
    steps[1] += 1
    if steps[1] >= cache[8]              # new epoch: nothing to add to the weights
        x .*= pw[1]
        pw .= 1.0
        steps[1] = 0
    end
    return nothing
end

# one step of the filters `u`, `v` of the potential, delayed by `delay_uv`, without the rest of the rule
function _idle_filters!(vars, param, v_post, dt)
    @unpack u, v = vars
    @unpack τu, τv = param
    D = _uv_delay_steps(param, dt)
    off = D == 0 ? 0 : _uv_delay_slot!(vars, v_post, D)
    @inbounds for i in eachindex(u)
        Vd = D == 0 ? v_post[i] : vars.vbuf[off+i]
        D == 0 || (vars.vbuf[off+i] = v_post[i])
        u[i] += dt * (-u[i] + Vd) / τu
        v[i] += dt * (-v[i] + Vd) / τv
    end
    return nothing
end

export vSTDPParameter, vSTDPVariables, plasticityvariables, plasticity!

@doc raw"""
    vSTDPDenseParameter(; A_LTD = 8e-4, A_LTP = 1.4e-3, θ_LTD = -70mV, θ_LTP = -49mV,
                          τu = 20ms, τv = 7ms, τx = 15ms, Wmax = 30pF, Wmin = 0.1pF, delay_uv = 0ms,
                          active = [true])

Clock-driven voltage-based STDP (Clopath et al. 2010): the rule of [`vSTDPParameter`](@ref) evaluated on every
synapse at every step (O(nnz) per step). Same equations, update order, fields (without `epoch`) and precision, but
`syn.W` always holds the current weights and a negative `A_LTP` is allowed. State: `vSTDPDenseVariables`.

# Equations
With ``V_i`` the postsynaptic potential (`v_post`), ``u_i``, ``v_i`` its low-pass filters,
``x_j`` the presynaptic trace and ``[z]_+ = \max(z, 0)``:
```math
\begin{aligned}
τ_x \frac{dx_j}{dt} &= -x_j + \sum_k δ(t - t_j^k), \qquad
τ_u \frac{du_i}{dt} = -u_i + V_i(t - ε), \qquad
τ_v \frac{dv_i}{dt} = -v_i + V_i(t - ε),\\
Δw_{ij}^{LTD} &= -A_{LTD}\,[u_i - θ_{LTD}]_+ \quad \text{at each presynaptic spike of } j,\\
\frac{dw_{ij}^{LTP}}{dt} &= A_{LTP}\, x_j\, [v_i - θ_{LTD}]_+\, [V_i - θ_{LTP}]_+ .
\end{aligned}
```
A presynaptic spike increases ``x_j`` by ``1/τ_x`` (units 1/ms) and potentiation is a rate,
integrated over `dt`. The filtered potential ``v`` is compared with `θ_LTD`, the instantaneous
one with `θ_LTP`. ``ε`` = `delay_uv` delays the potential that drives ``u`` and ``v`` as in
[`vSTDPParameter`](@ref).

# Integration
`plasticity!` (only under `train!`), per step: (1) forward Euler for ``x`` (all presynaptic
neurons, including this step's spikes), (2) forward Euler for ``u`` and ``v`` (all
postsynaptic neurons, driven by the current `v_post`), (3) for each presynaptic neuron ``j``:
if ``j`` fired, LTD on its outgoing synapses and clamp at
`Wmin`; then, whether or not ``j`` fired, the LTP increment `dt * A_LTP * x * ...` on all its
outgoing synapses and clamp at `Wmax`. At the first call, the voltage traces ``u`` and ``v`` are
set to the current postsynaptic potential.

With one transmission delay per pair the trace ``x`` is stored per synapse and updated in two steps (decay, then the arriving spikes): the equations are the same, the
rounding is not, so a synapse equals one with a common delay up to rounding errors and not bit for bit.

# Fields
- `A_LTD::FT = 8 * 10e-5pA / mV` (= 8e-4): LTD amplitude per mV.
- `A_LTP::FT = 14 * 10e-5pA / (mV * mV)` (= 1.4e-3): LTP amplitude per mV².
- `θ_LTD::FT = -70mV`: LTD threshold (also used for the filtered potential in the LTP term).
- `θ_LTP::FT = -49mV`: LTP threshold on the instantaneous potential.
- `τu::FT = 20ms`: time constant of ``u`` (LTD filter).
- `τv::FT = 7ms`: time constant of ``v`` (LTP filter).
- `τx::FT = 15ms`: time constant of the presynaptic trace ``x``.
- `Wmax::FT = 30pF`, `Wmin::FT = 0.1pF`: weight bounds.
- `delay_uv::FT = 0ms`: delay ``ε`` of the potential that drives ``u`` and ``v``.
- `active::VBT = [true]`: present in the parameter type; activation is controlled by the
  `active` field of `vSTDPDenseVariables` (see `set_LTP!`).

# References
Clopath, C., Büsing, L., Vasilaki, E. & Gerstner, W. (2010). Connectivity reflects coding: a
model of voltage-based STDP with homeostasis. Nature Neuroscience 13, 344-352. The default
parameter values are not referenced in the code.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.Poisson(N = 50, param = SNN.PoissonParameter(20Hz))
P = SNN.AdEx(N = 10, param = SNN.AdExParameter())
syn = SNN.SpikingSynapse(E, P, :ge; conn = (p = 0.2, μ = 1.0), LTPParam = SNN.vSTDPDenseParameter())
SNN.train!(model = SNN.compose(; E, P, syn), duration = 200ms)
```

See also: [Plasticity: conventions and implementation notes](https://juliasnn.github.io/SpikingNeuralNetworks.jl/dev/catalogue/plasticity_conventions/).
"""
vSTDPDenseParameter

@snn_kw struct vSTDPDenseParameter{FT = Float32} <: LTPParameter
    A_LTD::FT = 8 * 10e-5pA / mV
    A_LTP::FT = 14 * 10e-5pA / (mV * mV)
    θ_LTD::FT = -70mV
    θ_LTP::FT = -49mV
    τu::FT = 20ms
    τv::FT = 7ms
    τx::FT = 15ms
    Wmax::FT = 30.0pF
    Wmin::FT = 0.1pF
    delay_uv::FT = 0ms
    active::VBT = [true]
end
needs_transpose(::vSTDPDenseParameter) = false

"""
    vSTDPDenseVariables(; Npre, Npost, u = zeros(Npost), v = zeros(Npost), x = zeros(Npre), vbuf = zeros(0),
                          vslot = [1, 0], active = [true], initialized = [false])

State of `vSTDPDenseParameter`: `u`, `v` (low-pass filters of the postsynaptic potential with
time constants `τu`, `τv`, length `Npost`, mV), `x` (presynaptic spike trace, length `Npre`; with one transmission delay per pair one entry per synapse;
1/ms), the delay buffer of `delay_uv` (`vbuf`: `D` slots of `Npost` values, `vslot`: next slot and `D`),
the `active` flag and `initialized`: while `initialized[1]` is false, the first
`plasticity!` call sets `u` and `v` to the postsynaptic potential.
"""
vSTDPDenseVariables

@snn_kw struct vSTDPDenseVariables{VFT = Vector{Float32},VIT = Vector{Int},IT = Int} <: LTPVariables
    ## Plasticity variables
    Npost::IT
    Npre::IT
    u::VFT = zeros(Npost) # postsynaptic potential filtered with τu (LTD)
    v::VFT = zeros(Npost) # postsynaptic potential filtered with τv (LTP)
    x::VFT = zeros(Npre) # presynaptic spike trace
    vbuf::VFT = zeros(0) # delayed potential (delay_uv): D slots of Npost values
    vslot::VIT = [1, 0]  # next slot of vbuf, number of slots D it was filled for
    active::VBT = [true]
    initialized::VBT = [false] # u, v are set to v_post at the first plasticity! call
end

_rule_threads(::vSTDPDenseParameter) = false     # the per-step kernel is serial
_presynaptic_traces(::vSTDPDenseVariables) = (:x,)

function plasticityvariables(param::T, Npre, Npost) where {T<:vSTDPDenseParameter}
    return vSTDPDenseVariables(Npre = Npre, Npost = Npost, VFT = _vft(param))
end

# Low-pass filters `u`, `v` of the potential `V` (one entry per postsynaptic neuron). Without `@fastmath` and `@turbo`: these let the
# compiler round the vectorised part of the loop and its remainder differently, so the bits of a neuron would depend on its position
# and on the size of the population. `ivdep`: the three arrays are distinct.
function _uv_filter!(u, v, V, dt, τu, τv)
    @inbounds @simd ivdep for i in eachindex(u)
        u[i] += dt * (-u[i] + V[i]) / τu
        v[i] += dt * (-v[i] + V[i]) / τv
    end
    return nothing
end

# one step of the filters `u`, `v`, driven by the potential or, with `delay_uv`, by that of D steps ago, which the current one then replaces
function _filter_potential!(vars::vSTDPDenseVariables, param::vSTDPDenseParameter, v_post, dt)
    @unpack u, v = vars
    @unpack τu, τv = param
    D = _uv_delay_steps(param, dt)
    D == 0 && return _uv_filter!(u, v, v_post, dt, τu, τv)
    off = _uv_delay_slot!(vars, v_post, D)
    vbuf = vars.vbuf
    _uv_filter!(u, v, view(vbuf, (off+1):(off+length(u))), dt, τu, τv)
    copyto!(vbuf, off + 1, v_post, 1, length(u))
    return nothing
end

"""
    plasticity!(c::AbstractSparseSynapse, param::vSTDPDenseParameter, variables::vSTDPDenseVariables, dt::AbstractFloat, T::Time)

One step of the dense voltage-based STDP rule `vSTDPDenseParameter` (see its docstring for the
equations and the update order): updates the traces in `variables` and the weights `c.W` in
place, clamping them to `[Wmin, Wmax]`. Called by `train!`, never by `sim!`.
"""
function plasticity!(
    c::PT,
    param::vSTDPDenseParameter,
    plasticity::vSTDPDenseVariables,
    arrivals,
    dt::AbstractFloat,
    T::Time,
) where {PT<:AbstractSparseSynapse}
    @unpack rowptr, colptr, I, J, index, W, v_post, g, index = c
    arrives = arriving_flags(c)      # presynaptic spikes that reach the synapses in this step
    @unpack u, v, x, initialized = plasticity
    @unpack A_LTD, A_LTP, θ_LTD, θ_LTP, τu, τv, τx, Wmax, Wmin = param
    z = zero(eltype(W))
    if !initialized[1]
        u .= v_post
        v .= v_post
        initialized[1] = true
    end
    dtA_LTP = dt * A_LTP

    # update pre-synaptic spike trace
    @fastmath @inbounds begin
        for j in eachindex(arrives) # Iterate over all columns, j: presynaptic neuron
            x[j] += -dt * x[j] / τx + arrives[j] / τx
        end

        _filter_potential!(plasticity, param, v_post, dt)
        for j in eachindex(arrives) # Iterate over presynaptic neurons
            if arrives[j]
                @turbo for s = colptr[j]:(colptr[j+1]-1)
                    W[s] += - A_LTD * clamp(u[I[s]] - θ_LTD, z, Inf)
                    W[s] < Wmin && (W[s] = Wmin)
                end
            end
            @turbo for s = colptr[j]:(colptr[j+1]-1)
                W[s] += dtA_LTP *
                    x[j] *
                    clamp(v[I[s]] - θ_LTD, z, Inf) *
                    clamp(v_post[I[s]] - θ_LTP, z, Inf)
                W[s] > Wmax && (W[s] = Wmax)
            end
        end

    end
end

# One delay per pair: the same step with the trace `x` of every synapse. Without `@turbo`, so that the bits of a synapse do not depend on its position.
function plasticity!(
    c::AbstractSparseSynapse,
    param::vSTDPDenseParameter,
    plasticity::vSTDPDenseVariables,
    arrivals::ArrivalEvents,
    dt::AbstractFloat,
    T::Time,
)
    @unpack W, I, v_post = c
    @unpack u, v, x, initialized = plasticity
    @unpack A_LTD, A_LTP, θ_LTD, θ_LTP, τx, Wmax, Wmin = param
    if !initialized[1]
        u .= v_post
        v .= v_post
        initialized[1] = true
    end

    # 1. traces, with the arrivals of this step; 2. filters of the potential
    @inbounds @simd for s in eachindex(x)
        x[s] -= dt * x[s] / τx
    end
    _increment_traces!(x, arrivals, 1 / τx)
    _filter_potential!(plasticity, param, v_post, dt)

    # 3. depression at the arrivals; 4. potentiation of all synapses
    foreach_arrival_chunk((ch, targets) -> _depress_arrivals!(W, I, u, _due(arrivals, ch), A_LTD, θ_LTD, Wmin), arrivals)
    _potentiate_all!(W, I, x, v, v_post, dt * A_LTP, θ_LTD, θ_LTP, Wmax)
    return nothing
end

@inline function _depress_arrivals!(W, I, u, queue::ArrivalQueue, A_LTD, θ_LTD, Wmin)
    @inbounds for k in 1:queue.n
        s = queue.synapse[k]
        W[s] = max(W[s] - A_LTD * max(u[I[s]] - θ_LTD, zero(θ_LTD)), Wmin)
    end
    return nothing
end

# `ivdep`: a synapse writes its own weight only, the other arrays are read
function _potentiate_all!(W, I, x, v, v_post, dtA_LTP, θ_LTD, θ_LTP, Wmax)
    z = zero(eltype(W))
    @inbounds @simd ivdep for s in eachindex(W)
        i = I[s]
        W[s] = min(W[s] + dtA_LTP * x[s] * max(v[i] - θ_LTD, z) * max(v_post[i] - θ_LTP, z), Wmax)
    end
    return nothing
end

# rule switched off: the trace decays without spikes, the filters follow the potential
function idle_step!(c, param::vSTDPDenseParameter, vars::vSTDPDenseVariables, dt::AbstractFloat)
    vars.initialized[1] || return nothing
    x, τx = vars.x, param.τx
    @inbounds @simd for j in eachindex(x)
        x[j] -= dt * x[j] / τx
    end
    return _filter_potential!(vars, param, c.v_post, dt)
end

export vSTDPDenseParameter, vSTDPDenseVariables
