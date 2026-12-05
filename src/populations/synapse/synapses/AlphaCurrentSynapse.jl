#=
AlphaCurrentSynapse: current-based synapse with any number of alpha-function receptors.

Purpose: the synapse of the BMTK/NEST `glif_psc` and `iaf_psc_alpha` point networks, where each connection selects one
receptor port by index (`receptor_type`) and carries a signed current weight (pA). Usable by every generalized IF
population (`IF`, `AdEx`, `GLIF`).

Inputs: spike weights (pA) written by the connections into the receptor buffers `r1 .. rn` (or the names given).
Outputs: `syn_curr = -I_mean`, where `I_mean` is the exact mean over the step of the summed alpha currents.
=#

@doc raw"""
    AlphaCurrentSynapse(; τ = [2ms], names = (:r1, ..., :rn), polarity = nothing, VFT = Vector{Float32})
    AlphaCurrentSynapse(; exc = (names = ..., τ = ...), inh = (names = ..., τ = ...), VFT = Vector{Float32})
    AlphaCurrentSynapse(; ports = (τ_fast = ..., τ_slow = ..., amp_slow = ...), names = ..., polarity = ..., VFT = Vector{Float32})

Current-based synapse with `n` receptors, each with alpha-function kinetics of time constant `τ[k]` (ms). `τ` is a vector (one
entry per receptor, the same for all neurons), a matrix `N x n` (one row per neuron) or an [`Indexed`](@ref) table with one row per
parameter set and one column per receptor (the neurons choose their row; see the table constructor below).
Connections select a receptor by its name (`:r1`, `:r2`, ... by default, or the symbols given in `names`). Weights are
signed currents in pA: a positive weight depolarises, a negative weight hyperpolarises, on any receptor.

# Polarity
Each receptor can be declared excitatory or inhibitory: `polarity` is a vector with `:exc` or `:inh` for every receptor (`nothing`:
no declaration, nothing is checked). The second form lists the excitatory and the inhibitory receptors separately (`τ` of each group
as in the first form; both groups of the same kind, vectors or tables sharing one row map); the receptors are ordered excitatory
first. A `SpikingSynapse` onto a receptor with a declared polarity warns when it holds a weight of the opposite sign (the library
warns, and does not stop, on negative weights in general). With a declared polarity for every receptor, the synaptic current can be
monitored per group: `monitor!(E, [:syn_curr_exc, :syn_curr_inh])` records the contributions of the excitatory and of the
inhibitory receptors to `syn_curr` (their sum is `syn_curr`, up to rounding); nothing is computed when they are not monitored.

# Ports (fast and slow alpha)
`ports = (τ_fast, τ_slow, amp_slow)` declares ports of the `glif_psc_double_alpha` kind: a connection adds one weight ``w`` to port
``p``, which drives a fast alpha function (time constant `τ_fast[p]`, weight ``w``) and a slow one (`τ_slow[p]`, weight
`amp_slow[p]` ``w``), ``I_p(t) = w\,[\alpha(t;\tau_{fast}) + a_{slow}\,\alpha(t;\tau_{slow})]``. Each of the three is a vector with one
entry per port, a matrix `N x ports` or an `Indexed` table (rows x ports; a vector next to a table is the same for every row), with
the same exact-mean integration and per-row coefficient tables as `τ` below. The two alpha functions of port ``p`` are the receptors
`2p-1` and `2p` of the state (`x`, `I`: `N x 2 ports`); `names`, `polarity` and the connections refer to ports.
The input buffers of the ports are the matrix `receptors.ports` of size `n_ports x N` (the ports of one neuron are adjacent in
memory); the named buffers `receptors.r1`, ... are its rows (strided views). A connection writes `receptors.ports[p, i] += w`.

# Equations
For receptor ``k`` with time constant ``\tau_k`` and input spikes of weight ``w`` at times ``t_s``:
```math
\frac{dx_k}{dt} = -\frac{x_k}{\tau_k} + \frac{e}{\tau_k} \sum_s w_s\,\delta(t - t_s), \qquad
\frac{dI_k}{dt} = x_k - \frac{I_k}{\tau_k}
```
so that one spike of weight ``w`` gives ``I_k(t) = w \frac{e\,t}{\tau_k} e^{-t/\tau_k}``, with peak ``w`` at ``t = \tau_k``
(the normalisation of NEST `iaf_psc_alpha` and `glif_psc`). The synaptic current is ``I_{syn} = -\sum_k I_k``
(neuron convention ``C\,dV/dt = \ldots - I_{syn}``).

# Integration
Exact. At each step of length ``h``, the input accumulated in the receptor buffers is added to ``x_k`` (as ``w e/\tau_k``);
then the exact mean of ``\sum_k I_k`` over the step is stored in `I_mean` (used by the neuron as the synaptic current of the
step), and ``(x_k, I_k)`` are advanced exactly:
```math
I_k \leftarrow (I_k + h\,x_k)\,e^{-h/\tau_k}, \qquad x_k \leftarrow x_k\,e^{-h/\tau_k}.
```
The mean over the step is ``\bar I_k = I_k\,\tau_k (1 - E_k)/h + x_k\,\tau_k\,[\tau_k (1 - E_k)/h - E_k]``,
``E_k = e^{-h/\tau_k}``. The coefficients are computed in Float64 from `dt` at every step and rounded to the precision of
the population. The receptor buffers are then zeroed.

# Fields
- `τ = [2ms]`: time constants of the receptors (ms): vector of length `n`, matrix `N x n` or `Indexed` table (see above).
- `names::NT`: names of the receptor buffers, default `(:r1, ..., :rn)`.
- `polarity::Vector{Int8}`: `1` excitatory, `-1` inhibitory, `0` not declared, one entry per receptor (per port with `ports`).
- `amp::Tamp`: `amp_slow` of the ports (`nothing` without ports).

The precision follows `VFT` (default `Vector{Float32}`; `AlphaCurrentSynapse(VFT = Vector{Float64}, ...)` for Float64).
With per-neuron or `Indexed` time constants the coefficients (`E_k`, the mean coefficients and the spike scale) are computed once per
table row (or neuron) and per `dt`, and kept in the state `AlphaCurrentSynapseVars`; they are refreshed when `dt` changes, and by
[`refresh_coefficients!`](@ref) after an in-place edit of `τ`. A population with `N` neurons needs a matrix of `N` rows or an
`Indexed` map of length `N`.
State variables: `AlphaCurrentSynapseVars`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
syn = SNN.AlphaCurrentSynapse(τ = [5.5ms, 8.5ms, 2.8ms, 5.8ms])     # the BMTK GLIF receptors 1..4
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(3), synapse = syn)
```
"""
AlphaCurrentSynapse

# `Tτ`: the form of the time constants, a vector with one entry per receptor, or a matrix (neurons or table rows x receptors, an
# `Indexed` table for populations drawn from a few parameter sets). The precision is the element type of `VFT` (phantom parameter).
# `Tamp`: `Nothing` for receptors with one alpha function each; for ports (fast and slow alpha, see the docstring) the weight of the
# slow alpha relative to the fast one, in the form of τ (one entry or column per port)
struct AlphaCurrentSynapse{VFT<:AbstractVector{<:AbstractFloat},Tτ<:AbstractArray{<:AbstractFloat},NT<:Tuple,Tamp} <: AbstractSynapseParameter
    τ::Tτ
    names::NT
    polarity::Vector{Int8}
    amp::Tamp
end

# polarity of the receptors: `:exc` -> 1, `:inh` -> -1
function _alpha_polarity(polarity, n::Integer)
    polarity === nothing && return zeros(Int8, n)
    length(polarity) == n || throw(ArgumentError("AlphaCurrentSynapse: $(length(polarity)) polarities for $n receptors"))
    code(p) = p isa Integer ? Int8(sign(p)) : p === :exc ? Int8(1) : p === :inh ? Int8(-1) : throw(ArgumentError("AlphaCurrentSynapse: a polarity is :exc or :inh, got $(repr(p))"))
    return Int8[code(p) for p in polarity]
end

# number of receptors of a time-constant field: its length (one entry per receptor) or its number of columns
_alpha_nreceptors(τ::AbstractVector) = length(τ)
_alpha_nreceptors(τ::AbstractMatrix) = size(τ, 2)

# number of neurons a matrix-form field describes (`nothing` for the per-receptor vector)
_alpha_neurons(::AbstractVector) = nothing
_alpha_neurons(τ::AbstractMatrix) = size(τ, 1)

_alpha_precision(::Type{FT}, τ::Indexed) where {FT} = eltype(τ) === FT ? τ : _indexed_unchecked(FT.(τ.table), τ.index)
_alpha_precision(::Type{FT}, τ::AbstractArray) where {FT} = eltype(τ) === FT ? τ : FT.(τ)

# `(:r1, :r2, ..., :rn)`
_alpha_default_names(n::Integer) = ntuple(k -> Symbol(:r, k), n)

function AlphaCurrentSynapse(; VFT::Type{<:AbstractVector{<:AbstractFloat}} = Vector{Float32}, τ = nothing, names = nothing,
                             polarity = nothing, exc = nothing, inh = nothing, ports = nothing)
    amp = nothing
    if ports !== nothing
        (τ === nothing && exc === nothing && inh === nothing) || throw(ArgumentError("AlphaCurrentSynapse: `ports` replaces `τ`, `exc` and `inh`"))
        τ, amp = _alpha_ports(ports)
    end
    if exc !== nothing || inh !== nothing
        (names === nothing && polarity === nothing && τ === nothing) ||
            throw(ArgumentError("AlphaCurrentSynapse: `exc`/`inh` replace `τ`, `names` and `polarity`"))
        τ, names, polarity = _alpha_groups(exc, inh)
    end
    τ === nothing && (τ = [2.0])
    τ isa Indexed && ndims(τ) == 1 && throw(ArgumentError("AlphaCurrentSynapse: an `Indexed` τ needs a table with one column per receptor"))
    τ isa Real && (τ = [τ])
    τf = _alpha_precision(eltype(VFT), τ)
    n = _alpha_nreceptors(τf)
    n >= 1 || throw(ArgumentError("AlphaCurrentSynapse needs at least one receptor (τ is empty)"))
    all(>(0), τf isa Indexed ? τf.table : τf) || throw(ArgumentError("AlphaCurrentSynapse: every τ must be positive, got $τf"))
    nnames = amp === nothing ? n : n ÷ 2     # a port is two receptors
    names = names === nothing ? _alpha_default_names(nnames) : Tuple(names)
    length(names) == nnames || throw(ArgumentError("AlphaCurrentSynapse: $(length(names)) names for $nnames $(amp === nothing ? "receptors" : "ports")"))
    allunique(names) || throw(ArgumentError("AlphaCurrentSynapse: receptor names must be distinct, got $names"))
    :ports in names && throw(ArgumentError("AlphaCurrentSynapse: `:ports` is the name of the port matrix, not of a receptor"))
    ampf = amp === nothing ? nothing : _alpha_precision(eltype(VFT), amp)
    return AlphaCurrentSynapse{VFT,typeof(τf),typeof(names),typeof(ampf)}(τf, names, _alpha_polarity(polarity, nnames), ampf)
end

# `ports = (τ_fast, τ_slow, amp_slow)`, each a vector with one entry per port, a matrix (neurons x ports) or an `Indexed` table; a
# vector next to a table is the same for every row. Returns the time constants of the receptors (fast_1, slow_1, fast_2, ...) and `amp_slow`.
function _alpha_ports(ports)
    fields = map(k -> (haskey(ports, k) ? ports[k] : throw(ArgumentError("AlphaCurrentSynapse: `ports` needs τ_fast, τ_slow and amp_slow"))),
                 (:τ_fast, :τ_slow, :amp_slow))
    fields = map(f -> f isa Real ? [f] : f, fields)
    all(f -> f isa AbstractVector, fields) && begin
        length(fields[1]) == length(fields[2]) == length(fields[3]) ||
            throw(ArgumentError("AlphaCurrentSynapse: τ_fast, τ_slow and amp_slow need one entry per port"))
        τ = similar(float.(fields[1]), 2 * length(fields[1]))
        τ[1:2:end] .= fields[1]
        τ[2:2:end] .= fields[2]
        return τ, collect(float.(fields[3]))
    end
    tables = filter(f -> f isa Indexed, collect(fields))
    mats = filter(f -> f isa AbstractMatrix && !(f isa Indexed), collect(fields))
    (isempty(tables) || isempty(mats)) || throw(ArgumentError("AlphaCurrentSynapse: `ports` mixes per-neuron matrices and `Indexed` tables"))
    index = isempty(tables) ? nothing : first(tables).index
    all(t -> t.index == index, tables) || throw(ArgumentError("AlphaCurrentSynapse: the `Indexed` tables of `ports` need the same row map"))
    plain(f) = f isa Indexed ? f.table : f
    rows = isempty(tables) ? size(first(mats), 1) : size(first(tables).table, 1)
    expand(f) = f isa AbstractVector ? repeat(permutedims(float.(f)), rows) : float.(plain(f))
    fast, slow, amp = map(expand, fields)
    size(fast) == size(slow) == size(amp) || throw(ArgumentError("AlphaCurrentSynapse: τ_fast, τ_slow and amp_slow need one column per port"))
    τ = zeros(eltype(fast), rows, 2 * size(fast, 2))
    τ[:, 1:2:end] .= fast
    τ[:, 2:2:end] .= slow
    return index === nothing ? (τ, amp) : (Indexed(τ, index), Indexed(amp, index))
end

# `exc`/`inh` = (names, τ) of each group: the groups are joined, excitatory receptors first
function _alpha_groups(exc, inh)
    groups = [(g, pol) for (g, pol) in ((exc, :exc), (inh, :inh)) if g !== nothing]
    τs = [_alpha_group_τ(g.τ) for (g, _) in groups]
    τ = if all(t -> t isa Indexed, τs)
        all(t -> t.index == first(τs).index, τs) || throw(ArgumentError("AlphaCurrentSynapse: `exc` and `inh` tables need the same row map"))
        Indexed(reduce(hcat, [t.table for t in τs]), first(τs).index)
    elseif all(t -> t isa AbstractVector, τs)
        reduce(vcat, τs)
    elseif all(t -> t isa AbstractMatrix && !(t isa Indexed), τs)
        reduce(hcat, τs)
    else
        throw(ArgumentError("AlphaCurrentSynapse: `exc` and `inh` must give τ in the same form (vectors, matrices or tables of one row map)"))
    end
    names = reduce(vcat, [collect(Symbol.(g.names)) for (g, _) in groups])
    polarity = reduce(vcat, [fill(pol, length(g.names)) for (g, pol) in groups])
    return τ, Tuple(names), polarity
end
_alpha_group_τ(τ::Real) = [τ]
_alpha_group_τ(τ) = τ

@doc raw"""
    AlphaCurrentSynapse(table::AbstractMatrix, index; kwargs...)
    AlphaCurrentSynapse(taus::AbstractVector{<:AbstractVector}, index; kwargs...)

Synapse whose time constants come from a table with one row per parameter set and one column per receptor (or a vector of
per-set vectors `taus`), and the row map `index` of the neurons (`τ = Indexed(table, index)`; pass the map shared with the
`GLIFParameter` of the population). `kwargs` are those of `AlphaCurrentSynapse(; ...)`.

# Example
```jldoctest
julia> using SNNModels

julia> syn = AlphaCurrentSynapse([2.0 8.0; 5.0 10.0], [1, 2, 2, 1]);

julia> syn.τ[2, :], syn.names
(Float32[5.0, 10.0], (:r1, :r2))
```
"""
AlphaCurrentSynapse(table::AbstractMatrix{<:Real}, index::AbstractVector{<:Integer}; kwargs...) =
    AlphaCurrentSynapse(; τ = Indexed(table, index), kwargs...)
AlphaCurrentSynapse(taus::AbstractVector{<:AbstractVector{<:Real}}, index::AbstractVector{<:Integer}; kwargs...) =
    AlphaCurrentSynapse(permutedims(reduce(hcat, taus)), index; kwargs...)

## Step coefficients of the time-constant forms

# τ is a vector (one entry per receptor, the same for all neurons): the coefficients are computed at every step in the receptor
# loop, nothing is stored
abstract type AlphaCoefficients end
struct AlphaConstCoefs <: AlphaCoefficients end

# τ per neuron (matrix) or per table row (`Indexed`): coefficients per receptor and row (neuron or table row), valid for `dt`;
# `index` is the row map of the table form (`nothing` for per-neuron τ)
mutable struct AlphaStoredCoefs{A<:NamedTuple,I} <: AlphaCoefficients
    coef::A         # E, c_I, c_x, s: matrices rows x n_receptors
    index::I
    dt::Float64     # NaN: not computed yet
end


"""
    AlphaCurrentSynapseVars{MFT, VFT} <: AbstractSynapseVariable

State variables of `AlphaCurrentSynapse`.

# Fields
- `N::Int = 100`: number of neurons.
- `x::MFT`: rise variables (pA/ms), `N x n_receptors`.
- `I::MFT`: receptor currents (pA), `N x n_receptors`.
- `I_mean::VFT`: mean over the last step of the summed receptor currents (pA), one entry per neuron.
- `I_exc`, `I_inh`: contributions of the excitatory and inhibitory receptors to `syn_curr` (pA), one entry per neuron; empty
  unless monitored (`monitor!(E, [:syn_curr_exc, :syn_curr_inh])`).
- `coefs`: step coefficients stored for per-neuron or `Indexed` time constants (`AlphaConstCoefs` when `τ` is a vector).
"""
AlphaCurrentSynapseVars

@snn_kw struct AlphaCurrentSynapseVars{MFT = Matrix{Float32}, VFT = Vector{Float32}, CT<:AlphaCoefficients} <: AbstractSynapseVariable
    N::Int = 100
    x::MFT = zeros(eltype(MFT), N, 1)
    I::MFT = zeros(eltype(MFT), N, 1)
    I_mean::VFT = zeros(eltype(VFT), N)
    coefs::CT = AlphaConstCoefs()
    I_exc::VFT = zeros(eltype(VFT), 0)
    I_inh::VFT = zeros(eltype(VFT), 0)
end

function synaptic_variables(synapse::AlphaCurrentSynapse, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    n = _alpha_nreceptors(synapse.τ)
    neurons = _alpha_neurons(synapse.τ)
    neurons === nothing || neurons == N || throw(ArgumentError(
        "AlphaCurrentSynapse: τ describes $neurons neurons, the population has N = $N"))
    return AlphaCurrentSynapseVars(; N = N, MFT = Matrix{FT}, VFT = Vector{FT},
        x = zeros(FT, N, n), I = zeros(FT, N, n), I_mean = zeros(FT, N), coefs = _alpha_coefficients(synapse.τ, N, FT))
end

function synaptic_receptors(synapse::AlphaCurrentSynapse, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    synapse.amp === nothing && return NamedTuple{synapse.names}(ntuple(_ -> zeros(FT, N), length(synapse.names)))
    # ports: one matrix, the ports of a neuron adjacent; the named buffers are its rows
    ports = zeros(FT, length(synapse.names), N)
    return NamedTuple{(synapse.names..., :ports)}((ntuple(k -> view(ports, k, :), length(synapse.names))..., ports))
end

# connections name the receptor buffer directly; the E/I aliases (`:ge`, `:glu`, ...) have no meaning here
function get_synapse_symbol(synapse::AlphaCurrentSynapse, sym::Symbol)
    sym in synapse.names && return sym
    throw(ArgumentError("AlphaCurrentSynapse has the receptors $(synapse.names); got the target :$sym"))
end

## Exact one-step coefficients of one receptor

# Returns (E, c_I, c_x, s): decay `E = exp(-h/τ)`, mean coefficients `I_mean = c_I I + c_x x`, and the spike scale `s = e/τ`.
# Float64, rounded to `FT`. `1 - E` is written with `expm1` to keep its digits at small `h/τ`.
@inline function _alpha_coeffs(::Type{FT}, dt, τ) where {FT<:AbstractFloat}
    h, t = Float64(dt), Float64(τ)
    E = exp(-h / t)
    one_minus_E = -expm1(-h / t)
    c_I = t * one_minus_E / h
    c_x = t * (c_I - E)
    return FT(E), FT(c_I), FT(c_x), FT(ℯ / t)
end

# `Indexed` time constants use the table kind (coefficients per table row, read through the map) from `_TABLE_KIND_MIN_N` neurons
# on (see glif_coefficients.jl) and the neuron kind (coefficients expanded per neuron) below; `layout` is :auto, :table or :neuron
_alpha_coefficients(::AbstractVector, N, ::Type; layout::Symbol = :auto) = AlphaConstCoefs()
function _alpha_coefficients(τ::AbstractMatrix, N, ::Type{FT}; layout::Symbol = :auto) where {FT}
    table_kind = τ isa Indexed && (layout === :table || (layout === :auto && N >= _TABLE_KIND_MIN_N))
    rows = table_kind ? size(τ.table, 1) : size(τ, 1)
    n = size(τ, 2)
    coef = (E = zeros(FT, rows, n), c_I = zeros(FT, rows, n), c_x = zeros(FT, rows, n), s = zeros(FT, rows, n))
    return AlphaStoredCoefs(coef, table_kind ? τ.index : nothing, NaN)
end

# the values the stage computes from: the table rows (table kind) or the time constants of the neurons
_alpha_source(c::AlphaStoredCoefs{A,Nothing}, τ) where {A<:NamedTuple} = τ
_alpha_source(c::AlphaStoredCoefs{A,<:AbstractVector}, τ) where {A<:NamedTuple} = τ.table

# computes the stored coefficients for `dt`
function _alpha_fill!(c::AlphaStoredCoefs, synapse, dt, ::Type{FT}) where {FT}
    table = _alpha_source(c, synapse.τ)
    amp = synapse.amp === nothing ? nothing : _alpha_source(c, synapse.amp)
    @inbounds for k in axes(c.coef.E, 2), r in axes(c.coef.E, 1)
        E, c_I, c_x, s = _alpha_coeffs(FT, dt, table[r, k])
        # the slow alpha of a port carries `amp_slow` times the weight of the port
        amp === nothing || iseven(k) && (s *= FT(amp[r, k >> 1]))
        c.coef.E[r, k], c.coef.c_I[r, k], c.coef.c_x[r, k], c.coef.s[r, k] = E, c_I, c_x, s
    end
    c.dt = Float64(dt)
    return nothing
end

_alpha_prepare!(::AlphaConstCoefs, synapse, dt, ::Type) = nothing
function _alpha_prepare!(c::AlphaStoredCoefs, synapse, dt, ::Type{FT}) where {FT}
    c.dt == Float64(dt) || _alpha_fill!(c, synapse, dt, FT)
    return nothing
end

# once per step before the neuron loops (the chunks of a threaded step only read the stored coefficients)
_prepare_synapse!(synapse::AlphaCurrentSynapse, synvars::AlphaCurrentSynapseVars, dt) =
    _alpha_prepare!(synvars.coefs, synapse, dt, eltype(synvars.I_mean))

"""
    refresh_coefficients!(synvars::AlphaCurrentSynapseVars, synapse::AlphaCurrentSynapse)

Recompute the step coefficients at the next step. Needed only after editing the array `synapse.τ` in place: the coefficients of
per-neuron and `Indexed` time constants are computed once per `dt`.
"""
function refresh_coefficients!(synvars::AlphaCurrentSynapseVars, ::AlphaCurrentSynapse)
    synvars.coefs isa AlphaStoredCoefs && (synvars.coefs.dt = NaN)
    return synvars
end

# the stored coefficients as arrays indexed by (neuron, receptor)
_alpha_view(c::AlphaStoredCoefs{A,Nothing}) where {A} = c.coef
_alpha_view(c::AlphaStoredCoefs{A,<:AbstractVector}) where {A} = map(t -> _indexed_unchecked(t, c.index), c.coef)

## Update

@inline function update_synapses!(
    p::P,
    synapse::AlphaCurrentSynapse,
    receptors::RECT,
    synvars::AlphaCurrentSynapseVars,
    dt::AbstractFloat,
) where {P<:AbstractPopulation,RECT<:NamedTuple}
    _prepare_synapse!(synapse, synvars, dt)
    update_synapses!(p, synapse, receptors, synvars, dt, 1:Int(synvars.N))
end

# Chunk method: the neurons `rng` only; clears the input buffers of the same neurons.
@noinline function update_synapses!(
    p::P,
    synapse::AlphaCurrentSynapse,
    receptors::RECT,
    synvars::AlphaCurrentSynapseVars,
    dt::AbstractFloat,
    rng::UnitRange{Int},
) where {P<:AbstractPopulation,RECT<:NamedTuple}
    @unpack x, I, I_mean = synvars
    FT = eltype(I_mean)
    _alpha_prepare!(synvars.coefs, synapse, dt, FT)   # no-op when the step was prepared before the chunks

    # the mean current of the step is summed over the receptors
    @inbounds @simd for i in rng
        I_mean[i] = zero(FT)
    end
    _alpha_receptors!(synvars.coefs, synapse, receptors, x, I, I_mean, dt, rng)
    return nothing
end

## Split of the synaptic current by polarity (recording)

# contributions to `syn_curr` of the excitatory and inhibitory receptors, from the same expressions as the receptor loops
function _alpha_split!(synapse, receptors, synvars, dt, rng)
    x, I, Ie, Ii = synvars.x, synvars.I, synvars.I_exc, synvars.I_inh
    FT = eltype(Ie)
    ac = synvars.coefs isa AlphaStoredCoefs ? _alpha_view(synvars.coefs) : nothing
    for i in rng
        Ie[i] = zero(FT)
        Ii[i] = zero(FT)
    end
    ports = synapse.amp !== nothing
    for k in axes(x, 2)
        p = ports ? (k + 1) >> 1 : k
        target = synapse.polarity[p] > 0 ? Ie : Ii
        _, c_I0, c_x0, s0 = _alpha_coeffs(FT, dt, ac === nothing ? synapse.τ[k] : one(FT))
        ports && ac === nothing && iseven(k) && (s0 *= FT(synapse.amp[p]))
        for i in rng
            c_I, c_x, s = ac === nothing ? (c_I0, c_x0, s0) : (ac.c_I[i, k], ac.c_x[i, k], ac.s[i, k])
            input = ports ? receptors.ports[p, i] : receptors[k][i]
            target[i] -= c_I * I[i, k] + c_x * (x[i, k] + s * input)
        end
    end
    return nothing
end

## Polarity: connection check and recording hooks

# once per step, before the receptors are advanced; computes the split currents only when they are monitored
_prepare_split!(p, dt) = nothing
function _prepare_split!(p::AbstractGeneralizedIF, dt)
    hasfield(typeof(p), :synvars) && p.synvars isa AlphaCurrentSynapseVars && !isempty(p.synvars.I_exc) &&
        _alpha_split!(p.synapse, p.receptors, p.synvars, dt, 1:Int(p.synvars.N))
    return nothing
end

# the receptor of `post.synapse` that the connection onto `sym` writes to, and its polarity (0: not declared)
_polarity_of(post, sym::Symbol) = 0
function _polarity_of(post::AbstractGeneralizedIF, sym::Symbol)
    hasfield(typeof(post), :synapse) && post.synapse isa AlphaCurrentSynapse || return 0
    k = findfirst(==(Symbol(get_synapse_symbol(post.synapse, sym))), post.synapse.names)
    return k === nothing ? 0 : Int(post.synapse.polarity[k])
end

# warns when `W` holds weights against the declared polarity of the target receptor (called by `SpikingSynapse`)
function _check_polarity(post, sym::Symbol, W)
    pol = _polarity_of(post, sym)
    pol == 0 && return nothing
    bad = pol > 0 ? count(<(0), W) : count(>(0), W)
    bad > 0 && @warn "$bad of $(length(W)) weights have the sign opposite to the $(pol > 0 ? "excitatory" : "inhibitory") receptor :$sym of $(post.name)"
    return nothing
end

# the derived quantities `syn_curr_exc`, `syn_curr_inh` of a population with an `AlphaCurrentSynapse`
_derived_record(obj, sym::Symbol) = false
_derived_record(obj::AbstractGeneralizedIF, sym::Symbol) =
    sym in (:syn_curr_exc, :syn_curr_inh) && hasfield(typeof(obj), :synvars) && obj.synvars isa AlphaCurrentSynapseVars

function _enable_derived!(obj::AbstractGeneralizedIF, sym::Symbol)
    all(!=(0), obj.synapse.polarity) || throw(ArgumentError(
        "$sym needs the polarity of every receptor: AlphaCurrentSynapse(...; polarity = [:exc, :inh, ...])"))
    N = Int(obj.synvars.N)
    isempty(obj.synvars.I_exc) && (fill!(resize!(obj.synvars.I_exc, N), 0); fill!(resize!(obj.synvars.I_inh, N), 0))
    return nothing
end

_model_field(obj, key::Symbol) = getfield(obj, key)
_model_field(obj::AbstractGeneralizedIF, key::Symbol) =
    hasfield(typeof(obj), key) ? getfield(obj, key) : key === :syn_curr_exc ? obj.synvars.I_exc : obj.synvars.I_inh

# τ per receptor: the coefficients of receptor k are scalars of the loop over the neurons
function _alpha_receptors!(::AlphaConstCoefs, synapse::AlphaCurrentSynapse{<:Any,<:Any,<:Any,Nothing}, receptors, x, I, I_mean, dt, rng)
    FT = eltype(I_mean)
    z = zero(FT)
    h = FT(dt)
    @inbounds for k in eachindex(synapse.τ)
        E, c_I, c_x, s = _alpha_coeffs(FT, dt, synapse.τ[k])
        input = receptors[k]
        @simd for i in rng
            # spikes of this step enter the rise variable at the start of the step
            xk = x[i, k] + s * input[i]
            Ik = I[i, k]
            I_mean[i] += c_I * Ik + c_x * xk
            I[i, k] = (Ik + h * xk) * E
            x[i, k] = xk * E
            input[i] = z
        end
    end
end

# τ per neuron or per table row: the coefficients are read per neuron, or through the row map
function _alpha_receptors!(coefs::AlphaStoredCoefs, synapse::AlphaCurrentSynapse{<:Any,<:Any,<:Any,Nothing}, receptors, x, I, I_mean, dt, rng)
    FT = eltype(I_mean)
    z = zero(FT)
    h = FT(dt)
    ac = _alpha_view(coefs)
    @inbounds for k in axes(x, 2)
        input = receptors[k]
        @simd ivdep for i in rng
            xk = x[i, k] + ac.s[i, k] * input[i]
            Ik = I[i, k]
            I_mean[i] += ac.c_I[i, k] * Ik + ac.c_x[i, k] * xk
            I[i, k] = (Ik + h * xk) * ac.E[i, k]
            x[i, k] = xk * ac.E[i, k]
            input[i] = z
        end
    end
end

# Ports: a connection adds the weight of port `p` to `receptors.ports[p, i]`; receptors 2p-1 (fast alpha, weight w) and 2p (slow alpha,
# weight amp_slow[p] w) both read it, and the buffer is cleared after the slow one. τ per port: coefficients are scalars of the loop.
function _alpha_receptors!(::AlphaConstCoefs, synapse::AlphaCurrentSynapse{<:Any,<:Any,<:Any,<:AbstractArray}, receptors, x, I, I_mean, dt, rng)
    FT = eltype(I_mean)
    z = zero(FT)
    h = FT(dt)
    ports = receptors.ports
    @inbounds for k in axes(x, 2)
        p = (k + 1) >> 1
        E, c_I, c_x, s = _alpha_coeffs(FT, dt, synapse.τ[k])
        iseven(k) && (s *= FT(synapse.amp[p]))
        @simd for i in rng
            xk = x[i, k] + s * ports[p, i]
            Ik = I[i, k]
            I_mean[i] += c_I * Ik + c_x * xk
            I[i, k] = (Ik + h * xk) * E
            x[i, k] = xk * E
        end
        iseven(k) && @simd for i in rng
            ports[p, i] = z
        end
    end
end

# τ and amp_slow per neuron or per table row: the coefficients (with amp_slow in the spike scale of the slow alpha) are read per neuron
function _alpha_receptors!(coefs::AlphaStoredCoefs, synapse::AlphaCurrentSynapse{<:Any,<:Any,<:Any,<:AbstractArray}, receptors, x, I, I_mean, dt, rng)
    FT = eltype(I_mean)
    z = zero(FT)
    h = FT(dt)
    ac = _alpha_view(coefs)
    ports = receptors.ports
    @inbounds for k in axes(x, 2)
        p = (k + 1) >> 1
        @simd ivdep for i in rng
            xk = x[i, k] + ac.s[i, k] * ports[p, i]
            Ik = I[i, k]
            I_mean[i] += ac.c_I[i, k] * Ik + ac.c_x[i, k] * xk
            I[i, k] = (Ik + h * xk) * ac.E[i, k]
            x[i, k] = xk * ac.E[i, k]
        end
        iseven(k) && @simd for i in rng
            ports[p, i] = z
        end
    end
end

## Synaptic current

@inline function synaptic_current!(
    p::P,
    synapse::AlphaCurrentSynapse,
    synvars::AlphaCurrentSynapseVars,
    v::VT1,
    syncurr::VT2,
    rng::UnitRange{Int} = 1:Int(synvars.N),
) where {P<:AbstractPopulation,VT1<:AbstractVector,VT2<:AbstractVector}
    I_mean = synvars.I_mean
    # current-based: independent of `v`; the minus sign follows the neuron convention C dV/dt = ... - I_syn
    @inbounds @simd for i in rng
        syncurr[i] = -I_mean[i]
    end
    return nothing
end

_chunk_synapse(::AlphaCurrentSynapse) = true

# the same synapse in another precision
convert_precision(x::AlphaCurrentSynapse, ::Type{T}) where {T<:AbstractFloat} = float_type(x) === T ? x :
    AlphaCurrentSynapse{Vector{T},typeof(_alpha_precision(T, x.τ)),typeof(x.names),typeof(x.amp === nothing ? nothing : _alpha_precision(T, x.amp))}(
        _alpha_precision(T, x.τ), x.names, x.polarity, x.amp === nothing ? nothing : _alpha_precision(T, x.amp))

export AlphaCurrentSynapse, AlphaCurrentSynapseVars
