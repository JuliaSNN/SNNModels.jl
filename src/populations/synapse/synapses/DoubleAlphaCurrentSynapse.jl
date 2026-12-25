#=
DoubleAlphaCurrentSynapse: current-based synapse with ports of two alpha functions (fast and slow), as `glif_psc_double_alpha` of NEST.

Purpose: the synapse of the BMTK/NEST point networks whose ports carry a fast and a slow alpha function; each connection selects a port by index
and carries one signed current weight (pA). Usable by every generalized IF population (`IF`, `AdEx`, `GLIF`).

Inputs: spike weights (pA) written by the connections into the port matrix `receptor_matrix(population)` (`n_ports x N`, the ports of a neuron adjacent).
Outputs: `syn_curr = -I_mean`, where `I_mean` is the exact mean over the step of the summed alpha currents of all ports.

State, coefficient tables, polarity and the split current are those of `AlphaCurrentSynapse` (AlphaCurrentSynapse.jl).
=#

@doc raw"""
    DoubleAlphaCurrentSynapse(; τ_fast, τ_slow, amp_slow, names = (:r1, ..., :rn), polarity = nothing, VFT = Vector{Float32})
    DoubleAlphaCurrentSynapse(ports::NamedTuple; kwargs...)

Current-based synapse with `n` ports. A connection adds one weight ``w`` to port ``p``; the port drives a fast alpha function (time constant
`τ_fast[p]`, weight ``w``) and a slow one (`τ_slow[p]`, weight `amp_slow[p]` ``w``):
```math
I_p(t) = w\,[\alpha(t;\tau_{fast}) + a_{slow}\,\alpha(t;\tau_{slow})], \qquad \alpha(t;\tau) = \frac{e\,t}{\tau} e^{-t/\tau}.
```
Each of `τ_fast`, `τ_slow` and `amp_slow` is a vector with one entry per port (the same for all neurons), a matrix `N x n` (one row per
neuron) or an [`Indexed`](@ref) table with one row per parameter set and one column per port (the neurons choose their row, the same row map for
all three; a vector next to a table is the same for every row); a number is one port. The synaptic current is ``I_{syn} = -\sum_p I_p``
(neuron convention ``C\,dV/dt = \ldots - I_{syn}``).

# Ports and buffers
The input buffers are the matrix `receptor_matrix(population)` (`receptors.ports`, size `n x N`, the ports of one neuron adjacent in memory); the
named buffers `receptors.r1`, ..., `receptors.rn` (or the symbols of `names`) are its rows (strided views), `receptors.ports[p, i] += w` is what a
connection does. A multi-receptor `SpikingSynapse` with receptor index `k` writes into row `k`. The two alpha functions of port ``p`` are the
receptors `2p-1` (fast) and `2p` (slow) of the state (`x`, `I`: `N x 2n`); `names`, `polarity` and the connections refer to ports.

# Polarity
`polarity` is a vector with `:exc` or `:inh` for every port (`nothing`: no declaration, nothing is checked). A `SpikingSynapse` onto a port with a
declared polarity warns when it holds a weight of the opposite sign. With a declared polarity for every port, the synaptic current can be
monitored per group: `monitor!(E, [:syn_curr_exc, :syn_curr_inh])` records the contributions of the excitatory and of the inhibitory ports to
`syn_curr` (their sum is `syn_curr`, up to rounding); nothing is computed when they are not monitored.

# Integration
Exact, as for [`AlphaCurrentSynapse`](@ref): at each step the weight accumulated in a port is added to the rise variables of its fast and slow
alpha functions (as ``w e/\tau`` and ``a_{slow}\,w e/\tau_{slow}``), the exact mean of the summed currents over the step is stored in `I_mean`,
and the state is advanced exactly. The coefficients are computed in Float64 and rounded to the precision of the population; for per-neuron and
`Indexed` parameters they are computed once per table row (or neuron) and per `dt` and kept in the state `AlphaCurrentSynapseVars`
(refreshed by [`refresh_coefficients!`](@ref) after an in-place edit).

# Fields
- `τ`: time constants of the receptors in the order fast 1, slow 1, fast 2, ... (ms): vector of length `2n`, matrix `N x 2n` or `Indexed` table.
- `names::NT`: names of the port buffers, default `(:r1, ..., :rn)`.
- `polarity::Vector{Int8}`: `1` excitatory, `-1` inhibitory, `0` not declared, one entry per port.
- `amp`: `amp_slow` of the ports, in the form of the parameters (one entry or column per port).

The precision follows `VFT` (default `Vector{Float32}`). A population with `N` neurons needs matrices of `N` rows or an `Indexed` map of length `N`.

# Example
```julia
using SpikingNeuralNetworks
syn = SNN.DoubleAlphaCurrentSynapse(τ_fast = [2.0, 3.0], τ_slow = [8.0, 9.0], amp_slow = [0.5, 0.25], polarity = [:exc, :inh])
E = SNN.GLIF(N = 10, param = SNN.GLIFParameter(3), synapse = syn)
```
"""
DoubleAlphaCurrentSynapse

# `Tamp`: the weight of the slow alpha relative to the fast one, in the form of τ (one entry or column per port)
struct DoubleAlphaCurrentSynapse{VFT<:AbstractVector{<:AbstractFloat},Tτ<:AbstractArray{<:AbstractFloat},NT<:Tuple,Tamp<:AbstractArray{<:AbstractFloat}} <: AbstractAlphaSynapse
    τ::Tτ
    names::NT
    polarity::Vector{Int8}
    amp::Tamp
end

function DoubleAlphaCurrentSynapse(; VFT::Type{<:AbstractVector{<:AbstractFloat}} = Vector{Float32}, τ_fast, τ_slow, amp_slow,
                                   names = nothing, polarity = nothing)
    τ, amp = _double_alpha_ports((; τ_fast, τ_slow, amp_slow))
    τf = _alpha_precision(eltype(VFT), τ)
    ampf = _alpha_precision(eltype(VFT), amp)
    n = _alpha_nreceptors(τf) ÷ 2
    n >= 1 || throw(ArgumentError("DoubleAlphaCurrentSynapse needs at least one port"))
    all(>(0), τf isa Indexed ? τf.table : τf) || throw(ArgumentError("DoubleAlphaCurrentSynapse: every τ must be positive"))
    names = names === nothing ? _alpha_default_names(n) : Tuple(names)
    length(names) == n || throw(ArgumentError("DoubleAlphaCurrentSynapse: $(length(names)) names for $n ports"))
    allunique(names) || throw(ArgumentError("DoubleAlphaCurrentSynapse: port names must be distinct, got $names"))
    :ports in names && throw(ArgumentError("DoubleAlphaCurrentSynapse: `:ports` is the name of the port matrix, not of a port"))
    return DoubleAlphaCurrentSynapse{VFT,typeof(τf),typeof(names),typeof(ampf)}(τf, names, _alpha_polarity(polarity, n), ampf)
end

# the kinetics as one named tuple `(τ_fast, τ_slow, amp_slow)`
function DoubleAlphaCurrentSynapse(ports::NamedTuple; kwargs...)
    all(k -> haskey(ports, k), (:τ_fast, :τ_slow, :amp_slow)) || throw(ArgumentError("DoubleAlphaCurrentSynapse needs τ_fast, τ_slow and amp_slow, got $(keys(ports))"))
    return DoubleAlphaCurrentSynapse(; ports..., kwargs...)
end

# `(τ_fast, τ_slow, amp_slow)`, each a vector with one entry per port, a matrix (neurons x ports) or an `Indexed` table; a
# vector next to a table is the same for every row. Returns the time constants of the receptors (fast_1, slow_1, fast_2, ...) and `amp_slow`.
function _double_alpha_ports(ports)
    fields = map(k -> (haskey(ports, k) ? ports[k] : throw(ArgumentError("DoubleAlphaCurrentSynapse: `ports` needs τ_fast, τ_slow and amp_slow"))),
                 (:τ_fast, :τ_slow, :amp_slow))
    fields = map(f -> f isa Real ? [f] : f, fields)
    all(f -> f isa AbstractVector, fields) && begin
        length(fields[1]) == length(fields[2]) == length(fields[3]) ||
            throw(ArgumentError("DoubleAlphaCurrentSynapse: τ_fast, τ_slow and amp_slow need one entry per port"))
        τ = similar(float.(fields[1]), 2 * length(fields[1]))
        τ[1:2:end] .= fields[1]
        τ[2:2:end] .= fields[2]
        return τ, collect(float.(fields[3]))
    end
    tables = filter(f -> f isa Indexed, collect(fields))
    mats = filter(f -> f isa AbstractMatrix && !(f isa Indexed), collect(fields))
    (isempty(tables) || isempty(mats)) || throw(ArgumentError("DoubleAlphaCurrentSynapse: τ_fast, τ_slow and amp_slow mix per-neuron matrices and `Indexed` tables"))
    index = isempty(tables) ? nothing : first(tables).index
    all(t -> t.index == index, tables) || throw(ArgumentError("DoubleAlphaCurrentSynapse: the `Indexed` tables need the same row map"))
    plain(f) = f isa Indexed ? f.table : f
    rows = isempty(tables) ? size(first(mats), 1) : size(first(tables).table, 1)
    expand(f) = f isa AbstractVector ? repeat(permutedims(float.(f)), rows) : float.(plain(f))
    fast, slow, amp = map(expand, fields)
    size(fast) == size(slow) == size(amp) || throw(ArgumentError("DoubleAlphaCurrentSynapse: τ_fast, τ_slow and amp_slow need one column per port"))
    τ = zeros(eltype(fast), rows, 2 * size(fast, 2))
    τ[:, 1:2:end] .= fast
    τ[:, 2:2:end] .= slow
    return index === nothing ? (τ, amp) : (Indexed(τ, index), Indexed(amp, index))
end


# the ports are the rows of one `n x N` matrix (the ports of a neuron adjacent); the named buffers are views of its rows
function synaptic_receptors(synapse::DoubleAlphaCurrentSynapse, N::Int, ::Type{FT}) where {FT<:AbstractFloat}
    ports = zeros(FT, length(synapse.names), N)
    return NamedTuple{(synapse.names..., :ports)}((ntuple(k -> view(ports, k, :), length(synapse.names))..., ports))
end
receptor_matrix(::DoubleAlphaCurrentSynapse, receptors::NamedTuple) = receptors.ports

_alpha_amp(synapse::DoubleAlphaCurrentSynapse) = synapse.amp
# receptors 2p-1 (fast) and 2p (slow) of the state read port p; the slow one carries `amp_slow[p]` times the weight
_alpha_port(::DoubleAlphaCurrentSynapse, k::Integer) = (k + 1) >> 1
_alpha_input(::DoubleAlphaCurrentSynapse, receptors, p::Integer, i::Integer) = receptors.ports[p, i]
_alpha_slow_scale(synapse::DoubleAlphaCurrentSynapse, ::Type{FT}, k::Integer) where {FT} = iseven(k) ? FT(synapse.amp[k >> 1]) : one(FT)

# Kernels: a connection adds the weight of port `p` to `receptors.ports[p, i]`; receptors 2p-1 (fast alpha, weight w) and 2p (slow alpha,
# weight amp_slow[p] w) both read it, and the buffer is cleared after the slow one. τ per port: coefficients are scalars of the loop.
function _alpha_receptors!(::AlphaConstCoefs, synapse::DoubleAlphaCurrentSynapse, receptors, x, I, I_mean, dt, rng)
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
function _alpha_receptors!(coefs::AlphaStoredCoefs, synapse::DoubleAlphaCurrentSynapse, receptors, x, I, I_mean, dt, rng)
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


# `rebuild_parameter`: `@update` takes the keywords of the constructor, `τ_fast`, `τ_slow`, `amp_slow`, `names` and `polarity`
function _constructor_fields(x::DoubleAlphaCurrentSynapse)
    columns(τ::AbstractVector, k) = τ[k]
    columns(τ::AbstractMatrix, k) = τ[:, k]
    columns(τ::Indexed, k) = Indexed(τ.table[:, k], τ.index)
    n = _alpha_nreceptors(x.τ)
    return (; τ_fast = columns(x.τ, 1:2:n), τ_slow = columns(x.τ, 2:2:n), amp_slow = x.amp, x.names, x.polarity)
end

# the same synapse in another precision
convert_precision(x::DoubleAlphaCurrentSynapse, ::Type{T}) where {T<:AbstractFloat} = float_type(x) === T ? x :
    DoubleAlphaCurrentSynapse{Vector{T},typeof(_alpha_precision(T, x.τ)),typeof(x.names),typeof(_alpha_precision(T, x.amp))}(
        _alpha_precision(T, x.τ), x.names, x.polarity, _alpha_precision(T, x.amp))

export DoubleAlphaCurrentSynapse
