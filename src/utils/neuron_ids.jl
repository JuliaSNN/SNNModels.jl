#=
Neurons given by the user
=========================

Purpose: a group of neurons is given as indices, as a Boolean mask, or as `:ALL`. It is checked once, where it enters the library: the loops
that use it do not check their indices.

Inputs: the selection of the user and the size of the population.
Outputs: a `Vector{Int}` of indices in `1:N`, or an `ArgumentError` that names the owner.
=#

"""
    _neuron_ids(neurons, N, owner; repeated = true) -> Vector{Int}

Indices of the selected neurons of a population of `N`: `:ALL`, a Boolean mask of length `N` (`true` for a selected neuron), or a vector of
indices in `1:N`, returned in the given order as a new vector. `repeated = false` refuses an index that appears more than once. `owner` names
the component in the error message.
"""
function _neuron_ids(neurons, N::Integer, owner; repeated::Bool = true)
    neurons === :ALL && return collect(1:Int(N))
    neurons isa AbstractVector || throw(ArgumentError(
        "$owner: `neurons` must be :ALL, a vector of indices or a Boolean mask, got $(repr(neurons))"))

    if _is_mask(neurons)
        length(neurons) == N || throw(ArgumentError(
            "$owner: the Boolean mask of the neurons has $(length(neurons)) entries, the population has $N neurons"))
        return findall(==(true), neurons)
    end

    all(n -> n isa Real && isinteger(n), neurons) || throw(ArgumentError("$owner: the indices of the neurons must be integers"))
    outside = findfirst(n -> !(1 <= n <= N), neurons)
    outside === nothing || throw(ArgumentError(
        "$owner: neuron $(neurons[outside]) does not exist, the population has $N neurons (indices 1 to $N)"))
    repeated || allunique(neurons) || throw(ArgumentError("$owner: each neuron can be selected only once"))
    return Vector{Int}(neurons)
end

_is_mask(neurons::AbstractVector{Bool}) = true
_is_mask(neurons::AbstractVector) = !isempty(neurons) && all(n -> n isa Bool, neurons)
