#=
het.jl: parameter fields that differ across the neurons of a population.

A numeric parameter of a population model (`GLIFParameter`, `AlphaCurrentSynapse`) can take three forms, all read by the kernels
with the same expression `x[i]` (neuron `i`), so that one kernel serves every form:

  (a) a scalar: the same value for every neuron (the kernel wraps it in `Cst`, which compiles to the scalar itself);
  (b) a vector with one value per neuron;
  (c) `Indexed(table, index)`: a small table of values (one row per parameter set) and, for every neuron, the row it uses.

Form (c) is for populations whose neurons draw their parameters from a few parameter sets (cell types, fitted cells): the table
stays in the L1 cache and the map costs one byte per neuron (`UInt8` for up to 255 rows, `UInt16` up to 65 535) instead of four
for each field. The map is shared by all fields of one parameter set, so that the model reads one row index per neuron.

Inputs: tables (vectors or matrices of values) and row maps (`index`, one row number per neuron).
Outputs: `Cst`, `Indexed`, the helpers `compact_index`, `sample_rows` and `table_field`.
=#

## Scalar view

"""
    Cst(x)

Kernel view of a scalar parameter: `Cst(x)[i]` is `x` for every index. Not meant to be stored; parameter objects keep the plain number.
"""
struct Cst{T}
    x::T
end

Base.@propagate_inbounds Base.getindex(c::Cst, i...) = c.x
Base.eltype(::Type{Cst{T}}) where {T} = T

# parameter fields as kernel views: numbers become `Cst`, arrays are read as they are
_view(x::Real) = Cst(x)
_view(x::Cst) = x
_view(x::AbstractArray) = x

## Table with a row map

"""
    Indexed(table, index)

Parameter values given by a small table and a map from neurons to table rows: for a table vector, `x[i] == table[index[i]]`;
for a table matrix (one row per parameter set, one column per after-spike current or receptor), `x[i, j] == table[index[i], j]`.
`Indexed` is a read-only array with one entry per neuron (`length(x) == length(index)`).

`index` is converted to the smallest unsigned integer type that holds the number of rows (`compact_index`) and its values are
checked to lie in `1:size(table, 1)`. Fields built from the same `index` object share the map: use [`compact_index`](@ref) or
[`sample_rows`](@ref) once and pass the result to every field (an `index` that already has the compact type is not copied).

# Example
```jldoctest
julia> using SNNModels

julia> x = Indexed(Float32[10, 20, 30], [3, 1, 1, 2]);

julia> x[1], x[2], length(x), eltype(x.index)
(30.0f0, 10.0f0, 4, UInt8)

julia> collect(x)
4-element Vector{Float32}:
 30.0
 10.0
 10.0
 20.0
```
"""
struct Indexed{T,N,TT<:AbstractArray{T,N},I<:AbstractVector{<:Unsigned}} <: AbstractArray{T,N}
    table::TT
    index::I
    # unchecked: the checked constructor is `Indexed(table, index)`
    global _indexed_unchecked(table::TT, index::I) where {T,N,TT<:AbstractArray{T,N},I} = new{T,N,TT,I}(table, index)
end

# number of rows of the table
_nrows(table::AbstractArray) = size(table, 1)

function Indexed(table::AbstractArray, index::AbstractVector{<:Integer})
    ndims(table) in (1, 2) || throw(ArgumentError("Indexed: the table must be a vector or a matrix, got $(ndims(table)) dimensions"))
    idx = compact_index(index, _nrows(table))
    return _indexed_unchecked(table, idx)
end

Base.size(x::Indexed{T,1}) where {T} = (length(x.index),)
Base.size(x::Indexed{T,2}) where {T} = (length(x.index), size(x.table, 2))
Base.IndexStyle(::Type{<:Indexed{T,1}}) where {T} = IndexLinear()
Base.IndexStyle(::Type{<:Indexed{T,2}}) where {T} = IndexCartesian()
Base.@propagate_inbounds Base.getindex(x::Indexed{T,1}, i::Int) where {T} = x.table[x.index[i]]
Base.@propagate_inbounds Base.getindex(x::Indexed{T,2}, i::Int, j::Int) where {T} = x.table[x.index[i], j]

"""
    compact_index(index, nrows) -> Vector{<:Unsigned}

Row map `index` (integers in `1:nrows`) stored in the smallest unsigned type that holds `nrows` (`UInt8` up to 255 rows, `UInt16` up
to 65 535, then `UInt32`). Throws an `ArgumentError` for a value outside `1:nrows`. An `index` of the compact type is returned
unchanged (not copied).
"""
function compact_index(index::AbstractVector{<:Integer}, nrows::Integer)
    nrows >= 1 || throw(ArgumentError("compact_index: the table needs at least one row"))
    T = _index_eltype(nrows)
    lo, hi = extrema(index)
    (1 <= lo && hi <= nrows) || throw(ArgumentError("row map outside 1:$nrows (values from $lo to $hi)"))
    return index isa Vector{T} ? index : convert(Vector{T}, index)
end

_index_eltype(nrows::Integer) = nrows <= typemax(UInt8) ? UInt8 : nrows <= typemax(UInt16) ? UInt16 : UInt32

## Random row maps

"""
    sample_rows(rng, nsets, N; weights = nothing) -> Vector{<:Unsigned}

Row map for `N` neurons drawing one of `nsets` parameter sets at random: uniform, or with probabilities proportional to `weights`
(`nsets` non-negative numbers). Deterministic for a given `rng`. The result has the compact index type (see [`compact_index`](@ref)).

# Example
```jldoctest
julia> using SNNModels, Random

julia> index = sample_rows(MersenneTwister(1), 40, 1000; weights = rand(MersenneTwister(2), 40));

julia> length(index), eltype(index), extrema(index) .<= 40
(1000, UInt8, (true, true))
```
"""
function sample_rows(rng::AbstractRNG, nsets::Integer, N::Integer; weights = nothing)
    nsets >= 1 || throw(ArgumentError("sample_rows: nsets must be at least 1"))
    T = _index_eltype(nsets)
    index = Vector{T}(undef, N)
    if weights === nothing
        for i in 1:N
            index[i] = rand(rng, 1:nsets)
        end
        return index
    end
    length(weights) == nsets || throw(ArgumentError("sample_rows: $(length(weights)) weights for $nsets parameter sets"))
    all(w -> w >= 0, weights) && sum(weights) > 0 || throw(ArgumentError("sample_rows: weights must be non-negative with a positive sum"))
    cumulative = cumsum(Float64.(weights))
    cumulative ./= cumulative[end]
    for i in 1:N
        index[i] = min(searchsortedfirst(cumulative, rand(rng)), nsets)
    end
    return index
end

## Fields from a list of parameter sets

"""
    table_field(values, index)

Parameter field of a population built from `values`, the value of the field in each parameter set (numbers, or equal-length
vectors for the per-current and per-receptor fields), and the row map `index`. A field with the same value in every set is returned
as that value (scalar, or vector shared by all neurons: no table); otherwise `Indexed(table, index)` (`table` a vector for numbers,
a matrix with one row per set for vectors). Used by the table constructors of the parameter types.
"""
function table_field(values::AbstractVector, index::AbstractVector{<:Unsigned})
    isempty(values) && throw(ArgumentError("table_field: no parameter sets"))
    first_value = first(values)
    all(v -> v == first_value, values) && return first_value isa AbstractVector ? copy(first_value) : first_value
    if first_value isa AbstractVector
        all(v -> length(v) == length(first_value), values) || throw(ArgumentError("table_field: the vectors of the sets have different lengths"))
        table = permutedims(reduce(hcat, values))
    else
        table = collect(values)
    end
    return Indexed(table, index)
end

## Layout of derived quantities

# Number of neurons from which models with `Indexed` parameters read the quantities derived from them (step coefficients) through
# the row map of the table (the table kind). Below it the quantities are expanded to one value per neuron when they are computed
# (the neuron kind): the kernel then reads contiguous vectors, which is faster than gathering from the row tables while the
# vectors stay in cache; above it the gather reads one byte of map per neuron instead of the vectors. Measured crossover:
# `papers/JuliaSNN_publication/validation/heterogeneity` of the JuliaSNN project.
const _TABLE_KIND_MIN_N = 70_000

export Cst, Indexed, compact_index, sample_rows, table_field
