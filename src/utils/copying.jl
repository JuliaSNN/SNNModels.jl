# This file is a part of Julia. License is MIT: https://julialang.org/license

# deep copying

# Note: modelcopy_internal(::Any, ::IdDict) is
#       only exposed for specialization by libraries

"""
    modelcopy(x)

Deep copy of a model (or of any object), adapted from `Base.deepcopy`, that does not copy recorded
data.

The object graph is copied recursively as with `deepcopy` (shared references stay shared in the
copy). The difference is in `Dict`s that hold a `:data` key, i.e. the `records` dictionaries
filled by `monitor!`:

- the variables listed in `records[:data]` are replaced by empty buffers (`:fire` by an empty
  spike-record dictionary with `:time`, `:neurons`, `:times_buf`, `:neurons_buf`; every other
  variable by an empty vector: `Vector{Float32}` for a dense record, the type of the record for a list of snapshots), so monitors stay configured but hold no data;
- `:start_time` and `:end_time` are replaced by empty dictionaries;
- `:perturbation` is replaced by an empty dictionary.

All other fields (state variables, weights, parameters, the `Time` clock) are copied. Used by
`perturbation_test` to branch a model. A model whose partitions have run since the last [`gather!`](@ref) is an `ArgumentError`: it
holds the state before the run.

Specialised behaviour for a type `T` can be added by defining
`SNNModels.modelcopy_internal(x::T, dict::IdDict)`.

# Example
```julia
using SpikingNeuralNetworks
@load_units
E = SNN.IF(N = 10, name = "E")
model = SNN.compose(; E, silent = true)
SNN.monitor!(E, [:v])
sim!(model, 10ms)
model2 = SNN.modelcopy(model)
isempty(model2.pop.E.records[:v])   # true: the copy has no recorded data
```
"""
function modelcopy(@nospecialize x)
    isbitstype(typeof(x)) && return x
    x isa NamedTuple && get(x, :time, nothing) isa Time && _check_state_is_whole(x.time, "modelcopy")
    return modelcopy_internal(x, IdDict())::typeof(x)
end

modelcopy_internal(x::Union{Symbol,Core.MethodInstance,Method,GlobalRef,DataType,Union,UnionAll,Task,Regex},
                  stackdict::IdDict) = x
modelcopy_internal(x::Tuple, stackdict::IdDict) =
    ntuple(i->modelcopy_internal(x[i], stackdict), length(x))
modelcopy_internal(x::Module, stackdict::IdDict) = error("modelcopy of Modules not supported")

function modelcopy_internal(x::Base.SimpleVector, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    y = Core.svec(Any[modelcopy_internal(x[i], stackdict) for i = 1:length(x)]...)
    stackdict[x] = y
    return y
end

function modelcopy_internal(x::String, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    y = GC.@preserve x unsafe_string(pointer(x), sizeof(x))
    stackdict[x] = y
    return y
end

function modelcopy_internal(@nospecialize(x), stackdict::IdDict)
    T = typeof(x)::DataType
    nf = nfields(x)
    if ismutable(x)
        if haskey(stackdict, x)
            return stackdict[x]::typeof(x)
        end
        y = ccall(:jl_new_struct_uninit, Any, (Any,), T)
        stackdict[x] = y
        for i in 1:nf
            if isdefined(x, i)
                xi = getfield(x, i)
                if !isbits(xi)
                    xi = modelcopy_internal(xi, stackdict)::typeof(xi)
                end
                ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, i-1, xi)
            end
        end
    elseif nf == 0 || isbitstype(T)
        y = x
    else
        flds = Vector{Any}(undef, nf)
        for i in 1:nf
            if isdefined(x, i)
                xi = getfield(x, i)
                if !isbits(xi)
                    xi = modelcopy_internal(xi, stackdict)::typeof(xi)
                end
                flds[i] = xi
            else
                nf = i - 1 # rest of tail must be undefined values
                break
            end
        end
        y = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, flds, nf)
    end
    return y::T
end

function modelcopy_internal(x::Memory, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    _modelcopy_memory_t(x, eltype(x), stackdict)
end

function _modelcopy_memory_t(@nospecialize(x::Memory), T, stackdict::IdDict)
    if isbitstype(T)
        return (stackdict[x]=copy(x))
    end
    dest = typeof(x)(undef, length(x))
    stackdict[x] = dest
    xr = memoryref(x)
    dr = memoryref(dest)
    for i = 1:length(x)
        xi = Core.memoryrefnew(xr, i, false)
        if Core.memoryref_isassigned(xi, :not_atomic, false)
            xi = Core.memoryrefget(xi, :not_atomic, false)
            if !isbits(xi)
                xi = modelcopy_internal(xi, stackdict)::typeof(xi)
            end
            di = Core.memoryrefnew(dr, i, false)
            Core.memoryrefset!(di, xi, :not_atomic, false)
        end
    end
    return dest
end
function modelcopy_internal(x::Array{T, N}, stackdict::IdDict) where {T, N}
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    y = stackdict[x] = Array{T, N}(undef, ntuple(Returns(0), Val{N}()))
    setfield!(y, :ref, modelcopy_internal(x.ref, stackdict))
    setfield!(y, :size, x.size)
    y
end
function modelcopy_internal(x::GenericMemoryRef, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    mem = getfield(x, :mem)
    dest = memoryref(modelcopy_internal(mem, stackdict)::typeof(mem))
    i = Base.memoryrefoffset(x)
    i == 1 || (dest = Core.memoryrefnew(dest, i, true))
    return dest
end


# Empty buffer of the variable `key`: a dense record is reallocated at the next run whatever its size, a list of snapshots keeps its type.
function _empty_record(records, key::Symbol)
    meta = get(records, :meta, nothing)
    dense = meta isa AbstractDict && get(get(meta, :mode, Dict{Symbol,Symbol}()), key, :legacy) === :dense
    record = records[key]
    return dense || !(record isa AbstractVector) ? Float32[] : empty(record)
end

# No slot of the empty buffers is left to write: the counts copied from the original would point into them.
function _clear_allocated!(records)
    meta = get(records, :meta, nothing)
    meta isa AbstractDict && haskey(meta, :allocated) || return nothing
    map!(zero, values(meta[:allocated]))
    return nothing
end

function modelcopy_internal(x::Union{Dict,IdDict}, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end

    if isbitstype(eltype(x))
        return (stackdict[x] = copy(x))
    end

    dest = empty(x)
    stackdict[x] = dest
    for (k, v) in x
        if haskey(x, :data)
            # Records dict: preserve schema keys, wipe timing and data buffers.
            if k === :start_time || k === :end_time
                # Empty timing dicts — stale warmup timestamps must not survive into the copy.
                dest[k] = Dict{Symbol,Float64}()
                continue
            end
            # Perturbation accumulation lives on the original model only — pert_model
            # never reads records[:perturbation], so skip the O(N) deep copy.
            if k === :perturbation
                dest[k] = Dict{Symbol,Any}()
                continue
            end
            if k in x[:data]
                if k === :fire
                    dest[modelcopy_internal(k, stackdict)] = Dict{Symbol,AbstractVector}(
                        :time        => Vector{Float64}(),
                        :neurons     => Vector{Vector{Int}}(),
                        :times_buf   => Vector{Float64}(),
                        :neurons_buf => Vector{Int32}(),
                    )
                else
                    dest[modelcopy_internal(k, stackdict)] = _empty_record(x, k)
                end
                continue
            end
        end
        dest[modelcopy_internal(k, stackdict)] = modelcopy_internal(v, stackdict)
    end
    haskey(x, :data) && _clear_allocated!(dest)
    dest
end

function modelcopy_internal(x::Base.AbstractLock, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    y = typeof(x)()
    stackdict[x] = y
    return y
end

function modelcopy_internal(x::Base.GenericCondition, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    y = typeof(x)(modelcopy_internal(x.lock, stackdict))
    stackdict[x] = y
    return y
end

export modelcopy    