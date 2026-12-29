#=
io_upgrade: load files written under former type layouts and names (SNNModels <= 2.5.0).

Files written with the former name `Poisson` of the `PoissonPopulation` population (SNNModels <= 2.5.0) load as `PoissonPopulation`.

Those files hold `GLIFParameter{FT,Vector{FT}}`, `AlphaCurrentSynapse{Vector{FT},NT}`, `AlphaCurrentSynapseVars{MFT,VFT}`,
`GLIF{IT,VFT,MFT,PT,SYNT,SYNV,RECT}` and the connections and stimuli without the target-variable parameter `GT` (`SpikingSynapse`, `PoissonStimulusLayer`, `SpikeTimeStimulus`, `RateSpikeSynapse`;
`BalancedStimulus` has `GT` and `GIT`, for its excitatory and inhibitory targets; `BallAndStick` has `RECTS`, for the receptors of the soma).
The current types carry other type parameters (one per parameter field, the coefficient store of
the step), so JLD2 cannot instantiate the stored ones and would return placeholders. `upgrade_typemap` is a JLD2 function typemap: for the
the stored types it names the concrete current type (`JLD2.Upgrade`), and the `rconvert` methods below build it from the stored fields
(every parameter scalar, so the coefficient stores are the constant ones). `ChunkPtr` (cache of the threaded kernels, gate of the step) is read as
an empty one whatever its stored layout, so files of every version load. All other types go through `JLD2.default_typemap`.

Files of format 2 and earlier hold times in Float32: the clock `Time` (time in the precision of the model, `Int32` step counter, no base),
`last_spike` of the short-term plasticity, `last_pre`/`last_post` of the STDP rules and the times of the perturbation stores. The clock is
rebuilt by `rconvert` and starts from the stored time and counter, which are not corrected. JLD2 itself converts the vectors to the
Float64 type of the current fields; so for the sums kept in Float64 (`AccumulatorVector`: `WT` of `AggregateScaling`). Spike records (dictionaries) stay Float32 until they are continued (`_fire_times!` in record.jl).

The files written now carry the entry `FORMAT_KEY` (value `FORMAT_VERSION`); `check_format_version` rejects a newer one with a readable message.
=#

# format of the files written by `SNNsave`: 1 = SNNModels <= 2.4.0 (no entry), 2 = heterogeneous parameter forms,
# 3 = Float64 times and Int64 step counter (2.6.3 to 2.7.3), 4 = spikes in flight stored by their neurons, one presynaptic trace per synapse with one delay per
# pair: the plasticity rules act at the arrival, and an earlier version would continue such a model with other results
const FORMAT_VERSION = 4
const FORMAT_KEY = "snnmodels_format"

# concrete current types for the stored precision `FT` and receptor names `names`
function _upgrade_targets(FT::Type, names::Tuple)
    param = GLIFParameter(; FT)
    synapse = AlphaCurrentSynapse(; VFT = Vector{FT}, τ = fill(FT(2), length(names)), names)
    return (; param = typeof(param), synapse = typeof(synapse),
        vars = typeof(synaptic_variables(synapse, 1, FT)),
        # the stored receptor buffers are plain vectors (shared with the stored connections): the population keeps them
        pop = typeof(GLIF(; N = 1, VFT = Vector{FT}, param, synapse,
                          receptors = NamedTuple{names}(ntuple(_ -> zeros(FT, 1), length(names))))))
end

_stored_precision(::Type{Vector{FT}}) where {FT<:AbstractFloat} = FT

"""
    upgrade_typemap(f, path, params)

JLD2 type map that rebuilds the GLIF population, its parameter and its `AlphaCurrentSynapse` stored by SNNModels <= 2.4.0 as the
current types. Used by `SNNload`; pass it as `typemap = upgrade_typemap` to `JLD2.load` to read such a file by hand.
"""
function upgrade_typemap(f::JLD2.JLDFile, path::String, params::Vector)
    t = try
        _upgrade_target(path, params)
    catch
        nothing
    end
    return t === nothing ? JLD2.default_typemap(f, path, params) : JLD2.Upgrade(t)
end

# types with a field that older files lack (`last_call`: time of the last step; `WTmin` of `AggregateScaling`), and the same type parameters as before it was added
const _EXTENDED_VARIABLES = Dict("SNNModels.MarkramSTPVariables" => MarkramSTPVariables, "SNNModels.STDPVariables" => STDPVariables,
    "SNNModels.STDPTripletVariables" => STDPTripletVariables, "SNNModels.AggregateScaling" => AggregateScaling)

# the current type for a stored type (`path`, `params`), or nothing if the stored type is not an old one
function _upgrade_target(path::String, params::Vector)
    if path == "SNNModels.ChunkPtr" && isempty(params)
        return ChunkPtr       # the cache of the threaded kernels and the gate of the step: written by every version, always read empty
    elseif path == "SNNModels.ArrivalEvents" && length(params) == 1
        return ArrivalEvents{params[1]}                  # read empty
    elseif path == "SNNModels.Time" && length(params) == 1
        return Time{params[1]}
    elseif path == "SNNModels.SpikingSynapseDelayParameter" && length(params) == 4
        # files of 2.6.3 and earlier lack the last fields and store the delays in steps as Int32
        return SpikingSynapseDelayParameter{params[1],Vector{UInt16},params[3],params[4]}
    elseif path in keys(_EXTENDED_VARIABLES)
        return _EXTENDED_VARIABLES[path]{params...}
    elseif path == "SNNModels.GLIFParameter" && length(params) == 2 && params[2] isa Type
        return _upgrade_targets(_stored_precision(params[2]), (:r1,)).param
    elseif path == "SNNModels.AlphaCurrentSynapse" && length(params) == 2 && params[2] <: Tuple
        return _upgrade_targets(_stored_precision(params[1]), ntuple(i -> Symbol(:r, i), fieldcount(params[2]))).synapse
    elseif path == "SNNModels.AlphaCurrentSynapseVars" && length(params) == 2
        return AlphaCurrentSynapseVars{params[1],params[2],AlphaConstCoefs}
    elseif path == "SNNModels.SpikingSynapse" && length(params) == 7
        return SpikingSynapse{params..., params[2]}      # the type parameter `GT` (target variable) is the type of the stored `g`
    elseif path in ("SNNModels.PoissonStimulusLayer", "SNNModels.SpikeTimeStimulus") && length(params) == 3
        return (path == "SNNModels.SpikeTimeStimulus" ? SpikeTimeStimulus : PoissonStimulusLayer){params..., params[1]}
    elseif path == "SNNModels.RateSpikeSynapse" && length(params) == 2
        return RateSpikeSynapse{params..., params[2]}    # `GT` = the type of the stored `g`
    elseif path == "SNNModels.BalancedStimulus" && length(params) == 2
        return BalancedStimulus{params..., params[1], params[1]}   # `GT`, `GIT` = the type of the stored `ge`, `gi`
    elseif path == "SNNModels.BallAndStick" && length(params) == 11
        return BallAndStick{params..., params[10]}       # `RECTS` (receptors of the soma) = the type of both stored receptor sets
    elseif path == "SNNModels.SpikeTimeStimulus" && length(params) == 4
        return SpikeTimeStimulus{params...}              # same type; files of 2.6.2 and earlier lack the field `last_call`
    elseif path == "SNNModels.Poisson" && length(params) == 3
        # the population was renamed `PoissonPopulation` in 2.6.0; same fields and type parameters (VFT, IT, PP)
        return PoissonPopulation{params...}
    elseif path == "SNNModels.GLIF" && length(params) == 7
        VFT = params[2]
        FT = _stored_precision(VFT)
        names = fieldnames(params[7])
        T = _upgrade_targets(FT, names).pop
        T.parameters[1] === params[1] || return nothing
        return T
    end
    return nothing
end

# --- rebuilding the current types from the stored fields (JLD2 calls `rconvert(T, fields)`) ---

# the sub-row pointers refer to the arrays of the saved session and the gate restarts: an empty `ChunkPtr` is rebuilt on first use
JLD2.rconvert(::Type{ChunkPtr}, ::NamedTuple) = ChunkPtr()

# the clock: the stored time, step counter and dt; files of format 3 also hold the base of the time grid, and the count of the runs
function JLD2.rconvert(::Type{Time{FT}}, nt::NamedTuple) where {FT}
    clock = Time{FT}(nt.t, nt.tt, nt.dt)
    haskey(nt, :t0) && ((clock.t0, clock.tt0) = (nt.t0, nt.tt0))
    haskey(nt, :nruns) && ((clock.nruns, clock.is_in_partitions) = (nt.nruns, nt.is_in_partitions))
    return clock
end

JLD2.rconvert(::Type{T}, nt::NamedTuple) where {FT,T<:GLIFParameter{FT}} = GLIFParameter(; FT, nt...)
JLD2.rconvert(::Type{T}, nt::NamedTuple{(:τ, :names)}) where {T<:AlphaCurrentSynapse} =
    AlphaCurrentSynapse(; VFT = Vector{eltype(nt.τ)}, τ = nt.τ, names = nt.names)
JLD2.rconvert(::Type{T}, nt::NamedTuple{(:N, :x, :I, :I_mean)}) where {T<:AlphaCurrentSynapseVars} =
    AlphaCurrentSynapseVars(; MFT = typeof(nt.x), VFT = typeof(nt.I_mean), nt..., coefs = AlphaConstCoefs())
# connections and stimuli stored before the type parameter `GT`, and populations stored under the former name `Poisson`: the fields are the same
JLD2.rconvert(::Type{T}, nt::NamedTuple) where {T<:Union{SpikingSynapse,PoissonStimulusLayer,PoissonPopulation,RateSpikeSynapse,BalancedStimulus,BallAndStick}} = T(values(nt)...)
# components that keep the time of their last step: not in files of 2.6.2 and earlier, `SNNload` sets it to the time of the clock in the file
JLD2.rconvert(::Type{T}, nt::NamedTuple) where {T<:Union{SpikeTimeStimulus,MarkramSTPVariables,STDPVariables,STDPTripletVariables}} =
    haskey(nt, :last_call) ? T(values(nt)...) : T(values(nt)..., [-Inf])
# delays: fields added after 2.6.3 take their defaults, and the delays in steps, 4 bytes until then, are converted if they fit in 2 bytes
function JLD2.rconvert(::Type{T}, nt::NamedTuple) where {VFT,VST,MFT,VPT,T<:SpikingSynapseDelayParameter{VFT,VST,MFT,VPT}}
    Stored = eltype(VST)
    too_long = findfirst(>(typemax(Stored)), nt.delaysteps)
    too_long === nothing || _refuse_long_delay(Stored, nt.delaytime[too_long], nt.dt[1], nt.delaysteps[too_long])
    return SpikingSynapseDelayParameter(; VFT, VST, MFT, VPT, nt..., delaysteps = VST(nt.delaysteps))
end
# the queues follow from the spike lists and the chunks of the session: made again at the first step
JLD2.rconvert(::Type{T}, ::NamedTuple) where {T<:ArrivalEvents} = T()
# the lower bound of `WT`: not in files of 2.6.4 and earlier, computed again at every rescaling
JLD2.rconvert(::Type{T}, nt::NamedTuple) where {T<:AggregateScaling} = haskey(nt, :WTmin) ? T(values(nt)...) : T(values(nt)..., zeros(nt.N))
function JLD2.rconvert(::Type{T}, nt::NamedTuple) where {T<:GLIF}
    haskey(nt, :param) && !haskey(nt, :coefs) || throw(MethodError(JLD2.rconvert, (T, nt)))
    return GLIF(; VFT = typeof(nt.v), MFT = typeof(nt.asc), IT = typeof(nt.N), nt...,
        coefs = _glif_coefficients(nt.param, Int(nt.N), eltype(nt.v)))
end


# --- parameters of a file without fingerprint (SNNModels <= 2.6.4) ---

# Whether the text of `info` in the `config.jl` of a folder of an earlier version is that of the parameters `info`; nothing if there is no such file.
function _same_config_text(config_file, info)
    isfile(config_file) || return nothing
    lines = readlines(config_file)
    first_line = findfirst(==("info = ("), lines)
    isnothing(first_line) && return nothing
    last_line = findnext(==(")"), lines, first_line)
    isnothing(last_line) && return nothing
    expected = sprint() do io
        for (key, value) in _info_pairs(info)
            string(key) in ("study", "models") && continue      # not written
            _write_value_264(io, key, value, "    ")
        end
    end
    return _sort_dict_lines(lines[(first_line+1):(last_line-1)]) == _sort_dict_lines(split(expected, '\n'; keepempty = false))
end

# the entries of a dictionary (consecutive lines `:key => value`) in alphabetical order
function _sort_dict_lines(lines)
    lines = filter(!isempty, String.(lines))
    is_entry(line) = occursin(r"^\s*:.* => ", line)
    first_entry = 1
    for i in 1:(length(lines)+1)
        i <= length(lines) && is_entry(lines[i]) && continue
        sort!(view(lines, first_entry:(i-1)))
        first_entry = i + 1
    end
    return lines
end

# `write_value` of SNNModels <= 2.6.4: the text to compare with, not always valid Julia
function _write_value_264(io, key, value, indent = "", sign = "=")
    if value isa Number
        println(io, "$indent$key $sign $value,")
    elseif value isa String
        println(io, "$indent$key $sign \"$value\",")
    elseif value isa Symbol
        println(io, "$indent$key $sign :$value,")
    elseif value isa AbstractRange
        println(io, "$indent$key $sign $(first(value)):$(step(value)):$(last(value)),")
    elseif value isa Union{Tuple,Array}
        left, right = value isa Tuple ? ('(', ')') : ('[', ']')
        println(io, "$indent$key $sign $left")
        foreach(v -> _write_value_264(io, "", v, indent * "    ", ""), value)
        println(io, "$indent$right,")
    elseif value isa Dict
        println(io, "$indent$key = Dict(")
        for (k, v) in value
            println(io, v isa Number ? "$indent    :$k => $v" : "$indent    :$k => \"$v\",")
        end
        println(io, "$indent),")
    elseif value isa Union{Function,Type,Module}
        println(io, "$indent$key $sign $value,")               # had no readable form
    else
        println(io, "$indent$key $sign $(value isa NamedTuple ? "" : nameof(typeof(value)))(")
        foreach(f -> _write_value_264(io, f, getfield(value, f), indent * "    "), fieldnames(typeof(value)))
        println(io, "$indent),")
    end
end

# --- format version ---

"""
    check_format_version(data; what = "file")

Throws an `ArgumentError` if `data` (the entries of a file read by `SNNload`) was written by a newer format than this version reads.
Files without the entry (SNNModels <= 2.4.0) are read through `upgrade_typemap`.
"""
function check_format_version(data; what::AbstractString = "file")
    v = get(data, FORMAT_KEY, 1)
    v isa Integer && v <= FORMAT_VERSION && return data
    throw(ArgumentError("The $what has the format version $v; this version of SNNModels reads up to $FORMAT_VERSION. Update SNNModels."))
end
