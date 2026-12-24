#=
The folder of a saved model
===========================

Purpose: the folder of a model identifies its parameters `info`. Two different `info` never share a folder, and a model saved for other
parameters is neither returned nor overwritten.

Inputs: the base directory `path`, the `name` of the model and its parameters `info` (`NamedTuple`, dictionary or structure).
Outputs: the folder name (`_folder_name`), the file that holds the model of a request (`_find_saved`) and the folder to write in
(`_folder_to_write`).

The name is the readable one of DrWatson, `name-key1=value1-key2=value2`, if it holds every value exactly. If a value is rounded (more
than 3 significant digits), left out (vectors, tuples, dictionaries, ...) or ambiguous, or if the name is too long, a hash of all values is appended.
Every file also holds a fingerprint of `info`, which is compared before a model is returned. Files of SNNModels <= 2.6.4 have no fingerprint
and lie in folders without hash: there the text of `info` in `config.jl` is compared (`_same_config_text` in io_upgrade.jl).
=#

# entries of a file written by `SNNsave`: fingerprints of `info` and `config`
const INFO_KEY = "snnmodels_info"
const CONFIG_KEY = "snnmodels_config"

# longest folder name (bytes); the file systems allow 255
const _MAX_FOLDER_NAME = 200

## Fingerprint of a set of parameters

# keys and values of the parameters
_info_pairs(info::Union{NamedTuple,AbstractDict}) = pairs(info)
_info_pairs(info) = [k => getfield(info, k) for k in fieldnames(typeof(info)) if isdefined(info, k)]

# Text that describes `x` completely: equal texts mean equal values. Numbers are written by value (1, 1.0 and 1f0 are equal), the keys of
# dictionaries and named tuples are sorted. `parents`: the objects being described, for structures that contain themselves.
_stored_text(x) = sprint(_stored_text, x, Any[])

_stored_text(io::IO, x::Union{Bool,Nothing,Missing,Function,Type,Module}, parents) = print(io, x)
_stored_text(io::IO, x::Symbol, parents) = print(io, ':', repr(String(x)))
_stored_text(io::IO, x::AbstractString, parents) = print(io, repr(String(x)))
_stored_text(io::IO, x::Integer, parents) = print(io, BigInt(x))

function _stored_text(io::IO, x::Union{Float16,Float32,Float64}, parents)
    isinteger(x) ? print(io, BigInt(x)) : print(io, Float64(x))
    return nothing
end

_stored_text(io::IO, x::AbstractFloat, parents) = print(io, x)
_stored_text(io::IO, x::Ptr, parents) = print(io, "Ptr")            # an address means nothing in another session

function _stored_text(io::IO, x::AbstractArray, parents)
    print(io, size(x))
    _describe_items(io, x, '[', ']', parents)
end

_stored_text(io::IO, x::Tuple, parents) = _describe_items(io, x, '(', ')', parents)

function _stored_text(io::IO, x::Union{NamedTuple,AbstractDict}, parents)
    any(p -> p === x, parents) && return print(io, "<cycle>")
    push!(parents, x)
    entries = [sprint(_stored_text, k, parents) * "=>" * sprint(_stored_text, v, parents) for (k, v) in pairs(x)]
    pop!(parents)
    print(io, '{', join(sort!(entries), ','), '}')
end

function _stored_text(io::IO, x, parents)
    any(p -> p === x, parents) && return print(io, "<cycle>")
    fields = fieldnames(typeof(x))
    isempty(fields) && return print(io, nameof(typeof(x)), '(', x, ')')
    print(io, nameof(typeof(x)))
    push!(parents, x)
    _describe_items(io, (isdefined(x, f) ? getfield(x, f) : nothing for f in fields), '(', ')', parents)
    pop!(parents)
    return nothing
end

function _describe_items(io::IO, items, left, right, parents)
    any(p -> p === items, parents) && return print(io, "<cycle>")
    push!(parents, items)
    print(io, left)
    for item in items
        _stored_text(io, item, parents)
        print(io, ',')
    end
    print(io, right)
    pop!(parents)
    return nothing
end

# 64-bit FNV-1a hash (16 hexadecimal digits): the same in every session and Julia version, unlike `hash`
function _stable_hash(text::String)
    h = 0xcbf29ce484222325
    for byte in codeunits(text)
        h = (h ⊻ byte) * 0x00000100000001b3
    end
    return string(h; base = 16, pad = 16)
end

_fingerprint(::Nothing) = _stable_hash("{}")
_fingerprint(info) = _stable_hash(_stored_text(Dict(Symbol(k) => v for (k, v) in _info_pairs(info))))

## Folder name

# The name given by DrWatson: floating-point numbers with 3 significant digits; numbers, strings, symbols and dates only
_readable_name(name, info) = savename(name, info, connector = "-")

# whether `key=value` in the readable name tells `value` from every other one
function _readable_exactly(key, value)
    Base.isidentifier(string(key)) || return false
    text = chopprefix(savename((; v = value)), "v=")
    if value isa Bool
        return true
    elseif value isa Real
        return isequal(tryparse(Float64, text), value) || (value isa Integer && tryparse(BigInt, text) == value)
    elseif value isa AbstractString
        # not a text that reads as a value of another type, or that contains separators of the name or characters not allowed in one
        return !isempty(text) && isnothing(tryparse(Float64, text)) && text ∉ ("true", "false") &&
               !occursin(r"[=/\\:*?\"<>|\x00-\x1f]|^\s|\s$", text)
    end
    return false
end

"""
    _folder_name(name, info; hashed)

Name of the folder for the parameters `info`: the readable name, with a hash of `name` and all values appended if `hashed` (by default,
only if the readable name does not hold all the values exactly or is too long).
"""
function _folder_name(name, info; hashed::Bool = !_is_exact_name(name, info))
    readable = _readable_name(name, info)
    hashed || return readable
    code = first(_stable_hash(repr(String(name)) * _fingerprint(info)), 12)
    entries = replace(chopprefix(chopprefix(readable, name), "-"), r"[/\\:*?\"<>|\x00-\x1f]" => "_")
    room = max(0, _MAX_FOLDER_NAME - sizeof(basename(name)) - length(code) - 2)
    while sizeof(entries) > room
        entries = chop(entries)
    end
    return join(filter(!isempty, [name, entries, code]), "-")
end

_is_exact_name(name, info) = !occursin('=', name) && all(((k, v),) -> _readable_exactly(k, v), _info_pairs(info)) &&
    sizeof(basename(_readable_name(name, info))) <= _MAX_FOLDER_NAME

## Which model is stored in a file

# value stored under `key` in a JLD2 file, without reading the rest (nothing if there is none)
_stored_entry(file, key) = JLD2.jldopen(f -> haskey(f, key) ? f[key] : nothing, file, "r")

# Whether `file` was saved for the parameters `info`. Without fingerprint and without `config.jl` nothing can be compared: the file is
# accepted if its folder has the name that holds all the values.
function _saved_for(file, name, info)
    stored = _stored_entry(file, INFO_KEY)
    isnothing(stored) || return stored == _fingerprint(info)
    same_text = _same_config_text(joinpath(dirname(file), "config.jl"), info)
    return isnothing(same_text) ? _is_exact_name(name, info) : same_text
end

"""
    _find_saved(path, name, info, filename) -> file or nothing

The file `filename` saved for the parameters `info`: in the folder `SNNfolder(path, name, info)`, in the one with a hash (used if the first was
taken by other parameters), or in the one that earlier versions gave to `info`. A file found there that was saved for other parameters gives a
warning and is not returned.
"""
function _find_saved(path, name, info, filename)
    names = [_folder_name(name, info), _folder_name(name, info; hashed = true)]
    readable = _readable_name(name, info)
    sizeof(basename(readable)) <= 255 && push!(names, readable)
    for folder in unique(names)
        file = joinpath(path, folder, filename)
        isfile(file) || continue
        _saved_for(file, name, info) && return file
        @warn "$file was saved for other parameters than the requested ones (`info`, see `config.jl` in its folder); it is not used."
    end
    return nothing
end

# Folder in which to write the model of `info`: `SNNfolder(path, name, info)`, or the one with a hash if the first holds a model of other parameters
function _folder_to_write(path, name, info, filename)
    root = SNNfolder(path, name, info)
    _is_free(root, name, info, filename) && return root
    other = joinpath(path, _folder_name(name, info; hashed = true))
    (other == root || !_is_free(other, name, info, filename)) &&
        throw(ArgumentError("$root holds a model saved for other parameters: choose another `name` or `path`"))
    @warn "$root holds a model saved for other parameters; this one is saved in $other."
    return other
end

function _is_free(root, name, info, filename)
    isdir(root) || return true
    files = filter(endswith(".jld2"), readdir(root))
    isempty(files) && return true
    # the files of a folder have the same owner: look at one of them, and at the one to replace
    filename in files && !_saved_for(joinpath(root, filename), name, info) && return false
    return _saved_for(joinpath(root, first(files)), name, info)
end
