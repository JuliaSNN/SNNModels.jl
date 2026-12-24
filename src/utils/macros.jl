"""
    @symdict(x...)

Create a `Dict{Symbol,Any}` from variable names.

# Arguments
- `x...`: Variable names to include in the dictionary

# Returns
- Dictionary mapping variable names (as symbols) to their values

# Example
```julia
using SpikingNeuralNetworks
a = 1
b = 2
d = SNNModels.@symdict(a, b)  # Dict{Symbol,Any}(:a => 1, :b => 2)
```
"""
macro symdict(x...)
    ex = Expr(:block)
    push!(ex.args, :(d = Dict{Symbol,Any}()))
    for p in x
        push!(ex.args, :(d[$(QuoteNode(p))] = $(esc(p))))
    end
    push!(ex.args, :(d))
    return ex
end

"""
    snn_kw_str_param(x)

Parse struct type parameter expressions for the `@snn_kw` macro.

# Arguments
- `x::Symbol`: Simple type parameter
- `x::Expr`: Type parameter expression with constraints or defaults

# Returns
- Tuple containing parsed parameter information
"""
snn_kw_str_param(x::Symbol) = (x,)
function snn_kw_str_param(x::Expr)
    if x.head == :(<:)
        return (x.args...,)
    elseif x.head == :(=)
        if x.args[1] isa Expr && x.args[1].head == :(<:)
            return (x.args[1].args..., x.args[2])
        elseif x.args[1] isa Symbol
            return (x.args[1], Any, x.args[2])
        end
    end
    error("Can't handle param Expr: $x")
end
"""
    snn_kw_str_field(x)

Parse struct field expressions for the `@snn_kw` macro.

# Arguments
- `x::Symbol`: Simple field name
- `x::Expr`: Field expression with type annotation or default value

# Returns
- Tuple containing parsed field information
"""
snn_kw_str_field(x::Symbol) = (x,)
function snn_kw_str_field(x::Expr)
    if x.head == :(::)
        return (x.args...,)
    elseif x.head == :(=)
        return (x.args[1].args[1:2]..., x.args[2])
    end
    error("Can't handle field Expr: $x")
end

"""
    snn_kw_str_kws(x::Tuple)

Convert parsed field tuple to keyword argument expression.

# Arguments
- `x::Tuple`: Parsed field information (name, type, default)

# Returns
- Expression for keyword argument in constructor
"""
function snn_kw_str_kws(x::Tuple)
    if 1 <= length(x) <= 2
        return x[1]
    elseif length(x) == 3
        return Expr(:kw, x[1], x[3])
    end
end

"""
    snn_kw_str_kws_types(x::Tuple)

Convert parsed parameter tuple to typed keyword argument expression.

# Arguments
- `x::Tuple`: Parsed parameter information

# Returns
- Expression for typed keyword argument
"""
function snn_kw_str_kws_types(x::Tuple)
    if 1 <= length(x) <= 2
        return Expr(:(::), x[1], x[2])
    elseif length(x) == 3
        return Expr(:kw, x[1], x[3])
    end
end

"""
    KwStrSentinel

Sentinel type used internally by `@snn_kw` to track unassigned type parameters.
"""
struct KwStrSentinel end

"""
    snn_kw_str_sentinels(x)

Add sentinel default values to type parameters for tracking assignment.

# Arguments
- `x`: Parsed parameter tuple

# Returns
- Tuple with sentinel default value added
"""
function snn_kw_str_sentinels(x)
    if length(x) == 1
        return (x[1], Any, :($(KwStrSentinel)()))
    elseif length(x) == 2
        return (x[1], Any, :($(KwStrSentinel)()))
    else
        return x
    end
end
"""
    snn_kw_str_sentinel_check(x)

Generate code to check if type parameter was assigned or use default.

# Arguments
- `x`: Parsed parameter information

# Returns
- Expression checking for sentinel value
"""
snn_kw_str_sentinel_check(x) = :(
    if $(x[1]) isa $(KwStrSentinel)
        $(x[1]) = $(length(x) > 1 ? x[2] : Any)
    end
)

"""
    snn_kw_str_sentinel_check_concrete(x; dict)

Generate code to infer concrete type from field types if not explicitly provided.

# Arguments
- `x`: Parsed parameter information
- `dict`: Dictionary mapping type parameters to inferred concrete types

# Returns
- Expression checking for sentinel and inferring concrete type
"""
function snn_kw_str_sentinel_check_concrete(x; dict)
    # @show dict
    # @show x[1]
    @assert haskey(dict, x[1]) "Type parameter $(x[1]) defined in the struct is not used in any field"
    return :(
        if $(x[1]) isa $(KwStrSentinel)
            ## if it is longer than 1, set it to Any
            ## otherwise, x[2] is the default type 
            $(x[1]) = $(length(x) > 1 ? :($(dict[x[1]])) : Any)

        end
    )
end

"""
    snn_kw_get_concrete_types(x)

Infer concrete types for type parameters from field definitions.

# Arguments
- `x`: Vector of parsed field information

# Returns
- Dictionary mapping type parameters to inferred concrete types
"""
function snn_kw_get_concrete_types(x)
    my_dict = Dict{Symbol,Any}()
    for field in x
        if length(field) == 3
            my_dict[field[2]] = :(typeof($(field[1])))
        else
            if haskey(my_dict, field[2])
                continue
            else
                my_dict[field[2]] = Any
            end
        end
    end
    return my_dict
end




"""
    snn_kw_finalize(T, fields::NamedTuple) -> NamedTuple

Hook called by the keyword constructor of [`@snn_kw`](@ref) with the struct type `T` (with its type parameters,
e.g. `HH{Vector{Float64},Vector{Bool}}`) and the field values (in field order, before conversion) before the struct is
built. The default returns `fields`. Specialise it to derive or validate interdependent fields (e.g. the membrane pair,
see [`resolve_membrane`](@ref), and the precision checks of the populations); keep the same keys in the same order.
"""
snn_kw_finalize(::Any, fields::NamedTuple) = fields

"""
    snn_kw_derived(T) -> NamedTuple

Fields of the `@snn_kw` type `T` whose default is computed from other fields, with the fields they depend on: for `Receptor`,
`(gsyn = (:g0, :τr, :τd), α = (:τr, :τd), ...)`. Written by the macro from the defaults of the struct; read by [`rebuild_parameter`](@ref).
"""
snn_kw_derived(::Type) = (;)

"""
    snn_kw_type_params(T) -> Tuple of Symbols, or nothing

Names of the type parameters of the `@snn_kw` type `T` (keyword arguments of its constructor); `nothing` for other types.
"""
snn_kw_type_params(::Type) = nothing

# Names in `known` that the expression `x` reads: quoted symbols and the names of keyword arguments are not read
_names_read(x::Symbol, known) = x in known ? [x] : Symbol[]
_names_read(x, known) = Symbol[]
function _names_read(x::Expr, known)
    x.head === :quote && return Symbol[]
    args = x.head === :kw ? x.args[2:end] : x.args
    return unique!(reduce(vcat, (_names_read(a, known) for a in args); init = Symbol[]))
end

# `(field = fields its default reads, ...)` of the parsed fields of a struct
function _derived_fields(str_fields)
    derived = Pair{Symbol,Any}[]
    for (n, field) in enumerate(str_fields)
        length(field) == 3 || continue
        reads = _names_read(field[3], Symbol[f[1] for f in str_fields[1:n-1]])
        isempty(reads) || push!(derived, field[1] => Tuple(reads))
    end
    return (; derived...)
end

"""
    @snn_kw struct Name{T1 = Default1, T2 <: Bound, ...} <: Super
        field::T1 = default
        ...
    end

Variant of `Base.@kwdef` that also accepts default values for the type parameters.

The macro defines the struct (with the defaults stripped) and one keyword constructor
`Name(; field1 = default1, ..., T1 = Default1, T2 = ...)`. Field defaults may refer to earlier
fields and to the type parameters (which are the first keyword arguments, and may refer to earlier type parameters). Type parameters are keyword arguments of the constructor:

- a type parameter with a default (`FT = Float32`) takes that default unless passed explicitly;
- a type parameter without a default is inferred as `typeof(field)` of the first field with a
  default value that is annotated with that parameter (internally tracked by the sentinel
  `SNNModels.KwStrSentinel`); every such parameter must be used by at least one field.

All population, synapse, stimulus and parameter types of SNNModels are defined with this macro.

The macro can be used in any module: nothing besides `@snn_kw` needs to be imported.

# Example
```julia
using SpikingNeuralNetworks
using SNNModels: @snn_kw
@snn_kw struct MyStruct{FT = Float32}
    x::FT = 1.0
    y::FT = 2.0
end
MyStruct()              # MyStruct{Float32}(1.0f0, 2.0f0)
MyStruct(FT = Float64)  # MyStruct{Float64}(1.0, 2.0)
MyStruct(x = 3.0)       # MyStruct{Float32}(3.0f0, 2.0f0)
```
"""
macro snn_kw(str)
    str_abs = nothing
    if str.args[2] isa Expr && str.args[2].head == :(<:)
        # Lower abstract type
        str_abs = str.args[2].args[2]
        str.args[2] = str.args[2].args[1]
    end
    if str.args[2] isa Symbol
        # No type params
        str_name = str.args[2]
        str_params = []
    else
        # Has type params
        str_name = str.args[2].args[1]
        str_params = map(snn_kw_str_param, str.args[2].args[2:end])
    end
    @assert str_name isa Symbol
    @assert str_abs isa Union{Symbol,Nothing}
    str_fields =
        map(snn_kw_str_field, filter(x -> !(x isa LineNumberNode), str.args[3].args))

    # Remove default type params
    if length(str_params) > 0
        idx = 1
        for idx = 2:length(str.args[2].args)
            param = str_params[idx-1]
            if length(param) == 1
                str.args[2].args[idx] = param[1]
            else
                str.args[2].args[idx] = Expr(:(<:), param[1:2]...)
            end
        end
    end

    # Remove default field values
    idx = 1
    subidx = 1
    for idx = 1:length(str.args[3].args)
        if !(str.args[3].args[idx] isa LineNumberNode)
            field = str_fields[subidx]
            if length(field) == 1
                str.args[3].args[idx] = field[1]
            else
                str.args[3].args[idx] = Expr(:(::), field[1:2]...)
            end
            subidx += 1
        end
    end

    # Replace abstract type
    if str_abs !== nothing
        str.args[2] = Expr(:(<:), str.args[2], str_abs)
    end

    dict = snn_kw_get_concrete_types(str_fields)
    # Use sentinels to track if type param kwargs are assigned
    ctor_params = snn_kw_str_sentinels.(str_params)
    # ctor_params_bodies = snn_kw_str_sentinel_check.(str_params)
    ctor_params_bodies = snn_kw_str_sentinel_check_concrete.(str_params; dict = dict)

    # Constructor accepts field values and type params as kwargs
    # Type parameters come first so that field defaults can refer to them, e.g. `v::VFT = zeros(eltype(VFT), N)`.
    ctor_kws = Expr(
        :parameters,
        map(snn_kw_str_kws_types, ctor_params)...,
        map(snn_kw_str_kws, str_fields)...,
    )
    ctor_sig = Expr(:call, str_name, ctor_kws)
    ctor_call = if length(str_params) > 0
        Expr(:curly, str_name, first.(str_params)...)
    else
        str_name
    end
    # The field values pass through `snn_kw_finalize(T, fields)` with the type parameters resolved.
    nt_sym = gensym(:fields)
    nt_expr = Expr(:tuple, Expr(:parameters, first.(str_fields)...))
    ctor_body = Expr(
        :block,
        ctor_params_bodies...,
        Expr(:(=), nt_sym, Expr(:call, snn_kw_finalize, ctor_call, nt_expr)),
        Expr(:call, ctor_call, Expr(:..., nt_sym)),
    )
    ctor = Expr(:function, ctor_sig, ctor_body)

    # what `rebuild_parameter` needs to know about the struct: the fields computed from others and the type parameters
    subtypes = :(::Type{<:$str_name})
    derived = :($(@__MODULE__).snn_kw_derived($subtypes) = $(QuoteNode(_derived_fields(str_fields))))
    type_params = :($(@__MODULE__).snn_kw_type_params($subtypes) = $(QuoteNode(Tuple(Symbol[p[1] for p in str_params]))))

    return quote
        $(esc(str))
        $(esc(ctor))
        $(esc(derived))
        $(esc(type_params))
        nothing
    end
end

export @symdict, @snn_kw

"""
    @update base begin
        path.to.field = value
        ...
    end

Return a copy of the nested configuration `base` (a `NamedTuple`, possibly containing structs)
with the listed fields replaced. `base` itself is not modified. Each assignment is applied with
`update_with_merge`; missing intermediate keys are created (with a warning), structs on the path
are rebuilt through their keyword constructor: they keep their floating-point type, and the fields computed from an updated
field follow it (a new `τd` of a `Receptor` changes its `gsyn` and `α`), except those that were given explicitly, see
[`rebuild_parameter`](@ref).

The single-assignment form `@update base a.b = v` is equivalent to a block with one line.

# Example
```julia
using SpikingNeuralNetworks
config = (a = 1, b = (c = 2, d = 3))
new_config = @update config begin
    b.c = 5
    b.d = 6
end
# new_config == (a = 1, b = (c = 5, d = 6)); config is unchanged
```
"""
macro update(base, update_expr)
    # Verify if the expr is a block or a line
    if update_expr.head == :block
        # if a block, extract the expressions
        updates = update_expr.args

        # Start with the base configuration
        # The :($(esc(base))) is used to ensure the base is evaluated in the correct context (the macro's context)
        current_config = :($(esc(base)))

        # Process each update expression in the block
        for update_expr in updates
            isa(update_expr, LineNumberNode) && continue  # Ensure it's an expression

            # Extract the left-hand side and right-hand side, the left-hand side is the field to update, the right hand side is the new value
            lhs, rhs = update_expr.args

            # Escape the value to ensure it's evaluated in the correct context
            value = :($(esc(rhs)))

            # Assert the left-hand side has the correct structure
            # if isa(lhs, Symbol)
            #     pushfirst!(fields, lhs)  # Add the first part
            # else
            # @assert lhs.head == Symbol(".")
            fields = []
            while !isa(lhs, Symbol)
                pushfirst!(fields, lhs.args[2].value)  # Collect the field names
                lhs = lhs.args[1]  # Move to the next part of the path
            end
            pushfirst!(fields, lhs)  # Add the first part

            # Convert the field names into symbols
            field_syms = [Symbol(f) for f in fields]

            # Apply the update to the current config using the helper function
            current_config = :(update_with_merge($current_config, $field_syms, $value))
        end
        return current_config
    else
        # Extract the left-hand side and right-hand side, the left-hand side is the field to update, the right hand side is the new value
        lhs, rhs = update_expr.args

        # Escape the value to ensure it's evaluated in the correct context
        value = :($(esc(rhs)))

        # Assert the left-hand side has the correct structure
        # if isa(lhs, Symbol)
        #     pushfirst!(fields, lhs)  # Add the first part
        # else
        # @assert lhs.head == Symbol(".")
        fields = []
        while !isa(lhs, Symbol)
            pushfirst!(fields, lhs.args[2].value)  # Collect the field names
            lhs = lhs.args[1]  # Move to the next part of the path
        end
        pushfirst!(fields, lhs)  # Add the first part

        # Convert the field names into symbols
        field_syms = [Symbol(f) for f in fields]

        # Apply the update to the base config using the helper function
        return :(update_with_merge($(esc(base)), $field_syms, $value))
    end
    # end
end

"""
    update_with_merge(base_config::NamedTuple, path::Vector{Symbol}, value, full_path = nothing)
    update_with_merge(base_config, path::Vector{Symbol}, value, full_path = nothing)

Return a copy of `base_config` with the nested field at `path` set to `value` (the function
behind `@update` and `@update!`).

A missing final key is added with a warning; a missing intermediate key is created as an empty
`NamedTuple` with a warning. If an element on the path is a struct with fields, it is rebuilt with its keyword
constructor and the new value (see [`rebuild_parameter`](@ref)). Any other type throws a `TypeError`.

# Arguments
- `base_config::NamedTuple`: The configuration to update
- `path::Vector{Symbol}`: Field path to update (e.g., [:a, :b, :c] for a.b.c)
- `value`: New value to assign
- `full_path`: Full path for error messages (internal use)

# Returns
- Updated NamedTuple with the field modified
"""
function update_with_merge(
    base_config::NamedTuple,
    path::Vector{Symbol},
    value,
    full_path = nothing,
)
    full_path = isnothing(full_path) ? path : full_path
    if length(path) == 1
        # If it's the final field, update the value
        @debug "Updating field $(join(full_path,".")) to $value"
        !haskey(base_config, path[1]) && @warn "The field $(join(full_path,".")) was not present in config"
        return merge(base_config, (path[1] => value,))
    else
        key = path[1]
        if !haskey(base_config, key)
            @warn(
                "Field $key in $(join(full_path,".")) does not exist, assign it to an empty NamedTuple"
            )
            base_config = merge(base_config, (key => NamedTuple(),))
            updated_sub = update_with_merge(NamedTuple(), path[2:end], value, full_path)
            # updated_sub = update_with_merge(base_config, path, value)
            # sub = (;tmp=nothing)
        end
        sub = getfield(base_config, key)
        if isa(sub, NamedTuple)
            # Recursively update the nested subfield
            updated_sub = update_with_merge(sub, path[2:end], value, full_path)
        else # assume it is a struct. It will return an error if not.
            # @warn(
            #     "Field $key in $(join(full_path,".")) is not a NamedTuple. Overwriting $key with a new NamedTuple."
            # )
            updated_sub = update_with_merge(sub, path[2:end], value, full_path)
        end

        # Merge the updated subfield back into the base
        return merge(base_config, (key => updated_sub,))
    end
end

"""
    rebuild_parameter(x, changes::NamedTuple)

Copy of the parameter object `x` (any struct with a keyword constructor) with the fields `changes` replaced; the function behind
`@update` for structs.

- *Precision*: the floating-point type of `x` is kept; a new number is converted to it.
- *Computed fields*: a field whose default is computed from other fields (`snn_kw_derived`) is computed again when one of these
  changes: `gsyn`, `α`, `τr⁻`, `τd⁻` of a `Receptor`, the groups of a `MultiReceptorSynapse`, the index lists of a
  `ReceptorSynapse`, `geometry` and `type` of a `DendNeuronParameter`, `τ = 1/rate` of the turnover rules. The membrane values of
  `AdExParameter` and `IFParameter` have their own rule ([`membrane_update`](@ref)).
- *Values given explicitly*: a computed field that does not hold its computed value was given by the user (e.g. `gsyn = 3` in a
  `Receptor`) and is kept, whatever changes. Exceptions, where the new value would have no effect: a new `g0` always sets `gsyn`,
  and a new number of dendrites always sets `geometry` and `type`.
"""
function rebuild_parameter(x, changes::NamedTuple)
    T = typeof(x)
    constructor = Base.typename(T).wrapper
    changes = NamedTuple{keys(changes)}(map(f -> _match_field(x, f, changes[f]), keys(changes)))

    stale = _stale_fields(x, changes)
    fields = merge(_without(_constructor_fields(x), stale), changes)

    # the type parameters are kept; one that a new value does not fit is left to the constructor (all but the precision)
    precision, others = _type_keywords(x, stale)
    try
        return constructor(; fields..., precision..., others...)
    catch e
        (e isa MethodError && !isempty(others)) || rethrow()
    end
    return constructor(; fields..., precision...)
end

# The fields of `x` as keyword arguments of its constructor
_constructor_fields(x::T) where {T} = NamedTuple{fieldnames(T)}(map(f -> getfield(x, f), fieldnames(T)))
_without(nt::NamedTuple, names) = (; (k => v for (k, v) in pairs(nt) if !(k in names))...)

# A new value for the field `f`, in the floating-point type of the old one
_match_field(x::T, f::Symbol, value) where {T} =
    hasfield(T, f) && fieldtype(T, f) <: AbstractFloat && value isa Real ? convert(fieldtype(T, f), value) : value

# Type parameters of `x` as keyword arguments: `(precision, others)`; `others` without those of the fields to recompute
function _type_keywords(x::T, stale = ()) where {T}
    names = snn_kw_type_params(T)
    names === nothing && return (;), (;)
    declared = Base.unwrap_unionall(Base.typename(T).wrapper)
    recomputed = [fieldtype(declared, f) for f in stale]
    precision, others = Pair{Symbol,Any}[], Pair{Symbol,Any}[]
    for (k, variable, value) in zip(names, declared.parameters, T.parameters)
        if _is_float_param(value)
            push!(precision, k => value)
        elseif !(variable in recomputed)
            push!(others, k => value)
        end
    end
    return (; precision...), (; others...)
end

# Computed fields of `x` to be computed again after `changes`
function _stale_fields(x::T, changes::NamedTuple) where {T}
    derived = _has_state(x) ? (;) : snn_kw_derived(T)
    stale = Symbol[]
    for (f, sources) in pairs(derived)
        haskey(changes, f) || !any(s -> haskey(changes, s) || s in stale, sources) || push!(stale, f)
    end
    isempty(stale) && return stale

    # an explicit value differs from the one computed from the present fields
    computed = try
        Base.typename(T).wrapper(; _without(_constructor_fields(x), keys(derived))..., _type_keywords(x, keys(derived))[1]...)
    catch
        nothing      # the constructor cannot compute it: it was given
    end
    explicit(f) = computed === nothing || !_same_value(getfield(computed, f), getfield(x, f))
    return filter(f -> _always_computed(x, f, changes) || !explicit(f), stale)
end

# equal up to the rounding of a conversion between Float32 and Float64
_same_value(a::Real, b::Real) = isequal(a, b) || isapprox(a, b; rtol = 1e-5)
_same_value(a::AbstractArray{<:Real}, b::AbstractArray{<:Real}) = size(a) == size(b) && all(_same_value.(a, b))
_same_value(a, b) = isequal(a, b)

# computed fields that follow `changes` even if they were given explicitly
_always_computed(x, f::Symbol, changes::NamedTuple) = false

# Populations, connections, stimuli and state variables: the defaults of their fields are initial states, not functions of the others
_has_state(x) = false

function isstructwithfields(x)
    return isstructtype(typeof(x)) && !isempty(fieldnames(typeof(x)))
end

function update_with_merge(
    base_config::Any,
    path::Vector{Symbol},
    value,
    full_path = nothing,
)
    if isstructwithfields(base_config)
        key = path[1]
        if length(path) > 1
            sub = hasfield(typeof(base_config), key) ? getfield(base_config, key) : NamedTuple()
            value = update_with_merge(sub, path[2:end], value, full_path)
        end
        return rebuild_parameter(base_config, NamedTuple{(key,)}((value,)))
    else
        # error("Cannot update field in type $(typeof(base_config)) at path $(join(full_path,"."))")
        throw(TypeError(path[1], "path $(join(full_path,"."))", NamedTuple, typeof(value)))
    end
end

"""
    @update! base begin
        path.to.field = value
        ...
    end

In-place counterpart of `@update`: computes the updated configuration and rebinds the variable
`base` to it (`base = update_with_merge(...)`). The single-assignment form
`@update! base a.b = v` also works.

# Example
```julia
using SpikingNeuralNetworks
config = (a = 1, b = (c = 2, d = 3))
@update! config begin
    b.c = 7
end
config.b.c  # 7
```
"""
macro update!(base, update_expr)
    if update_expr.head == :block
        updates = update_expr.args
        current_config = :($(esc(base)))

        # Process each update expression in the block
        for update_expr in updates
            isa(update_expr, LineNumberNode) && continue  # Ensure it's an expression
            lhs, rhs = update_expr.args
            value = :($(esc(rhs)))
            fields = []
            while !isa(lhs, Symbol)
                pushfirst!(fields, lhs.args[2].value)  # Collect the field names
                lhs = lhs.args[1]  # Move to the next part of the path
            end
            pushfirst!(fields, lhs)  # Add the first part
            field_syms = [Symbol(f) for f in fields]
            current_config = :(update_with_merge($current_config, $field_syms, $value))
        end
        # return current_config
    else
        lhs, rhs = update_expr.args  # Extract the left-hand side and right-hand side
        fields = []
        while !isa(lhs, Symbol)
            pushfirst!(fields, lhs.args[2].value)  # Collect the field names
            lhs = lhs.args[1]  # Move to the next part of the path
        end
        pushfirst!(fields, lhs)  # Add the first part
        field_syms = [Symbol(f) for f in fields]
        current_config = :(update_with_merge($(esc(base)), $field_syms, $(esc(rhs))))
    end
    return Expr(:(=), esc(base), :($current_config))
end

"""
    pretty_nt_print(value, indent = 0)

Print a (nested) `NamedTuple` as an indented tree `field := value`, one field per line.
Non-`NamedTuple` values are printed with `println`.
"""
function pretty_nt_print(value, indent = 0)
    if isa(value, NamedTuple)
        println("{")
        for (subfield, subvalue) in pairs(value)
            print(" " ^ (indent + 2))
            print("  $subfield := ")
            pretty_nt_print(subvalue, indent + 2)
        end
        println(" " ^ (indent+2) * " " * "}")
    else
        println(value)
    end
end


function named_tuple_to_string(nt)
    fields = []
    for field in propertynames(nt)
        push!(fields, "$field = $(round.((getproperty(nt, field)), digits=2))")
    end
    return join(fields, "\n")
end

function normalize(v)
    return v / sum(abs, v)
end

export @update, @update!, update_with_merge, pretty_nt_print



# macro compose(args...)
#     # Separate non-keyworded and keyworded arguments
#     _non_kw_args = []
#     kw_args = []
#     for arg in args
#         if arg isa Expr && arg.head == :(=)
#             # if arg.args
#             push!(kw_args, :($(esc(arg))))
#         else
#             push!(_non_kw_args, arg)
#         end
#     end

#     # Convert non-keyworded arguments to keyworded arguments
#     non_kw_args = []
#     for arg in _non_kw_args
#         if arg isa Symbol
#             push!(kw_args, :($arg = $arg))
#         else
#             push!(non_kw_args, :($arg))
#             # error("Non-keyworded argument $arg is not a symbol")
#         end
#     end

#     # Extract name and time from keyworded arguments
#     name_arg = nothing
#     time_arg = nothing

#     for (n, arg) in enumerate(non_kw_args)
#         if arg isa Symbol || arg isa String
#             name_arg = arg
#         elseif arg == :time 
#             time_arg = arg
#         end
#     end


#     # Construct the call to compose

#     isnothing(name_arg) && (name_arg = randstring(10))
#     isnothing(time_arg) && (time_arg = Time())

#     @show kw_args
#     named_tuple_expr = :(; $(kw_args...))
#     # return Expr(:(named_tuple_expr))
#     return :(compose($named_tuple_expr, name=$name_arg, time=$time_arg))

# end

#, @compose
