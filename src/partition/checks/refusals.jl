#=
Refusals of a model: thrown one by one, or collected.

Purpose   `partition` throws the first `ArgumentError` of its checks. The keyword `parallel` of `sim!` and `train!` runs the same checks to know whether the
          model can be split, and names all that cannot in one warning.
Inputs    a check (a function that throws an `ArgumentError`) and what it looks at.
Outputs   `Refusals`, `_examine` (run a check), `_is_accepted`.
=#

"""
    Refusals()

The messages of the checks that refused something, and what they refused. Given to `_plan_partition` to collect them; with `nothing` they are thrown.
"""
struct Refusals
    messages::Vector{String}
    refused::Base.IdSet{Any}
end
Refusals() = Refusals(String[], Base.IdSet{Any}())

# Run `check()`, which looks at `x`, and return its result; `nothing` if it, or an earlier check of `x`, refused. Other errors than a refusal are thrown.
_examine(check::F, ::Nothing, x) where {F} = check()
function _examine(check::F, refusals::Refusals, x) where {F}
    x in refusals.refused && return nothing
    try
        return check()
    catch e
        e isa ArgumentError || rethrow()
        push!(refusals.messages, e.msg)
        push!(refusals.refused, x)
        return nothing
    end
end

_is_accepted(::Nothing, x) = true
_is_accepted(refusals::Refusals, x) = !(x in refusals.refused)
_all_accepted(refusals) = refusals === nothing || isempty(refusals.messages)
