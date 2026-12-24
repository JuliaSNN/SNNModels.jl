#=
Comparison of the whole state of two networks that hold their own state (serial, or written back by `gather!`).

Inputs    two networks (; P, C, S) built in the same way.
Outputs   `full_differences(A, B; records = true)`: the names of all that differs. Every field of every component is visited, parameters and records included, except
          those of `NOT_STATE`: a new field of the library is compared without a change here.
          `test/partition/full_differences_test.jl` changes one kind of state after the other and checks that each is seen.
=#

# Fields that are not compared, with the reason.
const NOT_STATE = Dict(
    :id => "random name", :targets => "random names of other components", :records => "compared by `record_differences!`",
    :randcache => "random numbers of the last step", :randcache_β => "random numbers of the last step",
    :Wcur => "work array", :flags => "work array", :ic => "work array", :cache => "derived from the parameters", :decay => "derived from the parameters",
    :coefs => "derived from the parameters at the first step", :chunkptr => "threads", :groups => "threads", :events => "derived from the ring of spike lists",
    :inbox => "input log of a step", :tracked => "input log of a step", :spiking => "spikes of the last step, held by `fire`",
    :spikes => "compared by `list_of`", :pre_spikes => "list of a population", :post_spikes => "list of a population")

function full_differences(A, B; records = true)
    out, seen = String[], IdDict{Any,Any}()
    for group in (:P, :C, :S), (k, (a, b)) in enumerate(zip(getfield(A, group), getfield(B, group)))
        name = "$(hasfield(typeof(a), :name) ? a.name : nameof(typeof(a))) ($group$k)"
        value_differences!(out, name, a, b, seen)
        records && record_differences!(out, "$name record", a.records, b.records, seen)
        a isa SpikingSynapse && b isa SpikingSynapse && note!(out, "$name W with the pending updates", PSM.plasticity_value(a, :W), PSM.plasticity_value(b, :W))
    end
    return out
end

# ---- values --------------------------------------------------------------------------------------------------------------------------------

function value_differences!(out, name, @nospecialize(x), @nospecialize(y), seen)
    typeof(x) === typeof(y) || return push!(out, "$name: $(typeof(x)) and $(typeof(y))")
    x isa Union{Number,AbstractString,Symbol,Module,Type,Nothing} && return isequal(x, y) || x == y ? out : push!(out, name)

    # an object that several components hold is compared once
    if ismutable(x)
        haskey(seen, x) && return out
        seen[x] = y
    end
    x isa AbstractArray && return array_differences!(out, name, x, y, seen)
    x isa AbstractDict && return dict_differences!(out, name, x, y, seen)
    x isa Union{PSM.SpikingSynapseDelayParameter,PSM.SpikingSynapseReceptorParameter} && return value_differences!(out, "$name in flight", delay_state(x, y), delay_state(y, x), seen)

    for f in fieldnames(typeof(x))
        haskey(NOT_STATE, f) && continue
        isdefined(x, f) == isdefined(y, f) || push!(out, "$name.$f")
        isdefined(x, f) && isdefined(y, f) && value_differences!(out, "$name.$f", getfield(x, f), getfield(y, f), seen)
    end
    hasfield(typeof(x), :spikes) && (list_of(x) == list_of(y) || push!(out, "$name.spikes"))
    return out
end

function array_differences!(out, name, x, y, seen)
    isbitstype(eltype(x)) && return note!(out, name, x, y)
    size(x) == size(y) || return push!(out, name)
    for k in eachindex(x)
        isassigned(x, k) && isassigned(y, k) && value_differences!(out, "$name[$k]", x[k], y[k], seen)
    end
    return out
end

function dict_differences!(out, name, x, y, seen)
    for key in union(keys(x), keys(y))
        haskey(x, key) && haskey(y, key) ? value_differences!(out, "$name[$key]", x[key], y[key], seen) : push!(out, "$name[$key]")
    end
    return out
end

# A spike list that a random population fills decides what its next step draws and clears; the others are made again from `fire` when they are read.
list_of(x) = nothing
list_of(p::Union{PoissonPopulation,VariablePoisson,InhomogeneousPoisson}) = p.spikes.fed ? p.spikes.idx[1:p.spikes.n] : Int32[]

# ---- spikes in flight ------------------------------------------------------------------------------------------------------------------------

"""
    delay_state(param, other)

State of the delays of a synapse, to be compared with that of `other`: the rings and queues are read from their present slot on, since the number of this slot has no
meaning. The entry of the present slot itself is overwritten in the next step. The delays in steps are made at the first step after a construction, or after a serial
rewiring, and are compared if both synapses have them.
"""
function delay_state(q::PSM.SpikingSynapseDelayParameter, other)
    (; delaytime, weights_change, pair_traces, idle, removed_delays, removed_steps) = q
    position = first(q.pos)
    increments = size(q.buffer, 1) == 0 ? zeros(eltype(q.buffer), 0, 0) : from_slot(q.buffer, position)
    delaysteps = isempty(q.delaysteps) || isempty(other.delaysteps) ? Int[] : Int.(q.delaysteps)
    return (; delaytime, weights_change, pair_traces, idle, removed_delays, removed_steps, increments, delaysteps,
            spike_lists = from_slot(q.spike_ring, position)[2:end], efficacies = from_slot(q.efficacy_ring, position)[2:end])
end
function delay_state(q::PSM.SpikingSynapseReceptorParameter, other)
    delaysteps = isempty(q.dsteps) || isempty(other.dsteps) ? Int[] : Int.(q.dsteps)
    # the queues of the threads hold different synapses, in an order that only matters within one neuron
    queues = isempty(q.pending) ? Vector{Int32}[] : [sort!(reduce(vcat, lists)) for lists in zip((from_slot(queue, q.pos) for queue in q.pending)...)]
    return (; q.nrec, q.receptor, q.delaytime, delaysteps, queues, spike_lists = from_slot(q.spike_ring, q.pos)[2:end])
end

from_slot(ring::AbstractVector, position) = circshift(ring, -position)
from_slot(buffer::AbstractMatrix, position) = circshift(buffer, (0, -position))

# ---- records -----------------------------------------------------------------------------------------------------------------------------------

function record_differences!(out, name, a, b, seen)
    keys_of(r) = get(r, :data, Symbol[])
    keys_of(a) == keys_of(b) || return push!(out, "$name: other variables")
    unwritten(r, key) = get(r[:meta][:allocated], key, 0)
    is_dense(key) = get(a[:meta][:mode], key, :legacy) === :dense
    samples(r, key) = (x = r[key]; selectdim(x, ndims(x), 1:(size(x, ndims(x)) - unwritten(r, key))))
    for key in keys_of(a)
        if key === :fire && is_dense(key)
            events(r, buffer) = r[:fire][buffer][1:(end - unwritten(r, :fire))]
            foreach(buffer -> note!(out, "$name fire", events(a, buffer), events(b, buffer)), (:times_buf, :neurons_buf))
        elseif is_dense(key)
            note!(out, "$name $key", samples(a, key), samples(b, key))
        else
            value_differences!(out, "$name $key", a[key], b[key], seen)
        end
        for bound in (:start_time, :end_time)
            isequal(get(a[bound], key, NaN), get(b[bound], key, NaN)) || push!(out, "$name $key $bound")
        end
    end
    isempty(keys_of(a)) || get(a[:meta], :last_call, nothing) == get(b[:meta], :last_call, nothing) || push!(out, "$name time of the last step")
    return out
end
