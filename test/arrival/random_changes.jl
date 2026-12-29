#=
Random sequences of changes of a synapse with transmission delays, against an independent account of what must be delivered.

Purpose   The changes (rewiring, another time step, `sim!` and `train!` steps, weights, copy to a file) are tested one by one elsewhere; here they come in any order,
          several between two steps, while spikes are in flight.

Inputs    seeds; the synapses `SYNAPSES`, by their rules and the form of their delays; the changes `rewire!`, `scale_weights!` and those of `first_difference`.

Method    `Account` knows the synapses as a list of pairs with a weight and a delay, and the spikes that were emitted. It calls no function of the package but the
          rounding of a delay to steps. The weights are powers of two, so that all sums are exact and the deliveries can be compared with `==`.
Outputs   tests: the input of every target in every step.
=#
@isdefined(saved_and_loaded) || include("rewired_delays.jl")
using Random, SNNModels.Logging

const N_PRE, N_POST, N_STEPS = 4, 5, 60
const DT_CHOICES = Float32[0.1, 0.125, 0.2, 0.25, 0.3]
whole_steps(delay, dt) = Int(ASM._delay_in_steps(delay, dt))

# ---- what must be delivered -----------------------------------------------------------------------------------------------------------------

const Connected = @NamedTuple{weight::Float32, delay::Float32}

@kwdef mutable struct Account
    pairs::Dict{Tuple{Int,Int},Connected}                       # (target, neuron) => weight and delay
    common_delay::Union{Nothing,Float32}                   # one for all pairs, known also without pairs
    increments::Bool                                       # constant weights: what a spike adds is fixed at its emission, also its target
    emitted::Vector{Tuple{Int,Int}} = []                   # (step, neuron)
    pending::Vector{Tuple{Int,Int,Float32}} = []           # (arrival step, target, increment)
    removed::Vector{Tuple{Int,Float32}} = []               # (last step in which an increment of a removed pair can arrive, delay of this pair)
    dt::Float32 = NaN32
end

# A new time step: if one of the delays that count takes another number of steps, everything in flight is dropped.
function change_dt!(account, step, dt)
    delays = account.common_delay === nothing ? [pair.delay for pair in values(account.pairs)] : [account.common_delay]
    append!(delays, (delay for (last, delay) in account.removed if last >= step))
    if !isnan(account.dt) && any(delay -> whole_steps(delay, account.dt) != whole_steps(delay, dt), delays)
        foreach(empty!, (account.emitted, account.pending, account.removed))
    end
    account.dt = dt
    return nothing
end

function expected_input!(account, step, dt, spikes)
    account.dt == dt || change_dt!(account, step, dt)
    append!(account.emitted, ((step, j) for j in spikes))
    input = zeros(Float32, N_POST)
    for ((i, j), pair) in account.pairs, (emission, neuron) in account.emitted
        neuron == j || continue
        arrival = emission + whole_steps(pair.delay, dt)
        if account.increments
            emission == step && push!(account.pending, (arrival, i, pair.weight))
        elseif arrival == step
            input[i] += pair.weight
        end
    end
    for (arrival, i, increment) in account.pending
        arrival == step && (input[i] += increment)
    end
    return input
end

# ---- the changes, made on the synapse and in the account --------------------------------------------------------------------------------------

random_weight(rng) = 2.0f0^rand(rng, 0:4)

# Some pairs removed, some new ones: with the common delay, or with the mean delay.
function rewire!(c, account, rng, step)
    old = account.pairs
    delays = [old[(Int(c.I[s]), Int(j))].delay for (s, j) in enumerate(ASM._presyn_index(c))]      # in the order in which the package sums them
    mean_delay = isempty(delays) ? 0.0f0 : allequal(delays) ? delays[1] : sum(delays) / length(delays)
    new_delay = something(account.common_delay, mean_delay)

    new = filter(_ -> rand(rng) < 0.6, old)
    for i in 1:N_POST, j in 1:N_PRE
        haskey(old, (i, j)) || rand(rng) > 0.1 || (new[(i, j)] = (; weight = random_weight(rng), delay = new_delay))
    end
    ASM.update_sparse_matrix!(c, matrix_of(new))

    # the last spike that a removed pair can have sent is that of the last step
    if any(((arrival, _, _),) -> arrival >= step, account.pending)
        append!(account.removed, ((step - 1 + whole_steps(pair.delay, account.dt), pair.delay) for (key, pair) in old if !haskey(new, key)))
    end
    account.pairs = new
    return nothing
end

matrix_of(pairs) = SA.sparse([i for (i, _) in keys(pairs)], [j for (_, j) in keys(pairs)], Float32[pair.weight for pair in values(pairs)], N_POST, N_PRE)

function scale_weights!(c, account)
    c.W .*= 2
    map!(pair -> (; weight = 2pair.weight, pair.delay), values(account.pairs))
    return nothing
end

# ---- one sequence ------------------------------------------------------------------------------------------------------------------------------

# Rules that leave the weights and the input as they are, and move their state: amplitudes 0; an efficacy of 1 for every spike (all resources used, back at the next step).
const WIDE = (; Wmin = 0.0, Wmax = 1.0f30)
const PAIR_RULE, VOLTAGE_RULE_OFF = STDPGerstner(; A_pre = 0.0, A_post = 0.0, WIDE...), vSTDPParameter(; A_LTD = 0.0, A_LTP = 0.0, WIDE...)
const FULL_EFFICACY = MarkramSTPParameterEvent(U = 1.0, τD = 1.0f-3, τF = 1.0f-3)

# (name, long-term rule, short-term rule, weights that are expected to change, one common delay)
const SYNAPSES = [
    ("one delay per pair, constant weights", NoLTP(), NoSTP(), false, false), ("one delay per pair, weights that change", NoLTP(), NoSTP(), true, false),
    ("one delay per pair, a rule", PAIR_RULE, NoSTP(), true, false), ("one delay per pair, deferred weights", VOLTAGE_RULE_OFF, NoSTP(), true, false),
    ("one delay per pair, a short-term rule", NoLTP(), FULL_EFFICACY, true, false),
    ("one delay per pair, both kinds of rules", VOLTAGE_RULE_OFF, FULL_EFFICACY, true, false),
    ("one common delay", NoLTP(), NoSTP(), true, true), ("one common delay, a rule", PAIR_RULE, NoSTP(), true, true),
    ("one common delay, both kinds of rules", VOLTAGE_RULE_OFF, FULL_EFFICACY, true, true)]

function synapse_and_account(rng, ltp, stp, weights_change, common)
    pairs = Dict((i, j) => (; weight = random_weight(rng), delay = rand(rng, 0:14) / 10.0f0) for i in 1:N_POST, j in 1:N_PRE if rand(rng) < 0.5)
    get!(pairs, (1, 1), (; weight = 1.0f0, delay = 0.7f0))
    get!(pairs, (2, 1), (; weight = 1.0f0, delay = 0.3f0))
    common_delay = common ? pairs[(1, 1)].delay : nothing
    common && map!(pair -> (; pair.weight, delay = common_delay), values(pairs))

    c = SpikingSynapse(Identity(N = N_PRE), Identity(N = N_POST), :g; conn = matrix_of(pairs), LTPParam = ltp, STPParam = stp,
                       delay_dist = common ? ASM.Dirac(common_delay) : ASM.Uniform(0.5, 1.5))
    common || (c.param.delaytime = [pairs[(Int(c.I[s]), Int(j))].delay for (s, j) in enumerate(ASM._presyn_index(c))])
    weights_change && ASM.expect_weight_changes!(c)
    return c, Account(; pairs, common_delay, increments = !weights_change)
end

function one_step!(c, clock, dt, spikes, plastic)
    c.fireJ .= in.(1:N_PRE, Ref(spikes))
    update_time!(clock, dt)
    fill!(c.g, 0)
    ASM.prepare_spikes!(c)
    plastic && update_traces!(c, c.param, dt, clock)
    ASM.forward!(c, c.param, dt, clock)
    plastic && plasticity!(c, c.param, dt, clock)
    ASM.release_spikes!(c)
    return copy(c.g)
end

# The first step in which the input is not the expected one, with the changes made until then; `nothing` if there is none.
function first_difference(seed, kind...; files)
    rng = MersenneTwister(seed)
    c, account = synapse_and_account(rng, kind...)
    clock, dt, changes = Time(), 0.1f0, String[]
    note(change, step) = push!(changes, "$change before step $step")
    for step in 1:N_STEPS
        while rand(rng) < 0.12                                                              # none, one or several between two steps
            rewire!(c, account, rng, step)
            note("rewiring", step)
        end
        rand(rng) < 0.05 && (ASM.update_sparse_matrix!(c); note("sorting", step))
        rand(rng) < 0.08 && (dt = rand(rng, DT_CHOICES); note("dt = $dt", step))
        !account.increments && rand(rng) < 0.05 && (scale_weights!(c, account); note("weights", step))
        files && rand(rng) < 0.05 && ((c, clock) = saved_and_loaded(c, clock); note("file", step))

        spikes = filter(_ -> rand(rng) < 0.3, 1:N_PRE)
        input, expected = one_step!(c, clock, dt, spikes, rand(rng) < 0.7), expected_input!(account, step, dt, spikes)
        input == expected || return (; seed, step, input, expected, changes)
    end
    return nothing
end

@testset "random changes, $name" for (name, kind...) in SYNAPSES
    @test filter(!isnothing, [first_difference(seed, kind...; files = false) for seed in 1:1500]) == []
    with_logger(NullLogger()) do
        @test filter(!isnothing, [first_difference(seed, kind...; files = true) for seed in 1:12]) == []
    end
end
