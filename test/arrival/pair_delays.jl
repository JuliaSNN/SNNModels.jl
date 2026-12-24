#=
One transmission delay per pair: every synapse sees the presynaptic spikes at its own arrival steps.

Inputs    the protocol and the slow reference of `reference.jl`; every long-term and short-term rule.
Outputs   tests: against the reference; bit equality of every synapse with the same synapse when all pairs have its delay; threads; modes of the run;
          the weight that is delivered; the traces, one per synapse.
=#
@isdefined(RULE_PAIRS) || include("common_delay.jl")

const LONGEST_DELAY = 50

# Delays in steps: 0 next to the longest one among the synapses of every presynaptic neuron and of every target. The first pair has the longest delay, that of the
# arrivals around which `test_protocol` puts the postsynaptic spikes.
function mixed_delays(npost = NPOST)
    choices = (LONGEST_DELAY, 0, 1, 23, 7)
    return [choices[mod1(i + 2(j - 1), 5)] for i in 1:npost, j in 1:NPRE]
end

const PAIR_RULES = [
    [(name, ltp, no_short_term_rule) for (name, ltp) in LONG_TERM_RULES];
    [(name, no_rule, stp) for (name, stp) in SHORT_TERM_RULES];
    [("$long with $short", ltp, stp) for (long, ltp) in LONG_TERM_RULES[[1, 11]] for (short, stp) in SHORT_TERM_RULES]
]

# with a delay of the potential that drives its filters (not in the reference)
delayed_potential_rule(FT) = vSTDPDenseParameter(; FT, VOLTAGE_RULE..., delay_uv = 0.7)
delayed_potential_event_rule(FT) = vSTDPParameter(; FT, VOLTAGE_RULE..., delay_uv = 0.7)

# ---- against the reference -----------------------------------------------------------------------------------------------------------

@testset "against the reference: $name, $FT, dt $dt" for (name, ltp, stp) in PAIR_RULES, FT in (Float32, Float64), dt in (0.1, 0.125)
    p, W0, delays = test_protocol(dt; delay = LONGEST_DELAY), initial_weights(), mixed_delays()
    c = make_synapse(FT, W0, delays, dt; ltp, stp)
    g = drive!(c, p)

    errors = largest_errors(c, g, run_reference(c, p, W0, delays))
    @test errors.W <= REFERENCE_TOLERANCE[FT].W
    @test errors.ρ <= REFERENCE_TOLERANCE[FT].ρ
    @test errors.g <= REFERENCE_TOLERANCE[FT].g
end

# ---- bit equality, synapse by synapse ------------------------------------------------------------------------------------------------

# Weights and efficacies of each pair in a synapse in which all pairs have its delay. The postsynaptic spikes are given, so a synapse does not depend on the others.
function values_of_common_delays(FT, p, W0, delays, dt; ltp, stp, plastic)
    W, ρ = similar(W0, FT), similar(W0, FT)
    for d in unique(delays)
        c = make_synapse(FT, W0, d, dt; ltp, stp)
        drive!(c, p; plastic)
        W[delays.==d], ρ[delays.==d] = final_weights(c)[delays.==d], final_efficacies(c)[delays.==d]
    end
    return W, ρ
end

# These two rules visit all neurons in every step without delay, in loops that let the compiler reorder the operations. With one delay per pair their traces
# are stored as those of the other rules: the last bits differ.
const OTHER_ROUNDING = (iSTDPPotential, vSTDPDenseParameter)

@testset "each synapse as with its delay for all pairs: $name, $mode" for (name, ltp, stp) in
    [PAIR_RULES; ("vSTDPDenseParameter, delay_uv", delayed_potential_rule, no_short_term_rule);
     ("vSTDPParameter, delay_uv", delayed_potential_event_rule, no_short_term_rule)],
    (mode, plastic) in ("train!" => n -> true, "sim! and train! in turn" => n -> isodd(n ÷ 70))

    # The long-term rules follow the mode at the arrival. The short-term state follows that at the emission, another definition than with a common delay.
    stp === no_short_term_rule || mode == "train!" || continue
    dt, W0, delays = 0.1, initial_weights(), mixed_delays()
    p = test_protocol(dt; delay = LONGEST_DELAY)
    c = make_synapse(Float32, W0, delays, dt; ltp, stp)
    drive!(c, p; plastic)
    W, ρ = values_of_common_delays(Float32, p, W0, delays, dt; ltp, stp, plastic)

    if c.LTPParam isa Union{OTHER_ROUNDING...}
        @test final_weights(c) ≈ W rtol = 1e-4
    else
        @test final_weights(c) == W
    end
    @test final_efficacies(c) == ρ
end

# Equal delays, one per pair: the queues must give the sums of the spike list, in which the presynaptic neurons follow in ascending order.
@testset "the input is summed in the order of the presynaptic neurons" begin
    dt, W0, d = 0.1, initial_weights(), 23
    p = test_protocol(dt; delay = d)
    for (ltp, stp) in ((LONG_TERM_RULES[1][2], no_short_term_rule), (LONG_TERM_RULES[1][2], SHORT_TERM_RULES[1][2]))
        pairs, common = (make_synapse(Float32, W0, delays, dt; ltp, stp) for delays in (fill(d, NPOST, NPRE), d))
        g = drive!(pairs, p)
        @test maximum(sum(p.pre; dims = 1)) > 2                    # several spikes arrive in one step
        @test g == drive!(common, p)
    end
end

@testset "threads: $name" for (name, ltp, stp) in PAIR_RULES
    dt, W0, delays = 0.1, initial_weights(npost = NPOST_THREADED), mixed_delays(NPOST_THREADED)
    p = test_protocol(dt; delay = LONGEST_DELAY, npost = NPOST_THREADED)
    serial, threaded = (make_synapse(Float32, W0, delays, dt; ltp, stp) for _ in 1:2)

    g = drive!(serial, p)
    @test with_threaded_kernels(() -> drive!(threaded, p)) == g
    @test isequal(synapse_state(threaded), synapse_state(serial))
    Threads.nthreads() == 1 || @test threaded.chunkptr.builds > 0
end

@testset "the number of chunks changes with spikes in flight" begin
    dt, W0, delays = 0.1, initial_weights(npost = NPOST_THREADED), mixed_delays(NPOST_THREADED)
    p = test_protocol(dt; delay = LONGEST_DELAY, npost = NPOST_THREADED)
    ltp, stp = LONG_TERM_RULES[1][2], SHORT_TERM_RULES[1][2]
    whole, pieces = (make_synapse(Float32, W0, delays, dt; ltp, stp) for _ in 1:2)

    g, clock = drive!(whole, p), Time()
    first_part = drive!(pieces, p; steps = 1:125, clock)
    second_part = with_threaded_kernels(() -> drive!(pieces, p; steps = 126:310, clock))
    third_part = drive!(pieces, p; steps = 311:nsteps(p), clock)
    @test hcat(first_part, second_part, third_part) == g
    @test isequal(synapse_state(pieces), synapse_state(whole))
end

# ---- arrivals and deliveries ---------------------------------------------------------------------------------------------------------

# input of the target 1 in 80 steps in which the presynaptic neuron `j` alone fires in step 3
function response(c, j; plastic = n -> true)
    pre = falses(NPRE, 80)
    pre[j, 3] = true
    return drive!(c, Protocol(pre, falses(NPOST, 80), fill(-70.0, NPOST, 80), 0.1); plastic)
end

@testset "a spike arrives once at each synapse, after its delay: $mode" for (mode, plastic) in
    ("train!" => n -> true, "sim!" => n -> false, "sim! then train! in flight" => n -> n > 5, "train! then sim! in flight" => n -> n <= 5)

    delays = mixed_delays()
    for (ltp, stp) in ((LONG_TERM_RULES[1][2], no_short_term_rule), (no_rule, SHORT_TERM_RULES[1][2]), (LONG_TERM_RULES[1][2], SHORT_TERM_RULES[1][2]))
        c = make_synapse(Float32, initial_weights(), delays, 0.1; ltp, stp)
        g = response(c, 2; plastic)
        @test [findall(!iszero, g[i, :]) for i in 1:NPOST] == [[3 + delays[i, 2]] for i in 1:NPOST]
    end
end

@testset "the weight at arrival is delivered: $name" for (name, ltp) in ("rule" => LONG_TERM_RULES[1][2], "no rule, weights that change" => no_rule)
    delays = fill(20, NPOST, NPRE)
    delays[2, 1] = 4
    c = make_synapse(Float64, fill(2.0, NPOST, NPRE), delays, 0.1; ltp)
    ltp === no_rule && (c.param.weights_change = true)
    pre = falses(NPRE, 40)
    pre[1, 5] = true
    p, clock = Protocol(pre, falses(NPOST, 40), fill(-70.0, NPOST, 40), 0.1), Time()
    before = drive!(c, p; steps = 1:15, clock)
    c.W .= 3
    after = drive!(c, p; steps = 16:40, clock)
    @test before[2, 9] == 2 && count(!iszero, before) == 1
    @test after[:, 25-15] == [3, 0, 3, 3, 3] && count(!iszero, after) == NPOST - 1
end

# a weight that a normalisation changes while the spike is in flight
@testset "normalisation of a synapse without rule: the weight at arrival" begin
    pre, post = Identity(N = 2), Identity(N = 2)
    c = SpikingSynapse(pre, post, :g; conn = Float32[1 3; 2 2], delay_dist = ASM.Uniform(0.5, 1.5))
    c.param.delaytime = Float32[2.0, 0.5, 1.0, 1.5]               # steps of 0.1 ms: 20, 5, 10, 15
    norm = SynapseNormalization([c]; param = MultiplicativeNorm(τ = 1.0f0))
    c.W .*= 2                                                      # restored to the first sums at the step 10
    clock, delivered = Time(), Dict{Tuple{Int,Int},Float32}()
    for n in 1:30
        pre.fire .= n == 1
        update_time!(clock, 0.1f0)
        fill!(c.g, 0)
        ASM.forward!(c, c.param, 0.1f0, clock)
        plasticity!(norm, norm.param, 0.1f0, clock)
        foreach(i -> c.g[i] == 0 || (delivered[(n, i)] = c.g[i]), 1:2)
    end
    @test delivered == Dict((6, 2) => 4, (11, 1) => 3, (16, 2) => 2, (21, 1) => 1)
end

# ---- traces, one per synapse -----------------------------------------------------------------------------------------------------------

@testset "the trace of a synapse starts at the arrival" begin
    delays = mixed_delays()
    c = make_synapse(Float64, initial_weights(), delays, 0.1; ltp = LONG_TERM_RULES[1][2])
    response(c, 2)                                                 # 80 steps, one spike in step 3
    trace = as_matrix(plasticity_value(c, :LTPVars, :tpre, 8.0))
    @test all(iszero, trace[:, setdiff(1:NPRE, 2)])
    @test trace[:, 2] ≈ exp.(-0.1 / 17 .* (78 .- delays[:, 2]))    # steps from the arrival to the end, the last decay included
end

@testset "a second trace is stored only if the rule uses it" begin
    delays = mixed_delays()
    lengths(rule, names) = (c = make_synapse(Float32, initial_weights(), delays, 0.1; ltp = FT -> rule); drive!(c, test_protocol(0.1));
                            map(name -> length(getfield(c.LTPVars, name)), names))
    n = NPOST * NPRE
    @test lengths(STDPTriplet(A3_minus = 0.0), (:r1, :r2)) == (n, 0)
    @test lengths(STDPTriplet(A3_minus = 0.1), (:r1, :r2)) == (n, n)
    @test lengths(STDPAntiSymmetric(), (:tr_x, :tr_y)) == (n, 0)
    @test lengths(STDPSymmetric(), (:tr_x, :tr_y)) == (n, n)
end
