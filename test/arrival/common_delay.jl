#=
One transmission delay common to all synapses: the plasticity rules see the presynaptic spikes at their arrival.

Inputs    the protocol and the slow reference of `reference.jl`; every long-term and short-term rule.
Outputs   tests: against the reference; bit equality with the undelayed rule and the shifted presynaptic train; threads; modes of the run.
=#
@isdefined(reference_run) || include("reference.jl")

# Largest errors allowed against the reference, five to ten times the largest ones found. The equations are the same; the rounding is not: the package keeps
# lazily decayed traces (stored value times a factor common to all neurons) and, in Float32, traces and weights with 24 bits, summed over hundreds of spikes. The
# reference multiplies Float64 numbers in every step. Units: `W` in the range of the weights, `g` in the largest input.
const REFERENCE_TOLERANCE = Dict(Float64 => (W = 1e-13, ρ = 1e-13, g = 1e-13), Float32 => (W = 1e-4, ρ = 1e-6, g = 1e-4))

delays_in_steps(dt) = (0, 1, round(Int, 5 / dt))                # 0, one step, 5 ms

# all long-term rules alone, all short-term rules alone, and one pair of both
const RULE_PAIRS = [
    [(name, ltp, no_short_term_rule) for (name, ltp) in LONG_TERM_RULES];
    [(name, no_rule, stp) for (name, stp) in SHORT_TERM_RULES];
    [("$long with $short", ltp, stp) for ((long, ltp), (short, stp)) in zip(LONG_TERM_RULES[[1, 11]], SHORT_TERM_RULES[1:2])]
]

@testset "against the reference: $name, $FT, dt $dt, delay $d steps" for (name, ltp, stp) in RULE_PAIRS, FT in (Float32, Float64), dt in (0.1, 0.125),
    d in delays_in_steps(dt)

    p, W0 = test_protocol(dt; delay = d), initial_weights()
    c = make_synapse(FT, W0, d, dt; ltp, stp)
    g = drive!(c, p)
    reference = run_reference(c, p, W0, d)

    errors = largest_errors(c, g, reference)
    @test errors.W <= REFERENCE_TOLERANCE[FT].W
    @test errors.ρ <= REFERENCE_TOLERANCE[FT].ρ
    @test errors.g <= REFERENCE_TOLERANCE[FT].g

    # the protocol moves the weights, so that a rule that does nothing cannot pass
    ltp === no_rule || @test maximum(abs.(reference.W .- W0)) > 0.05 * (WMAX - WMIN)
end

# ---- bit equality with the shifted train ---------------------------------------------------------------------------------------------

# all vectors of the state of a rule; `Wcur` is a scratch vector, not initialised
rule_state(vars) = [getfield(vars, f) for f in fieldnames(typeof(vars)) if getfield(vars, f) isa AbstractVector && f !== :Wcur]
synapse_state(c) = (c.W, c.ρ, rule_state(c.LTPVars), rule_state(c.STPVars))

@testset "undelayed rule with the shifted train, bit for bit: $name, $FT, dt $dt" for (name, ltp, stp) in RULE_PAIRS, FT in (Float32, Float64), dt in (0.1, 0.125)
    d, W0 = round(Int, 5 / dt), initial_weights()
    p = test_protocol(dt; delay = d)
    delayed, zero_delay, undelayed = (make_synapse(FT, W0, delay, dt; ltp, stp) for delay in (d, 0, nothing))

    g = drive!(delayed, p)
    @test g == drive!(zero_delay, shifted(p, d))
    @test isequal(synapse_state(delayed), synapse_state(zero_delay))
    @test g == drive!(undelayed, shifted(p, d))
    @test isequal(synapse_state(delayed), synapse_state(undelayed))
end

@testset "threads: $name" for (name, ltp, stp) in RULE_PAIRS
    dt, W0 = 0.1, initial_weights()
    p = test_protocol(dt; delay = 50)
    serial = make_synapse(Float32, W0, 50, dt; ltp, stp)
    g = drive!(serial, p)

    threaded = make_synapse(Float32, W0, 50, dt; ltp, stp)
    minimum_operations = ASM.SYN_MIN_OPS[]
    ASM.SYN_MIN_OPS[] = 0                                       # thread every step, however small
    set_neurons_per_thread!(2)
    try
        @test drive!(threaded, p) == g
    finally
        set_neurons_per_thread!(0)
        ASM.SYN_MIN_OPS[] = minimum_operations
    end
    @test isequal(synapse_state(threaded), synapse_state(serial))
end

# ---- one arrival per spike, in every mode ----------------------------------------------------------------------------------------------

# steps in which a single spike of all presynaptic neurons, emitted in step 3, reaches the target
function arrival_steps(c, plastic)
    pre = falses(NPRE, 30)
    pre[:, 3] .= true
    g = drive!(c, Protocol(pre, falses(NPOST, 30), fill(-70.0, NPOST, 30), 0.1); plastic)
    return findall(n -> any(!iszero, view(g, :, n)), 1:30)
end

@testset "a spike arrives once, $d steps after its emission: $mode" for d in (0, 1, 8),
    (mode, plastic) in ("train!" => n -> true, "sim!" => n -> false, "sim! then train! in flight" => n -> n > 5, "train! then sim! in flight" => n -> n <= 5)

    for (ltp, stp) in ((LONG_TERM_RULES[1][2], no_short_term_rule), (no_rule, SHORT_TERM_RULES[1][2]), (LONG_TERM_RULES[1][2], SHORT_TERM_RULES[1][2]))
        c = make_synapse(Float32, initial_weights(), d, 0.1; ltp, stp)
        @test arrival_steps(c, plastic) == [3 + d]
    end
end

# The mode in which the spike arrives decides: a run that switches equals the undelayed one with the shifted train and the same switch.
@testset "switch between sim! and train! with spikes in flight: $name" for (name, ltp, stp) in RULE_PAIRS
    dt, d, W0 = 0.1, 50, initial_weights()
    p, plastic = test_protocol(dt; delay = d), n -> isodd(n ÷ 70)
    delayed, zero_delay = make_synapse(Float32, W0, d, dt; ltp, stp), make_synapse(Float32, W0, 0, dt; ltp, stp)
    @test drive!(delayed, p; plastic) == drive!(zero_delay, shifted(p, d); plastic)
    @test isequal(synapse_state(delayed), synapse_state(zero_delay))
end

@testset "the weight at arrival is delivered" begin
    dt, d = 0.1, 20
    c = make_synapse(Float64, fill(2.0, NPOST, NPRE), d, dt; ltp = LONG_TERM_RULES[1][2])
    pre = falses(NPRE, 40)
    pre[1, 5] = true
    p, clock = Protocol(pre, falses(NPOST, 40), fill(-70.0, NPOST, 40), dt), Time()
    drive!(c, p; steps = 1:15, clock)                           # the spike is in flight
    c.W .= 3
    g = drive!(c, p; steps = 16:40, clock)
    @test g[:, 25-15] == fill(3.0, NPOST) && count(!iszero, g) == NPOST
end
