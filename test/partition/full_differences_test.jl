#=
`full_differences` sees every kind of state.

Inputs    a network with every kind of state that a run changes, run twice in the same way.
Outputs   tests: no difference between the two; one after each change of a single entry, with the name of what was changed.
=#
@isdefined(test_exact) || include("helpers.jl")

function network_with_every_state()
    Random.seed!(1)
    E, I = GLIF(; N = 60, name = "E", param = GLIFParameter(3), synapse = alpha_synapse()), IF(; N = 40, name = "I")
    X, R = PoissonPopulation(; N = 30, name = "X", param = PoissonParameter(30Hz)), SigmoidRate(; N = 20, name = "R")
    different = PSM.Uniform(0.5f0, 1.5f0)
    EE = SpikingSynapse(E, E; i = rand(1:60, 300), j = rand(1:60, 300), w = fill(5.0f0, 300), receptor = rand(1:2, 300), delaytime = rand(1:9, 300) .* 0.1f0, name = "EE")
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.3, μ = 1.0), delay_dist = different, name = "EI")
    II = SpikingSynapse(I, I, :gi; conn = (p = 0.3, μ = 1.0), LTPParam = STDPGerstner(), STPParam = MarkramSTPParameterEvent(), delay_dist = different, name = "II")
    XI = SpikingSynapse(X, I, :ge; conn = (p = 0.3, μ = 1.0), LTPParam = vSTDPParameter(A_LTP = 1.0f-2, θ_LTP = -60.0f0), name = "XI")
    RR = RateSynapse(R, R; μ = 1.0, p = 0.3, name = "RR")
    norm = SynapseNormalization([II]; param = MultiplicativeNorm(τ = 2ms))
    turnover = MetaPlasticity(ActivityDependentTurnover(τ = 5.0f0, τpre = 10.0f0, τpost = 10.0f0), XI)
    rate(t, v) = (v[:x] += 0.01; v[:x])
    S = [BalancedStimulus(I, :ge, :gi; param = BalancedParameter(r0 = 2kHz, β = 50.0)),
         Stimulus(PoissonLayer(40Hz; N = 50), E, :r1; conn = (p = 0.3, μ = 300.0)),
         Stimulus(SpikeTimeParameter(collect(1.0:60.0), rand(1:5, 60)), I, :ge; conn = (p = 0.3, μ = 1.0), N = 5),
         Stimulus(PoissonVariable(; rate, variables = Dict{Symbol,Any}(:x => 0.5)), I, :ge)]
    monitor!(II, [:W]; SAMPLE_SIZE...)
    monitor!(S[1], [:ge]; SAMPLE_SIZE...)
    monitor!(I, [:v, :fire]; SAMPLE_SIZE...)
    monitor!(I, [:tabs]; SAMPLE_SIZE...)
    net = network([E, I, X, R], [EE, EI, II, XI, RR, norm, turnover], S)
    Random.seed!(2)
    return run_serial!(net; chunks = [20.0f0], plastic = true)
end

# Change the first entry that is not zero.
bump!(x) = (x[something(findfirst(!iszero, x), 1)] += one(eltype(x)); nothing)

# what changes => (part of the name that must be reported, the change)
const CHANGES = [
    "potential of a population" => ("I (P2).v", n -> bump!(n.P[2].v)),
    "matrix of receptor currents" => ("E (P1)", n -> bump!(n.P[1].synvars.x)),
    "spikes of the last step" => ("E (P1).fire", n -> (n.P[1].fire[1] = !n.P[1].fire[1])),
    "spike list of a random population" => ("X (P3)", n -> (list = n.P[3].spikes; list.fed ? (list.idx[1] += 1; list.n = max(list.n, 1)) : (list.fed = true; list.n = 1; list.idx[1] = 1))),
    "rate of a rate population" => ("R (P4).x", n -> bump!(n.P[4].x)),
    "weights" => ("II (C3).W", n -> bump!(n.C[3].W)),
    "deferred updates of the weights" => ("XI (C4).LTPVars.snap", n -> bump!(n.C[4].LTPVars.snap)),
    "targets of the synapses" => ("II (C3).I", n -> bump!(n.C[3].I)),
    "efficacies" => ("II (C3).ρ", n -> bump!(n.C[3].ρ)),
    "traces of a rule" => ("LTPVars.tpre", n -> bump!(n.C[3].LTPVars.tpre)),
    "short-term state" => ("STPVars.u", n -> bump!(n.C[3].STPVars.u)),
    "times of the last spikes" => ("STPVars.last_spike", n -> bump!(n.C[3].STPVars.last_spike)),
    "increments in flight" => ("EI (C2).param in flight.increments", n -> bump!(n.C[2].param.buffer)),
    "spike lists in flight" => ("II (C3).param in flight.spike_lists", n -> foreach(list -> push!(list, 1), n.C[3].param.spike_ring)),
    "delays" => ("II (C3).param in flight.delaytime", n -> bump!(n.C[3].param.delaytime)),
    "queues of a multi-receptor synapse" => ("EE (C1).param in flight.queues", n -> push!(n.C[1].param.pending[1][2], Int32(1))),
    "slot of the queues" => ("EE (C1).param in flight.queues", n -> (n.C[1].param.pos += 1)),
    "weights of rates" => ("RR (C5).W", n -> bump!(n.C[5].W)),
    "state of a normalisation" => ("W0", n -> bump!(n.C[6].W0)),
    "traces of a turnover rule" => ("(C7).pre", n -> bump!(n.C[7].pre)),
    "rates of a BalancedStimulus" => ("(S1).r", n -> bump!(n.S[1].r)),
    "spikes of a layer" => ("(S2).fire", n -> (n.S[2].fire[1] = !n.S[2].fire[1])),
    "weights of a layer" => ("(S2).W", n -> bump!(n.S[2].W)),
    "position in a spike list" => ("(S3).next_index", n -> (n.S[3].next_index[1] += 1)),
    "variables of a rate function" => ("variables[x]", n -> (n.S[4].param.variables[:x] += 1)),
    "switch of a stimulus" => ("(S4).param.active", n -> (n.S[4].param.active[1] = false)),
    "parameter of a stimulus" => ("(S2).param.rate", n -> (n.S[2].param.rate *= 2)),
    "parameter of a population" => ("E (P1).param.asc_k", n -> bump!(n.P[1].param.asc_k)),
    "samples of a population" => ("I (P2) record v", n -> (n.P[2].records[:v][1] += 1)),
    "samples that are not columns" => ("I (P2) record tabs", n -> (n.P[2].records[:tabs][1][1] += 1)),
    "recorded spikes" => ("I (P2) record fire", n -> (n.P[2].records[:fire][:times_buf][1] += 1)),
    "samples of a connection" => ("II (C3) record W", n -> (n.C[3].records[:W][1] += 1)),
    "start of the record of a connection" => ("II (C3) record W start_time", n -> (n.C[3].records[:start_time][:W] -= 20)),
    "end of the record of a stimulus" => ("record ge end_time", n -> (n.S[1].records[:end_time][:ge] += 1)),
    "samples of a stimulus" => ("record ge", n -> (n.S[1].records[:ge][1] += 1)),
]

@testset "equal networks" begin
    @test full_differences(network_with_every_state(), network_with_every_state()) == String[]
end

@testset "a change is seen: $what" for (what, (name, change!)) in CHANGES
    A = network_with_every_state()
    B = deepcopy(A)
    change!(B)
    found = full_differences(A, B)
    @test any(contains(name), found)
end
