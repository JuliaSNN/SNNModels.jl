#=
The delays in steps are stored in 2 bytes: the longest delay is 65535 steps.

Purpose   A delay that does not fit must be an error that says so, wherever delays are turned into steps, and never a short delay (the remainder of a division by
          2^16). The error must leave the synapse as it was, so that it goes on with a time step at which the delays fit.
Outputs   tests: the longest delay arrives on time; one step more is refused at the first step, with a new time step, with delays written by hand, after a rewiring, by
          `partition` and when a file is read; the state of the synapse before and after the refusal; the memory of the delays.
=#
@isdefined(service_synapse) || include("pair_services.jl")

const LIMIT = 65535
const DT_EXACT = 0.125f0                                  # a power of two: 65535 and 65536 steps are exact in Float32
in_ms(steps) = steps * DT_EXACT

# delays in ms, of the same six synapses as `service_synapse`; a number is a common delay
function limited_synapse(delays; rules...)
    c = service_synapse(; rules..., delays = delays isa Number ? 5 : [5, 4, 3, 2, 1, 0])
    c.param.delaytime = delays isa Number ? Float32[delays] : Float32.(delays)
    return c
end
with_longest(steps) = in_ms.([steps, 3, 7, 12, 0, 9])

const LIMITED_KINDS = [("no rule", (;)), ("a long-term rule", (; ltp = QUIET_RULE)), ("a short-term rule", (; stp = MarkramSTPParameterEvent()))]

# ---- the longest delay --------------------------------------------------------------------------------------------------------------------

@testset "a delay of 65535 steps, $kind, $name" for (name, rules) in LIMITED_KINDS, (kind, delays) in ("one per pair" => with_longest(LIMIT), "common" => in_ms(LIMIT))
    c = limited_synapse(delays; rules...)
    received, c = deliveries!(c, 1:(LIMIT+3), Dict(2 => [1]); dt = n -> DT_EXACT)
    # neuron 1 has the synapses (1,1), with the longest delay, and (2,1)
    @test sort(collect(keys(received))) == (kind == "common" ? [(2 + LIMIT, 1), (2 + LIMIT, 2)] : [(2 + 3, 2), (2 + LIMIT, 1)])
    @test maximum(c.param.delaysteps) == LIMIT
end

# ---- one step more ------------------------------------------------------------------------------------------------------------------------

# the message names the delay, the time step and the limit
const TOO_LONG = r"8192\.0 ms is 65536 steps of 0\.125 ms.*65535"
state_in_flight(c) = deepcopy(map(f -> getfield(c.param, f), (:delaytime, :delaysteps, :buffer, :dt, :pos, :spike_ring, :efficacy_ring, :drain)))

@testset "first step, $name" for (name, rules) in LIMITED_KINDS
    for delays in (with_longest(LIMIT + 1), in_ms(LIMIT + 1))
        @test_throws TOO_LONG deliveries!(limited_synapse(delays; rules...), 1:1, Dict(); dt = n -> DT_EXACT)
        @test_throws ArgumentError deliveries!(limited_synapse(delays; rules...), 1:1, Dict(); dt = n -> DT_EXACT)
    end
    # not a number and infinite
    @test_throws ArgumentError deliveries!(limited_synapse([1, NaN, 1, 1, 1, 1]; rules...), 1:1, Dict())
    @test_throws ArgumentError deliveries!(limited_synapse([1, Inf, 1, 1, 1, 1]; rules...), 1:1, Dict())
end

# The synapse runs at 0.1 ms with spikes in flight; then a step for which 1.2 ms do not fit, or delays that do not fit, or both a rewiring and such delays.
@testset "with spikes in flight, $what, $name" for (name, rules) in LIMITED_KINDS,
    what in ("a new time step", "delays written by hand", "delays written by hand, then a rewiring")

    clock = Time()
    first_part, c = deliveries!(service_synapse(; rules...), 1:6, EMITTED; clock)
    delays, tiny = copy(c.param.delaytime), 1.0f-5
    dt = what == "a new time step" ? tiny : 0.1f0
    if what != "a new time step"
        c.param.delaytime[1] = 6553.6f0
        empty!(c.param.delaysteps)                         # computed again at the next step
        endswith(what, "rewiring") && ASM.update_sparse_matrix!(c, SA.sparse(Int.(c.I), Int.(ASM._presyn_index(c)), copy(c.W), 4, 3))
    end
    before = state_in_flight(c)
    @test_throws "65535" deliveries!(c, 7:7, Dict(); dt = n -> dt, clock)
    @test isequal(state_in_flight(c), before)

    # the synapse goes on as if nothing had been tried
    copyto!(c.param.delaytime, delays)
    empty!(c.param.delaysteps)
    rest, _ = deliveries!(c, 7:30, EMITTED; clock)
    @test merge(first_part, rest) == first(deliveries!(service_synapse(; rules...), 1:30, EMITTED))
end

@testset "partition" begin
    for (delays, exchange) in ((with_longest(LIMIT + 1) .+ in_ms(3), :block), (with_longest(LIMIT + 1), :in_step), (in_ms(LIMIT + 1), :block))
        pre, post = Identity(N = 3), Identity(N = 4)
        c = SpikingSynapse(pre, post, :g; conn = SA.sparse([1, 2, 3, 1, 4, 2], [1, 1, 2, 2, 3, 3], ones(Float32, 6), 4, 3), delay_dist = ASM.Uniform(1, 2))
        c.param.delaytime = delays isa Number ? [delays] : delays
        before = state_in_flight(c)
        # shortened by the exchange period the delays would fit
        @test_throws "65535" ASM.partition([pre, post], [c], [], 2; dt = DT_EXACT, exchange)
        @test isequal(state_in_flight(c), before)
    end
end

# ---- files --------------------------------------------------------------------------------------------------------------------------------

@testset "steps stored in 4 bytes in a file" begin
    P = ASM.SpikingSynapseDelayParameter
    stored(steps) = (; delaytime = Float32[in_ms(steps), 1], delaysteps = Int32[steps, 8], buffer = zeros(Float32, 0, 1), dt = Float32[DT_EXACT])
    target = ASM._upgrade_target("SNNModels.SpikingSynapseDelayParameter", Any[Vector{Float32}, Vector{Int32}, Matrix{Float32}, Vector{Int}])
    param = ASM.JLD2.rconvert(target, stored(LIMIT))
    @test param isa P && typeof(param) === target && param.delaysteps == [LIMIT, 8] && eltype(param.delaysteps) === UInt16
    @test_throws TOO_LONG ASM.JLD2.rconvert(target, stored(LIMIT + 1))
end

# ---- memory -------------------------------------------------------------------------------------------------------------------------------

@testset "two bytes per synapse" begin
    c = limited_synapse(with_longest(20))
    deliveries!(c, 1:1, Dict(); dt = n -> DT_EXACT)
    @test sizeof(c.param.delaysteps) == 2 * length(c.W)
end
