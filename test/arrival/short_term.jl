#=
Short-term plasticity with one transmission delay common to all synapses: every spike carries its own efficacy.

Outputs   tests: the efficacies delivered at the arrivals are those of the undelayed synapse, in the same order, also when several spikes are in flight.
=#
@isdefined(reference_run) || include("reference.jl")

const EMISSIONS = [5, 6, 7, 9, 15, 16, 60, 90, 91, 140]          # intervals from 1 step, much shorter than the delays

# efficacy delivered by each spike of the presynaptic neuron 1, in the order of arrival, and the steps of the arrivals
function delivered_efficacies(stp, FT, delay)
    c = make_synapse(FT, ones(NPOST, NPRE), delay, 0.1; stp)
    pre = falses(NPRE, 240)
    pre[1, EMISSIONS] .= true
    g = drive!(c, Protocol(pre, falses(NPOST, 240), fill(-70.0, NPOST, 240), 0.1))
    arrivals = findall(!iszero, g[1, :])
    return g[1, arrivals], arrivals
end

@testset "efficacy of each spike, delay of $delay steps: $name, $FT" for (name, stp) in SHORT_TERM_RULES, FT in (Float32, Float64), delay in (1, 8, 50)
    undelayed, _ = delivered_efficacies(stp, FT, nothing)
    delayed, arrivals = delivered_efficacies(stp, FT, delay)

    @test arrivals == EMISSIONS .+ delay
    # The interval between two spikes is a difference of clock times. At other times the last bits of a Float64 interval differ; Float32 rounds them away.
    @test FT === Float32 ? delayed == undelayed : isapprox(delayed, undelayed; rtol = 1e-12)
    @test allunique(undelayed)                                    # an efficacy given to another spike would show
end

# ---- one delay per pair ------------------------------------------------------------------------------------------------------------------

@testset "efficacy of each spike, one delay per pair: $name, $FT" for (name, stp) in SHORT_TERM_RULES, FT in (Float32, Float64)
    undelayed, _ = delivered_efficacies(stp, FT, nothing)
    delays = [(50, 0, 1, 23, 7)[i] for i in 1:NPOST, j in 1:NPRE]
    c = make_synapse(FT, ones(NPOST, NPRE), delays, 0.1; stp)
    pre = falses(NPRE, 240)
    pre[1, EMISSIONS] .= true
    g = drive!(c, Protocol(pre, falses(NPOST, 240), fill(-70.0, NPOST, 240), 0.1))

    for i in 1:NPOST
        arrivals = findall(!iszero, g[i, :])
        @test arrivals == EMISSIONS .+ delays[i, 1]
        @test FT === Float32 ? g[i, arrivals] == undelayed : isapprox(g[i, arrivals], undelayed; rtol = 1e-12)
    end
end

# The mode at the emission decides whether a spike has an efficacy of its own. One that is emitted while the rule does not run is delivered with the efficacy that
# the synapse has at the arrival, that of the last spike that arrived before.
@testset "a spike emitted during sim!, one delay per pair" begin
    stp = SHORT_TERM_RULES[1][2]
    delays = [(30, 5)[mod1(i, 2)] for i in 1:NPOST, j in 1:NPRE]
    c = make_synapse(Float32, ones(NPOST, NPRE), delays, 0.1; stp)
    pre = falses(NPRE, 100)
    pre[1, [10, 25, 40]] .= true
    g = drive!(c, Protocol(pre, falses(NPOST, 100), fill(-70.0, NPOST, 100), 0.1); plastic = n -> !(20 <= n <= 35))   # the second spike: sim!

    for i in 1:NPOST
        first_spike, second, third = g[i, [10, 25, 40].+delays[i, 1]]
        @test first_spike ≈ 0.3 * (2 - 0.3)
        @test second == first_spike && third != first_spike
    end
end
