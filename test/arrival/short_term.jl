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
