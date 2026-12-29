#=
The bits of a neuron and of its synapses under `vSTDPDenseParameter` do not depend on the size of the population.

Inputs    random weights, potentials and presynaptic spikes.
Outputs   tests: the rule on the whole network equals the rule on slices whose bounds are not multiples of the vector width.
=#
@isdefined(test_exact) || include("helpers.jl")

# Drive the rule directly with random potentials and presynaptic spikes: no population update takes part in the comparison.
function rule_run(weights, potentials, spikes, rows, rule)
    pre, post = Identity(N = size(weights, 2)), IF(N = length(rows))
    c = SpikingSynapse(pre, post, :ge; conn = weights[rows, :], LTPParam = rule)
    T = Time()
    for step in axes(potentials, 2)
        PSM.update_time!(T, PDT)
        post.v .= potentials[rows, step]
        pre.fire .= spikes[:, step]
        PSM.plasticity!(c, c.param, PDT, T)
    end
    return (u = c.LTPVars.u, v = c.LTPVars.v, W = Matrix(PSM.matrix(c)))
end

@testset "vSTDPDense on slices, delay_uv = $delay_uv" for delay_uv in (0.0f0, 0.7f0)
    rng = MersenneTwister(3)
    N, Npre, nsteps = 103, 40, 300
    weights = PSM.sparse(5.0f0 .* rand(rng, Float32, N, Npre) .* (rand(rng, N, Npre) .< 0.6))
    potentials = -75.0f0 .+ 40.0f0 .* rand(rng, Float32, N, nsteps)
    spikes = rand(rng, Npre, nsteps) .< 0.05
    rule = vSTDPDenseParameter(; delay_uv)

    whole = rule_run(weights, potentials, spikes, 1:N, rule)
    @test whole.W != weights
    for nparts in (2, 3, 5, 8, 13, 50)
        slices = PSM._slices(N, nparts, 1)
        parts = [rule_run(weights, potentials, spikes, r, rule) for r in slices]
        for field in (:u, :v, :W)
            differing = count(getfield(whole, field) .!= reduce(vcat, [getfield(p, field) for p in parts]))
            @test (field, nparts, differing) == (field, nparts, 0)
        end
    end
end
