# Makes model_v261.jld2 / model_v250.jld2: a plastic delayed synapse (STDP) that ran threaded, saved by SNNModels 2.6.1 / 2.5.0, whose `ChunkPtr`
# has the layout without the gate of the step. Run with the version to save: julia -t 2 --project=<environment> make_v261_fixture.jl <output folder> <tag>
using SNNModels, Random
@load_units

Random.seed!(1)
pre = (isdefined(SNNModels, :PoissonPopulation) ? SNNModels.PoissonPopulation : SNNModels.Poisson)(N = 150, param = PoissonParameter(60Hz))
post = IF(N = 200)
syn = SpikingSynapse(pre, post, :ge; conn = (p = 0.1, μ = 2.0), LTPParam = STDPGerstner(A_pre = 5e-3, A_post = -5e-3),
                     delay_dist = SNNModels.Dirac(0.8ms))
model = compose(pre = pre, post = post, syn = syn, silent = true)

# threaded run, so that the saved `ChunkPtr` holds a table
SNNModels.set_neurons_per_thread!(128)
SNNModels.SYN_MIN_OPS[] = 0
train!(model, 20ms)
println(save_model(model = model, path = ARGS[1], name = "chunkptr", info = (v = ARGS[2],)))
