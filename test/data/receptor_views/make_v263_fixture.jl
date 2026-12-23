# Makes model_v263.jld2: a population with a `BalancedStimulus` and a `RateSpikeSynapse` onto plain-vector targets, saved by SNNModels 2.6.3,
# before both types carried the type parameters of their target variable. The test `syn/receptor_views.jl` loads it with the current version.
# Run with the version to save: julia --project=<environment> make_v263_fixture.jl <output folder> <tag>
using SNNModels, Random
@load_units

Random.seed!(1)
E = IF(N = 20, name = "E")
R = SigmoidRate(N = 3, name = "R")
R.I .= 6.0
noise = BalancedStimulus(E, :ge, :gi; param = BalancedParameter(r0 = 1kHz, w = 0.5), name = "noise")
drive = RateSpikeSynapse(R, E, :ge; conn = fill(2.0, 20, 3), name = "drive")
model = compose(; E, R, noise, drive, silent = true)

train!(model, 20ms)
println(save_model(model = model, path = ARGS[1], name = "balanced_ratespike", info = (v = ARGS[2],)))
