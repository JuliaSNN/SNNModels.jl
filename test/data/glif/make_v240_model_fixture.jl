# Writes the fixture `model_v240.jld2` (a small GLIF network saved by `SNNsave`) and `model_v240_continuation.txt` (the spike times and
# the state bits of a continuation run), with SNNModels 2.4.0. `test/utils/glif_io_test.jl` loads the fixture with the current code
# and must reproduce the continuation bit for bit. Usage (in an environment with SNNModels 2.4.0):
#   include("make_v240_model_fixture.jl"); write_v240_fixture(dir)
using SNNModels, Random
@load_units

function glif_fixture_model()
    Random.seed!(21)
    E = GLIF(N = 20, param = GLIFParameter(5), synapse = AlphaCurrentSynapse(τ = [5.5, 8.5, 2.8]), name = "E")
    E.I .= 300pA .* (0.8 .+ 0.4 .* rand(20))
    P = SNNModels.PoissonPopulation(N = 30, param = SNNModels.PoissonParameter(30Hz))
    exc = SpikingSynapse(P, E, :r1; conn = (μ = 60.0, p = 0.3))
    rec = SpikingSynapse(E, E, :r2; conn = (μ = -8.0, p = 0.2))
    model = compose(; E, P, exc, rec, silent = true)
    monitor!(E, [:fire])
    return model
end

# continuation: 50 ms with the global generator seeded, then the spikes and the state as hexadecimal bit patterns
function glif_fixture_continuation(model)
    Random.seed!(22)
    sim!(model, 50ms)
    E = model.pop.E
    bits(x) = join(string.(reinterpret(UInt32, vec(Float32.(x))); base = 16), " ")
    spikes = join(sort(vcat((fill(i, 0) for i in 1:0)..., [t for tt in spiketimes(E) for t in tt])), " ")
    return ["nspikes $(sum(length, spiketimes(E)))", "spiketimes " * join(Float32.(sort(reduce(vcat, spiketimes(E)))), " "),
            "v " * bits(E.v), "θs " * bits(E.θs), "θv " * bits(E.θv), "asc " * bits(E.asc), "syn_curr " * bits(E.syn_curr),
            "I1 " * bits(E.synvars.I)]
end

function write_v240_fixture(dir)
    model = glif_fixture_model()
    Random.seed!(23)
    sim!(model, 100ms)
    SNNsave(model; path = dir, name = "glif_v240", info = (v = 1,), type = :model)
    clear_records!(model)   # the saved file holds no records: the continuation counts the spikes after the save only
    write(joinpath(dir, "model_v240_continuation.txt"), join(glif_fixture_continuation(model), "\n") * "\n")
end
