#=
Files of the versions with a Float32 clock
==========================================

Purpose: makes `data_v250.jld2` and `data_v261.jld2`, models saved with their records by SNNModels 2.5.0 and 2.6.1, in which the clock,
the last spike times of the short-term plasticity and of the STDP rule, the records and the perturbation stores hold Float32 times.
`test/clock/old_files.jl` loads and continues them.

Inputs: run with the environment of the version to save,

    julia --project=<environment> make_clock_fixture.jl <output folder> <tag>

Outputs: `<output folder>/data_<tag>.jld2`, and `data_<tag>.txt` with values read by the version that wrote the file (time, step counter,
spike count of each neuron, one line each).
=#
using SNNModels, Random
@load_units

# time step at which the Float32 clock drifts
const FIXTURE_DT = 0.1f0

function clock_fixture_model()
    Random.seed!(1)
    poisson = isdefined(SNNModels, :PoissonPopulation) ? SNNModels.PoissonPopulation : SNNModels.Poisson   # renamed in 2.6.0
    pre = poisson(N = 30, param = PoissonParameter(40Hz), name = "pre")
    post = IF(N = 20, name = "post")
    # event-driven short-term plasticity (last_spike) and pair STDP (last_pre, last_post)
    syn = SpikingSynapse(pre, post, :ge; conn = (p = 0.5, μ = 12.0), LTPParam = STDPGerstner(), STPParam = MarkramSTPParameter())
    # one spike every 10.3 ms for 600 ms: those after 300 ms are pending in the file
    times = [10.3k for k in 1:58]
    stim = SpikeTimeStimulusIdentity(post, :ge; param = SpikeTimeParameter(times, [mod1(k, 20) for k in 1:58]), name = "times")
    return compose(; pre, post, syn, stim, silent = true)
end

function make_clock_fixture(folder, tag)
    model = clock_fixture_model()
    monitor!(model.pop.post, [:fire, :v]; sr = 1kHz, monitor_time = 300ms)   # sizes the buffers: small files
    monitor!(model.stim.stim, [:fire])
    train!(model, 200ms; dt = FIXTURE_DT)
    perturbation_test(model, 20ms; trigger! = m -> (m.pop.post.I .+= 200pA), add_records = "kick", dt = FIXTURE_DT)
    train!(model, 100ms; dt = FIXTURE_DT)

    mktempdir() do dir
        info = (v = tag,)
        SNNsave(model; path = dir, name = "clock", info)
        cp(joinpath(SNNModels.SNNfolder(dir, "clock", info), SNNModels.SNNfile(:data, 0)), joinpath(folder, "data_$tag.jld2"); force = true)
    end
    open(joinpath(folder, "data_$tag.txt"), "w") do io
        println(io, "time ", model.time.t[1])
        println(io, "step ", model.time.tt[1])
        println(io, "spikes ", join(length.(spiketimes(model.pop.post)), " "))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    make_clock_fixture(ARGS...)
end
