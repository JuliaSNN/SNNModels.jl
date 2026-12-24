#=
Files with spikes in flight written before the rules read the spikes at their arrival
======================================================================================

Purpose: makes `delays_v263.jld2`, a model with one transmission delay common to all pairs, saved while spikes are in flight. Its plastic synapses hold them
as increments in a ring buffer (weight times efficacy at the emission), its synapse without rule as spike lists. `test/arrival/old_files.jl` continues it.

Inputs: run with the environment of the version to save (SNNModels 2.6.3),

    julia -t 1 --project=<environment> make_v263_fixture.jl <output folder>

Outputs: `<output folder>/delays_v263.jld2`, and `delays_v263.txt` with the input of every target in the steps after the saving, computed by the version
that wrote the file: `<synapse> <step> <input of each target>`.
=#
using SNNModels
@load_units

const DT = 0.125f0
const DELAY_STEPS = 8
const SAVED_STEP = 16
const LAST_STEP = SAVED_STEP + DELAY_STEPS + 4

# presynaptic neuron => emission steps. In flight at the saving: 10, 12, 14 (one neuron, closer than the delay) and 16. The synapse without rule also
# receives a spike emitted after the saving.
const EMISSIONS = Dict(1 => (3, 10, 12, 14), 2 => (5, 16))
const LATER_EMISSIONS = Dict(3 => (SAVED_STEP + 3,))
const POST_STEPS = (4, 13)                                         # the postsynaptic traces are not zero when the spikes arrive

function fixture_model()
    pre = Identity(N = 3, name = "pre")
    conn = Float32[1.5 2.5 3.5; 2.0 3.0 4.0]
    synapse(name; rules...) = SpikingSynapse(pre, Identity(N = 2, name = "target of $name"), :g; conn, name, delay_dist = SNNModels.Dirac(DELAY_STEPS * DT), rules...)
    learning = synapse("learning"; LTPParam = STDPGerstner(A_pre = 0.2, A_post = -0.15, Wmax = 10.0))
    short_term = synapse("short_term"; STPParam = MarkramSTPParameter())
    plain = synapse("plain")
    return compose(; pre, learning, short_term, plain, silent = true)
end

# One `train!` step of a synapse, by hand: only the synapse acts, so that the input of the target is what arrives in the step.
function step_synapse!(c, clock, emitting, fires)
    c.fireJ .= [j in emitting for j in eachindex(c.fireJ)]
    c.fireI .= fires
    fill!(c.g, 0)
    SNNModels.prepare_spikes!(c)
    update_traces!(c, c.param, DT, clock)
    SNNModels.forward!(c, c.param, DT, clock)
    plasticity!(c, c.param, DT, clock)
    SNNModels.release_spikes!(c)
    return copy(c.g)
end

emitting(emissions, step) = [j for (j, steps) in emissions if step in steps]

function make_fixture(folder)
    model = fixture_model()
    for step in 1:SAVED_STEP
        update_time!(model.time, DT)
        foreach(c -> step_synapse!(c, model.time, emitting(EMISSIONS, step), step in POST_STEPS), values(model.syn))
    end

    mktempdir() do dir
        info = (v = "v263",)
        save_model(; model, path = dir, name = "delays", info)
        cp(joinpath(SNNModels.SNNfolder(dir, "delays", info), SNNModels.SNNfile(:model, 0)), joinpath(folder, "delays_v263.jld2"); force = true)
    end

    open(joinpath(folder, "delays_v263.txt"), "w") do io
        for step in (SAVED_STEP+1):LAST_STEP
            update_time!(model.time, DT)
            for (name, c) in pairs(model.syn)
                later = name === :plain ? emitting(LATER_EMISSIONS, step) : Int[]
                println(io, name, " ", step, " ", join(step_synapse!(c, model.time, later, false), " "))
            end
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    make_fixture(only(ARGS))
end
