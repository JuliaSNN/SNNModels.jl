#=
A file of 2.6.3 with a common delay and spikes in flight, continued.

Inputs    `test/data/arrival/delays_v263.jld2` and `.txt` (see `make_v263_fixture.jl`): three synapses with a delay of 8 steps, saved while four spikes are in
          flight, and the input that each target got afterwards from the version that wrote the file.
Outputs   tests: every spike in flight is delivered once, at its arrival step, with the increment of the file. The file does not say which neurons emitted
          these spikes: the rules do not see them, and loading says so once. A synapse without rule continues exactly.
=#
using SNNModels, Test
include(joinpath(@__DIR__, "..", "data", "arrival", "make_v263_fixture.jl"))   # `step_synapse!`, the steps and the emissions

const OLD_FILE = joinpath(@__DIR__, "..", "data", "arrival", "delays_v263")
const NO_EMISSIONS = Dict{Int,Tuple}()

load_old() = SNNload(path = OLD_FILE * ".jld2").model

# input of the targets of synapse `name` in the steps after the saving, one column per step, as computed by 2.6.3
function recorded_inputs(name)
    rows = [split(line) for line in eachline(OLD_FILE * ".txt") if startswith(line, "$name ")]
    @assert [parse(Int, row[2]) for row in rows] == (SAVED_STEP+1):LAST_STEP
    return reduce(hcat, [parse.(Float32, row[3:end]) for row in rows])
end

# the same steps with the loaded synapse
function continue_synapse!(c, clock, emissions)
    inputs = map((SAVED_STEP+1):LAST_STEP) do step
        update_time!(clock, DT)
        step_synapse!(c, clock, emitting(emissions, step), false)
    end
    return reduce(hcat, inputs)
end

arrival_columns(steps) = [step + DELAY_STEPS - SAVED_STEP for step in steps]

@testset "loading says once that the rules do not see the spikes in flight" begin
    message = r"spikes in flight"
    model = @test_logs (:info,) (:warn, message) load_old()
    @test get_time(model) == SAVED_STEP * DT

    # the spikes have arrived: a file saved again by this version is loaded without the warning
    foreach(c -> continue_synapse!(c, model.time, NO_EMISSIONS), values(model.syn))
    mktempdir() do dir
        save_model(; model, path = dir, name = "again", info = (; v = 1))
        @test_logs (:info,) (:info,) load_model(dir, "again", (; v = 1))
    end
end

@testset "spikes in flight arrive once: $name" for name in (:learning, :short_term, :plain)
    model = load_old()
    inputs = continue_synapse!(model.syn[name], model.time, name === :plain ? LATER_EMISSIONS : NO_EMISSIONS)
    @test inputs == recorded_inputs(name)

    in_flight = arrival_columns((10, 12, 14, 16))
    expected = name === :plain ? [in_flight; arrival_columns((SAVED_STEP + 3,))] : in_flight
    @test findall(!iszero, vec(sum(inputs; dims = 1))) == sort(expected)
    name === :plain || @test size(model.syn[name].param.buffer, 1) == 0     # the buffer is released once it is empty
end

@testset "the rules do not see the spikes in flight of the file" begin
    model = load_old()
    c, W = model.syn.learning, copy(model.syn.learning.W)
    @test all(>(0), c.LTPVars.tpost)                                  # an arrival would depress
    continue_synapse!(c, model.time, NO_EMISSIONS)
    @test c.W == W

    c = load_old().syn.short_term
    u, x, ρ = copy(c.STPVars.u), copy(c.STPVars.x), copy(c.ρ)
    continue_synapse!(c, Time(SAVED_STEP * DT), NO_EMISSIONS)
    @test (c.STPVars.u, c.STPVars.x, c.ρ) == (u, x, ρ)
end

@testset "a spike emitted after the loading is seen by the rule at its arrival" begin
    emission = SAVED_STEP + 2
    changed = map((LAST_STEP, emission + DELAY_STEPS - 1)) do last
        model = load_old()
        c, W = model.syn.learning, copy(model.syn.learning.W)
        for step in (SAVED_STEP+1):last
            update_time!(model.time, DT)
            step_synapse!(c, model.time, step == emission ? [3] : Int[], false)
        end
        findall(c.W .!= W)
    end
    @test changed == ([5, 6], Int[])                                  # the two synapses of neuron 3, not before the arrival
end

@testset "the empty buffer of a plastic synapse with a delay of 0 is released" begin
    # 2.6.3 kept one buffer column for it, empty after every step
    c = SpikingSynapse(Identity(N = 1), Identity(N = 1), :g; conn = ones(Float32, 1, 1), delay_dist = SNNModels.Dirac(0.0), LTPParam = STDPGerstner())
    c.param.buffer = zeros(Float32, 1, 1)
    clock = Time()
    update_time!(clock, DT)
    @test step_synapse!(c, clock, [1], false) == [1.0f0]
    @test size(c.param.buffer) == (0, 1)
end
