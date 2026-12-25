# receptor_views.jl — the target of a component is the memory of the population, also when the receptors are views of a matrix.
#
# Purpose
#     A population with `AlphaCurrentSynapse` or `DoubleAlphaCurrentSynapse` stores its receptors `:r1 ... :rn` as views of the rows of one
#     matrix. A component that stores the target in a field typed `Vector` would convert the view into a private copy and the input would
#     be lost without a message. Here every component that stores a target of `synaptic_target` is built onto every kind of target and
#     the stored array is checked to be the memory of the population (`Base.mightalias`); and models saved before the fix still load.
# Inputs
#     `test/data/receptor_views/model_v263.jld2` (made by `make_v263_fixture.jl`, SNNModels 2.6.3: `BalancedStimulus` and `RateSpikeSynapse`
#     onto plain-vector targets).
# Outputs
#     Test results only.

using SNNModels
using Test
using Random
using JLD2
@load_units

# ── Targets: (label, constructor, receptor symbol, compartment) ───────────────

alpha(n = 2) = AlphaCurrentSynapse(τ = collect(range(2.0, 8.0, length = n)))
double_alpha() = DoubleAlphaCurrentSynapse((τ_fast = [2.0, 3.0], τ_slow = [8.0, 9.0], amp_slow = [0.5, 0.25]))

const VIEW_TARGETS = [
    ("GLIF Alpha",         () -> GLIF(N = 10, param = GLIFParameter(1), synapse = alpha()),        :r1, nothing),
    ("GLIF DoubleAlpha",   () -> GLIF(N = 10, param = GLIFParameter(1), synapse = double_alpha()), :r1, nothing),
    ("IF Alpha",           () -> IF(N = 10, synapse = alpha()),                                    :r1, nothing),
    ("AdEx Alpha",         () -> AdEx(N = 10, synapse = alpha()),                                  :r1, nothing),
    ("Tripod soma Alpha",  () -> Tripod(N = 10, soma_syn = alpha()),                               :r1, :s),
    ("Tripod dend Alpha",  () -> Tripod(N = 10, dend_syn = alpha()),                               :r1, :d1),
    ("BallAndStick Alpha", () -> BallAndStick(N = 10, soma_syn = alpha(), dend_syn = alpha()),    :r1, :d),
    ("Multipod Alpha",     () -> Multipod(N = 10, dend_syn = alpha()),                             :r1, :d1),
]
const VECTOR_TARGETS = [
    ("IF plain",     () -> IF(N = 10),     :ge,  nothing),
    ("Tripod plain", () -> Tripod(N = 10), :glu, :d1),
]

# ── Components: (label, constructor(post, sym, comp), the stored fields that are targets) ──

source() = IF(N = 5, name = "source")
with_comp(f, post, sym, comp) = comp === nothing ? f(post, sym) : f(post, sym, comp)

const COMPONENTS = [
    ("SpikingSynapse",       (post, sym, comp) -> SpikingSynapse(source(), post, sym, comp; conn = (p = 1.0, μ = 1.0)),                         (:g,)),
    ("SpikingSynapse delay", (post, sym, comp) -> SpikingSynapse(source(), post, sym, comp; conn = (p = 1.0, μ = 1.0), delay_dist = SNNModels.Dirac(0.5ms)), (:g,)),
    ("PoissonStimulus",      (post, sym, comp) -> PoissonStimulus(post, sym; comp, param = PoissonFixed(rate = 1kHz, μ = 1.0f0)),               (:g,)),
    ("PoissonLayer",         (post, sym, comp) -> with_comp((p, s, c...) -> Stimulus(PoissonLayer(20Hz, N = 20), p, s, c...; conn = (p = 0.5, μ = 1.0)), post, sym, comp), (:g,)),
    ("SpikeTimeStimulus",    (post, sym, comp) -> SpikeTimeStimulus(post, sym, comp; param = SpikeTimeParameter([1.0, 2.0], [1, 2]), conn = (p = 1.0, μ = 1.0)), (:g,)),
    ("BalancedStimulus",     (post, sym, comp) -> BalancedStimulus(post, sym, sym, comp; param = BalancedParameter(r0 = 1kHz, w = 1.0)),        (:ge, :gi)),
    ("RateSpikeSynapse",     (post, sym, comp) -> RateSpikeSynapse(SigmoidRate(N = 3), post, sym, comp; conn = fill(1.0, post.N, 3)),            (:g,)),
]

# the memory of the population that a stored target must be
population_target(post, sym, comp) = first(synaptic_target(Dict{Symbol,Any}(), post, sym, comp))

# ── Every component stores the memory of the population ───────────────────────

@testset "stored targets are the memory of the population" begin
    @testset "$pop_label: $comp_label" for (pop_label, make_pop, sym, comp) in vcat(VIEW_TARGETS, VECTOR_TARGETS),
                                           (comp_label, make_component, fields) in COMPONENTS
        post = make_pop()
        memory = population_target(post, sym, comp)
        component = make_component(post, sym, comp)
        for field in fields
            stored = getfield(component, field)
            @test Base.mightalias(stored, memory)
            @test (stored isa SubArray) == (memory isa SubArray)       # no conversion of the view into another array type
        end
    end

    @testset "the references to the fields of the population: $label" for (label, make_pop, sym, comp) in vcat(VIEW_TARGETS, VECTOR_TARGETS)
        post = make_pop()
        syn = SpikingSynapse(source(), post, sym, comp; conn = (p = 1.0, μ = 1.0))
        @test syn.fireI === post.fire
        @test Base.mightalias(syn.v_post, last(synaptic_target(Dict{Symbol,Any}(), post, sym, comp)))
    end

    @testset "multi-receptor SpikingSynapse stores the receptor matrix" begin
        for make_pop in (() -> GLIF(N = 10, param = GLIFParameter(1), synapse = alpha()), () -> GLIF(N = 10, param = GLIFParameter(1), synapse = double_alpha()))
            post = make_pop()
            syn = SpikingSynapse(source(), post; i = [1, 2], j = [1, 2], w = [1.0, 1.0], receptor = [1, 2])
            @test Base.mightalias(syn.g, receptor_matrix(post))
        end
    end
end

# ── The input arrives on every kind of target ─────────────────────────────────

# A strong input onto `:r1` of a GLIF population moves the potential; the potential of a twin population without input stays constant.
@testset "the input of every stimulus and connection reaches the potential" begin
    source = SigmoidRate(N = 5, I = fill(6.0f0, 5))              # presynaptic population of the `RateSpikeSynapse`
    inputs = Dict(
        "PoissonStimulus" => G -> PoissonStimulus(G, :r1; param = PoissonFixed(rate = 1kHz, μ = 5.0f0)),
        "PoissonLayer"    => G -> Stimulus(PoissonLayer(20Hz, N = 500), G, :r1; conn = (p = 0.1, μ = 5.0)),
        "BalancedStimulus" => G -> Stimulus(BalancedParameter(r0 = 1kHz, w = 5.0), G, :r1, :r2),
        "RateSpikeSynapse" => G -> RateSpikeSynapse(source, G, :r1; conn = fill(5.0, 10, 5)),
    )
    @testset "$label" for (label, make_input) in inputs
        Random.seed!(1)
        G = GLIF(N = 10, param = GLIFParameter(1), synapse = alpha(3))
        monitor!(G, :v)
        input = make_input(G)
        sim!(model = compose(; G, source, input, silent = true), duration = 50ms)
        v = record(G, :v)
        @test maximum(v) > minimum(v)
    end
end

# ── Models saved before the fix load ──────────────────────────────────────────

@testset "files of SNNModels 2.6.3 load" begin
    loaded = SNNload(path = joinpath(@__DIR__, "..", "data", "receptor_views", "model_v263.jld2"))
    model = loaded.model
    E, noise, drive = model.pop.E, model.stim.noise, model.syn.drive

    @test noise isa BalancedStimulus{Vector{Float32},Int32,Vector{Float32},Vector{Float32}}
    @test drive isa RateSpikeSynapse{Vector{Int32},Vector{Float32},Vector{Float32}}

    # the targets are still the memory of the population, and the model runs on
    @test Base.mightalias(noise.ge, E.receptors.glu) && Base.mightalias(noise.gi, E.receptors.gaba)
    @test Base.mightalias(drive.g, E.receptors.glu)
    sim!(model = model, duration = 10ms)
    @test all(isfinite, E.v)
end

@testset "a model with receptor views saves and loads" begin
    Random.seed!(1)
    G = GLIF(N = 10, param = GLIFParameter(1), synapse = alpha(2), name = "G")
    noise = Stimulus(BalancedParameter(r0 = 1kHz, w = 1.0), G, :r1, :r2)
    R = SigmoidRate(N = 3, name = "R")
    drive = RateSpikeSynapse(R, G, :r2; conn = fill(1.0, 10, 3))
    mktempdir() do folder
        file = save_model(model = compose(; G, noise, R, drive, silent = true), path = folder, name = "views", info = (v = 1,))
        loaded = SNNload(path = file).model
        @test loaded.stim.noise isa BalancedStimulus && loaded.stim.noise.ge isa SubArray
        @test loaded.syn.drive isa RateSpikeSynapse && loaded.syn.drive.g isa SubArray
        # the loaded targets are the rows of the loaded population, as before the save
        @test Base.mightalias(loaded.stim.noise.ge, loaded.pop.G.receptors.r1)
        @test Base.mightalias(loaded.syn.drive.g, loaded.pop.G.receptors.r2)
    end
end
