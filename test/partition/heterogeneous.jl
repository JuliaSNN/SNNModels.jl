#=
Populations whose neurons have different parameters, in partitions.

Inputs    populations with one value per neuron (vectors, matrices, dendrites) or a table of parameter sets with a row per neuron
          (`Indexed`), in every storage layout of the step coefficients.
Outputs   tests: the partitioned run equals the serial run bit for bit, and a field that may hold values per neuron that is
          not declared is refused by name.
=#
@isdefined(test_exact) || include("helpers.jl")

const NSETS = 8                       # parameter sets of a table
const NRECEPTORS = 3

# ---- parameters -----------------------------------------------------------------------------------------------------------------

# Numbers that differ between the sets, in the ranges of the GLIF tests of the package.
function glif_sets(level)
    rng = Xoshiro(3)
    u(lo, hi) = lo + (hi - lo) * rand(rng)
    pair(a, b) = [u(a...), u(b...)]
    return [GLIFParameter(level; C = u(40, 90), gl = u(5, 12), El = u(-80, -70), Vt = u(-54, -48), Vr = u(-85, -75), t_ref = u(2, 5),
                          a_s = u(0.2, 0.6), b_s = u(0.005, 0.02), f_v = u(0.1, 0.25), δv = u(12, 19), a_v = u(0.002, 0.01),
                          b_v = u(0.05, 0.15), asc_init = pair((-5, 0), (-5, 0)), asc_k = pair((0.002, 0.01), (0.05, 0.2)),
                          asc_amp = pair((-15, -5), (-250, -150)), asc_r = pair((0.5, 1), (0.5, 1))) for _ in 1:NSETS]
end
receptor_table(seed = 4) = 1.5f0 .+ 7.5f0 .* rand(Xoshiro(seed), Float32, NSETS, NRECEPTORS)
sets_of_neurons(N) = sample_rows(Xoshiro(5), NSETS, N)

expanded(x) = x
expanded(x::Indexed) = ndims(x) == 1 ? collect(x) : Matrix(x)
per_neuron(p::GLIFParameter) = GLIFParameter(; (k => expanded(getfield(p, k)) for k in fieldnames(typeof(p)))...)

# GLIF population of a level; `form` of the parameters and `layout` of the coefficients of an `Indexed` form
function glif(N; level = 5, form = :indexed, layout = :auto)
    index = sets_of_neurons(N)
    sets, taus = glif_sets(level), receptor_table()
    form === :scalar && return GLIF(; N, name = "E", param = sets[1], synapse = AlphaCurrentSynapse(τ = taus[1, :]))

    param, τ = GLIFParameter(sets, index), Indexed(taus, index)
    form === :vector && return GLIF(; N, name = "E", param = per_neuron(param), synapse = AlphaCurrentSynapse(τ = Matrix(τ)))
    if form === :mixed                        # a scalar, a vector and tables with two different maps
        other = GLIFParameter(sets, reverse(index))
        fields = Dict{Symbol,Any}(k => getfield(param, k) for k in fieldnames(typeof(param)))
        param = GLIFParameter(; fields..., gl = 8.0, C = collect(param.C), El = other.El)
        return GLIF(; N, name = "E", param, synapse = AlphaCurrentSynapse(; τ))
    end

    synapse = AlphaCurrentSynapse(; τ)
    state = PSM.synaptic_variables(synapse, N, Float32)
    synvars = PSM.AlphaCurrentSynapseVars(; N, x = state.x, I = state.I, I_mean = state.I_mean,
                                          coefs = PSM._alpha_coefficients(τ, N, Float32; layout))
    return GLIF(; N, name = "E", param, synapse, synvars, coefs = PSM._glif_coefficients(param, N, Float32; layout))
end

# ---- runs -----------------------------------------------------------------------------------------------------------------------

# E/I network with random current and layer input; `exc`, `inh` are the receptors of the heterogeneous population
heterogeneous_network(excitatory; exc = :r1, inh = :r2, μ_layer = 40.0, I_base = 300.0, σ = 80.0) = ei_network(;
    excitatory, exc, inh, stimuli = (E, I) -> [CurrentStimulus(E; param = CurrentNoise(E; I_base, I_dist = PSM.Normal(0.0, σ))),
                                               poisson_layers(E, I, exc; μ = μ_layer)...])

# The neurons must behave differently from a population with one parameter set, else the test could not see a wrong slice.
function test_heterogeneous(excitatory, homogeneous; kwargs...)
    A = test_exact(() -> heterogeneous_network(excitatory; kwargs...); chunks = [50.0f0], split = [20.0f0, 30.0f0])
    H = run_serial!(heterogeneous_network(homogeneous; kwargs...); chunks = [50.0f0])
    @test A.P[1].v != H.P[1].v
end

@testset "GLIF, level $level, $form parameters, $layout layout" for (level, form, layout) in (
        (1, :indexed, :auto), (1, :indexed, :table), (1, :indexed, :neuron), (1, :vector, :auto),
        (5, :indexed, :table), (5, :indexed, :neuron), (5, :vector, :auto), (5, :mixed, :auto))
    test_heterogeneous(N -> glif(N; level, form, layout), N -> glif(N; level, form = :scalar))
end

@testset "GLIF with one parameter set" begin
    for level in (1, 5)
        test_exact(() -> heterogeneous_network(N -> glif(N; level, form = :scalar)); chunks = [50.0f0], split = [20.0f0, 30.0f0])
    end
end

@testset "AdEx with one parameter per neuron" begin
    param(N) = PSM.make_heterogeneous(AdExParameter(), N; τm = PSM.Uniform(5.0f0, 15.0f0), Vt = PSM.Uniform(-53.0f0, -48.0f0),
                                      b = PSM.Uniform(20.0f0, 100.0f0))
    test_heterogeneous(N -> AdEx(; N, name = "E", param = param(N)), N -> AdEx(; N, name = "E"); exc = :ge, inh = :gi, μ_layer = 10.0,
                       I_base = 800.0)
end

@testset "$model with one time constant per neuron, $form" for (model, I_base) in ((IF, 385.0), (AdEx, 900.0)), form in (:indexed, :matrix)
    synapse(N) = (τ = Indexed(receptor_table(), sets_of_neurons(N)); AlphaCurrentSynapse(τ = form === :matrix ? Matrix(τ) : τ))
    test_heterogeneous(N -> model(; N, name = "E", synapse = synapse(N)),
                       N -> model(; N, name = "E", synapse = AlphaCurrentSynapse(τ = receptor_table()[1, :])); I_base)
end

@testset "double alpha ports with one time constant per neuron, $form" for form in (:indexed, :matrix)
    port(seed, N) = (x = Indexed(receptor_table(seed), sets_of_neurons(N)); form === :matrix ? Matrix(x) : x)
    ports(N) = (τ_fast = port(4, N), τ_slow = port(6, N), amp_slow = port(7, N))
    one_set = (τ_fast = receptor_table(4)[1, :], τ_slow = receptor_table(6)[1, :], amp_slow = receptor_table(7)[1, :])
    test_heterogeneous(N -> GLIF(; N, name = "E", synapse = DoubleAlphaCurrentSynapse(ports(N))),
                       N -> GLIF(; N, name = "E", synapse = DoubleAlphaCurrentSynapse(one_set)))
end

@testset "currents split by the polarity of the receptors" begin
    # derived quantities, stored only while they are monitored
    build() = begin
        net = heterogeneous_network(N -> GLIF(; N, name = "E", param = glif(N).param,
                                              synapse = AlphaCurrentSynapse(τ = receptor_table()[1, :], polarity = [:exc, :inh, :exc])))
        monitor!(net.P[1], [:syn_curr_exc, :syn_curr_inh]; sr = 1000Hz)
        net
    end
    A = test_exact(build; chunks = [50.0f0], split = [20.0f0, 30.0f0])
    @test any(!=(0), dense_samples(A.P[1], :syn_curr_exc))
end

# ---- layout of a slice ----------------------------------------------------------------------------------------------------------

@testset "a slice shares no array that the step writes" begin
    N = 128
    for form in (:vector, :indexed), layout in (:table, :neuron)
        E = glif(N; form, layout)
        a, b = PSM._slice_population(E, 1:64), PSM._slice_population(E, 65:128)
        for q in (a, b)
            @test all(Base.mightalias(x, y) == false for (x, y) in zip(q.coefs.scalar, E.coefs.scalar))
            @test q.coefs !== E.coefs
        end
        form === :indexed && layout === :table || continue
        # tables stay tables: the row map is cut once and shared by all the fields, as in the population
        @test b.coefs.index === b.param.C.index === b.synapse.τ.index
        @test b.coefs.index == sets_of_neurons(N)[65:128]
    end
end

@testset "a slice has its own copy of a mutable parameter" begin
    for (p, field) in ((AdEx(N = 64), :param), (Tripod(N = 64), :adex))
        original, copied = getfield(p, field), getfield(PSM._slice_population(p, 1:32), field)
        @test copied !== original
        @test all(isequal(getfield(copied, f), getfield(original, f)) for f in fieldnames(typeof(original)))
    end
end

@testset "as many receptors, currents or parameter sets as neurons" begin
    # small tables whose length is by chance the number of neurons are not values per neuron
    E = GLIF(; N = 3, param = GLIFParameter(5), synapse = AlphaCurrentSynapse(τ = [2.0, 3.0, 4.0]))
    @test PSM._slice_population(E, 1:2).synapse.τ == [2, 3, 4]
    E = GLIF(; N = 2, param = GLIFParameter(5))
    @test PSM._slice_population(E, 1:1).param.asc_k == E.param.asc_k
    E = AdEx(; N = 4, synapse = PSM.ReceptorSynapse())
    @test length(PSM._slice_population(E, 1:2).synapse.syn) == 4
end

# ---- fields that are not declared -------------------------------------------------------------------------------------------------

struct GainTable                      # a type that the slicer does not know
    gain::Vector{Float32}
end
struct NestedTable
    tables::Vector{Vector{Float32}}
end
struct UserSynapse <: PSM.AbstractSynapseParameter
    table::GainTable
end

@testset "a field that may hold values per neuron is not shared silently" begin
    N = 64
    refused(x) = try
        PSM._infer_role((; gains = x), :gains, x, [], PSM.Probed(N), "population E.gains")
        "accepted"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
    for x in (GainTable(zeros(Float32, N)), NestedTable([zeros(Float32, N)]), (; a = 1, b = GainTable(zeros(Float32, N))), Ref(zeros(N)),
              zeros(Float32, 3, N), zeros(Float32, N, 2, 2), Dict(:gain => zeros(N)), [zeros(Float32, N)], (1, zeros(2N)))
        message = refused(x)
        @test occursin("population E.gains", message) && occursin("one entry per neuron (N = 64) or be common", message)
    end

    # no array of the size of the population: common to the partitions
    for x in (GainTable(zeros(Float32, 5)), NestedTable([zeros(Float32, 5)]), 1.0f0, nothing, :name, "name", zeros(Float32, 5), sum)
        @test refused(x) == "accepted"
    end

    # the error of `partition` names the population and the field
    E = AdEx(; N, name = "E")
    fields = Dict{Symbol,Any}(f => getfield(E, f) for f in fieldnames(typeof(E)))
    odd = AdEx(; fields..., synapse = UserSynapse(GainTable(zeros(Float32, N))))
    @test_throws r"population E.synapse.table.gain: the field `gain` of GainTable" partition(network([odd])..., 2; dt = PDT)
end
