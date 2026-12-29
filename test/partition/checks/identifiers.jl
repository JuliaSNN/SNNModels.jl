#=
Two components with one identifier, by which the synapses and stimuli refer to their populations.

Inputs    copied populations and synapses, and the example of the docstring of `partition_layout`.
Outputs   tests: `partition` refuses them and names both; separate components, and rules that share an identifier, are accepted.
=#
@isdefined(test_exact) || include("../helpers.jl")
@isdefined(UserModels) || include("../user_models.jl")

refusal(f) = try
    f()
    "no error"
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
split_network(net, nparts = 2) = partition(net..., nparts; dt = PDT)

@testset "populations with one identifier" begin
    E = IF(; N = 64, name = "E")
    for (F, name) in ((deepcopy(E), "E"), (IF(; N = 64, name = "F", id = E.id), "F"), (UserModels.Leaky(; N = 32, name = "L", id = E.id), "L"))
        message = refusal(() -> split_network(network([IF(; N = 32), E, F])))
        @test occursin("the populations E (number 2) and $name (number 3) have the same `id` $(repr(E.id))", message)
        @test occursin("randstring(12)", message)
    end
end

@testset "synapses with one identifier" begin
    net = ei_network()
    push!(net.C, with_plasticity(net.C[2]; LTP = STDPGerstner()))
    @test occursin("the synapses EI (number 2) and EI (number 5) have the same `id`", refusal(() -> split_network(net)))
end

@testset "rules with one identifier" begin
    # nothing refers to a rule: the results are those of the serial run
    normalisation(synapse) = SynapseNormalization([synapse]; id = "same", param = MultiplicativeNorm(τ = 20ms))
    build() = (net = ei_network(; ltp = STDPGerstner()); push!(net.C, normalisation(net.C[1]), normalisation(net.C[3])); net)
    test_exact(build; plastic = true, counts = (2,))
end

@testset "the example of the docstring gives every population its own identifier" begin
    docstrings = Base.Docs.meta(PSM)[Base.Docs.Binding(PSM, :partition_layout)].docs
    text = join(only(values(docstrings)).text)
    examples = [m[1] for m in eachmatch(r"```julia\n(.*?)```"s, text)]
    example = Module(:Example)
    Base.include_string(example, String(first(examples)))
    leaky(name) = Base.invokelatest(getglobal(example, :Leaky); N = 64, name)
    a, b = leaky("a"), leaky("b")
    @test a.id != b.id
    @test refusal(() -> Base.invokelatest(split_network, network([a, b]))) == "no error"
end
