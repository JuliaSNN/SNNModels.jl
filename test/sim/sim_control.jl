using SNNModels
using Test
using MetaGraphs
using Graphs: nv, ne
@load_units

@testset "Simulation control" begin

    # IFParameter(El=-49mV) → spontaneous firing (close to Vt=-50mV)
    _active_param = IFParameter(El = -49mV)

    function _model()
        E     = IF(N = 10, param = _active_param)
        model = compose(pop = E, silent = true)
        monitor!(E, [:fire])
        return model, E
    end

    @testset "get_time — zero before sim!" begin
        model, _ = _model()
        @test get_time(model) ≈ 0.0f0
    end

    @testset "get_time — advances after sim!" begin
        model, _ = _model()
        sim!(model, 100ms)
        @test get_time(model) ≈ 100f0
    end

    @testset "reset_time! — resets to zero" begin
        model, _ = _model()
        sim!(model, 200ms)
        @test get_time(model) ≈ 200f0
        reset_time!(model)
        @test get_time(model) ≈ 0.0f0
    end

    @testset "clear_records! — empties fire record" begin
        model, E = _model()
        sim!(model, 300ms)
        @test sum(length, spiketimes(E)) > 0
        clear_records!(E)
        @test sum(length, spiketimes(E)) == 0
    end

    @testset "monitor! — sr keyword stored" begin
        E = IF(N = 5)
        monitor!(E, [:v]; sr = 500Hz)
        @test E.records[:sr][:v] ≈ 500Hz   # stored in units Hz = 1/second
    end

    @testset "monitor! — multiple fields" begin
        E = IF(N = 5)
        monitor!(E, [:v, :fire]; sr = 1000Hz)
        @test haskey(E.records, :v)
        @test haskey(E.records, :fire)
    end

    @testset "graph(model) — returns MetaDiGraph" begin
        E   = IF(N = 10, param = _active_param)
        I   = IF(N = 5,  param = _active_param)
        syn = SpikingSynapse(E, I, :ge; conn = (p = 0.5f0, μ = 1.0f0))
        model = compose(E = E, I = I, syn = syn, silent = true)
        g = graph(model)
        @test g isa MetaDiGraph
        @test nv(g) >= 2
        @test ne(g) >= 1
    end

    @testset "graph(model) — several connections between the same two populations" begin
        E = IF(N = 10, name = "E")
        I = IF(N = 5, name = "I")
        exc = SpikingSynapse(E, I, :ge; conn = (p = 0.5f0, μ = 1.0f0), name = "exc")
        inh = SpikingSynapse(E, I, :gi; conn = (p = 0.5f0, μ = 1.0f0), name = "inh", LTPParam = STDPGerstner())
        back = SpikingSynapse(I, E, :ge; conn = (p = 0.5f0, μ = 1.0f0), name = "back")
        norm = SynapseNormalization([inh]; param = MultiplicativeNorm(τ = 20ms))
        model = compose(; E, I, exc, inh, back, norm, silent = true)
        g = graph(model)

        # one vertex per population; one edge per ordered pair (the normalization adds none)
        @test nv(g) == 2 && ne(g) == 2
        v = Dict(get_prop(g, i, :key) => i for i in 1:nv(g))
        edge = props(g, v[:E], v[:I])
        @test edge[:multi] == 2
        @test props(g, v[:I], v[:E])[:multi] == 1

        # every per-connection list has one entry per connection, and entry i describes one single connection
        lists = (:type, :name, :pop, :key, :id, :meta, :target, :count)
        @test all(k -> length(edge[k]) == 2, lists)
        @test edge[:count] == [1, 2]
        @test sort(edge[:key]) == [:exc, :inh]
        for (i, key) in enumerate(edge[:key])
            syn = model.syn[key]
            @test edge[:id][i] == syn.id
            @test edge[:name][i] == syn.name
            @test edge[:target][i] == syn.targets[:sym]
            @test edge[:type][i] == syn.targets[:type]
            @test edge[:pop][i] == "E -> I.$(syn.targets[:sym])"
        end

        # the normalization is labelled on the connection it acts on, wherever it is in the list
        @test edge[:meta][findfirst(==(:inh), edge[:key])] == :norm
        @test edge[:meta][findfirst(==(:exc), edge[:key])] == :none
        @test props(g, v[:I], v[:E])[:meta] == [:none]
    end

end
true
