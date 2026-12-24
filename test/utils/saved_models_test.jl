# Saved models: the folder identifies the parameters, a model of other parameters is never returned nor overwritten, config.jl is Julia source.
using SNNModels, Test, JLD2
import Dates: Date
@load_units

module _SavedModelsTypes
struct Setting
    τ::Float64
    names::Vector{String}
end
end

_neuron(I) = (E = IF(N = 1); E.I .= I; compose(; E, silent = true))
_quiet(f) = redirect_stdout(f, devnull)

@testset "Two different `info` never share a folder" begin
    infos = [
        (I = 100.01,), (I = 100.04,), (I = 100.0,), (I = [100.0],), (I = [500.0],), (I = (1, 2),), (I = (2, 1),),
        (I = [1 2; 3 4],), (I = [1, 3, 2, 4],), (I = 0.1,), (I = 0.1f0,), (I = "0.1",), (I = "x",), (I = :x,), (I = "true",), (I = true,),
        (I = nothing,), (I = missing,), (I = NaN,), (I = "a=1",), (a = 1, b = 2), (a = "1-b=2",), (a = Dict(:x => 1),), (a = Dict(:x => 2),),
        (a = "p/q",), (a = "p:q",), (a = (b = 1.0001,),), (a = (b = 1.0002,),), (a = sin,), (a = cos,), (a = 1//2,), (a = 1:3,), (a = 1:4,),
        (a = "l"^400,), (a = "l"^401,), (a = Date(2026, 1, 1),), (a = _SavedModelsTypes.Setting(1.0, ["a"]),), (a = _SavedModelsTypes.Setting(1.0, ["b"]),),
        (a = 123456789,), (a = 123456780,), NamedTuple(),
    ]
    folders = [SNNfolder("models", "n", info) for info in infos]
    clashes = [(infos[i], infos[j]) for i in eachindex(infos) for j in 1:(i-1) if folders[i] == folders[j] && !isequal(infos[i], infos[j]) && infos[i] != infos[j]]
    @test isempty(clashes)
    @test all(f -> dirname(f) == "models" && sizeof(basename(f)) <= 255, folders)
    # the name of the model counts too
    @test SNNfolder("models", "n-a=1", (b = 2,)) != SNNfolder("models", "n", (a = 1, b = 2))
    # a name that holds all the values exactly stays as it is; otherwise the readable part comes first
    @test SNNfolder("models", "net", (seed = 3, p = 0.2, rule = "fixed")) == joinpath("models", "net-p=0.2-rule=fixed-seed=3")
    @test startswith(basename(SNNfolder("models", "net", (seed = 3, I = 100.04))), "net-I=100.0-seed=3-")
    # the same parameters give the same folder, in any order
    @test SNNfolder("m", "n", (a = 1.23456, b = [1, 2])) == SNNfolder("m", "n", (b = [1, 2], a = 1.23456))
    @test SNNfolder("m", "n", (a = Dict(:x => 1, :y => 2),)) == SNNfolder("m", "n", (a = Dict(:y => 2, :x => 1),))
end

@testset "load_or_run: the model of the request, the same shape every time" begin
    for (a, b) in (((I = 100.01,), (I = 100.04,)), ((I = [100.0],), (I = [500.0],)))
        dir, calls = mktempdir(), Ref(0)
        run(info; kw...) = _quiet(() -> load_or_run(i -> (calls[] += 1; _neuron(i.I[1])); path = dir, name = "n", info, kw...))
        first_a, first_b, second_a, second_b = run(a), run(b), run(a), run(b)
        @test calls[] == 2
        @test first_a.model.pop.E.I[1] == second_a.model.pop.E.I[1] == Float32(a.I[1])
        @test first_b.model.pop.E.I[1] == second_b.model.pop.E.I[1] == Float32(b.I[1])
        @test sort(collect(keys(first_a))) == sort(collect(keys(second_a))) == [:config, :model]
    end
    # the configuration is part of the request
    dir = mktempdir()
    run_config(config; kw...) = _quiet(() -> load_or_run(i -> _neuron(1); path = dir, name = "n", info = (a = 1,), config, kw...))
    @test run_config((dt = 0.1, n = [1, 2])).config == (dt = 0.1, n = [1, 2])
    @test run_config((dt = 0.1, n = [1, 2])).config == (dt = 0.1, n = [1, 2])
    @test_throws ArgumentError run_config((dt = 0.2, n = [1, 2]))
    # file counter and suffix
    @test run_config((dt = 0.3,); count = 2, suffix = "b").config == run_config((dt = 0.3,); count = 2, suffix = "b").config
end

# Folder as written by SNNModels <= 2.6.4: DrWatson's name, no entry with the parameters, config.jl with `info` as the text below
function _old_folder(dir, folder, I, info_lines)
    root = mkpath(joinpath(dir, folder))
    JLD2.save(joinpath(root, "model-.jld2"), Dict("model" => _neuron(I), "config" => nothing))
    write(joinpath(root, "config.jl"), "# Configuration file generated on: 2026-01-01T00:00:00\n# Corresponding Git commit hash: unknown\n\ninfo = (\n" * info_lines * ")\n")
    return root
end

@testset "Folders of earlier versions" begin
    dir = mktempdir()
    current(r) = isnothing(r) ? nothing : r.model.pop.E.I[1]
    load(name, info) = _quiet(() -> load_model(dir, name, info))

    _old_folder(dir, "n-I=100.0", 100.04, "    I = 100.04,\n")
    @test current(load("n", (I = 100.04,))) == 100.04f0          # found under its old name
    @test current(load("n", (I = 100.01,))) === nothing         # same old name, other parameters
    @test current(load("n", (I = 100.0,))) === nothing
    _old_folder(dir, "v", 7, "    I =  [\n         7.0,\n         8.0,\n    ],\n")
    @test load("v", (I = [7.0, 9.0],)) === nothing
    @test load("v", (I = [8.0, 7.0],)) === nothing
    _old_folder(dir, "d-a=1", 5, "    a = 1,\n    d = Dict(\n        :b => 2\n        :a => 1\n    ),\n")
    @test current(load("d", (a = 1, d = Dict(:a => 1, :b => 2)))) == 5
    @test load("d", (a = 1, d = Dict(:a => 1, :b => 3))) === nothing
    root = _old_folder(dir, "e-a=1", 6, "    a = 1,\n")
    rm(joinpath(root, "config.jl"))
    @test current(load("e", (a = 1,))) == 6                     # nothing to compare with, and the name holds all the parameters

    # a new model does not overwrite the old one that has the folder of its name
    _quiet(() -> save_model(; model = _neuron(100), path = dir, name = "n", info = (I = 100.0,)))
    @test current(load("n", (I = 100.0,))) == 100
    @test current(load("n", (I = 100.04,))) == 100.04f0
end

@testset "Saving over a model with another configuration gives a warning" begin
    dir = mktempdir()
    save(config) = _quiet(() -> save_model(; model = _neuron(1), path = dir, name = "n", info = (a = 1,), config))
    # only this warning is counted: outside a git repository, saving gives another one
    overwrites(config) = count(log -> occursin("overwritten", string(log.message)), first(Test.collect_test_logs(() -> save(config))))
    @test overwrites((b = 1,)) == 0
    @test overwrites((b = 1,)) == 0
    @test overwrites((b = 2,)) == 1
end

@testset "config.jl is valid Julia and gives the values back" begin
    file = joinpath(mktempdir(), "config.jl")
    function read_back(info)
        write_config(file, info; config = nothing)
        m = Module()
        Base.include(m, file)
        return invokelatest(getfield, m, :info)
    end
    for info in (
        (a = 1, b = 2.5, c = 0.1f0, d = true), (s = "say \"hi\"",), (s = "a\$b \\ \n τ",), (s = SubString("abc", 1, 2),), (q = :x, r = Symbol("a b")),
        (d = Dict(:a => 1, :b => 2),), (d = Dict("k" => Dict(:x => [1, 2], 3 => "z")),), (d = Dict{Symbol,Any}(),),
        (t = (1,), u = (), n = (x = 1,), e = NamedTuple()), (v = [1.5, 2.5], w = [[1, 2], [3]], m = [1 2; 3 4], z = Float32[]),
        (r = 1:2:9, f = 0.0:0.1:1.0), (x = nothing, y = missing, z = Inf32), (f = sin, T = Float32), (var"a b" = 1,), NamedTuple(),
    )
        @test isequal(read_back(info), info)
    end
    # a structure is written with its fields
    write_config(file, (s = _SavedModelsTypes.Setting(2.0, ["a\$"]),); config = (k = "\$x",))
    m = Module()
    Core.eval(m, :(Setting(; τ, names) = (τ, names)))
    Base.include(m, file)
    @test invokelatest(getfield, m, :info).s == (2.0, ["a\$"])
    @test invokelatest(getfield, m, :config).k == "\$x"
end
