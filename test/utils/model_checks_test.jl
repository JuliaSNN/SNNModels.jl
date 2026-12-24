# Wrong input of compose, connect! and the weight matrices: a clear message instead of a silent error or an endless loop.
using SNNModels, Test, SparseArrays
@load_units

@testset "compose: arguments that are not components" begin
    E = IF(N = 1)
    for extra in ((; dt = 1), (; a = 0.1f0), (; a = :x), (; a = [1, 2]), (; a = (b = 3,)), (; a = nothing), (; a = (b = "text",)))
        message = try; compose(; E, extra..., silent = true); ""; catch e; e isa ArgumentError ? e.msg : string(typeof(e)); end
        @test occursin("compose", message) && occursin(string(first(keys(extra))), message)
    end
    @test_throws ArgumentError compose(3; E, silent = true)
    # containers stay accepted
    m = compose((; E); pops = [IF(N = 2), IF(N = 3)], d = Dict(:x => IF(N = 4)), note = "text", silent = true)
    @test sort([p.N for p in m.pop]) == [1, 2, 3, 4]
end

@testset "compose: the same object under two names" begin
    E, I = IF(N = 2), IF(N = 2)
    EI = SpikingSynapse(E, I, :ge; conn = (p = 1.0, μ = 1.0))
    stim = Stimulus(PoissonFixed(rate = 1kHz), E, :ge)
    @test_throws ArgumentError compose(; A = E, B = E, silent = true)
    @test_throws ArgumentError compose(; E, I, EI, EI2 = EI, silent = true)
    @test_throws ArgumentError compose(; E, s1 = stim, s2 = stim, silent = true)
    message = try; compose((; E); again = E, silent = true); ""; catch e; e.msg; end
    @test occursin("E", message) && occursin("again", message)
    @test compose(; E, I, EI, stim, silent = true) isa NamedTuple
    @test compose(; A = E, B = deepcopy(E), silent = true) isa NamedTuple
end

@testset "compose: a connection to a population that is not in the model" begin
    E, I = IF(N = 2, name = "E"), IF(N = 2, name = "I")
    EI = SpikingSynapse(E, I, :ge; conn = (p = 1.0, μ = 1.0), name = "EI")
    stim = Stimulus(PoissonFixed(rate = 1kHz), E, :ge)
    @test_logs (:warn, r"presynaptic.*`EI`") compose(; I, EI, silent = true)
    @test_logs (:warn, r"postsynaptic.*`EI`") compose(; E, EI, silent = true)
    @test_logs (:warn, r"`stim`") compose(; I, stim, silent = true)
    @test_logs compose(; E, I, EI, stim, silent = true)
    @test_logs compose(; EI, silent = true)          # part of a model, to be merged later
end

@testset "Names with Greek letters" begin
    @test SNNModels.f2l("αβγδ", 2) == "αβ"
    @test SNNModels.f2l("αβγδ", 6) == "αβγδ  "
    E = IF(N = 2, name = "ασυμμετρικός_πληθυσμός")
    @test (print_model(compose(; E, silent = true)); true)
end

@testset "connect! with weight 0 creates the synapse" begin
    E = SpikingSynapse(IF(N = 3), IF(N = 3), :ge; conn = sparse([1], [2], Float32[5], 3, 3))
    connect!(E, 3, 1, 0.0f0)
    @test nnz(matrix(E)) == 2 && matrix(E)[1, 3] == 0 && matrix(E)[1, 2] == 5
    connect!(E, 2, 1, 0)                              # an existing synapse
    @test nnz(matrix(E)) == 2 && iszero(E.W)
    connect!(E, 3, 1, 2.0f0)
    @test matrix(E)[1, 3] == 2
end

@testset "NaN weights are refused" begin
    E, I = IF(N = 2), IF(N = 2)
    W = Float32[0 1; 2 0]
    bad = Float32[0 NaN; 2 0]
    for conn in (bad, sparse(bad), (p = 0.5, μ = NaN), (p = 0.5, μ = 1.0, σ = NaN))
        @test_throws ArgumentError SpikingSynapse(E, I, :ge; conn)
    end
    EI = SpikingSynapse(E, I, :ge; conn = W)
    @test_throws ArgumentError update_sparse_matrix!(EI, sparse(bad))
    @test_throws ArgumentError connect!(EI, 1, 1, NaN32)
    @test_throws ArgumentError update_weights!(EI, 1, 2, NaN32)
    @test_throws ArgumentError update_weights!(EI, [1], [2], NaN32)
    @test Matrix(matrix(EI)) == W                     # unchanged
    @test_throws ArgumentError SNNModels.RateSynapse(Rate(N = 2), Rate(N = 2); conn = bad)
end

@testset "matrix of the rate connections" begin
    A = Float32[0 1 0; 2 0 3]
    pre, post = SNNModels.Rate(N = 3), SNNModels.Rate(N = 2)
    c = SNNModels.RateSynapse(pre, post; conn = A)
    @test Matrix(matrix(c)) == A && size(matrix(c)) == (2, 3)
    @test Matrix(matrix(c, :W)) == A
    d = SNNModels.SpikeRateSynapse(Identity(N = 3), post; conn = A)
    @test Matrix(matrix(d)) == A
    for call in (() -> connect!(c, 1, 1, 3.0f0), () -> update_sparse_matrix!(c, sparse(A)), () -> update_sparse_matrix!(d))
        message = try; call(); ""; catch e; e isa ArgumentError ? e.msg : string(typeof(e)); end
        @test occursin("RateSynapse", message)
    end
    @test Matrix(matrix(c)) == A
end

@testset "Records of a population without neurons" begin
    E = IF(N = 0)
    monitor!(E, :v)
    sim!([E]; duration = 1ms)
    message = try; record(E, :v); ""; catch e; sprint(showerror, e); end
    @test occursin("no elements", message)
    F = IF(N = 2)
    monitor!(F, :v)                                   # not simulated yet
    @test occursin("holds no samples", try; record(F, :v); ""; catch e; sprint(showerror, e); end)
end
