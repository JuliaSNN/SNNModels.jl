# The Julia examples of README.md run, in their order, and do what their comments say.
using SNNModels, Test

@testset "README examples" begin
    readme = read(joinpath(pkgdir(SNNModels), "README.md"), String)
    blocks = [m.captures[1] for m in eachmatch(r"```julia\n(.*?)```"s, readme)]
    @test length(blocks) == 3
    session = Module(:Readme)
    run_block(k) = include_string(session, blocks[k], "README.md, example $k")

    run_block(1)
    @test get_time(session.model.time) == 200
    @test any(!=(0.5f0), session.EE.W)                              # `train!` changed the weights
    run_block(2)
    @test sum(length, spiketimes(session.E)) > 0
    run_block(3)
    # x(t) = 1 - exp(-t / τ) for A after 200 ms and 100 ms with τ = 20 ms
    @test all(x -> isapprox(x, 1; atol = 1e-3), session.A.x)
    @test all(>(1), session.AB.w)
    # dw/dt = η x_A x_B with x_A = 1 and x_B close to w: Δw is close to η 100 ms
    @test all(w -> isapprox(w - 1, 0.1; atol = 0.02), session.AB.w)
end
