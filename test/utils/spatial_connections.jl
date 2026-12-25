#=
Density of the distance-dependent connectivity
==============================================

Purpose: `compute_connections` promises a mean connection probability `ϵ p`. It holds for narrow profiles too, where the peak of the profile
reaches probability 1, or the call is an error that says why it cannot hold.

Inputs: random positions on a periodic box; the expected density `ϵ p` is known without the library.
Outputs: test results. The tolerance is 5 standard errors, from the spread of the expected number of partners between neurons.
=#
using SNNModels
using Test
using Random
using Statistics
using Distributions: Normal
using SNNModels.Logging
@load_units

const _BOX = (0.936f0, 0.464f0)       # mm, the box of an auditory cortex model
const _WEIGHTS = Normal(1, 0.1)

warned(f) = (logger = TestLogger(min_level = Logging.Warn); out = with_logger(f, logger); (out, [r.message for r in logger.logs]))
connect(points; p, σ = nothing, ϵ = 1.0, box = _BOX, spatial...) = warned() do
    σs = isnothing(σ) ? (;) : (σs = (E = (σ, σ),),)
    SNNModels.compute_connections(:E, :I, points; conn = (; p), dist = _WEIGHTS, spatial = (; type = :gaussian, σs..., ϵ, grid_size = collect(box), spatial...))
end

# density of the connections, and its distance from `expected` in standard errors: rows and columns are not independent (each point is used
# many times), so the error is taken from the means over rows and over columns
function density_error(L, expected)
    rows, columns = vec(mean(L, dims = 2)), vec(mean(L, dims = 1))
    se = sqrt(var(rows) / length(rows) + var(columns) / length(columns))
    return mean(L), (mean(L) - expected) / max(se, 1e-9)
end

# largest mean probability of a profile of width σ: probability 1 wherever the profile, cut at exp(-10), is not 0
reachable(σ) = mean(min(x, _BOX[1] - x)^2 + min(y, _BOX[2] - y)^2 < 10σ^2 for x in range(0, _BOX[1], 401)[1:400], y in range(0, _BOX[2], 401)[1:400])

@testset "Gaussian profile: density ϵ p, σ = $σ" for σ in (0.05, 0.1, 0.2, 0.4)
    Random.seed!(1)
    points = place_populations((E = 1500, I = 1500), collect(_BOX))
    for p in (0.01, 0.1, 0.4, 0.79), ϵ in (0.1, 0.5, 1.0)
        target = p * ϵ
        if target > 1.02 * reachable(σ)
            @test_throws ArgumentError connect(points; p, σ, ϵ)
            continue
        elseif target > 0.98 * reachable(σ)
            continue
        end
        (L, W, P), messages = connect(points; p, σ, ϵ)
        density, z = density_error(L, target)
        @test abs(z) < 5
        @test abs(mean(P) - target) < 0.05 * target + 0.002
        @test maximum(P) <= 1 && count(!=(0), W) == count(L)
        # the realised connections follow `P` (one Bernoulli draw per pair)
        @test abs(sum(L) - sum(Float64, P)) < 5 * sqrt(sum(x -> Float64(x) * (1 - x), P)) + 1
        # one message, and only if some pairs have probability 1
        @test length(messages) == (maximum(P) == 1)
        @test all(m -> occursin("E", m) && occursin("I", m) && occursin("p = $p", m), messages)
    end
end

@testset "Unsaturated profile: the plain formula" begin
    Random.seed!(2)
    box = (1.0f0, 1.0f0)
    points = place_populations((E = 200, I = 200), collect(box))
    (_, _, P), messages = connect(points; p = 0.02, σ = 0.1, box)
    @test isempty(messages)
    # γ = 1 / mean(g), with ∫ g = π σ² on a box much larger than σ; `gaussian_weight` approximates the exponential (1 %)
    d = [SNNModels.periodic_distance(a, b, collect(box)) for a in points.I, b in points.E]
    near = d .< 0.05
    @test P[near] ≈ 0.02 / (π * 0.1^2) .* exp.(-(d[near] ./ 0.1) .^ 2) rtol = 0.02
end

@testset "Autapses: probability 0" begin
    Random.seed!(3)
    points = place_populations((E = 300,), collect(_BOX))
    for spatial in ((type = :gaussian, σs = (E = (0.2, 0.2),)), (type = :critical_distance, dc = 0.1, p_long = (E = 0.5,)))
        L, _, P = SNNModels.compute_connections(:E, :E, points; conn = (p = 0.1,), dist = _WEIGHTS, spatial = (; spatial..., ϵ = 1.0, grid_size = collect(_BOX)))
        @test all(i -> !L[i, i] && P[i, i] == 0, 1:300)
        @test abs(mean(P) * 300 / 299 - 0.1) < 0.01
    end
end

@testset "Critical distance: density ϵ p or an error" begin
    Random.seed!(4)
    points = place_populations((E = 1500, I = 1500), collect(_BOX))
    critical(; p, dc, pl, ϵ = 1.0) = connect(points; p, ϵ, type = :critical_distance, dc, p_long = (E = pl,))
    # dc = 0.3 is more than half of the short side: the disc meets its periodic image
    for (p, dc, pl, ϵ) in ((0.05, 0.1, 0.5, 1.0), (0.1, 0.1, 0.4, 0.5), (0.3, 0.3, 0.3, 1.0), (0.3, 0.2, 0.0, 0.5))
        (L, W, P), messages = critical(; p, dc, pl, ϵ)
        _, z = density_error(L, p * ϵ)
        @test abs(z) < 5
        @test isempty(messages) && maximum(P) <= 1
        near = [SNNModels.periodic_distance(a, b, collect(_BOX)) < dc for a in points.I, b in points.E]
        @test abs(sum(P[.!near]) / length(P) - pl * p * ϵ) < 0.03 * p * ϵ + 1e-3        # share of the long-range connections
    end
    message = try critical(p = 0.5, dc = 0.1, pl = 0.1); "" catch err; sprint(showerror, err) end
    # largest p with (1 - pl) γs p <= 1, γs = A / (π dc²)
    @test occursin("$(round(π * 0.1^2 / prod(_BOX) / 0.9, digits = 3))", message)
    @test_throws ArgumentError critical(p = 0.9, dc = 0.2, pl = 1.0)                       # long range above 1
end

@testset "Wrong input" begin
    points = place_populations((E = 20, I = 20), [1.0f0, 1.0f0])
    @test_throws ArgumentError connect(points; p = 0.1, σ = 0.1, box = (1.0f0, 1.0f0), type = :gauss)
    @test_throws ArgumentError connect(points; p = 1.1, σ = 1.0, box = (1.0f0, 1.0f0))
    @test_throws ArgumentError connect(points; p = 0.8, σ = 1.0, ϵ = 2.0, box = (1.0f0, 1.0f0))
    @test_throws ArgumentError connect(points; p = -0.1, σ = 1.0, box = (1.0f0, 1.0f0))
    @test_throws ArgumentError connect(points; p = NaN, σ = 1.0, box = (1.0f0, 1.0f0))
    @test_throws ArgumentError connect(points; p = 0.1, σ = 0.0, box = (1.0f0, 1.0f0))
    @test_throws ArgumentError connect(points; p = 0.1, σ = 1e-5, box = (1.0f0, 1.0f0))        # narrower than the grid can resolve
    @test sum(connect(points; p = 0.0, σ = 0.1, box = (1.0f0, 1.0f0))[1][1]) == 0
end

@testset "Box sizes in Float32, Float64 and integers" begin
    draw(box) = (Random.seed!(5); points = place_populations((E = 30, I = 30), box);
                 L = SNNModels.compute_connections(:E, :I, points; conn = (p = 0.1,), dist = _WEIGHTS,
                                                   spatial = (type = :gaussian, σs = (E = (0.2, 0.2),), ϵ = 1.0, grid_size = box))[1]; (points, L))
    reference, L = draw([1.0f0, 1.0f0])
    @test eltype(reference.E) == Vector{Float32}
    for box in ([1.0, 1.0], [1, 1])
        points, L2 = draw(box)
        @test points == reference && eltype(points.E) == Vector{Float32} && L2 == L
    end
    a, b = [0.05f0, 0.0f0], [0.95f0, 0.0f0]
    @test SNNModels.periodic_distance(a, b, 1.0) ≈ SNNModels.periodic_distance(a, b, 1.0f0) ≈ 0.1
end
true
