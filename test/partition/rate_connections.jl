#=
Connections of rate units in partitions: spikes -> rates, rates -> rates with their weight update, rates -> spikes.

Inputs    `mixed_network`: spiking and rate populations joined in both directions, with delays and plasticity.
Outputs   tests: spikes, states, weights and records equal the serial run for every number of partitions, with contiguous and scattered neurons, also after
          `gather!`, a new partition, a late start and a reset of the clock; no byte is allocated per step.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")

const LINKS = (
    "spikes to rates" => (:spikes_to_rates,),
    "rates to rates" => (:rates,),
    "rates to spikes" => (:rates_to_spikes,),
    "all connections" => (:spikes_to_rates, :rates, :rates_to_spikes),
)

# A partitioned run must be able to fail: the rate units move, and the connections change what they do.
input_of(net, name) = net.P[findfirst(p -> p.name == name, net.P)]

@testset "partitioned == serial: $name, $(plastic ? "train!" : "sim!")" for (name, links) in LINKS, plastic in (false, true)
    build() = mixed_network(; links)
    for owners in (nothing, random_owners, interleaved_owners, descending_owners)
        A = test_exact(build; plastic, owners)
        unlinked = run_serial!(mixed_network(; links = ()); plastic)
        :spikes_to_rates in links && @test input_of(A, "X").x != input_of(unlinked, "X").x && input_of(A, "S").x != input_of(unlinked, "S").x
    end
end

@testset "the weights of the rates change, in both precisions" begin
    for FT in (Float32, Float64), owners in (nothing, random_owners)
        build() = mixed_network(; links = (:spikes_to_rates, :rates), FT, lr = 1e-2)
        A = test_exact(build; plastic = true, owners)
        XX(net) = net.C[findfirst(c -> c.name == "XX", net.C)]
        @test eltype(XX(A).W) === FT && count(XX(A).W .!= XX(build()).W) > 0.9 * length(XX(A).W)
        @test all(isfinite, XX(A).W)
    end
end

@testset "rates onto dendrites and relays" begin
    function with_rates(net, targets...)
        S = SigmoidRate(; N = 100, name = "S", param = SigmoidRateParameter(θ = 0.5))
        S.x .= randn(100)
        links = [RateSpikeSynapse(S, net.P[1], target...; conn = (p = 0.3, μ = 5.0), name = "S $target") for target in targets]
        back = SpikeRateSynapse(net.P[1], S; μ = 1.0, p = 0.2, name = "back")
        return network([S, net.P...], [net.C..., links..., back], net.S), S
    end
    # the monitored population stays the first one of the comparison
    reordered((net, S)) = network([net.P[2:end]..., S], net.C, net.S)
    for owners in (nothing, random_owners)
        test_exact(() -> reordered(with_rates(tripod_network(), (:glu, :d1), (:gaba, :s))); owners)
        test_exact(() -> reordered(with_rates(relay_network(:layer), (:g,))); owners)
    end
end

# The receptors `:r1`, `:r2` of a population with alpha receptors are row views of one matrix: the connection must write into the receptor, not a copy.
@testset "rates onto receptors that are views: $name" for (name, kind, target, μ) in (
    ("GLIF :r1", :glif, (:r1,), 100.0), ("GLIF :r2", :glif, (:r2,), 50.0), ("soma", :tripod_soma, (:r1, :s), 300.0), ("dendrite", :tripod, (:r2, :d1), 100.0))
    function inputs(E)
        S = SigmoidRate(; N = 100, name = "S", param = SigmoidRateParameter(θ = 0.5))
        S.x .= randn(100)
        return [S, RateSpikeSynapse(S, E, target...; conn = (p = 0.3, μ), name = "S $target")]
    end
    build() = alpha_network(kind, inputs)
    @test build().C[end].g isa SubArray

    silent = run_serial!(alpha_network(kind, E -> []))
    for owners in (nothing, random_owners, interleaved_owners)
        A = test_exact(build; owners)
        # the input has an effect
        @test length(fire_events(A.P[1])[1]) > 10 + length(fire_events(silent.P[1])[1])
        @test A.P[1].records[first(A.P[1].records[:data])] != silent.P[1].records[first(A.P[1].records[:data])]
    end
    @test partitioned_bytes(build(), false; owners = random_owners) == 0
end

# A rate population that no connection reads, and that is only the postsynaptic side of a learning `RateSynapse`: its rates are used by the weight update
# alone, which `sim!` does not run, so they are exchanged in `train!` only.
@testset "a rate population read only by the learning rule" begin
    function one_way()
        Random.seed!(1)
        X, Y = Rate(; N = 96, name = "X"), Rate(; N = 96, name = "Y")
        X.I .= 1
        Y.I .= 1
        foreach(p -> monitor!(p, [:x, :r]; SAMPLE_SIZE...), (X, Y))
        return network([X, Y], [RateSynapse(X, Y; μ = 1.0, p = 0.2, name = "XY")])
    end
    for owners in (nothing, random_owners), nparts in (2, 3)
        A = run_serial!(one_way(); chunks = [100.0f0], plastic = true)
        B = one_way()
        pm = run_partitions!(B, nparts; chunks = [100.0f0], plastic = true, assignment = assign(B, nparts, owners))
        @test isempty(differences(A, B, pm))

        # the weights learn from the rates of Y, which only the rule reads; Y moves with them
        @test A.C[1].W != one_way().C[1].W
        @test PSM.merged_weights(pm, 1) == A.C[1].W
    end
end

# A turnover event in a step in which the weights of `RateSynapse` are updated: the update of the columns is run after the connections of the step, also at
# the steps of the events (every 10 steps here).
@testset "turnover and the weight update of rates in the same step" begin
    function with_turnover()
        net = mixed_network()
        EE = net.C[findfirst(c -> c.name == "EE", net.C)]
        push!(net.C, MetaPlasticity(ActivityDependentTurnover(τ = 1.0f0, fraction = 0.02f0, τpre = 20.0f0, τpost = 30.0f0, μ = 1.0f0), EE))
        return net
    end
    for owners in (nothing, random_owners)
        A = test_exact(with_turnover; plastic = true, owners, counts = (2, 3))
        # the events moved synapses, and the rates learned
        EE = A.C[findfirst(c -> c.name == "EE", A.C)]
        @test EE.I != with_turnover().C[findfirst(c -> c.name == "EE", A.C)].I
        XX = A.C[findfirst(c -> c.name == "XX", A.C)]
        @test XX.W != with_turnover().C[findfirst(c -> c.name == "XX", A.C)].W
    end
end

@testset "columns updated by the partitions" begin
    for (colptr, nparts) in ((Int32[1, 3, 3, 10, 11], 2), (Int32[1, 1, 1], 3), (Int32[1, 100, 101], 4), (Int32.(1:7:701), 8))
        columns = PSM._balanced_columns(colptr, nparts)
        @test length(columns) == nparts && reduce(vcat, columns) == 1:length(colptr)-1
    end
    @test maximum(length, PSM._balanced_columns(Int32.(1:7:701), 8)) <= 14
end

# A population of a user with rates, defined outside the package.
module UserRates
using SNNModels, Random
using SNNModels: @snn_kw, AbstractPopulation, AbstractPopulationParameter
struct LinearParameter <: AbstractPopulationParameter end
@snn_kw mutable struct Linear{VFT = Vector{Float32}} <: AbstractPopulation
    id::String = randstring(12)
    name::String = "Linear"
    param::LinearParameter = LinearParameter()
    N::Int32 = 100
    r::VFT = zeros(Float32, N)
    output::VFT = zeros(Float32, N)
    g::VFT = zeros(Float32, N)
    records::Dict = Dict()
end
function SNNModels.integrate!(p::Linear, ::LinearParameter, dt::Float32)
    for i in 1:p.N
        p.r[i] += dt * (0.1f0 - p.r[i] + 0.1f0 * p.g[i])
        p.g[i] = 0
    end
end
SNNModels.synaptic_target(targets::Dict, p::Linear, sym, target) = (targets[:sym] = :g; (p.g, p.r))
SNNModels.synaptic_target(targets::Dict, p::Linear) = SNNModels.synaptic_target(targets, p, :g, nothing)

# The same population with the form of `synaptic_target` that has no name only, which a connection built from `(pre, post)` uses
@snn_kw mutable struct Unnamed{VFT = Vector{Float32}} <: AbstractPopulation
    id::String = randstring(12)
    name::String = "Unnamed"
    param::LinearParameter = LinearParameter()
    N::Int32 = 100
    r::VFT = zeros(Float32, N)
    output::VFT = zeros(Float32, N)
    g::VFT = zeros(Float32, N)
    records::Dict = Dict()
end
SNNModels.integrate!(p::Unnamed, param::LinearParameter, dt::Float32) = SNNModels.integrate!(Linear(; p.id, p.name, p.N, p.r, p.g), param, dt)
SNNModels.synaptic_target(targets::Dict, p::Unnamed) = (targets[:sym] = :g; (p.g, p.r))
end

@testset "a rate population of a user" begin
    build() = begin
        Random.seed!(1)
        E, L, X = IF(; N = 100, name = "E"), UserRates.Linear(; N = 200, name = "L"), Rate(; N = 200, name = "X")
        monitor!(E, :fire; RATE_SIZE...)
        monitor!(L, [:r]; SAMPLE_SIZE...)
        input = PoissonStimulus(E, :ge; param = PoissonFixed(rate = 4kHz, μ = 3.0f0))
        return network([E, L, X], [RateSynapse(L, X; μ = 1.0, p = 0.2, name = "LX"), RateSynapse(X, L; μ = 1.0, p = 0.2, name = "XL"),
                                   SpikeRateSynapse(E, L; μ = 1.0, p = 0.2, name = "EL")], [input])
    end
    @test_throws "declare `sends = SNNModels.SendsValues(:r)`" partition(build()..., 2; dt = PDT)
    @eval SNNModels.partition_layout(::UserRates.Linear) = PartitionLayout(; sends = SNNModels.SendsValues(:r))
    Base.invokelatest() do
        for owners in (nothing, random_owners)
            test_exact(build; plastic = true, owners)
        end
    end
end

@testset "a population of a user whose target can be found without a name only" begin
    @eval SNNModels.partition_layout(::UserRates.Unnamed) = PartitionLayout(; sends = SNNModels.SendsValues(:r))
    Base.invokelatest() do
        L, X, E = UserRates.Unnamed(; N = 64, name = "L"), Rate(; N = 64, name = "X"), IF(; N = 64, name = "E")
        for c in (RateSynapse(X, L; μ = 1.0, p = 0.2, name = "XL"), SpikeRateSynapse(E, L; μ = 1.0, p = 0.2, name = "EL"))
            error = try
                partition(network([L, X, E], [c])..., 2; dt = PDT)
                nothing
            catch e
                e
            end
            @test error isa ArgumentError
            @test occursin("connection $(c.name)", error.msg) && occursin("`SNNModels.synaptic_target(targets::Dict, post::Unnamed, sym::Symbol, target)`", error.msg)
        end
    end
end

@testset "a population that does not send its rates is named" begin
    P, X = InhomogeneousPoisson(N = 64, name = "source", param = InhomogeneousPoissonParam(r0 = 20Hz)), Rate(N = 64)
    PX = RateSynapse(P, X; conn = ones(Float32, 64, 64), name = "PX")
    @test_throws "connection PX (RateSynapse) reads the rates of the population source" partition(network([P, X], [PX])..., 2; dt = PDT)
end

# Run `chunks` in partitions, written back and partitioned in another way between two runs; the last one is serial. `reset`: with the clock set to 0.
function changing_partitions!(net, chunks; plastic, clock, dt, reset = false)
    for (k, (duration, owners, nparts)) in enumerate(zip(chunks, (random_owners, nothing, descending_owners), (3, 2, 5)))
        k > 1 && reset && reset_time!((; pop = net.P, syn = net.C, stim = net.S, time = clock))
        k == length(chunks) && return run_serial!(net; chunks = [duration], plastic, dt, time = clock)
        gather!(run_partitions!(net, nparts; chunks = [duration], plastic, dt, time = clock, assignment = assign(net, nparts, owners)))
    end
end

# Records, states and weights of two models that have both been written back.
function whole_differences(A, B)
    out = record_differences(A, B)
    for (p, q) in zip(A.P, B.P), f in (:x, :r, :g, :v, :w, :fire)
        hasfield(typeof(p), f) && note!(out, "$(p.name).$f", getfield(p, f), getfield(q, f))
    end
    foreach((c, d) -> hasfield(typeof(c), :W) && note!(out, "$(c.name).W", c.W, d.W), A.C, B.C)
    return out
end

@testset "written back, partitioned again, from $(start / 1000) s, dt = $dt, reset: $reset" for start in (0.0, 2100e3), dt in TIME_STEPS, reset in (false, true)
    chunks = [20.0, 20.0, 15.0]
    for plastic in (false, true), (_, links) in LINKS
        A, clock = mixed_network(; links), Time(start; dt)
        for (k, duration) in enumerate(chunks)
            k > 1 && reset && reset_time!((; pop = A.P, syn = A.C, stim = A.S, time = clock))
            run_serial!(A; chunks = [duration], plastic, dt, time = clock)
        end
        B = mixed_network(; links)
        changing_partitions!(B, chunks; plastic, clock = Time(start; dt), dt, reset)
        @test whole_differences(A, B) == String[]
    end
end

@testset "a reset without writing back" begin
    links, chunks = last(last(LINKS)), (30.0, 20.0)
    A, clock = mixed_network(; links), Time()
    run_serial!(A; chunks = [chunks[1]], plastic = true, time = clock)
    reset_time!((; pop = A.P, syn = A.C, stim = A.S, time = clock))
    run_serial!(A; chunks = [chunks[2]], plastic = true, time = clock)

    B, clock = mixed_network(; links), Time()
    pm = partition(B..., 3; dt = PDT, time = clock)
    train!(pm, chunks[1]; workers = available_workers(3), pin = false)
    reset_time!((; pop = B.P, syn = B.C, stim = B.S, time = clock))
    train!(pm, chunks[2]; workers = available_workers(3), pin = false)
    @test differences(A, B, pm) == String[]
end

@testset "bytes per step: $name" for (name, links) in LINKS
    for plastic in (false, true), owners in (nothing, random_owners)
        @test (plastic, partitioned_bytes(mixed_network(; links), plastic; owners)) == (plastic, 0)
    end
end
