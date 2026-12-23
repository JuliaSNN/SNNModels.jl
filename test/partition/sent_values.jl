#=
The vector that a population sends to the other partitions (`SendsValues`): what may write into it, and what may replace it.

Purpose   The partitions exchange the rates of a population from its field `r` (`value_exchange.jl`), posted after the integration of the step. A connection that
          adds into that very vector would make the partitions read other values than the serial loop; a population whose `integrate!` puts another vector in the
          field leaves the connections with the vector of the construction, which the partitions do not follow.
Inputs    user populations that declare `sends = SendsValues(:r)`: one that updates `r` in place, one that replaces it.
Outputs   tests: connections that write into the sent vector are refused at `partition`, naming both; a population that replaces the vector is
          refused at the end of the run, with what to do; the same populations with the target `g` and in-place updates equal the serial run.
=#
@isdefined(test_exact) || include("helpers.jl")

module SentVectors
using SNNModels, Random
using SNNModels: @snn_kw, AbstractPopulation, AbstractPopulationParameter

struct LinearParameter <: AbstractPopulationParameter end

# Rate units of a user: `r` is the output, `g` the input, `x` another vector; the targets are `r` (`:r`) and `g` (any other symbol).
@snn_kw mutable struct Relaxing{VFT = Vector{Float32},VBT = Vector{Bool}} <: AbstractPopulation
    id::String = randstring(12)
    name::String = "Relaxing"
    param::LinearParameter = LinearParameter()
    N::Int32 = 100
    r::VFT = zeros(Float32, N)
    x::VFT = zeros(Float32, N)
    g::VFT = zeros(Float32, N)
    fire::VBT = zeros(Bool, N)
    records::Dict = Dict()
end

# The same, but its update puts a new vector in `r`.
@snn_kw mutable struct Replacing{VFT = Vector{Float32},VBT = Vector{Bool}} <: AbstractPopulation
    id::String = randstring(12)
    name::String = "Replacing"
    param::LinearParameter = LinearParameter()
    N::Int32 = 100
    r::VFT = zeros(Float32, N)
    x::VFT = zeros(Float32, N)
    g::VFT = zeros(Float32, N)
    fire::VBT = zeros(Bool, N)
    records::Dict = Dict()
end

const Rates = Union{Relaxing,Replacing}

function SNNModels.integrate!(p::Relaxing, ::LinearParameter, dt::Float32)
    for i in 1:p.N
        p.r[i] += dt * (0.1f0 - p.r[i] + 0.1f0 * p.g[i])
        p.g[i] = 0
    end
end

function SNNModels.integrate!(p::Replacing, ::LinearParameter, dt::Float32)
    p.r = p.r .+ dt .* (0.1f0 .- p.r .+ 0.1f0 .* p.g)
    p.g .= 0
end

function SNNModels.synaptic_target(targets::Dict, p::Rates, sym, target)
    sym === :r ? (targets[:sym] = :r; (p.r, p.x)) : (targets[:sym] = :g; (p.g, p.r))
end
SNNModels.synaptic_target(targets::Dict, p::Rates) = SNNModels.synaptic_target(targets, p, :g, nothing)
SNNModels.partition_layout(::Rates) = PartitionLayout(; sends = SNNModels.SendsValues(:r), draws = SNNModels.NoDraws())
end

const RATE_USER_TYPES = (SentVectors.Relaxing, SentVectors.Replacing)

# The population of the user, a rate population X that it drives, and a Poisson source Q.
function sent_network(User; onto = :g, stimulus = nothing)
    Random.seed!(1)
    L, X = User(; N = 96, name = "L"), Rate(; N = 96, name = "X")
    Q = PoissonPopulation(; N = 96, name = "Q", param = PoissonParameter(100Hz))
    monitor!(L, [:r]; SAMPLE_SIZE...)
    monitor!(X, [:x, :r]; SAMPLE_SIZE...)
    stimuli = stimulus === nothing ? [] : [stimulus(L)]
    return network([L, X, Q], [SpikingSynapse(Q, L, onto; conn = (p = 0.2, μ = 1.0), name = "QL"), RateSynapse(L, X; μ = 1.0, p = 0.2, name = "LX")], stimuli)
end

refused_message(f) = try
    f()
    "no error"
catch e
    e isa ArgumentError ? e.msg : rethrow()
end

Base.invokelatest() do
    @testset "a connection that writes into the vector that is sent" begin
        # a synapse onto `r`, which the population sends
        message = refused_message(() -> partition(sent_network(SentVectors.Relaxing; onto = :r)..., 2; dt = PDT))
        @test occursin("connection QL (SpikingSynapse)", message) && occursin("the field `r` of the population L", message) && occursin("SendsValues(:r)", message)

        # the other vectors of the population are accepted
        @test partition(sent_network(SentVectors.Relaxing)..., 2; dt = PDT) isa PartitionedModel
    end

    @testset "a population of a user that updates the sent vector in place" begin
        for owners in (nothing, random_owners), nparts in (2, 3), plastic in (false, true)
            A = run_serial!(sent_network(SentVectors.Relaxing); plastic)
            B = sent_network(SentVectors.Relaxing)
            pm = run_partitions!(B, nparts; plastic, assignment = assign(B, nparts, owners))
            @test isempty(differences(A, B, pm))
            @test !allequal(A.P[1].r)
        end

        # a stimulus onto the sent vector runs before the integration, so that the values posted include it: it is accepted, and equals the serial run
        layer(L) = Stimulus(PoissonLayer(50Hz, N = 100), L, :r; conn = (p = 0.2, μ = 1.0), name = "layer")
        A = run_serial!(sent_network(SentVectors.Relaxing; stimulus = layer))
        B = sent_network(SentVectors.Relaxing; stimulus = layer)
        pm = run_partitions!(B, 3)
        @test isempty(differences(A, B, pm))
    end

    @testset "a population of a user that replaces the sent vector" begin
        for nparts in (2, 3), plastic in (false, true)
            net = sent_network(SentVectors.Replacing)
            pm = partition(net..., nparts; dt = PDT)
            err = try
                (plastic ? train! : sim!)(pm, 5.0; workers = available_workers(nparts), pin = false)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test occursin("population L puts another vector in its field `r`", err.msg) && occursin("update it in place", err.msg)

            # the models of the run cannot be used: the next run is refused
            @test_throws "stopped by an error" sim!(pm, 5.0; workers = 1, pin = false)
        end
    end
end
