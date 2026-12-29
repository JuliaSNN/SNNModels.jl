#=
Synapses without transmission delay give the results recorded before the rules read the spikes at their arrival.

Inputs    `test/data/arrival/no_delay_digests.txt`, written by `make_no_delay_digests.jl` with the package at the commit named there: for every rule and
          precision a SHA-256 of the bits of the results, and three numbers.
Outputs   tests: on the processor type of the file the bits are the same. On another one the compiler may round differently: the numbers are compared.
          Those of `vSTDPDenseParameter` are always compared as numbers.
=#
@isdefined(reference_run) || include("reference.jl")
using SHA

const DIGESTS = joinpath(@__DIR__, "..", "data", "arrival", "no_delay_digests.txt")

digest(arrays...) = bytes2hex(sha256(reduce(vcat, [collect(reinterpret(UInt8, vec(Array(x)))) for x in arrays])))
summary_numbers(W, ρ, g) = Float64.((sum(W), sum(ρ), sum(g)))

# one synapse driven by the protocol, without delay
function rule_run(ltp, stp, FT, dt)
    c = make_synapse(FT, initial_weights(), nothing, dt; ltp, stp)
    g = drive!(c, test_protocol(dt; delay = 0))
    W, ρ = final_weights(c), final_efficacies(c)
    return digest(W, ρ, g), summary_numbers(W, ρ, g)
end

# recurrent network with long-term, short-term and inhibitory plasticity, through `train!`: spikes and weights
function network_run()
    Random.seed!(11)
    E, I = IF(N = 80, name = "E"), IF(N = 20, name = "I")
    layer(target, seed) = Stimulus(PoissonLayer(10Hz, N = 400), target, :ge; conn = (p = 0.1, μ = 3.0))
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.2, μ = 1.0), LTPParam = STDPGerstner(A_pre = 1e-2, A_post = -1e-2), STPParam = MarkramSTPParameterEvent())
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 1.0), LTPParam = STDPTriplet())
    IE = SpikingSynapse(I, E, :gi; conn = (p = 0.2, μ = 2.0), LTPParam = iSTDPRate(r = 5Hz))
    monitor!(E, [:fire]; monitor_rate = 200Hz, monitor_time = 300ms)
    train!([E, I], [EE, EI, IE], [layer(E, 1), layer(I, 2)]; duration = 300ms, dt = 0.125f0)
    W, spikes = [EE.W; EI.W; IE.W], reduce(vcat, spiketimes(E); init = Float32[])
    return digest(W, EE.ρ, spikes), summary_numbers(W, EE.ρ, spikes)
end

function all_runs()
    runs = Pair{String,Any}["network" => network_run()]
    for FT in (Float32, Float64), dt in (0.1, 0.125)
        append!(runs, ["$name $FT $dt" => rule_run(ltp, no_short_term_rule, FT, dt) for (name, ltp) in LONG_TERM_RULES])
        append!(runs, ["$name $FT $dt" => rule_run(no_rule, stp, FT, dt) for (name, stp) in SHORT_TERM_RULES])
    end
    return runs
end

# file: a line `# cpu <name>`, then `key | digest | three numbers`
function read_digests(path)
    lines = readlines(path)
    cpu = split(only(filter(startswith("# cpu"), lines)))[3]
    records = map(filter(!startswith("#"), lines)) do line
        key, hash, numbers = strip.(split(line, "|"))
        String(key) => (String(hash), Tuple(parse.(Float64, split(numbers))))
    end
    return cpu, Dict(records)
end

if !@isdefined(WRITE_DIGESTS)                                     # set by the script that writes the file
    @testset "results without delay" begin
        cpu, recorded = read_digests(DIGESTS)
        runs = all_runs()
        @test length(recorded) == length(runs)
        @testset "$key" for (key, (hash, numbers)) in runs
            if startswith(key, "vSTDPDenseParameter")             # its vectorised loops are rounded according to the version of the compiler too
                @test all(isapprox.(numbers, recorded[key][2]; rtol = occursin("Float32", key) ? 3e-5 : 1e-10))
            elseif Sys.CPU_NAME == cpu
                @test hash == recorded[key][1]
            elseif key != "network"                               # a recurrent network amplifies a different last bit
                @test all(isapprox.(numbers, recorded[key][2]; rtol = 1e-3))
            end
        end
    end
end
