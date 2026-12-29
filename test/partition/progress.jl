#=
The progress bar of a partitioned run: the firing rates and the time that the serial bar shows.

Inputs    networks that record `:fire`, run with `pbar = true` in the serial loop and in partitions, their text on `stderr`.
Outputs   tests: the last text of the bar (running rates of every population, time of the model) equals the serial one; the options that are refused.

The running rate is an average over all the steps of a run, so its last value depends on the spikes of every step and every neuron.
=#
@isdefined(test_exact) || include("helpers.jl")

# Text that `run` writes on `stderr`.
function text_on_stderr(run)
    path = tempname()
    open(path, "w") do io
        redirect_stderr(run, io)
    end
    text = read(path, String)
    rm(path)
    return text
end

# The last rate of every population, and the last time, that the bar showed: "E rate =  0.71Hz" ... "Time = 0.02s".
function last_bar(text)
    rates = Dict(m[1] => m[2] for m in eachmatch(r"(\w+) rate =  ([\d.]+)Hz", text))
    times = [m[1] for m in eachmatch(r"Time = ([\d.]+)s", text)]
    return (; rates, time = isempty(times) ? nothing : last(times))
end

network_with_rules() = ei_network(; delay = :het, ltp = STDPGerstner(), stimuli = (E, I) -> [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 3kHz)),
                                                                                         poisson_layers(E, I, :ge)...])

# Bars of runs one after the other, at the times `start`; `reset`: the clock goes back to 0 between the runs. `partitions(net, clock)` gives the model
# to run (or nothing: the serial loop).
function bars_of_runs(build; start = 0.0, dt = PDT, plastic = false, reset = false, nparts = nothing, assignment = nothing, durations = (10.0f0, 6.0f0))
    net, clock = build(), Time(start; dt)
    run = plastic ? train! : sim!
    pm = nparts === nothing ? nothing : partition(net.P, net.C, net.S, nparts; dt, time = clock, assignment)
    return map(enumerate(durations)) do (k, duration)
        k > 1 && reset && reset_time!((; pop = net.P, syn = net.C, stim = net.S, time = clock))
        last_bar(text_on_stderr() do
            pm === nothing ? run(net.P, net.C, net.S; dt, duration, time = clock, pbar = true) :
                             run(pm, duration; pbar = true, workers = available_workers(nparts), pin = false)
        end)
    end
end

@testset "bar of $nparts partitions equals the serial bar, dt = $dt, $(plastic ? "train!" : "sim!"), $(owners === nothing ? "contiguous" : "scattered")" for
        nparts in (1, 2, 3, 8), dt in TIME_STEPS, plastic in (false, true), owners in (nothing, random_owners)
    nparts == 1 && owners !== nothing && continue
    assignment = owners === nothing ? nothing : assign(network_with_rules(), nparts, owners)
    serial = bars_of_runs(network_with_rules; dt, plastic)
    @test all(bar -> length(bar.rates) == 2 && bar.time !== nothing, serial)
    @test bars_of_runs(network_with_rules; dt, plastic, nparts, assignment) == serial
end

@testset "bar from $(start / 1000) s, dt = $dt, clock reset between the runs: $reset" for start in (0.0, 2100e3), dt in TIME_STEPS, reset in (false, true)
    serial = bars_of_runs(network_with_rules; start, dt, plastic = true, reset)
    @test bars_of_runs(network_with_rules; start, dt, plastic = true, reset, nparts = 3, assignment = nothing) == serial
    @test bars_of_runs(network_with_rules; start, dt, plastic = true, reset, nparts = 1) == serial
    start > 0 && !reset && @test startswith(last(serial).time, "2100.")
end

@testset "a run without the bar writes nothing" begin
    net = network_with_rules()
    pm = partition(net.P, net.C, net.S, 3; dt = PDT)
    @test isempty(text_on_stderr(() -> sim!(pm, 5.0f0; workers = available_workers(3), pin = false)))
end

@testset "bar after gather! and a serial continuation" begin
    serial = last_bar(text_on_stderr() do
        net = network_with_rules()
        sim!(net.P, net.C, net.S; dt = PDT, duration = 10.0f0)
        sim!(net.P, net.C, net.S; dt = PDT, duration = 8.0f0, pbar = true, time = Time(10.0; dt = PDT))
    end)
    gathered = last_bar(text_on_stderr() do
        net, clock = network_with_rules(), Time()
        pm = partition(net.P, net.C, net.S, 3; dt = PDT, time = clock)
        sim!(pm, 10.0f0; workers = available_workers(3), pin = false)
        gather!(pm)
        sim!(net.P, net.C, net.S; dt = PDT, duration = 8.0f0, pbar = true, time = clock)
    end)
    @test gathered == serial
end

@testset "the bar needs the spikes of every step: refused with an exchange period" begin
    net = ei_network(; delay = 8)
    pm = partition(net.P, net.C, net.S, 2; dt = PDT, exchange = :block)
    @test_throws "pbar" sim!(pm, 8.0f0; pbar = true, workers = 1)
    @test PSM.get_time(pm.time) == 0                         # nothing ran
    sim!(pm, 8.0f0; workers = 1)                             # and the model is still usable
end
