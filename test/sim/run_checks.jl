# Checks at the start of a run, and the firing rate of the progress bar.
using SNNModels, Test, Random
@load_units

_message(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : string(typeof(e)); end

@testset "One object twice in a run" begin
    E, I = IF(N = 2, name = "E"), IF(N = 2, name = "I")
    EI = SpikingSynapse(E, I, :ge; conn = (p = 1.0, μ = 1.0), name = "EI")
    stim = Stimulus(PoissonFixed(rate = 1kHz), E, :ge; name = "noise")
    none = SNNModels.AbstractStimulus[]
    for run! in (sim!, train!)
        @test occursin("`E`", _message(() -> run!([E, E])))
        @test occursin("`EI`", _message(() -> run!([E, I], [EI, EI])))
        @test occursin("`noise`", _message(() -> run!([E, I], [EI], [stim, stim])))
        model = compose(; E, I, EI, stim, silent = true)
        @test occursin("`E`", _message(() -> run!(E; model)))
        @test get_time(model.time) == 0                         # refused before the first step
    end
    # one step per dt: v(10 ms) = El + (v0 - El) exp(-10 / 15)
    A = IF(N = 1, v = [-60.0f0])
    sim!(IF(N = 1); model = compose(; A, silent = true), duration = 10ms)
    @test A.v[1] ≈ -70 + 10 * exp(-10 / 15) atol = 0.05
end

@testset "A connection whose presynaptic population is not simulated" begin
    # three spikes in the last step of the first run; without the check they would reach I again in every step of the second
    E, I = Identity(N = 10, name = "E"), Identity(N = 1, name = "I")
    EI = SpikingSynapse(E, I, :g; conn = ones(Float32, 1, 10), name = "EI")
    s = SpikeTimeStimulusIdentity(E, :g; param = SpikeTimeParameter([1.0, 1.0, 1.0], [2, 5, 7]))
    model = compose(; E, I, EI, s, silent = true)
    sim!(model, 1ms)
    @test I.g[1] == 3
    rest = remove_element(remove_element(model, :s), :E)
    for run! in (sim!, train!)
        message = _message(() -> run!(rest, 5ms))
        @test occursin("`EI`", message) && occursin("presynaptic", message)
        @test occursin("`EI`", _message(() -> run!([I], [EI])))
    end
    @test get_time(rest.time) == 1ms
    sim!(remove_element(rest, :EI), 5ms)                        # without the synapse: no input after the three spikes
    @test I.g[1] == 0

    # rate connections read the rate of the population in the same way
    R, X = SigmoidRate(N = 4), IF(N = 4)
    RX = RateSpikeSynapse(R, X, :ge; conn = (p = 1.0, μ = 1.0))
    @test occursin("presynaptic", _message(() -> sim!([X], [RX])))
    @test sim!([R, X], [RX]) isa SNNModels.Time
end

@testset "Progress bar: firing rate in Hz" begin
    # last rate shown for each population, in the order of the populations
    function shown(P, dt, duration)
        path = tempname()
        open(path, "w") do io
            redirect_stdio(() -> sim!(P; duration, dt, pbar = true), stdout = io, stderr = io)
        end
        text = read(path, String)
        rates = [parse(Float64, m.captures[1]) for m in eachmatch(r"rate =\s+([-\d.e]+)\s*Hz", text)]
        return rates[(end-length(P)+1):end]
    end
    for (N, dt) in ((1000, 0.125), (4000, 0.125), (1000, 0.1), (1000, 1.0))
        Random.seed!(1)
        P = PoissonPopulation(N = N, param = PoissonParameter(50Hz)); monitor!(P, :fire)
        # 100 steps of average: the SD of the estimate is sqrt(50 Hz / (N * 200 steps * dt)): 1.4 Hz for 1000 neurons at 0.125 ms
        sd = sqrt(50e-3 / (N * 200 * dt)) * 1e3
        @test only(shown([P], dt, 1000.0)) ≈ 50 atol = 5sd + 0.01
    end
    # the average of a short run is that of its steps; populations with the same name have their own rates
    a = PoissonPopulation(N = 4000, param = PoissonParameter(200Hz)); b = PoissonPopulation(N = 4000, param = PoissonParameter(20Hz))
    foreach(p -> monitor!(p, :fire), (a, b))
    Random.seed!(2)
    rates = shown([a, b], 0.125, 5.0)
    @test rates[1] ≈ 200 atol = 20
    @test rates[2] ≈ 20 atol = 10
end
