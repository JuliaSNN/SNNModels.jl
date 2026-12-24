#=
`perturbation! = LocalPerturbation(f)` in runs with several partitions: every partition calls the function with its own pieces of the model.

Inputs    the test networks of `helpers.jl`, and functions that change the state, the weights, the stimuli or the parameters neuron by neuron, or that do not.
Outputs   tests: the partitioned run equals the serial run with the same function, also for what a partition holds in two places; a function that is not
          local, draws random numbers, or changes something that the partitions cannot follow is an error that names it.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")

# ---- tools ----------------------------------------------------------------------------------------------------------------------

# Whether the step at `t` is the first one of the time `at` (ms).
at_step(t, dt, at) = at - dt / 2 < t <= at + dt / 2

function serial_with(net, f; plastic, dt = PDT, chunks = [20.0f0], time = Time(; dt), continued = 0)
    for duration in chunks
        (plastic ? train! : sim!)(net.P, net.C, net.S; dt, duration, time, perturbation! = f)
    end
    continued > 0 && (plastic ? train! : sim!)(net.P, net.C, net.S; dt, duration = continued, time)
    return net
end

# `continued`: duration (ms) of a serial run without the function, after `gather!`.
function partitioned_with(net, nparts, f; plastic, dt = PDT, chunks = [20.0f0], continued = 0, kwargs...)
    time = Time(; dt)
    pm = partition(net.P, net.C, net.S, nparts; dt, time, kwargs...)
    for duration in chunks
        (plastic ? train! : sim!)(pm, duration; workers = available_workers(nparts), pin = false, perturbation! = f)
    end
    gather!(pm)
    continued > 0 && (plastic ? train! : sim!)(net.P, net.C, net.S; dt, duration = continued, time)
    return net
end

# The runs with `f` are equal, also in what follows them without the function, and `f` matters: the run without it is another one.
function test_local(build, f; modes = (false, true), counts = (2, 3, 5), dt = PDT, chunks = [12.0f0, 8.0f0], matters = true)
    for plastic in modes
        A = serial_with(build(), f; plastic, dt, chunks, continued = 5.0f0)
        @test !isempty(fire_events(A.P[1])[1])
        matters && @test !isempty(full_differences(A, serial_with(build(), nothing; plastic, dt, chunks, continued = 5.0f0)))
        for nparts in counts
            B = partitioned_with(build(), nparts, LocalPerturbation(f); plastic, dt, chunks, continued = 5.0f0)
            @test (plastic, nparts, full_differences(A, B)) == (plastic, nparts, String[])
        end
    end
    return nothing
end

plastic_net(; kwargs...) = ei_network(; delay = :het, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(), μ_layer = 5.0, kwargs...)

# ---- the wrapper ----------------------------------------------------------------------------------------------------------------

@testset "the wrapper is the function, in a serial run too" begin
    seen = []
    q = LocalPerturbation((; P, t, kwargs...) -> (push!(seen, t); P[1].v .-= 0.1f0))
    A = serial_with(plastic_net(), q; plastic = true, chunks = [2.0f0])
    B = serial_with(plastic_net(), q.f; plastic = true, chunks = [2.0f0])
    @test length(seen) == 2 * round(Int, 2 / PDT) && full_differences(A, B) == String[]
end

@testset "declared in one line, as in the docstring" begin
    hyperpolarise = LocalPerturbation((; P, t, _...) -> (3 <= t < 9 && (P[1].v .-= 0.1f0)))
    A = serial_with(plastic_net(), hyperpolarise; plastic = false)
    B = partitioned_with(plastic_net(), 3, hyperpolarise; plastic = false)
    @test full_differences(A, B) == String[]
    @test !isempty(full_differences(A, serial_with(plastic_net(), nothing; plastic = false)))
end

@testset "what the function is given" begin
    # the empty stimulus, which the partitions do not hold, keeps its position
    function build()
        net = plastic_net()
        return merge(net, (; S = PSM.AbstractStimulus[net.S[1], EmptyStimulus(), net.S[2]]))
    end
    lock_of_log, log = ReentrantLock(), []
    note = LocalPerturbation(function (; P, C, S, t, dt, start_time)
        lock(() -> push!(log, (t, dt, start_time, typeof(P), typeof(C), typeof(S), map(length, (P, C, S)), S[2] isa EmptyStimulus,
                              [p.name for p in P], [c.name for c in C], P[1].N)), lock_of_log)
    end)
    for dt in TIME_STEPS, start in (0.0, 2100e3)
        A, B = build(), build()
        sim!(A.P, A.C, A.S; dt, duration = Float32(20dt), time = Time(start; dt), perturbation! = note)
        serial = copy(log); empty!(log)
        pm = partition(B.P, B.C, B.S, 3; dt, time = Time(start; dt))
        sim!(pm, Float32(20dt); workers = available_workers(3), pin = false, perturbation! = note)
        partitioned = copy(log); empty!(log)

        sizes = unique(last.(partitioned))
        @test length(serial) == 20 && sum(length, (PSM._slices(300, 3, 16))) == 300 && issubset(length.(PSM._slices(300, 3, 16)), sizes)
        # every partition at every step, and the calls of the check at the first step
        for entry in serial
            same = count(x -> x[1:(end-1)] == entry[1:(end-1)], partitioned)
            @test entry[1] == 0 ? same > 3 : same == 3
        end
        @test Set(x[1:(end-1)] for x in partitioned) == Set(x[1:(end-1)] for x in serial)
    end
end

# ---- equal to the serial run ----------------------------------------------------------------------------------------------------

@testset "state of the neurons, dt = $dt" for dt in TIME_STEPS
    test_local(plastic_net, (; P, kwargs...) -> (P[1].v .= min.(P[1].v, -52.0f0)); dt)
    test_local(plastic_net, (; P, t, kwargs...) -> (3 < t < 9 && (P[1].v .-= 0.05f0)); dt)
end

@testset "at time 0, before the first sample" begin
    function first_sample(; P, t, kwargs...)
        t == 0 && (P[1].v .-= 3.0f0)
    end
    test_local(plastic_net, first_sample; modes = (true,))
end

@testset "dendritic conductances of a Tripod" begin
    function reset_dendrites!(; P, t, kwargs...)
        for p in P
            20 < t < 24 && hasproperty(p, :v_s) || continue
            p.synvars_d1.g .= 0
            p.synvars_d2.h .= 0
        end
    end
    test_local(tripod_network, reset_dendrites!; counts = (2, 5), chunks = [60.0f0, 40.0f0])
end

@testset "weights at a given time" begin
    scale!(; C, t, dt, kwargs...) = at_step(t, dt, 6.0) && (C[1].W .*= 1.5f0; C[3].W .*= 0.5f0)
    test_local(plastic_net, scale!)
    test_local(() -> plastic_net(; ltp = vSTDPParameter()), scale!; modes = (true,))
    normalised() = plastic_net(; meta = EE -> [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 3ms))])
    test_local(normalised, scale!; modes = (true,))
    switch_off!(; C, t, dt, kwargs...) = at_step(t, dt, 6.0) && set_LTP!(C[1], false)
    test_local(plastic_net, switch_off!; modes = (true,))
end

@testset "a turnover rule moves the weights that the function changes" begin
    rewired() = plastic_net(; meta = EE -> [MetaPlasticity(RandomTurnover(τ = 5.0f0, threshold = 0.2f0, μ = 1.0f0), EE)])
    test_local(rewired, (; C, t, dt, kwargs...) -> (at_step(t, dt, 6.0) && (C[1].W .*= 1.5f0)); modes = (true,))
end

private_inputs(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 3kHz)), CurrentStimulus(E; param = CurrentNoise(E; I_base = 400.0, α = 0.5)),
                        PoissonStimulus(I, :ge; param = PoissonVariable(variables = Dict{Symbol,Any}(:r => 2kHz), rate = (t, v) -> v[:r])),
                        poisson_layers(E, I, :ge)...]

@testset "stimuli switched off or changed at a given time" begin
    build() = ei_network(; stimuli = private_inputs)
    changes = (
        "one Poisson input off" => S -> set_active!(S[1], false),
        "the layers off" => S -> foreach(s -> set_active!(s, false), S[4:5]),
        "rate" => S -> (S[1].param.rate = 1.0f0),
        "current" => S -> (S[2].param.I_base .= 0),
        "variable" => S -> (S[3].param.variables[:r] = 5.0),
        "weights of a layer" => S -> (S[4].W .*= 2),
    )
    @testset "$name" for (name, change!) in changes
        test_local(build, (; S, t, dt, kwargs...) -> (at_step(t, dt, 6.0) && change!(S)); modes = (false,), counts = (2, 3))
    end
end

# Neurons whose parameter can be replaced (`IZ` is a mutable population), or changed in place (`AdExParameter` is a mutable struct).
izhikevich_net(; kwargs...) = plastic_net(; excitatory = N -> IZ(; N, name = "E"), μ_layer = 8.0, kwargs...)
adaptive_net(param = N -> AdExParameter(); kwargs...) = plastic_net(; excitatory = N -> AdEx(; N, name = "E", param = param(N)), μ_layer = 60.0, kwargs...)

@testset "a list of spike times: $name" for (name, change!) in ("muted" => s -> (s.next_index[1] = -1), "shifted" => s -> (s.param.spiketimes .+= 3.0))
    build() = network([(Random.seed!(1); E = IF(; N = 200, name = "E"); monitor!(E, :fire; RATE_SIZE...); E)], [],
                      [Stimulus(SpikeTimeParameter(sort(rand(4000) .* 20), rand(1:50, 4000)), E, :ge; conn = (p = 0.2, μ = 2.0), N = 50)])
    test_local(build, (; S, t, dt, kwargs...) -> (at_step(t, dt, 6.0) && change!(S[1])); modes = (false,), counts = (3,))
end

@testset "a parameter that is replaced or changed" begin
    bursting = IZParameter(; a = 0.02, b = 0.2, c = -50, d = 2)
    test_local(izhikevich_net, (; P, t, dt, kwargs...) -> (at_step(t, dt, 6.0) && (P[1].param = bursting)))
    # one that is put back
    test_local(izhikevich_net, (; P, t, kwargs...) -> (P[1].param = 4 < t < 8 ? bursting : IZParameter()); modes = (false,), counts = (3,))
    test_local(adaptive_net, (; P, t, dt, kwargs...) -> (at_step(t, dt, 6.0) && (P[1].param.Vt = -53.0f0)); modes = (false,))
    # a rule
    slower(; C, t, dt, kwargs...) = at_step(t, dt, 6.0) && (C[1].LTPParam = STDPGerstner(; τpre = 5ms, A_post = 1.0f-3))
    test_local(plastic_net, slower; modes = (true,), counts = (2,))
end

@testset "a parameter with one value per neuron, changed in place" begin
    thresholds(N) = PSM.make_heterogeneous(AdExParameter(), N; Vt = PSM.Uniform(-53.0f0, -48.0f0))
    lower!(; P, t, dt, kwargs...) = at_step(t, dt, 6.0) && (P[1].param.Vt .-= 2)
    test_local(() -> adaptive_net(thresholds), lower!; modes = (false,))
end

# ---- what a partition holds in two places ---------------------------------------------------------------------------------------

@testset "random population $name, updated on a whole copy" for (name, source) in pairs(SOURCES)
    # the sample at time 0 is that of the slices
    build() = source_network(source; μ = 4.0)
    silence!(; P, t, kwargs...) = (t == 0 || 5 < t < 9) && (P[1].fire .= false)
    test_local(build, silence!; modes = (false,), counts = (3,), matters = false)
end

@testset "rate of a random population" begin
    one_rate!(; P, t, dt, kwargs...) = at_step(t, dt, 6.0) && (P[1].param = PoissonParameter(200Hz))
    test_local(() -> source_network(SOURCES.sparse), one_rate!)
    each_rate!(; P, t, dt, kwargs...) = at_step(t, dt, 6.0) && (P[1].param.rate .*= 3)
    test_local(() -> source_network(SOURCES.sparse_rates), each_rate!; modes = (false,))
    common!(; P, t, dt, kwargs...) = at_step(t, dt, 6.0) && (P[1].r .*= 2)
    test_local(() -> source_network(SOURCES.common_rate), common!; modes = (false,))
end

@testset "a recorded parameter of a population updated on a whole copy is refused" begin
    net = source_network(SOURCES.dense_rates)
    monitor!(net.P[1], [:rate]; variables = :param)
    pm = partition(net.P, net.C, net.S, 2; dt = PDT)
    @test_throws "param_rate" sim!(pm, 1.0f0; workers = 1, pin = false, perturbation! = LocalPerturbation((; kwargs...) -> nothing))
end

@testset "rates and the weights of a connection that learns" begin
    build() = (net = mixed_network(; lr = 1e-2); foreach(c -> c isa RateSynapse && monitor!(c, [:W]; SAMPLE_SIZE...), net.C); net)
    XX = findfirst(c -> c.name == "XX", build().C)
    @testset "$name" for (name, change!) in ("weights" => (P, C) -> (C[XX].W .*= 1.5f0), "rates" => (P, C) -> (P[2].x .= 0; P[2].r .= 0),
                                             "learning rate" => (P, C) -> (C[XX].param = PSM.RateSynapseParameter(; lr = 0.1f0)))
        for at in (0.0, 6.0)
            f(; P, C, t, dt, kwargs...) = at_step(t, dt, at) && change!(P, C)
            for plastic in (false, true)
                A = serial_with(build(), f; plastic)
                B = partitioned_with(build(), 3, LocalPerturbation(f); plastic)
                @test (plastic, at, full_differences(A, B)) == (plastic, at, String[])
                samples(net) = dense_samples(net.C[XX], :W)
                @test isequal(samples(A), samples(B))
            end
        end
    end
end

@testset "weights of a multi-receptor synapse" begin
    build() = alpha_network(:glif, E -> [SpikingSynapse(E, E; i = rand(1:160, 2000), j = rand(1:160, 2000), w = 30 .* randn(2000), receptor = rand(1:2, 2000),
                                                        delaytime = rand(1:9, 2000) .* PDT, name = "EE"),
                                         Stimulus(PoissonLayer(20Hz, N = 500), E, :r1; conn = (p = 0.1, μ = 300.0))])
    test_local(build, (; C, t, dt, kwargs...) -> (at_step(t, dt, 6.0) && (C[3].W .*= -1)); modes = (false,))
end

@testset "independent noise: the function acts on the slices" begin
    f = LocalPerturbation((; P, S, t, kwargs...) -> (t > 5 && (P[1].v .= -500.0f0; set_active!(S[2], false))))
    net = ei_network(; stimuli = private_inputs)
    pm = partition(net.P, net.C, net.S, 3; dt = PDT, streams = :independent)
    sim!(pm, 10.0f0; workers = available_workers(3), pin = false, perturbation! = f)
    @test net.P[1].v != fill(-500.0f0, 300)                                    # the original is not changed before `gather!`
    gather!(pm)
    @test all(<(5.15), fire_events(net.P[1])[1])
end

# ---- refused --------------------------------------------------------------------------------------------------------------------

# Text of the error of a partitioned run with `f`; the run must have changed nothing in the original network but its records.
function error_of(f; build = plastic_net, nparts = 3, plastic = true, exchange = :in_step, duration = 10.0f0)
    net = build()
    pm = partition(net.P, net.C, net.S, nparts; dt = PDT, exchange)
    try
        (plastic ? train! : sim!)(pm, duration; workers = available_workers(nparts), pin = false, perturbation! = f)
        return "no error"
    catch e
        return sprint(showerror, e)
    end
end
local_error(f; kwargs...) = error_of(LocalPerturbation(f); kwargs...)

@testset "a function that is not declared, or an exchange period" begin
    undeclared = error_of((; kwargs...) -> nothing)
    @test occursin("LocalPerturbation", undeclared) && occursin("3 partitions", undeclared)
    block = error_of(LocalPerturbation((; kwargs...) -> nothing); build = () -> ei_network(; delay = 8), plastic = false, exchange = :block)
    @test occursin(":block", block) && occursin("perturbation!", block)
end

# `from`: the function acts from this time on, or at every step
const NOT_LOCAL = (
    "mean of the potential" => ((P, C, S) -> (P[1].v .-= mean(P[1].v))) => "population E.v",
    "the first 50 neurons" => ((P, C, S) -> (P[1].v[1:50] .= 0)) => "population E.v",
    "size of the population" => ((P, C, S) -> (P[2].v .-= 1.0f0 / P[2].N)) => "population I.v",
    "sum of the weights" => ((P, C, S) -> (C[1].W ./= sum(C[1].W))) => "synapse EE.W",
    "a trace" => ((P, C, S) -> (C[1].LTPVars.tpost[1] = 1)) => "synapse EE.LTPVars.tpost",
    "weights of a stimulus" => ((P, C, S) -> (S[1].W ./= length(S[1].W))) => "stimulus",
    "order of the neurons" => ((P, C, S) -> (P[1].v .= cumsum(P[1].v) ./ 100)) => "population E.v",
)
@testset "not local: $name, from $from ms" for (name, (change!, field)) in NOT_LOCAL, from in (0.0, 5.0)
    text = local_error((; P, C, S, t, kwargs...) -> (t >= from && change!(P, C, S)))
    @test occursin(field, text) && occursin("LocalPerturbation", text)
end

@testset "not local: a parameter from the mean" begin
    @test occursin("population E.param.El", local_error((; P, t, kwargs...) -> (t >= 5 && (P[1].param.El = mean(P[1].v))); build = adaptive_net))
end

@testset "not local on a state that is the same in all neurons" begin
    # the mean of a slice is that of the population as long as all potentials are equal
    build() = (net = plastic_net(); net.P[1].v .= -60; net)
    @test occursin("population E.v", local_error((; P, kwargs...) -> (P[1].v .-= mean(P[1].v)); build))
end

@testset "random numbers, from $from ms" for from in (0.0, 5.0)
    text = local_error((; P, t, kwargs...) -> (t >= from && (P[1].v .+= randn(Float32, P[1].N))))
    @test occursin("random numbers", text)
    # also when they change nothing
    @test occursin("random numbers", local_error((; t, kwargs...) -> (t >= from && rand(); nothing)))
    # a generator of the function
    rng = Xoshiro(1)
    @test occursin("population E.v", local_error((; P, t, kwargs...) -> (t >= from && (P[1].v .+= randn(rng, Float32, P[1].N)))))
end

@testset "objects of the model that the function holds itself" begin
    net = plastic_net()
    pm = partition(net.P, net.C, net.S, 3; dt = PDT)
    E = net.P[1]
    run(f) = try
        sim!(pm, 5.0f0; workers = available_workers(3), pin = false, perturbation! = LocalPerturbation(f))
        "no error"
    catch e
        sprint(showerror, e)
    end
    @test occursin("P, C, S", run((; kwargs...) -> (E.v .-= 1)))
    v = E.v
    @test occursin("P, C, S", run((; P, kwargs...) -> (P[1].v .-= v[1])))
    # by a global variable, which cannot be seen before the run
    global GLOBAL_POPULATION = E
    @test occursin("P, C, S", run((; kwargs...) -> (GLOBAL_POPULATION.v .-= 1; nothing)))
end

@testset "one parameter object of two populations, changed in place" begin
    function build()
        param = AdExParameter()
        return network([AdEx(; N = 64, name, param) for name in ("A", "B")])
    end
    @test occursin("population B.param", local_error((; P, t, kwargs...) -> (t > 3 && (P[1].param.El -= 1)); build, nparts = 2))
end

@testset "an array or a component put in the place of another" begin
    @test occursin("in place", local_error((; P, t, kwargs...) -> (t > 3 && (P[1].v = P[1].v .- 1)); build = izhikevich_net))
    @test occursin("in place", local_error((; P, C, t, kwargs...) -> (t > 3 && (C[1] = C[2]))))
end

@testset "the spikes of a presynaptic population" begin
    @test occursin("fireJ", local_error((; C, t, kwargs...) -> (t > 3 && (C[1].fireJ .= true))))
end

@testset "input of a relay whose update follows the stimuli" begin
    text = local_error((; P, t, kwargs...) -> (t > 3 && (P[1].g .+= 1)); build = () -> relay_network(:layer), plastic = false)
    @test occursin("R", text) && occursin("Identity", text)
    # any writer other than a stimulus makes the update dense: the input is followed
    test_local(() -> relay_network(:mixed), (; P, t, kwargs...) -> (t > 3 && (P[1].g .+= 0.01f0)); modes = (false,), counts = (3,))
end

@testset "an error in the function stops all the workers" begin
    for from in (0.0, 5.0)
        @test occursin("my message", local_error((; P, t, kwargs...) -> (t >= from && error("my message"))))
        # in one partition only: the smaller one
        only_one(; P, t, kwargs...) = t >= 5 && P[1].N == length(last(PSM._slices(300, 3, 16))) && error("my message")
        @test occursin("my message", local_error(only_one))
    end
end

# ---- which changes are seen ----------------------------------------------------------------------------------------------------

@testset "a change is seen in a part of the entries" begin
    P = [IF(; N = 5000, name = "E"), GLIF(; N = 1000, param = GLIFParameter(1), synapse = alpha_synapse(3), name = "G"), IZ(; N = 200)]
    E, G, Z = P
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.02, μ = 1.0), LTPParam = STDPGerstner())
    print = PSM.Fingerprint([P; EE])
    # number of calls until a change that is made in every call is seen
    function calls_until_seen(change!; limit = 100)
        for k in 1:limit
            PSM._remember!(print)
            @test !PSM._has_changed(print)
            change!()
            PSM._has_changed(print) && return k
        end
        return limit + 1
    end

    @testset "$name at once" for (name, change!) in (
        "all neurons" => () -> (E.v .-= 1), "the first 50" => () -> (E.v[1:50] .+= 1), "50 neurons elsewhere" => () -> (E.v[1234:1283] .+= 1),
        "last neuron" => () -> (E.v[end] += 1), "sign" => () -> (E.v .*= -1), "one receptor, a row of a matrix" => () -> (G.receptors.r2 .+= 1),
        "50 neurons of a receptor" => () -> (G.receptors.r3[301:350] .+= 1), "weights" => () -> (EE.W .*= 1.5f0), "first trace" => () -> (EE.LTPVars.tpost[1] += 1),
        "parameter" => () -> (Z.param = IZParameter(; a = rand())))
        # wherever the reading starts
        @test all(_ -> calls_until_seen(change!) == 1, 1:50)
    end
    @testset "one neuron, repeated" for i in (2, 777, 4999)
        @test 1 <= calls_until_seen(() -> (E.v[i] += 1)) <= PSM._ENTRY_DISTANCE
    end
    # an array put in the place of another one between two calls is followed
    Z.v = copy(Z.v)
    @test calls_until_seen(() -> (Z.v .+= 1)) == 1
end

# ---- cost -----------------------------------------------------------------------------------------------------------------------

@testset "no perturbation, no allocation" begin
    @test partitioned_bytes(plastic_net(), true) == 0
end

@testset "a multi-receptor synapse, delays: $delays" for delays in (:none, :common, :different)
    build() = begin
        Random.seed!(1)
        E = GLIF(; N = 96, name = "E", param = GLIFParameter(1), synapse = alpha_synapse())
        delaytime = delays === :none ? nothing : delays === :common ? fill(1.0f0, 500) : Float32.(rand(5:15, 500) ./ 10)
        EE = SpikingSynapse(E, E; i = rand(1:96, 500), j = rand(1:96, 500), w = fill(20.0f0, 500), receptor = rand(1:2, 500), delaytime, name = "EE")
        monitor!(E, :fire; RATE_SIZE...)
        return network([E], [EE], [PoissonStimulus(E, :r1; param = PoissonFixed(rate = 2kHz, μ = 150.0f0))])
    end
    lower = LocalPerturbation((; P, t, kwargs...) -> (P[1].v .-= 0.1f0))
    A = serial_with(build(), lower; plastic = false)
    B = build()
    pm = partition(B.P, B.C, B.S, 2; dt = PDT)
    sim!(pm, 20.0f0; workers = 1, perturbation! = lower)
    gather!(pm)
    @test full_differences(A, B) == String[] && !isempty(fire_events(A.P[1])[1])

    # the check that had to be told apart: delays that the function sets again
    if delays !== :none
        again = LocalPerturbation((; C, kwargs...) -> (C[1].param.dt = oftype(C[1].param.dt, NaN)))
        C = build()
        @test_throws "sets the delays of the synapse EE again" sim!(partition(C.P, C.C, C.S, 2; dt = PDT), 1.0f0; workers = 1, perturbation! = again)
    end
end

@testset "the function runs in the subnormal mode of the caller, as in the serial loop" begin
    # a value that the function itself brings into the subnormal numbers, between two steps that flush them
    decay = LocalPerturbation((; P, kwargs...) -> (P[1].I .*= 0.5f0))
    build() = (Random.seed!(1); E = IF(; N = 64, name = "E"); E.I .= range(1.0f0, 2.0f0; length = 64); network([E]))
    A = serial_with(build(), decay; plastic = false, chunks = [14.0f0])         # 2^-140
    B = build()
    pm = partition(B..., 2; dt = PDT)
    sim!(pm, 14.0f0; workers = 1, perturbation! = decay)
    gather!(pm)
    @test all(issubnormal, A.P[1].I) && full_differences(A, B) == String[]
end
