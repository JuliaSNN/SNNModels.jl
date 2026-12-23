#=
Monitors of connections and stimuli in partitions: weights, efficacies, delays, traces of the rules, the input that stimuli write.

Inputs    networks whose synapses, rules and stimuli are monitored, run in one or several chunks, from several start times, with resets of the clock.
Outputs   tests: the records of every connection and stimulus equal the serial ones (samples, order of the rows, sample times); what is refused, with its reason.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(partitioned_bytes) || include("allocation_tools.jl")

# ---- comparison -----------------------------------------------------------------------------------------------------------------

# Names of the records of the connections and stimuli that differ: samples, and the times of the first and the last one.
function component_differences(A, B)
    out = String[]
    for (a, b) in zip(vcat(A.C, A.S), vcat(B.C, B.S))
        for key in get(a.records, :data, ())
            name = "$(PSM._owner_name(a)) record $key"
            if a.records[:meta][:mode][key] === :dense
                note!(out, name, dense_samples(a, key), dense_samples(b, key))
            else
                isequal(a.records[key], b.records[key]) || push!(out, name)
            end
            for bound in (:start_time, :end_time)
                isequal(a.records[bound][key], b.records[bound][key]) || push!(out, "$name $bound")
            end
        end
    end
    return out
end
all_differences(A, B) = vcat(record_differences(A, B), component_differences(A, B))

# ---- networks -------------------------------------------------------------------------------------------------------------------

const SAMPLES = (sr = 1kHz, monitor_time = 200ms)
current_noise(I) = CurrentStimulus(I; param = CurrentNoise(I; I_base = 300.0, I_dist = PSM.Normal(0.0, 50.0)))
balanced(E) = Stimulus(BalancedParameter(; r0 = 2kHz, β = 3.0, τ = 5ms, w = 0.7, wIE = 1.3), E, :ge)
spike_times(E) = Stimulus(SpikeTimeParameter(sort(rand(Float32, 600) .* 40.0f0), rand(1:500, 600)), E, :ge; conn = (p = 0.1, μ = 2.0), N = 500)

recorded_input(E, I) = [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 3kHz)), current_noise(I), balanced(E), poisson_layers(E, I, :ge)..., spike_times(E)]

# Monitors of the input: the vectors that the stimuli write, and the weights and spikes of the layers.
function monitor_input!(S)
    poisson, current, balanced_input, layer, _, times = S
    monitor!(poisson, [:g]; SAMPLES...)
    monitor!(current, [(:I, [5, 70, 2])]; SAMPLES...)
    monitor!(balanced_input, [:ge, :gi]; SAMPLES...)
    monitor!(layer, [:g, :W]; SAMPLES...)
    monitor!(times, [:g, (:W, [1, 4, 17, 80]), :next_spike]; SAMPLES...)
end

# E/I network with plasticity, short-term plasticity, a normalisation and a scaling rule, and the variables that each of them holds recorded.
function recorded_synapses(; seed = 1, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(), delay = :het, stimuli = recorded_input)
    meta(EE) = [SynapseNormalization([EE]; name = "norm", param = MultiplicativeNorm(τ = 20ms)),
                AggregateScaling(300, [EE]; param = AggregateScalingParameter(300, 10Hz; τ = 5ms, Wmin = 0.01, Wmax = 5.0))]
    net = ei_network(; seed, delay, ltp, stp, ltpI, meta, stimuli)
    EE, EI, IE, II, norm, scale = net.C
    monitor!(EE, [:W, :ρ, :g, :v_post, :fireI, :fireJ]; SAMPLES...)
    monitor!(EE, [:tpre, :tpost, :last_pre, :Npost], :LTPVars; SAMPLES...)
    monitor!(EE, [:u, :x, :last_spike], :STPVars; SAMPLES...)
    monitor!(EE, [:delaytime], :param; SAMPLES...)
    monitor!(IE, [(:tpost, [4, 8, 2])], :LTPVars; SAMPLES...)
    monitor!(IE, [:W]; SAMPLES...)
    monitor!(EI, [(:W, [9, 2, 400])]; SAMPLES...)
    monitor!(II, [(:W, [40, 3, 600, 3])]; SAMPLES...)
    monitor!(norm, [:W0, :W1, :μ, :t]; SAMPLES...)
    monitor!(scale, [:Wt, :WT, :y, :μ, :N]; SAMPLES...)
    monitor_input!(net.S)
    return net
end

# ---- records equal the serial ones ----------------------------------------------------------------------------------------------

# For every number of partitions and kind of assignment, in one run and in a sequence of runs.
function test_component_records(build; plastic = false, exchange = :in_step, chunks = ([15.0f0, 5.0f0, 20.0f0],), counts = (1, 2, 3, 8),
                                owners = (nothing, random_owners, descending_owners))
    A = nothing
    for durations in chunks
        A = run_serial!(build(); chunks = durations, plastic)
        for nparts in counts, assignment in owners
            nparts == 1 && assignment !== nothing && continue
            B = build()
            run_partitions!(B, nparts; chunks = durations, plastic, exchange, assignment = assign(B, nparts, assignment))
            @test (nparts, assignment, all_differences(A, B)) == (nparts, assignment, String[])
        end
    end
    return A
end

# every record has samples, that are not all the same: the comparison can fail
function test_records_are_alive(A, keys_of)
    for (component, keys) in keys_of, key in keys
        samples = dense_samples(component, key)
        @test !isempty(samples) && length(unique(samples)) > 1
    end
end

@testset "records of synapses, rules and stimuli equal the serial ones, $(plastic ? "train!" : "sim!")" for plastic in (false, true)
    A = test_component_records(recorded_synapses; plastic)
    EE, EI, IE, II, norm, scale = A.C
    plastic && test_records_are_alive(EE, [EE => (:W, :ρ, :LTPVars_tpre, :LTPVars_tpost, :STPVars_u, :v_post)])
    test_records_are_alive(A.S[1], [A.S[1] => (:g,), A.S[2] => (:I,), A.S[3] => (:ge, :gi), A.S[4] => (:g,), A.S[6] => (:g, :next_spike)])
    @test size(dense_samples(EE, :W), 1) == length(EE.W) && size(dense_samples(EE, :param_delaytime), 1) == length(EE.param.delaytime)
    @test size(dense_samples(EI, :W), 1) == 3 && size(dense_samples(A.S[2], :I), 1) == 3
end

@testset "the other time step" begin
    dt = only(filter(!=(PDT), TIME_STEPS))
    A = run_serial!(recorded_synapses(); chunks = [15.0f0, 20.0f0], plastic = true, dt)
    for nparts in (2, 3), owners in (nothing, random_owners)
        B = recorded_synapses()
        run_partitions!(B, nparts; chunks = [15.0f0, 20.0f0], plastic = true, dt, assignment = assign(B, nparts, owners))
        @test (dt, nparts, all_differences(A, B)) == (dt, nparts, String[])
    end
end

# ---- rules whose variables are read through accessors, and the other rules -------------------------------------------------------

monitor_rule!(net, variables...) = (monitor!(net.C[1], variables...; SAMPLES...); monitor!(net.C[1], [:W, :ρ]; SAMPLES...); net)

const RULE_MONITORS = (
    "triplet" => () -> monitor_rule!(ei_network(; ltp = STDPTriplet(), delay = :het), [:r1, :r2, :o1, :o2], :LTPVars),
    "voltage rule, lazy weights" =>
        () -> monitor_rule!(ei_network(; ltp = vSTDPParameter(A_LTP = 1.0f-2, θ_LTP = -60.0f0), delay = 8), [:u, :v, :x, :K], :LTPVars),
    "dense voltage rule" => () -> monitor_rule!(ei_network(; ltp = vSTDPDenseParameter(delay_uv = 0.7f0), delay = 8), [:u, :v, :x], :LTPVars),
    "heterogeneous short-term rule" =>
        () -> monitor_rule!(ei_network(; stp = MarkramSTPParameterHet(τD = fill(200.0f0, 300), τF = fill(1500.0f0, 300), U = Float32.(range(0.1, 0.7; length = 300)))),
                            [:u, :x, :_ρ], :STPVars),
    "short-term rule per timestep" => () -> monitor_rule!(ei_network(; stp = MarkramSTPParameterTimestep(), delay = 8), [:u, :x], :STPVars),
    "inhibitory rule on the first connection" => () -> monitor_rule!(ei_network(; ltp = iSTDPRate(), delay = :none), [:tpre, :tpost, :last_spike], :LTPVars),
    "no delay, no rule" => () -> monitor_rule!(ei_network(; delay = :none), [:ρ]),
)

@testset "records of a rule: $name" for (name, build) in RULE_MONITORS
    A = test_component_records(build; plastic = true, counts = (1, 3), chunks = ([15.0f0, 25.0f0],), owners = (nothing, random_exact_owners))
    # the recorded variables of the rule move (the weights do not, for a short-term rule alone)
    moving = [key for key in A.C[1].records[:data] if key !== :W && length(unique(dense_samples(A.C[1], key))) > 1]
    @test !isempty(moving) || name == "no delay, no rule"
end

# ---- connections of rate units ---------------------------------------------------------------------------------------------------

function recorded_rates(; links = (:spikes_to_rates, :rates, :rates_to_spikes), kwargs...)
    net = mixed_network(; links, kwargs...)
    for c in net.C
        c isa Union{SpikeRateSynapse,RateSynapse,RateSpikeSynapse} || continue
        monitor!(c, c isa SpikeRateSynapse ? [:W, :g, :rI, :fireJ] : c isa RateSynapse ? [:W, :g, :rI, :rJ, (:W, [3, 9, 50])] : [:W, :g, :rJ]; SAMPLES...)
    end
    return net
end

@testset "records of rate connections, learning weights, $(plastic ? "train!" : "sim!")" for plastic in (false, true)
    A = test_component_records(() -> recorded_rates(; lr = 1e-2); plastic, counts = (1, 2, 3, 8), chunks = ([10.0f0, 5.0f0, 15.0f0],))
    XX = A.C[findfirst(c -> c.name == "XX", A.C)]
    @test size(dense_samples(XX, :W), 1) == length(XX.W)
    plastic && @test length(unique(dense_samples(XX, :W))) > length(XX.W)
end

# ---- clock: other start times, resets, and a serial continuation -----------------------------------------------------------------

as_model(net, clock) = (; pop = net.P, syn = net.C, stim = net.S, time = clock)

@testset "from $(start / 1000) s, dt = $dt, clock reset between the runs: $reset" for start in (0.0, 0.03, 2100e3), dt in TIME_STEPS, reset in (false, true)
    durations = [12.0f0, 8.0f0, 10.0f0]
    build() = recorded_synapses()
    restart!(net, clock) = reset && reset_time!(as_model(net, clock))

    A, clock = build(), Time(start; dt)
    for (k, duration) in enumerate(durations)
        k > 1 && restart!(A, clock)
        run_serial!(A; chunks = [duration], plastic = true, dt, time = clock)
    end
    for (nparts, owners) in ((3, nothing), (2, random_owners))
        B, clock = build(), Time(start; dt)
        pm = partition(B.P, B.C, B.S, nparts; dt, time = clock, assignment = assign(B, nparts, owners))
        for (k, duration) in enumerate(durations)
            k > 1 && restart!(B, clock)
            train!(pm, duration; workers = available_workers(nparts), pin = false)
        end
        @test (start, nparts, all_differences(A, B)) == (start, nparts, String[])
    end
end

@testset "gather! and a serial continuation, from $(start / 1000) s" for start in (0.0, 2100e3)
    A, clock = recorded_synapses(), Time(start)
    run_serial!(A; chunks = [20.0f0, 10.0f0, 10.0f0], plastic = true, time = clock)
    for (nparts, owners) in ((3, nothing), (2, random_owners))
        B, clock = recorded_synapses(), Time(start)
        pm = run_partitions!(B, nparts; chunks = [20.0f0, 10.0f0], plastic = true, time = clock, assignment = assign(B, nparts, owners))
        gather!(pm)
        run_serial!(B; chunks = [10.0f0], plastic = true, time = clock)
        @test (nparts, all_differences(A, B)) == (nparts, String[])
    end
end

@testset "partitioned again after a run, with other lists" begin
    A, clock = recorded_synapses(), Time()
    run_serial!(A; chunks = [10.0f0, 10.0f0, 10.0f0], plastic = true, time = clock)
    B, clock = recorded_synapses(), Time()
    for owners in (random_owners, nothing, descending_owners)
        gather!(run_partitions!(B, 3; chunks = [10.0f0], plastic = true, time = clock, assignment = assign(B, 3, owners)))
    end
    @test all_differences(A, B) == String[]
end

# ---- an exchange period ---------------------------------------------------------------------------------------------------------

@testset "records with an exchange period" begin
    build() = begin
        net = ei_network(; delay = 8, stimuli = recorded_input)
        EE, EI = net.C[1], net.C[2]
        monitor!(EE, [:W, :g, :v_post, :fireI]; SAMPLES...)
        monitor!(EI, [(:W, [4, 4, 2])]; SAMPLES...)
        monitor_input!(net.S)
        net
    end
    test_component_records(build; exchange = :block, counts = (2, 3), chunks = ([24.0f0, 40.0f0],), owners = (nothing, random_owners))
end

# ---- multi-receptor synapses and a population count -----------------------------------------------------------------------------

function receptor_net(delay)
    Random.seed!(1)
    E, I = GLIF(; N = 300, name = "E", param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0, 3.0])), IF(; N = 75, name = "I")
    n = 6000
    steps = delay === :none ? nothing : delay === :het ? rand(0:17, n) : fill(delay, n)
    EE = SpikingSynapse(E, E; i = rand(1:300, n), j = rand(1:300, n), w = 60.0 .+ 120.0 .* randn(n), receptor = rand(1:4, n),
                        delaytime = steps === nothing ? nothing : steps .* PDT, name = "EE")
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 3.0), name = "EI", LTPParam = STDPGerstner(), delay_keywords(delay === :none ? 8 : delay, STDPGerstner())...)
    input = [Stimulus(PoissonLayer(20Hz, N = 500), E, r; conn = (p = 0.1, μ = 200.0)) for r in (:r1, :r3)]
    monitor!(E, :fire; RATE_SIZE...)
    return network([E, I], [EE, EI], input)
end

@testset "records of a multi-receptor synapse, delay $delay" for delay in (:none, 8, :het)
    function build()
        net = receptor_net(delay)
        monitor!(net.C[1], [:W, :g, :v_post]; SAMPLES...)
        monitor!(net.C[1], [(:W, [3, 9, 4000])]; SAMPLES...)
        monitor!(net.C[2], [:W]; SAMPLES...)
        net
    end
    test_component_records(build; counts = (1, 3), plastic = true, chunks = ([10.0f0, 20.0f0],), owners = (nothing, random_owners))
end

@testset "the number of neurons of a population is that of the whole population" begin
    build() = (net = ei_network(; monitors = Symbol[]); monitor!(net.P[1], [:N], :synvars; sr = 1kHz); monitor!(net.P[1], [:v]; sr = 1kHz); net)
    A = run_serial!(build(); chunks = [10.0f0])
    @test A.P[1].records[:synvars_N][1] == 300
    for nparts in (1, 2, 3)
        B = build()
        run_partitions!(B, nparts; chunks = [10.0f0])
        @test B.P[1].records[:synvars_N] == A.P[1].records[:synvars_N] && record_differences(A, B) == String[]
    end
end

# ---- cost -----------------------------------------------------------------------------------------------------------------------
# A network without monitors of connections allocates nothing per step. The serial recorder allocates a few kilobytes per sample of a connection; the
# partitions allocate what it does, no more.

function monitored_network(monitored)
    net = ei_network(; delay = :het, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent())
    if monitored
        EE = net.C[1]
        monitor!(EE, [:W, :ρ, :g]; SAMPLES...)
        monitor!(EE, [:tpre], :LTPVars; SAMPLES...)
        monitor!(EE, [:u], :STPVars; SAMPLES...)
        monitor!(net.S[1], [:g, :W]; SAMPLES...)
    end
    return net
end

# Bytes of `LOOP_STEPS` steps of the serial loop less those of one step.
function serial_bytes(net, plastic)
    step!(n) = (plastic ? train! : sim!)(net.P, net.C, net.S; dt = PDT, duration = Float32(n * PDT), time = Time())
    bytes(n) = @allocated step!(n)
    bytes(1); bytes(1)
    return bytes(LOOP_STEPS + 1) - bytes(1)
end

@testset "bytes per step of a model with monitors of connections and stimuli, $(plastic ? "train!" : "sim!")" for plastic in (false, true)
    for owners in (nothing, random_owners)
        @test partitioned_bytes(monitored_network(false), plastic; owners) == 0
        @test partitioned_bytes(monitored_network(true), plastic; owners) <= serial_bytes(monitored_network(true), plastic) + 64
    end
    @test serial_bytes(monitored_network(true), plastic) > 0                    # the monitors cost something, the comparison is not empty
end
