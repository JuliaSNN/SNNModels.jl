#=
Test networks, serial and partitioned runs, and the exact comparison of the two. Included by every file of `test/partition/`.

Inputs    seeds, sizes and rules of the test networks.
Outputs   `ei_network`, `tripod_network`, `source_network`, `relay_network`, `rate_network`, `alpha_network`,
          `mixed_network` (networks), `run_serial!`,
          `run_partitions!` (runs), `differences` (names of the quantities that differ between two runs), `test_exact` (the tests that a partitioned run equals the serial one), `OWNERS` (assignments of neurons).
=#
using Test, Random, Statistics
using SNNModels
@load_units
const PSM = SNNModels
# Time step (ms) of the partition tests; `test_exact` repeats its runs with the other one of `TIME_STEPS`. 0.1 ms is not a binary number, 0.125 ms is.
const PDT = parse(Float32, get(ENV, "SNN_PARTITION_DT", "0.1"))
const TIME_STEPS = (0.1f0, 0.125f0)

# the partitions replace the threaded loops: another test file may have left them on
set_neurons_per_thread!(0)

# ---- networks -------------------------------------------------------------------------------------------------------------------
# A network is a NamedTuple (P, C, S) of populations, connections and stimuli; the connections of `ei_network` are EE, EI, IE, II.

# Settings of the monitors, sized for runs of up to 200 ms so that no buffer grows (the package warns when one does).
const RATE_SIZE = (monitor_rate = 200Hz, monitor_time = 200ms)
const SAMPLE_SIZE = (sr = 1000Hz, monitor_time = 200ms)

network(P, C = [], S = []) = (P = PSM.AbstractPopulation[P...], C = PSM.AbstractConnection[C...], S = PSM.AbstractStimulus[S...])

# Keywords of the delay of a synapse: `:none` (no delay parameter), a number of steps, or `:het` (one delay per synapse).
delay_keywords(delay) =
    delay === :none ? (;) :
    delay === :het ? (; delay_dist = PSM.Uniform(0.5f0, 1.5f0)) : (; delay_dist = PSM.Distributions.Dirac(Float32(delay) * PDT))

# WAITS FOR PHASE 3 (one delay per pair with a plasticity rule): until such a synapse is supported, `delay = :het` gives a synapse with a rule one common
# delay of 8 steps; the synapses without rule of the same network keep one delay per synapse. Set to `true` when the package accepts it.
const PAIR_DELAYS_WITH_RULES = false
delay_keywords(delay, ltp, stp = NoSTP()) =
    delay === :het && !(ltp isa NoLTP && stp isa NoSTP) && !PAIR_DELAYS_WITH_RULES ? delay_keywords(8) : delay_keywords(delay)

poisson_layers(E, I, target; μ = 2.4) = [
    Stimulus(PoissonLayer(10Hz, N = 500), E, target; conn = (p = 0.1, μ = μ)),
    Stimulus(PoissonLayer(10Hz, N = 500), I, :ge; conn = (p = 0.1, μ = 2.4)),
]

# E/I network. `excitatory(N)` builds the E population, `exc`/`inh` are its targets; `ltp`, `stp` are the rules of E -> E, `ltpI` of
# I -> E; `meta(EE)` returns further connections, `stimuli(E, I)` the stimuli (default: two Poisson layers of weight `μ_layer`).
function ei_network(; seed = 1, N = 300, delay = 8, excitatory = N -> IF(; N, name = "E"), exc = :ge, inh = :gi, ltp = NoLTP(),
                    stp = NoSTP(), ltpI = NoLTP(), meta = EE -> (), stimuli = nothing, μ_layer = 2.4, monitors = [:v])
    Random.seed!(seed)
    E, I = excitatory(N), IF(; N = N ÷ 4, name = "I")
    dk = delay_keywords(delay)
    EE = SpikingSynapse(E, E, exc; conn = (p = 0.1, μ = 0.5), LTPParam = ltp, STPParam = stp, name = "EE", delay_keywords(delay, ltp, stp)...)
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 1.0), name = "EI", dk...)
    IE = SpikingSynapse(I, E, inh; conn = (p = 0.2, μ = 8.0), LTPParam = ltpI, name = "IE", delay_keywords(delay, ltpI)...)
    II = SpikingSynapse(I, I, :gi; conn = (p = 0.2, μ = 2.0), name = "II", dk...)
    S = stimuli === nothing ? poisson_layers(E, I, exc; μ = μ_layer) : stimuli(E, I)

    monitor!(E, :fire; RATE_SIZE...)
    monitor!(I, :fire; RATE_SIZE...)
    isempty(monitors) || monitor!(E, monitors; SAMPLE_SIZE...)
    return network([E, I], [EE, EI, IE, II, meta(EE)...], S)
end

# Network of a multicompartment population with zero-delay synapses onto the soma and the dendrites; `voltages` are recorded.
function dendritic_network(build, dendrites, voltages; seed = 1, N = 160)
    Random.seed!(seed)
    E = build(N)
    I = IF(; N = N ÷ 4, param = IFParameter(τm = 7ms, R = 0.06, El = -55mV), name = "I")
    C = [
        SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 0.3)),
        SpikingSynapse(I, E, :gaba, :s; conn = (p = 0.2, μ = 0.75)),
        [SpikingSynapse(E, E, :glu, d; conn = (p = 0.1, μ = 2.0)) for d in dendrites]...,
    ]
    S = [Stimulus(PoissonLayer(20Hz, N = 1000), E, :glu, d; conn = (p = 0.1, μ = 1.5)) for d in (:s, dendrites...)]
    monitor!(E, :fire; RATE_SIZE...)
    monitor!(I, :fire; RATE_SIZE...)
    monitor!(E, voltages; SAMPLE_SIZE...)
    return network([E, I], C, S)
end

function tripod_network(; kwargs...)
    net = dendritic_network(N -> Tripod(; N, name = "E"), (:d1, :d2), [:v_s, :v_d1, :v_d2]; kwargs...)
    monitor!(net.P[1], [:g], :synvars_d1; SAMPLE_SIZE...)      # a matrix (neurons x receptors) in a struct field
    return net
end

# Population with alpha receptors: its receptors `:r1`, `:r2` are row views of one matrix (`receptor_matrix`), not vectors.
# `kind`: `:glif` (one compartment), `:tripod_soma` (alpha receptors on the soma, plain dendrites), `:tripod` (alpha receptors on all compartments).
# `inputs(E)` gives the populations (after I), connections and stimuli that act on the population; the inhibitory population I projects onto the receptor `:r2`.
alpha_synapse(n = 2) = AlphaCurrentSynapse(τ = collect(range(2.0, 8.0, length = n)))
function alpha_network(kind::Symbol, inputs; seed = 1, N = 160)
    Random.seed!(seed)
    E = kind === :glif ? GLIF(; N, param = GLIFParameter(1), synapse = alpha_synapse(), name = "E") :
        kind === :tripod ? Tripod(; N, soma_syn = alpha_synapse(), dend_syn = alpha_synapse(), name = "E") :
        Tripod(; N, soma_syn = alpha_synapse(), name = "E")
    I = IF(; N = N ÷ 4, name = "I")
    comp = kind === :glif ? () : (:s,)
    C = [SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 1.0), name = "EI"),
         SpikingSynapse(I, E, :r2, comp...; conn = (p = 0.2, μ = 1.0), name = "IE")]
    monitor!(E, :fire; RATE_SIZE...)
    monitor!(E, kind === :glif ? [:v] : [:v_s, :v_d1]; SAMPLE_SIZE...)
    monitor!(I, :fire; RATE_SIZE...)
    extra = inputs(E)
    kinds = (PSM.AbstractPopulation, PSM.AbstractConnection, PSM.AbstractStimulus)
    populations, connections, stimuli = (filter(x -> x isa kind, extra) for kind in kinds)
    return network([E, I, populations...], [C..., connections...], stimuli)
end

# Random spike sources of both regimes: below 3 % per step the numbers are drawn per spike (sparse), above per neuron (dense).
const SOURCES = (;
    sparse = N -> PoissonPopulation(; N, name = "sparse", param = PoissonParameter(30Hz)),
    dense = N -> PoissonPopulation(; N, name = "dense", param = PoissonParameter(500Hz)),
    sparse_rates = N -> PoissonPopulation(; N, name = "sparse_rates", param = PoissonParameter(Float32.(range(0Hz, 60Hz; length = N)))),
    dense_rates = N -> PoissonPopulation(; N, name = "dense_rates", param = PoissonParameter(Float32.(range(1Hz, 400Hz; length = N)))),
    # the largest probability of the neurons moves around 3 %: the regime changes during the run
    private_rates = N -> InhomogeneousPoisson(; N, name = "private_rates", param = InhomogeneousPoissonParam(r0 = 200Hz, β = 8.0, τ = 2ms)),
    common_rate = N -> VariablePoisson(; N, name = "common_rate", param = VariablePoissonParameter(r0 = N * 250Hz, β = 4.0, τ = 5ms)),
)

# Random populations among populations that draw nothing and random stimuli: `sources[1]` -> E, a turnover rule on E -> E, and E, I between them.
function source_network(sources...; seed = 1, N = 300, delay = 8, stimuli = (E, I) -> PSM.AbstractStimulus[], meta = EE -> (), μ = 2.0)
    Random.seed!(seed)
    E, I = IF(; N, name = "E"), IF(; N = N ÷ 4, name = "I")
    X = [source(N ÷ 2 + 10k) for (k, source) in enumerate(sources)]
    dk = delay_keywords(delay)
    XE = [SpikingSynapse(x, E, :ge; conn = (p = 0.1, μ = μ), LTPParam = STDPGerstner(), name = "$(x.name) E",
                         delay_keywords(delay, STDPGerstner())...) for x in X]
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 0.5), name = "EE", dk...)
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 3.0), name = "EI", dk...)
    IE = SpikingSynapse(I, E, :gi; conn = (p = 0.2, μ = 2.0), name = "IE", dk...)
    foreach(p -> monitor!(p, :fire; monitor_rate = 900Hz, monitor_time = 200ms), (X..., E, I))
    monitor!(E, [:v]; SAMPLE_SIZE...)
    # the first source comes before E and I, the others after them
    return network([X[1], E, I, X[2:end]...], [XE..., EE, EI, IE, meta(EE)...], stimuli(E, I))
end

# Relay population R -> E. Its input: `:layer`, `:private`, `:times` (stimuli that log the neurons they write), `:synapse` or `:mixed`.
function relay_network(input::Symbol; seed = 1, N = 300, delay = :none)
    Random.seed!(seed)
    R, E, X = Identity(; N, name = "R"), IF(; N, name = "E"), PoissonPopulation(; N = 100, name = "X", param = PoissonParameter(40Hz))
    dk = delay_keywords(delay)
    C = [SpikingSynapse(R, E, :ge; conn = (p = 0.1, μ = 4.0), name = "RE", dk...)]
    # a part of the weights is negative: a neuron that receives them only does not fire
    signed = PSM.sprand(Float32, N, 100, 0.03) .- 0.3f0 .* PSM.sprand(Float32, N, 100, 0.03)
    synapse() = SpikingSynapse(X, R, :g; conn = signed, name = "XR", dk...)
    chain() = SpikingSynapse(E, R, :g; conn = (p = 0.02, μ = 1.0), name = "ER", dk...)
    layer() = Stimulus(PoissonLayer(10Hz, N = 100), R, :g; conn = (p = 0.02, μ = 1.0))
    private() = PoissonStimulus(R, :g; param = PoissonFixed(rate = 60Hz))
    times() = Stimulus(SpikeTimeParameter(sort(rand(Float32, 1500) .* 100.0f0), rand(1:N, 1500)), R, :g; conn = (p = 0.01, μ = 1.0), N = N)
    S = input === :layer ? [layer()] : input === :private ? [private()] : input === :times ? [times(), private()] : input === :mixed ? [layer()] : []
    input in (:synapse, :mixed) && append!(C, [synapse(), chain()])

    monitor!(R, :fire; monitor_rate = 500Hz, monitor_time = 200ms)
    monitor!(R, [:g, :h, :spikecount]; SAMPLE_SIZE...)
    monitor!(E, :fire; RATE_SIZE...)
    return network([R, E, X], C, S)
end

# Unconnected rate units with an external current of their own, next to a spiking population.
function rate_network(; seed = 1, N = 300, VFT = Vector{Float32})
    Random.seed!(seed)
    P = [Rate(; N, VFT), SigmoidRate(; N, VFT), WilsonCowan(; N, VFT)]
    foreach(p -> (p.x .= randn(N); p.I .= 5 .* randn(N); p.g .= randn(N)), P)
    foreach(p -> monitor!(p, [:x, :r, :g]; SAMPLE_SIZE...), P)
    E = IF(; N = 100, name = "E")
    monitor!(E, :fire; RATE_SIZE...)
    return network([E, P...], [], [PoissonStimulus(E, :ge; param = PoissonFixed(rate = 4kHz, μ = 2.0f0))])
end

# Sparse connections of rate units, with weights of both signs; `rate(N)` is one of the rate populations.
signed_weights(N_post, N_pre, p, μ) = PSM.sprandn(Float32, N_post, N_pre, p) .* Float32(μ)

# Spiking populations E, I and rate populations X (fast, `tanh`) and S (sigmoid, a rate in kHz) joined by the connections `links`:
# `:spikes_to_rates`, `:rates`, `:rates_to_spikes`. The spiking synapses have delays and plasticity.
function mixed_network(; links = (:spikes_to_rates, :rates, :rates_to_spikes), seed = 1, N = 300, delay = :het, FT = Float32, lr = 1e-3)
    net = ei_network(; seed, N, delay, ltp = STDPGerstner(), stp = MarkramSTPParameterEvent(), ltpI = iSTDPRate(),
                     meta = EE -> [SynapseNormalization([EE]; param = MultiplicativeNorm(τ = 20ms))], μ_layer = 4.0)
    E, I = net.P
    X = Rate(; N = 200, name = "X", VFT = Vector{FT})
    S = SigmoidRate(; N = 170, name = "S", VFT = Vector{Float32}, param = SigmoidRateParameter(θ = 0.5))
    S.I .= randn(170)
    foreach(p -> monitor!(p, [:x, :r, :g]; SAMPLE_SIZE...), (X, S))
    C = PSM.AbstractConnection[]
    if :spikes_to_rates in links
        push!(C, SpikeRateSynapse(E, X; μ = 2.0, p = 0.2, name = "EX"), SpikeRateSynapse(I, S; conn = signed_weights(170, N ÷ 4, 0.3, 1.0), name = "IS"),
              SpikeRateSynapse(E, S; conn = signed_weights(170, N, 0.1, 0.5), name = "ES"))
    end
    if :rates in links
        param = PSM.RateSynapseParameter(; lr)
        push!(C, RateSynapse(X, X; μ = 1.5, p = 0.2, name = "XX", param))
        FT === Float32 && push!(C, RateSynapse(S, X; conn = signed_weights(200, 170, 0.2, 5.0), name = "SX", param),
                                RateSynapse(X, S; conn = signed_weights(170, 200, 0.2, 0.3), name = "XS", param))
    end
    if :rates_to_spikes in links
        push!(C, RateSpikeSynapse(S, E, :ge; conn = (p = 0.3, μ = 2.0), name = "SE"), RateSpikeSynapse(S, I, :gi; conn = (p = 0.2, μ = 1.0), name = "SI"))
    end
    # the rate populations come between the spiking ones, their connections before and after the synapses
    return network([E, X, I, S], [C[1:2:end]..., net.C..., C[2:2:end]...], net.S)
end

# ---- assignments of the neurons to the partitions ------------------------------------------------------------------------------
# `kind(N, nparts)` gives the partition of every neuron. Random ones come from a generator of their own: the stream of the model does not move.

contiguous_owners(lengths) = reduce(vcat, [fill(k, n) for (k, n) in enumerate(lengths)])
descending_owners(N, nparts) = nparts + 1 .- cld.((1:N) .* nparts, N)            # contiguous, but the last partition has the first neurons
interleaved_owners(N, nparts) = mod1.(1:N, nparts)
function random_owners(N, nparts)
    rng = Xoshiro(N + 1000nparts)
    # one neuron per partition at least, the others anywhere: the lists have different lengths
    return shuffle(rng, vcat(1:nparts, rand(rng, 1:nparts, N - nparts)))
end
# Random, and with the rounding of the serial run (`_is_exact_slice`): multiples of 16 neurons, and the rest of the population in one partition. For
# populations of fewer than 32 neurons per partition such lists do not exist: random ones.
function random_exact_owners(N, nparts)
    N < 32nparts && return random_owners(N, nparts)
    nblocks = N ÷ 16
    blocks = repeat(shuffle(Xoshiro(N + nparts), mod1.(1:nblocks, nparts)); inner = 16)
    return vcat(shuffle(Xoshiro(N + 2nparts), blocks), fill(nparts, N % 16))
end
const OWNERS = (; random_owners, interleaved_owners, descending_owners)

assign(net, nparts, ::Nothing) = nothing
assign(net, nparts, kind) = [kind(Int(p.N), nparts) for p in net.P]

# ---- runs -----------------------------------------------------------------------------------------------------------------------

# as many workers as the session has threads for: with one thread the partitions run one after the other on it
available_workers(nparts) = min(nparts, Threads.nthreads())

function run_serial!(net; chunks = [100.0f0], plastic = false, dt = PDT, time = Time{PSM._model_float(net.P)}())
    for duration in chunks
        (plastic ? train! : sim!)(net.P, net.C, net.S; dt, duration, time)
    end
    return net
end

function run_partitions!(net, nparts; workers = available_workers(nparts), chunks = [100.0f0], plastic = false, dt = PDT, kwargs...)
    pm = partition(net.P, net.C, net.S, nparts; dt, kwargs...)
    for duration in chunks
        (plastic ? train! : sim!)(pm, duration; workers, pin = false)
    end
    return pm
end

# ---- exact comparison -----------------------------------------------------------------------------------------------------------
# Every function returns the names of the quantities that differ: `@test isempty(...)` shows them.

# NaN marks caches that were never filled
same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(isequal.(a, b) .| (a .== b))
note!(out, name, a, b) = (same(a, b) || push!(out, name); out)

# written part of the `:fire` events and of a dense record
written_events(p) = length(p.records[:fire][:times_buf]) - p.records[:meta][:allocated][:fire]
fire_events(p) = (n = 1:written_events(p); (p.records[:fire][:times_buf][n], p.records[:fire][:neurons_buf][n]))
function dense_samples(p, key)
    record = p.records[key]
    return selectdim(record, ndims(record), 1:(size(record, ndims(record))-get(p.records[:meta][:allocated], key, 0)))
end

function record_differences(A, B)
    out = String[]
    for (p, q) in zip(A.P, B.P), key in get(p.records, :data, ())
        name = "$(p.name) record $key"
        if key === :fire
            foreach((a, b) -> note!(out, name, a, b), fire_events(p), fire_events(q))
        else
            note!(out, name, dense_samples(p, key), dense_samples(q, key))
        end
        for bound in (:start_time, :end_time)
            isequal(p.records[bound][key], q.records[bound][key]) || push!(out, "$name $bound")
        end
    end
    return out
end

# Array of a whole population from the rows of its slices, `neurons[p]` being the neurons of partition `p`.
function stacked(slices, neurons)
    whole = similar(first(slices), sum(length, neurons), size(first(slices))[2:end]...)
    for (slice, list) in zip(slices, neurons), (k, i) in enumerate(list)
        selectdim(whole, 1, i) .= selectdim(slice, 1, k)
    end
    return whole
end

# every per-neuron array of a population against the stacked slices
state_differences!(out, name, x, slices, neurons) = out
state_differences!(out, name, x::AbstractArray, slices, neurons) =
    ndims(x) in (1, 2) && size(x, 1) == sum(length, neurons) ? note!(out, name, x, stacked(slices, neurons)) : out
function state_differences!(out, name, x::Union{NamedTuple,PSM.Dendrite,PSM.AbstractSynapseVariable}, slices, neurons)
    for f in propertynames(x)
        state_differences!(out, "$name.$f", getfield(x, f), [getfield(s, f) for s in slices], neurons)
    end
    return out
end

function population_differences(net, pm)
    out = String[]
    for (i, p) in enumerate(net.P), f in fieldnames(typeof(p))
        f in (:id, :name, :records, :spikes, :param, :N, :randcache, :randcache_β) && continue
        state_differences!(out, "$(p.name).$f", getfield(p, f), [getfield(part.P[i], f) for part in pm.parts], pm.slices[i])
    end
    return out
end

function rule_differences!(out, c, synapses, slices, group)
    vars = getfield(c, group)
    vars isa PSM.NoVariables && return out
    pieces = PSM.Pieces(length(c.fireI), slices, synapses)
    for (f, role) in pairs(PSM._complete_layout(c).roles[group].roles)
        role isa Union{PSM.Scratch,PSM.NeuronCount} && continue
        x, parts = getfield(vars, f), [getfield(getfield(q, group), f) for q in synapses]
        merged = PSM._merge_parts(role, parts, pieces)
        x isa AbstractArray ? note!(out, "$(c.name) $group.$f", x, merged) : isequal(x, merged) || push!(out, "$(c.name) $group.$f")
        # what the partitions hold in common must be equal in all of them
        role isa Union{PSM.PerPre,PSM.Shared} && !all(part -> isequal(part, parts[1]), parts) &&
            push!(out, "$(c.name) $group.$f differs between partitions")
    end
    return out
end

function connection_differences(net, pm)
    out = String[]
    for (k, c) in enumerate(net.C)
        if c isa SpikingSynapse
            synapses = [part.C[k] for part in pm.parts]
            post = findfirst(p -> p.id == c.targets[:post], net.P)
            pieces = PSM.Pieces(length(c.fireI), pm.slices[post], synapses)
            note!(out, "$(c.name) I", c.I, PSM._merge_targets(synapses, pm.slices[post], pieces.order))
            note!(out, "$(c.name) colptr", c.colptr, PSM._merge_colptr(synapses))
            note!(out, "$(c.name) W", PSM.plasticity_value(c, :W), merged_weights(pm, k))
            note!(out, "$(c.name) stored W", c.W, PSM._merge_columns(synapses, [q.W for q in synapses], pieces.order))
            note!(out, "$(c.name) ρ", c.ρ, PSM._merge_parts(PSM.PerSynapse(), [q.ρ for q in synapses], pieces))
            # in `:block` mode the delays of the partitions are shortened by the exchange period
            c.param isa PSM.SpikingSynapseDelayParameter && pm.exchange === :in_step &&
                note!(out, "$(c.name) delay", c.param.delaytime,
                      PSM._merge_parts(PSM.PerSynapseOrCommon(), [q.param.delaytime for q in synapses], pieces))
            rule_differences!(out, c, synapses, pm.slices[post], :LTPVars)
            rule_differences!(out, c, synapses, pm.slices[post], :STPVars)
        elseif c isa Union{SpikeRateSynapse,RateSynapse,RateSpikeSynapse}
            note!(out, "$(c.name) W", c.W, merged_weights(pm, k))
        elseif c isa Union{SynapseNormalization,AggregateScaling}
            post = findfirst(p -> p.id == c.targets[:post], net.P)
            for f in (c isa AggregateScaling ? (:Wt, :WT, :y, :μ) : (:W0, :W1, :μ))
                note!(out, "$(nameof(typeof(c))) $f", getfield(c, f), stacked([getfield(part.C[k], f) for part in pm.parts], pm.slices[post]))
            end
        end
    end
    return out
end

# `A`: network of the serial run; `B`, `pm`: network and partitions of the partitioned run
differences(A, B, pm) = vcat(record_differences(A, B), population_differences(A, pm), connection_differences(A, pm))

# Partitioned == serial for every number of partitions: also more partitions than workers and a run in two chunks. Returns the serial
# network. The network must be active: at least one spike of its first population. `owners`: kind of assignment (default: contiguous slices).
const PARTITION_COUNTS = (1, 2, 3, 8)
function test_exact(build; plastic = false, exchange = :in_step, owners = nothing, counts = PARTITION_COUNTS, chunks = [100.0f0], split = [40.0f0, 60.0f0])
    A = run_serial!(build(); chunks, plastic)
    @test haskey(A.P[1].records, :fire) && !isempty(fire_events(A.P[1])[1])
    for nparts in counts
        B = build()
        pm = run_partitions!(B, nparts; chunks, plastic, exchange, assignment = assign(B, nparts, owners))
        @test isempty(differences(A, B, pm))
    end
    A2, B = run_serial!(build(); chunks = split, plastic), build()
    pm = run_partitions!(B, 5; workers = available_workers(2), chunks = split, plastic, exchange, assignment = assign(B, 5, owners))
    @test isempty(differences(A2, B, pm))

    # the other time step, with fewer partitions
    dt = only(filter(!=(PDT), TIME_STEPS))
    A3 = run_serial!(build(); chunks = split, plastic, dt)
    for nparts in first(filter(>(1), counts), 2)
        B = build()
        D = exchange === :block ? _common_period(B.C, dt, split) : :auto
        pm = run_partitions!(B, nparts; chunks = split, plastic, exchange, D, dt, assignment = assign(B, nparts, owners))
        @test (dt, differences(A3, B, pm)) == (dt, String[])
    end
    return A
end
# Longest exchange period that divides the runs `chunks` (ms).
_common_period(C, dt, chunks) =
    findlast(D -> all(duration -> round(Int, duration / dt) % D == 0, chunks), 1:min_delay_steps(C, dt))

# Run `check()` only with at least `n` threads; otherwise the test is reported as skipped.
function with_threads(check, n::Int, what::String)
    Threads.nthreads() >= n && return check()
    @info "skipped, needs $n Julia threads" what
    @test_skip what
    return nothing
end

# differences between two serial networks: every array of the populations, synapses and stimuli, and the records unless `records` is false (a loaded model
# has none)
function serial_differences(A, B; records = true)
    whole(net) = (; pops = net.P, conns = net.C, slices = [[1:Int(p.N)] for p in net.P], parts = [(; id = 1, P = net.P, C = net.C, S = net.S)])
    out = vcat(records ? record_differences(A, B) : String[], population_differences(A, whole(B)))
    # the regime of a random population and its spike list decide what the next step draws and clears
    for (p, q) in zip(A.P, B.P)
        p isa Union{PoissonPopulation,VariablePoisson,InhomogeneousPoisson} || continue
        list(s) = (s.fed, s.idx[1:(s.fed ? s.n : 0)])
        list(p.spikes) == list(q.spikes) || push!(out, "$(p.name) spikes")
    end
    for (c, q) in zip(A.C, B.C), f in fieldnames(typeof(c))
        x, y = getfield(c, f), getfield(q, f)
        f in (:fireI, :fireJ, :v_post, :g) || !(x isa AbstractVector{<:Number}) || note!(out, "$(nameof(typeof(c))) $f", x, y)
    end
    return out
end
