# Test networks, serial and partitioned runs, and the exact comparison of the two. Included by every file of `test/partition/`.
using Test, Random, Statistics
using SNNModels
@load_units
const PSM = SNNModels
const PDT = 0.1f0                     # time step of all partition tests (ms)

# ---- networks -------------------------------------------------------------------------------------------------------------------
# A network is a NamedTuple (P, C, S) of populations, connections and stimuli; the connections of `ei_network` are EE, EI, IE, II.

network(P, C = [], S = []) = (P = PSM.AbstractPopulation[P...], C = PSM.AbstractConnection[C...], S = PSM.AbstractStimulus[S...])

# Keywords of the delay of a synapse: `:none` (no delay parameter), a number of steps, or `:het` (one delay per synapse).
delay_keywords(delay) =
    delay === :none ? (;) :
    delay === :het ? (; delay_dist = PSM.Uniform(0.5f0, 1.5f0)) : (; delay_dist = PSM.Distributions.Dirac(Float32(delay) * PDT))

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
    EE = SpikingSynapse(E, E, exc; conn = (p = 0.1, μ = 0.5), LTPParam = ltp, STPParam = stp, name = "EE", dk...)
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 1.0), name = "EI", dk...)
    IE = SpikingSynapse(I, E, inh; conn = (p = 0.2, μ = 8.0), LTPParam = ltpI, name = "IE", dk...)
    II = SpikingSynapse(I, I, :gi; conn = (p = 0.2, μ = 2.0), name = "II", dk...)
    S = stimuli === nothing ? poisson_layers(E, I, exc; μ = μ_layer) : stimuli(E, I)

    monitor!(E, :fire)
    monitor!(I, :fire)
    isempty(monitors) || monitor!(E, monitors; sr = 1000Hz)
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
    monitor!(E, :fire)
    monitor!(I, :fire)
    monitor!(E, voltages; sr = 1000Hz)
    return network([E, I], C, S)
end

function tripod_network(; kwargs...)
    net = dendritic_network(N -> Tripod(; N, name = "E"), (:d1, :d2), [:v_s, :v_d1, :v_d2]; kwargs...)
    monitor!(net.P[1], [:g], :synvars_d1; sr = 1000Hz)      # a matrix (neurons x receptors) in a struct field
    return net
end

# ---- runs -----------------------------------------------------------------------------------------------------------------------

# as many workers as the session has threads for: with one thread the partitions run one after the other on it
available_workers(nparts) = min(nparts, Threads.nthreads())

function run_serial!(net; chunks = [100.0f0], plastic = false, time = Time())
    for duration in chunks
        (plastic ? train! : sim!)(net.P, net.C, net.S; dt = PDT, duration, time)
    end
    return net
end

function run_partitions!(net, nparts; workers = available_workers(nparts), chunks = [100.0f0], plastic = false, kwargs...)
    pm = partition(net.P, net.C, net.S, nparts; dt = PDT, kwargs...)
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
fire_events(p) = (n = 1:PSM._written_events(p); (p.records[:fire][:times_buf][n], p.records[:fire][:neurons_buf][n]))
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

# every per-neuron array of a population against the stacked slices
state_differences!(out, name, x, slices, N) = out
state_differences!(out, name, x::AbstractArray, slices, N) =
    ndims(x) in (1, 2) && size(x, 1) == N ? note!(out, name, x, reduce(vcat, slices)) : out
function state_differences!(out, name, x::Union{NamedTuple,PSM.Dendrite,PSM.AbstractSynapseVariable}, slices, N)
    for f in propertynames(x)
        state_differences!(out, "$name.$f", getfield(x, f), [getfield(s, f) for s in slices], N)
    end
    return out
end

function population_differences(net, pm)
    out = String[]
    for (i, p) in enumerate(net.P), f in fieldnames(typeof(p))
        f in (:id, :name, :records, :spikes, :param, :N, :randcache) && continue
        state_differences!(out, "$(p.name).$f", getfield(p, f), [getfield(part.P[i], f) for part in pm.parts], Int(p.N))
    end
    return out
end

# postsynaptic index of every synapse, in the order of the unsliced synapse
merged_targets(pm, k) = mapreduce(vcat, 1:length(pm.parts[1].C[k].colptr)-1) do j
    mapreduce(vcat, pm.parts) do part
        c = part.C[k]
        offset = first(pm.slices[findfirst(p -> p.id == pm.conns[k].targets[:post], pm.pops)][part.id]) - 1
        c.I[c.colptr[j]:(c.colptr[j+1]-1)] .+ offset
    end
end
merged_colptr(pm, k) = sum(part.C[k].colptr .- 1 for part in pm.parts) .+ 1

function rule_differences!(out, c, pm, k, group)
    vars = getfield(c, group)
    vars isa PSM.NoVariables && return out
    kinds = PSM._rule_field_kinds(group === :LTPVars ? c.LTPParam : c.STPParam, length(c.colptr) - 1)
    for f in fieldnames(typeof(vars))
        x = getfield(vars, f)
        (x isa AbstractVector && f !== :Wcur) || continue
        slices = [getfield(getfield(part.C[k], group), f) for part in pm.parts]
        merged = kinds[f] === :post ? reduce(vcat, slices) :
                 kinds[f] !== :pre && length(x) == length(c.W) ? PSM._merge_per_synapse(pm, k, q -> getfield(getfield(q, group), f)) :
                 first(slices)
        f === :vbuf && continue                                   # interleaved slots: seen through `u` and `v`
        note!(out, "$(c.name) $group.$f", x, merged)
    end
    return out
end

function connection_differences(net, pm)
    out = String[]
    for (k, c) in enumerate(net.C)
        if c isa SpikingSynapse
            note!(out, "$(c.name) I", c.I, merged_targets(pm, k))
            note!(out, "$(c.name) colptr", c.colptr, merged_colptr(pm, k))
            note!(out, "$(c.name) W", PSM.plasticity_value(c, :W), merged_weights(pm, k))
            length(c.ρ) == length(c.W) && note!(out, "$(c.name) ρ", c.ρ, PSM._merge_per_synapse(pm, k, q -> q.ρ))
            rule_differences!(out, c, pm, k, :LTPVars)
            rule_differences!(out, c, pm, k, :STPVars)
        elseif c isa Union{SynapseNormalization,AggregateScaling}
            for f in (c isa AggregateScaling ? (:Wt, :WT, :y, :μ) : (:W0, :W1, :μ))
                note!(out, "$(nameof(typeof(c))) $f", getfield(c, f), reduce(vcat, [getfield(part.C[k], f) for part in pm.parts]))
            end
        end
    end
    return out
end

# `A`: network of the serial run; `B`, `pm`: network and partitions of the partitioned run
differences(A, B, pm) = vcat(record_differences(A, B), population_differences(A, pm), connection_differences(A, pm))

# Partitioned == serial for every number of partitions: also more partitions than workers and a run in two chunks. Returns the serial
# network. The network must be active: at least one spike of its first population.
const PARTITION_COUNTS = (1, 2, 3, 8)
function test_exact(build; plastic = false, exchange = :in_step, counts = PARTITION_COUNTS, chunks = [100.0f0], split = [40.0f0, 60.0f0])
    A = run_serial!(build(); chunks, plastic)
    @test haskey(A.P[1].records, :fire) && !isempty(fire_events(A.P[1])[1])
    for nparts in counts
        B = build()
        pm = run_partitions!(B, nparts; chunks, plastic, exchange)
        @test isempty(differences(A, B, pm))
    end
    A2, B = run_serial!(build(); chunks = split, plastic), build()
    pm = run_partitions!(B, 5; workers = available_workers(2), chunks = split, plastic, exchange)
    @test isempty(differences(A2, B, pm))
    return A
end

# Run `check()` only with at least `n` threads; otherwise the test is reported as skipped.
function with_threads(check, n::Int, what::String)
    Threads.nthreads() >= n && return check()
    @info "skipped, needs $n Julia threads" what
    @test_skip what
    return nothing
end
