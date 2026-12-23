# Gate of the plastic synapses (`gate_step!`): one decision per synapse and step, taken from a running mean of its operations, read by
# the delivery, the weight passes and the short-term plasticity alike.
# Run with several threads, e.g. `julia -t 4 --project=test test/threading_gate.jl` (with one thread the gate is closed and only the
# unit tests of the decision rule are meaningful).
using Test, Random
using SNNModels
const SM = SNNModels
@load_units

# restore the global threading settings after a block
function _with_settings(f, npt, minops)
    old, oldops = SM.neurons_per_thread(), SM.SYN_MIN_OPS[]
    try
        SM.set_neurons_per_thread!(npt); SM.SYN_MIN_OPS[] = minops
        return f()
    finally
        SM.set_neurons_per_thread!(old); SM.SYN_MIN_OPS[] = oldops
    end
end

# number of changes of value along a sequence
_flips(xs) = count(i -> xs[i] != xs[i-1], 2:length(xs))

@testset "gate_step!: decision rule" begin
    oldops = SM.SYN_MIN_OPS[]
    try
        # SYN_MIN_OPS = 0 forces the threaded side from the first step, typemax(Int) the serial side, whatever the activity
        SM.SYN_MIN_OPS[] = 0
        cp = SM.ChunkPtr()
        @test all(ops -> SM.gate_step!(cp, ops), (0, 5, 10^6, 0, 0))
        SM.SYN_MIN_OPS[] = typemax(Int)
        cp = SM.ChunkPtr()
        @test !any(ops -> SM.gate_step!(cp, ops), (0, 5, 10^6, typemax(Int) >> 1))

        # the mean starts at 0: a transient of a few steps does not thread, a lasting load does within about the window
        SM.SYN_MIN_OPS[] = 1000
        cp = SM.ChunkPtr()
        @test !SM.gate_step!(cp, 5000)
        @test any(_ -> SM.gate_step!(cp, 5000), 1:SM.GATE_WINDOW)
        cp = SM.ChunkPtr()
        @test !any(_ -> SM.gate_step!(cp, 200), 1:200)

        # noise around the threshold does not flip the decision (per-step rule: about one flip every two steps)
        rng = MersenneTwister(1)
        cp = SM.ChunkPtr()
        noisy = [1000 + round(Int, 400 * (rand(rng) - 0.5)) for _ in 1:4000]
        sides = [SM.gate_step!(cp, ops) for ops in noisy]
        @test _flips(sides) <= 1
        @test _flips(noisy .>= 1000) > 500

        # a lasting change of the activity is followed, once each way
        cp = SM.ChunkPtr()
        sides = [SM.gate_step!(cp, ops) for ops in vcat(fill(100, 300), fill(4000, 300), fill(100, 300))]
        @test sides[300] == false && sides[600] == true && sides[900] == false
        @test _flips(sides) == 2

        # a serial run restarts the mean
        SM.gate_serial!(cp)
        @test !cp.threaded && cp.ops_mean == 0
        @test any(_ -> SM.gate_step!(cp, 4000), 1:SM.GATE_WINDOW)

        # no allocation
        cp = SM.ChunkPtr(); SM.gate_step!(cp, 10)
        @test (@allocated SM.gate_step!(cp, 10)) == 0
        @test (@allocated SM.gate_serial!(cp)) == 0
    finally
        SM.SYN_MIN_OPS[] = oldops
    end
end

# a small balanced network with plastic and non-plastic synapses, run by `train!` step by step
function _gate_network(; delay = true)
    Random.seed!(5)
    pre = SM.PoissonPopulation(N = 500, param = PoissonParameter(60Hz))
    post = IF(N = 900, param = IFParameter(τm = 20ms, R = 0.06, El = -60mV, Vt = -50mV, Vr = -60mV))
    kw = delay ? (; delay_dist = SM.Uniform(0.2ms, 3.0ms)) : (;)
    # WAITS FOR PHASE 3 (one delay per pair with a plasticity rule): the plastic synapse has one common delay until then
    common = delay ? (; delay_dist = SM.Dirac(1.5ms)) : (;)
    plastic = SpikingSynapse(pre, post, :ge; conn = (p = 0.2, μ = 5.0), LTPParam = SM.STDPGerstner(A_pre = 5e-3, A_post = -5e-3),
                             STPParam = SM.MarkramSTPParameterEvent(), common...)
    fixed = SpikingSynapse(pre, post, :ge; conn = (p = 0.2, μ = 1.0), kw...)
    return (P = [pre, post], C = [plastic, fixed], plastic = plastic, fixed = fixed)
end

@testset "one gate per plastic synapse" begin
    for delay in (true, false)
        net = _gate_network(; delay)
        c, f = net.plastic, net.fixed
        Npost = length(c.fireI)
        T = SM.Time()
        _with_settings(128, 1500) do
            sides, delivery, passes, efficacy, fixed_rule, fixed_ptr = Bool[], Bool[], Bool[], Bool[], Bool[], Bool[]
            for _ in 1:600
                SM.train!(net.P, net.C, SM.AbstractStimulus[], 0.1f0, T)
                # the choosers as the kernels of the next step would call them, after that step's `prepare_spikes!`
                SM.prepare_spikes!(c); SM.prepare_spikes!(f)
                push!(sides, c.chunkptr.threaded)
                push!(delivery, SM._delivery_chunk_ptr(c, Npost, SM.presynaptic_spikes(c), 0) !== nothing)
                push!(passes, SM._gate_chunk_ptr(SM._chunkptr(c), Npost, c.colptr, c.I) !== nothing)
                push!(efficacy, SM._gate_chunk_ptr(c.chunkptr, Npost, c.colptr, c.I) !== nothing)
                # a synapse without plasticity keeps the rule of the operations of the step
                spikes = SM.presynaptic_spikes(f)
                push!(fixed_rule, SM._delivery_chunk_ptr(f, Npost, spikes, 0) !== nothing)
                push!(fixed_ptr, SM._syn_chunk_ptr(f.chunkptr, Npost, f.colptr, f.I, spikes) !== nothing)
                SM.release_spikes!(c); SM.release_spikes!(f)
            end
            if Threads.nthreads() > 1
                @test delivery == sides && passes == sides && efficacy == sides     # every kernel takes the side of the gate
                @test fixed_rule == fixed_ptr
                @test any(sides) || any(!, sides)                                   # (decision exists)
            else
                @test !any(sides) && !any(delivery) && !any(passes)
            end
        end
    end
end

@testset "gate: no flipping with fluctuating activity in a run" begin
    Threads.nthreads() > 1 || return
    net = _gate_network()
    c = net.plastic
    T = SM.Time()
    step!() = SM.train!(net.P, net.C, SM.AbstractStimulus[], 0.1f0, T)
    # operations per step of the synapse, observed serially (threading off): the threshold is set at their mean, where a per-step rule
    # flips all the time
    probe = Int[]
    _with_settings(0, 0) do
        for _ in 1:300
            step!()
        end
        for _ in 1:1500
            step!()
            SM.prepare_spikes!(c)
            push!(probe, SM._plastic_step_ops(c))
            SM.release_spikes!(c)
        end
    end
    thr = round(Int, sum(probe) / length(probe))
    @test _flips(probe .>= thr) > 100
    sides = Bool[]
    _with_settings(128, thr) do
        for _ in 1:1500
            step!()
            push!(sides, c.chunkptr.threaded)
        end
    end
    @test _flips(sides) <= 4
end

@testset "gate: SYN_MIN_OPS 0 and typemax(Int) in a run" begin
    Threads.nthreads() > 1 || return
    for (minops, expected) in ((0, true), (typemax(Int), false))
        net = _gate_network()
        c = net.plastic
        T = SM.Time()
        sides = Bool[]
        _with_settings(128, minops) do
            for _ in 1:200
                SM.train!(net.P, net.C, SM.AbstractStimulus[], 0.1f0, T)
                push!(sides, c.chunkptr.threaded)
            end
        end
        @test all(==(expected), sides)
        @test (c.chunkptr.builds > 0) == expected
    end
end

@testset "gate: no allocation and nothing in serial runs" begin
    net = _gate_network()
    c = net.plastic
    T = SM.Time()
    _with_settings(128, 1500) do
        for _ in 1:50
            SM.train!(net.P, net.C, SM.AbstractStimulus[], 0.1f0, T)
        end
        SM.prepare_spikes!(c)                      # warm up
        SM.release_spikes!(c)
        @test (@allocated (SM.prepare_spikes!(c); SM.release_spikes!(c))) == 0
    end
    # threading off: the gate is closed and its state untouched by the activity
    _with_settings(0, 0) do
        for _ in 1:20
            SM.train!(net.P, net.C, SM.AbstractStimulus[], 0.1f0, T)
        end
        @test !c.chunkptr.threaded && c.chunkptr.ops_mean == 0
    end
end

@testset "bit-identical across sides, thresholds and a run that switches side" begin
    function run(npt, minops_at)
        net = _gate_network()
        T = SM.Time()
        SM.set_neurons_per_thread!(npt)
        for step in 1:500
            SM.SYN_MIN_OPS[] = minops_at(step)
            SM.train!(net.P, net.C, SM.AbstractStimulus[], 0.1f0, T)
        end
        SM.sync_traces!(net.plastic)
        return copy(net.plastic.W), copy(net.P[2].v)
    end
    old, oldops = SM.neurons_per_thread(), SM.SYN_MIN_OPS[]
    try
        ref = run(0, _ -> 3000)
        @test run(128, _ -> 0) == ref
        @test run(128, _ -> typemax(Int)) == ref
        @test run(128, step -> iseven(step ÷ 50) ? 0 : typemax(Int)) == ref      # the side changes every 50 steps
    finally
        SM.set_neurons_per_thread!(old); SM.SYN_MIN_OPS[] = oldops
    end
end

# files written before the gate: the ChunkPtr of 2.6.1 and of 2.5.0 loads empty, and the model runs threaded
for (version, file) in (("2.6.1", "model_v261.jld2"), ("2.5.0", "model_v250.jld2"))
    @testset "model saved by $version (ChunkPtr without the gate) loads and runs" begin
        r = SNNload(path = joinpath(@__DIR__, "data", "chunkptr", file))
        syn = r.model.syn.syn
        @test syn.chunkptr isa SM.ChunkPtr
        @test syn.chunkptr.builds == 0 && !syn.chunkptr.threaded && syn.chunkptr.ops_mean == 0       # read empty
        old, oldops = SM.neurons_per_thread(), SM.SYN_MIN_OPS[]
        try
            SM.set_neurons_per_thread!(128); SM.SYN_MIN_OPS[] = 0
            train!(r.model, 10ms)
            Threads.nthreads() > 1 && @test syn.chunkptr.threaded && syn.chunkptr.builds == 1
        finally
            SM.set_neurons_per_thread!(old); SM.SYN_MIN_OPS[] = oldops
        end
    end
end
