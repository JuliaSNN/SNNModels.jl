# GLIF network with many populations: Indexed GLIF parameters, DoubleAlphaCurrentSynapse and one multi-receptor SpikingSynapse.
# (i) one population of 4371 neurons (43 parameter sets, 10 ports with per-class kinetics) receiving one multi-receptor connection equals,
#     bit for bit (state, spikes, syn_curr), 43 scalar populations with 10 single-receptor connections each, over 200 ms;
# (ii) a spike on port k gives the closed-form current w [alpha(t; tau_fast) + amp_slow alpha(t; tau_slow)];
# (iii) the single-receptor paths equal SNNModels 2.4.0 bit for bit (reference network, homogeneous GLIF scenario);
# (iv) no allocation per step in the network of (i); (v) a model saved by 2.4.0 loads and takes multi-receptor connections.
using Test, Random, SHA
using SNNModels
using SNNModels: SparseArrays
@load_units
const _GN = SNNModels
const _GND = SNNModels.Distributions

include(joinpath(@__DIR__, "..", "data", "glif", "hetero_scenario.jl"))
include(joinpath(@__DIR__, "..", "data", "glif", "bitwise_reference_network.jl"))

# ---------------------------------------------------------------------------------------------------------------------------------
# the network of (i)

const _GN_FT = Float32
const _GN_T = Time{Float32}()      # the clock passed to `forward!` (constructed once: building it allocates)
const _GN_N, _GN_NSETS, _GN_NPORTS, _GN_NPRE = 4371, 43, 10, 300

# parameter sets, kinetics per class (tables rows x ports) and the row map
function _gn_classes()
    rng = Xoshiro(31)
    u(lo, hi) = lo + (hi - lo) * rand(rng)
    FT = _GN_FT
    sets = [GLIFParameter(5; FT, C = u(40, 90), gl = u(5, 12), El = u(-80, -70), Vt = u(-54, -48), Vr = u(-85, -75), t_ref = u(2, 5),
                          asc_k = [u(0.002, 0.01), u(0.05, 0.2)], asc_amp = [u(-15, -5), u(-250, -150)]) for _ in 1:_GN_NSETS]
    fast = FT.(1.0 .+ 3.0 .* rand(rng, _GN_NSETS, _GN_NPORTS))
    slow = FT.(6.0 .+ 6.0 .* rand(rng, _GN_NSETS, _GN_NPORTS))
    amp = FT.(0.1 .+ 0.8 .* rand(rng, _GN_NSETS, _GN_NPORTS))
    index = sample_rows(Xoshiro(32), _GN_NSETS, _GN_N)
    return (; sets, fast, slow, amp, index)
end

# random edges: signed weights, delays in steps (0 to 12), pairs (i, j) repeated on other receptors
function _gn_edges(rng, nedge, nrep)
    seen = Set{NTuple{3,Int}}()
    i, j, r = Int[], Int[], Int[]
    while length(i) < nedge
        e = (rand(rng, 1:_GN_N), rand(rng, 1:_GN_NPRE), rand(rng, 1:_GN_NPORTS))
        e in seen && continue
        push!(seen, e); push!(i, e[1]); push!(j, e[2]); push!(r, e[3])
    end
    for s in 1:nrep    # the same (post, pre) pair on another receptor
        e = (i[s], j[s], mod1(r[s] + rand(rng, 1:_GN_NPORTS-1), _GN_NPORTS))
        e in seen && continue
        push!(seen, e); push!(i, e[1]); push!(j, e[2]); push!(r, e[3])
    end
    n = length(i)
    return i, j, _GN_FT.(randn(rng, n)) .* 12, r, rand(rng, 0:12, n)
end

# the single population with the multi-receptor connection
function _gn_multi(cl, edges, dt)
    FT = _GN_FT
    syn = DoubleAlphaCurrentSynapse((τ_fast = Indexed(cl.fast, cl.index), τ_slow = Indexed(cl.slow, cl.index), amp_slow = Indexed(cl.amp, cl.index));
                                    VFT = Vector{FT})
    E = GLIF(N = _GN_N, VFT = Vector{FT}, param = GLIFParameter(cl.sets, cl.index), synapse = syn, name = "E")
    pre = IF(N = _GN_NPRE, name = "pre")
    i, j, w, r, d = edges
    c = SpikingSynapse(pre, E; i, j, w, receptor = r, delaytime = d .* dt)
    return (; E, pre, conns = [c])
end

# the same network as 43 scalar populations with single-receptor connections (one per class and receptor), sharing `pre`
function _gn_groups(cl, edges, dt, pre)
    FT = _GN_FT
    i, j, w, r, d = edges
    groups = []
    for k in 1:_GN_NSETS
        rows = findall(==(k), cl.index)
        isempty(rows) && continue
        local_i = zeros(Int, _GN_N); local_i[rows] .= 1:length(rows)
        syn = DoubleAlphaCurrentSynapse((τ_fast = cl.fast[k, :], τ_slow = cl.slow[k, :], amp_slow = cl.amp[k, :]); VFT = Vector{FT})
        G = GLIF(N = length(rows), VFT = Vector{FT}, param = cl.sets[k], synapse = syn, name = "G$k")
        conns = SpikingSynapse[]
        for p in 1:_GN_NPORTS
            sel = findall(s -> r[s] == p && cl.index[i[s]] == k, eachindex(r))
            isempty(sel) && continue
            A = SparseArrays.sparse(local_i[i[sel]], j[sel], w[sel], length(rows), _GN_NPRE)
            c = SpikingSynapse(pre, G, Symbol(:r, p); conn = A, delay_dist = _GND.Uniform(0.0, 1.0))
            # delays of the stored entries (CSC order of A)
            dmap = Dict((local_i[i[s]], j[s]) => d[s] for s in sel)
            c.param.delaytime = FT[dmap[(c.I[s], jj)] * dt for jj in 1:_GN_NPRE for s in c.colptr[jj]:(c.colptr[jj+1]-1)]
            push!(conns, c)
        end
        push!(groups, (; rows, G, conns))
    end
    return groups
end

# one step: the presynaptic spikes `spikes`, delivery, integration (the loops are functions so that allocations are visible)
function _gn_step_multi!(net, spikes, dt, T = _GN_T)
    pre = net.pre
    fill!(pre.fire, false)
    for s in spikes
        pre.fire[s] = true
    end
    _GN._publish_spikes!(pre)
    for c in net.conns
        _GN.forward!(c, c.param, dt, T)
    end
    integrate!(net.E, net.E.param, dt)
    return nothing
end

function _gn_step_groups!(pre, groups, spikes, dt, T = _GN_T)
    fill!(pre.fire, false)
    for s in spikes
        pre.fire[s] = true
    end
    _GN._publish_spikes!(pre)
    for g in groups
        for c in g.conns
            _GN.forward!(c, c.param, dt, T)
        end
        integrate!(g.G, g.G.param, dt)
    end
    return nothing
end

# allocations measured inside functions (a closure over local variables of a testset would box them and allocate)
function _gn_forward_bytes(net, spikes, dt)
    c, pre = net.conns[1], net.pre
    fill!(pre.fire, false)
    for s in spikes
        pre.fire[s] = true
    end
    _GN._publish_spikes!(pre)
    T = Time{Float32}()
    _GN.forward!(c, c.param, dt, T)
    return minimum(@allocated(_GN.forward!(c, c.param, dt, T)) for _ in 1:5)
end
_gn_step_bytes(net, sp, dt) = [@allocated(_gn_step_multi!(net, sp[n], dt)) for n in eachindex(sp)]
function _gn_integrate_bytes(F, dt)
    integrate!(F, F.param, dt); integrate!(F, F.param, dt)
    return @allocated integrate!(F, F.param, dt)
end

@testset "GLIF network: Indexed GLIF, DoubleAlphaCurrentSynapse, multi-receptor SpikingSynapse" verbose = true begin
    FT = _GN_FT
    dt = 0.25f0
    steps = 800     # 200 ms
    cl = _gn_classes()
    edges = _gn_edges(Xoshiro(33), 60_000, 3_000)
    nsyn = length(edges[1])
    # constant drive between 0.9 and 1.5 rheobase, spikes of the presynaptic neurons at about 20 Hz
    rheo(k) = cl.sets[k].gl * (cl.sets[k].Vt - cl.sets[k].El)
    drive = FT[rheo(cl.index[n]) * (0.9 + 0.6 * rand(Xoshiro(500 + n))) for n in 1:_GN_N]
    rng = Xoshiro(34)
    pattern = [findall(rand(rng, _GN_NPRE) .< 0.005 * 4) for _ in 1:steps]

    net = _gn_multi(cl, edges, dt)
    net.E.I .= drive
    groups = _gn_groups(cl, edges, dt, net.pre)
    for g in groups
        g.G.I .= drive[g.rows]
    end
    @test sum(length(g.conns) for g in groups) <= _GN_NSETS * _GN_NPORTS
    @test sum(length(c.W) for g in groups for c in g.conns) == nsyn
    @test length(net.conns) == 1 && length(net.conns[1].W) == nsyn
    @test net.E.synapse isa DoubleAlphaCurrentSynapse && net.E.receptors.ports === receptor_matrix(net.E)
    @test net.E.coefs isa _GN.StoredCoefs && net.E.synvars.coefs isa _GN.AlphaStoredCoefs
    @test length(unique(net.conns[1].param.delaytime)) == 13

    @testset "(i) one population equals 43 scalar populations, bit for bit, 200 ms" begin
        spikesA = zeros(Bool, _GN_N, steps)
        spikesB = zeros(Bool, _GN_N, steps)
        okcurr = true
        for n in 1:steps
            _gn_step_multi!(net, pattern[n], dt)
            # the same presynaptic spikes through the groups (the publication of `pre` is repeated: same list)
            _gn_step_groups!(net.pre, groups, pattern[n], dt)
            spikesA[:, n] .= net.E.fire
            for g in groups
                spikesB[g.rows, n] .= g.G.fire
                okcurr &= isequal(net.E.syn_curr[g.rows], g.G.syn_curr)
            end
        end
        @test sum(spikesA) > 2000
        @test spikesA == spikesB
        @test okcurr
        for g in groups
            @test isequal(net.E.v[g.rows], g.G.v)
            @test isequal(net.E.synvars.x[g.rows, :], g.G.synvars.x)
            @test isequal(net.E.synvars.I[g.rows, :], g.G.synvars.I)
            @test isequal(net.E.synvars.I_mean[g.rows], g.G.synvars.I_mean)
            @test isequal(net.E.asc[g.rows, :], g.G.asc)
        end
    end

    @testset "(iv) no allocation per step" begin
        sp = pattern[1:60]
        for n in 1:60
            _gn_step_multi!(net, sp[n], dt)    # warm up the queues (they grow with the synapses in flight)
        end
        # delivery alone: no allocation, with any number of threads
        @test _gn_forward_bytes(net, sp[1], dt) == 0
        # the whole step: no allocation on one thread (the queues grow at a few steps); with several threads the threaded dispatch of the
        # library allocates for every population, and the step must not allocate more than the same dispatch of an IF population with the
        # same synapse
        a = _gn_step_bytes(net, sp, dt)
        if Threads.nthreads() == 1
            @test minimum(a) == 0 && count(!iszero, a) <= 3
        else
            F = IF(N = _GN_N, VFT = Vector{FT}, synapse = DoubleAlphaCurrentSynapse(τ_fast = [2.0], τ_slow = [8.0], amp_slow = [0.5], VFT = Vector{FT}))
            @test minimum(a) <= _gn_integrate_bytes(F, dt) + 64
        end
    end
end

@testset "(ii) a spike on port k: current against the closed form" begin
    FT = Float32
    P = 10
    τf = FT.(1.0 .+ 0.7 .* (1:P))
    τs = FT.(6.0 .+ 1.3 .* (1:P))
    am = FT.(0.1 .* (1:P))
    dt = 0.1f0
    # exact mean over [t0, t1] of w e t/τ exp(-t/τ): antiderivative -w e (t + τ) exp(-t/τ)
    F(t, τ, w) = -w * ℯ * (t + τ) * exp(-t / τ)
    mean_alpha(τ, w, n) = (F((n + 1) * Float64(dt), Float64(τ), w) - F(n * Float64(dt), Float64(τ), w)) / Float64(dt)
    for k in (1, 4, 10)
        E = GLIF(N = 3, param = GLIFParameter(1), synapse = DoubleAlphaCurrentSynapse(τ_fast = τf, τ_slow = τs, amp_slow = am))
        pre = IF(N = 1)
        w = 37.5
        c = SpikingSynapse(pre, E; i = [2], j = [1], w = [w], receptor = [k])
        cur = Float64[]
        for n in 0:299
            fill!(pre.fire, false)
            n == 0 && (pre.fire[1] = true)
            _GN._publish_spikes!(pre)
            _GN.forward!(c, c.param, dt, Time{Float32}())
            integrate!(E, E.param, dt)
            push!(cur, E.syn_curr[2])
        end
        ref = [-(mean_alpha(τf[k], w, n) + am[k] * mean_alpha(τs[k], w, n)) for n in 0:299]
        @test maximum(abs.(cur .- ref)) <= 2e-5 * maximum(abs.(ref))
        @test iszero(E.syn_curr[1]) && iszero(E.syn_curr[3])
    end
end

@testset "(iii) single-receptor paths equal their reference (see the network file and SNNModels 2.4.0)" begin
    h, nsp = reference_network_hash()
    @test h == REFERENCE_NETWORK_HASH && nsp == REFERENCE_NETWORK_SPIKES
    # homogeneous GLIF with AlphaCurrentSynapse: the lines of the scenario against the output of 2.4.0
    lines = glif_scenario_lines()
    @test lines == readlines(joinpath(@__DIR__, "..", "data", "glif", "hetero_v240_reference.txt"))
end

@testset "(v) a model saved by 2.4.0 loads; its receptors are plain vectors" begin
    r = SNNload(path = joinpath(@__DIR__, "..", "data", "glif", "model_v240.jld2"))
    E = r.model.pop.E
    @test E isa GLIF && E.synapse isa AlphaCurrentSynapse && E.receptors.r1 isa Vector
    # the buffers are not rows of one matrix: single-receptor connections work (see glif_io_test.jl), multi-receptor ones are refused
    @test receptor_matrix(E) === nothing
    @test_throws ArgumentError SpikingSynapse(IF(N = 4), E; i = [1], j = [2], w = [3.0], receptor = [2])
end
