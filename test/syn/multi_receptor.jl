# Multi-receptor SpikingSynapse (one object per population pair, a receptor and a delay per synapse).
# (a) equivalence: one multi-receptor object equals one single-receptor object per receptor, bit for bit, for no delay, a constant delay and
#     per-synapse delays (10 receptors, random weights of both signs, so that a different summation order would show);
# (b) duplicated (post, pre) pairs stay separate synapses; (c) a spike of step t reaches receptor k of neuron i at step t + d, and not before;
# (d) delays given as `steps * dt` give back `steps`; (e) threaded delivery equals serial; (f) no allocation per step;
# (g) construction errors; (h) the receptor buffers `:r1 .. :rn` are rows of `receptor_matrix`, single-receptor connections to them still work.
using Test, Random, SNNModels
using SNNModels: SparseArrays
@load_units
const _MR = SNNModels
const _MRD = SNNModels.Distributions

_mr_post(N, n, name = "post") = GLIF(N = N, param = GLIFParameter(1), synapse = AlphaCurrentSynapse(τ = fill(2.0, n)), name = name)

# deliver the spikes `spikes` (indices of `pre`) of one step through the connections `conns`
function _mr_step!(pre, conns, spikes, dt)
    fill!(pre.fire, false)
    pre.fire[spikes] .= true
    _MR._publish_spikes!(pre)
    for c in conns
        _MR.forward!(c, c.param, dt, Time{Float32}())
    end
    return nothing
end

# random edges without duplicated (post, pre) pairs inside one receptor, signed weights, delays in steps
function _mr_edges(rng, Npre, Npost, n, nedge; dmax = 9)
    seen = Set{NTuple{3,Int}}()
    i, j, r = Int[], Int[], Int[]
    while length(i) < nedge
        e = (rand(rng, 1:Npost), rand(rng, 1:Npre), rand(rng, 1:n))
        e in seen && continue
        push!(seen, e); push!(i, e[1]); push!(j, e[2]); push!(r, e[3])
    end
    w = Float32.(randn(rng, nedge)) .* 10
    d = rand(rng, 0:dmax, nedge)
    return i, j, w, r, d
end

# the single-receptor reference: one object per receptor on its own copy of the target, delays set in CSC order
function _mr_reference(pre, post, i, j, w, r, d, n, dt, mode)
    objs = SpikingSynapse[]
    for k in 1:n
        sel = findall(==(k), r)
        A = SparseArrays.sparse(i[sel], j[sel], w[sel], post.N, pre.N)
        if mode === :const
            c = SpikingSynapse(pre, post, Symbol(:r, k); conn = A, delay_dist = _MRD.Dirac(Float32(4dt)))
        else
            c = SpikingSynapse(pre, post, Symbol(:r, k); conn = A, delay_dist = mode === :delays ? _MRD.Uniform(0.0, 1.0) : nothing)
            if mode === :delays
                # delay of the stored entry (i, j): the entries of `A` are in CSC order
                dmap = Dict((i[s], j[s]) => d[s] for s in sel)
                c.param.delaytime = Float32[dmap[(c.I[s], jj)] * dt for jj in 1:pre.N for s in c.colptr[jj]:(c.colptr[jj+1]-1)]
            end
        end
        push!(objs, c)
    end
    return objs
end

@testset "multi-receptor SpikingSynapse" verbose = true begin
    dt = 0.25f0
    Npre, Npost, n = 30, 40, 10

    @testset "(a) equals one single-receptor object per receptor, bit for bit" begin
        for mode in (:nodelay, :const, :delays)
            rng = MersenneTwister(5)
            i, j, w, r, d = _mr_edges(rng, Npre, Npost, n, 600)
            mode === :const && fill!(d, 4)
            pre = IF(N = Npre, name = "pre")
            postA, postB = _mr_post(Npost, n), _mr_post(Npost, n)
            multi = SpikingSynapse(pre, postA; i, j, w, receptor = r,
                                   delaytime = mode === :nodelay ? nothing : d .* dt)
            refs = _mr_reference(pre, postB, i, j, w, r, d, n, dt, mode)
            @test length(multi.W) == sum(length(c.W) for c in refs)
            MA, MB = _MR.receptor_matrix(postA), _MR.receptor_matrix(postB)
            ok = true
            nonzero = 0
            for step in 1:400
                spikes = findall(rand(rng, Npre) .< 0.15)
                _mr_step!(pre, [multi], spikes, dt)
                _mr_step!(pre, refs, spikes, dt)
                ok &= all(isequal.(MA, MB))
                nonzero += count(!iszero, MA)
                fill!(MA, 0); fill!(MB, 0)
            end
            @test ok
            @test nonzero > 1000
            @test eltype(multi.param.receptor) == UInt8
            @test length(multi.W) == length(multi.param.receptor)
        end
    end

    @testset "(b) duplicated pairs stay separate synapses" begin
        pre = IF(N = 3); post = _mr_post(5, 4)
        # neuron 2 -> neuron 4: three synapses, two on receptor 3 (weights add), one on receptor 1; the order of the input is not the CSC order
        c = SpikingSynapse(pre, post; i = [4, 1, 4, 4], j = [2, 1, 2, 2], w = [1.5, 7.0, -0.5, 2.0], receptor = [3, 2, 1, 3])
        @test length(c.W) == 4
        @test c.I == Int32[1, 4, 4, 4]                         # CSC order, equal pairs in input order
        @test c.W == Float32[7.0, 1.5, -0.5, 2.0]
        @test c.param.receptor == UInt8[2, 3, 1, 3]
        M = _MR.receptor_matrix(post)
        _mr_step!(pre, [c], [2], dt)
        @test M[:, 4] == Float32[-0.5, 0, 3.5, 0]
        @test iszero(M[:, 1])
        fill!(M, 0)
        _mr_step!(pre, [c], [1], dt)
        @test M[2, 1] == 7.0f0 && count(!iszero, M) == 1
    end

    @testset "(c) a spike of step t arrives at step t + d, at the receptor, not before" begin
        pre = IF(N = 4); post = _mr_post(6, 10)
        M = _MR.receptor_matrix(post)
        for (d, k, i) in ((0, 1, 2), (1, 7, 3), (5, 10, 6), (12, 4, 1))
            # the other synapses give the object several distinct delays (per-synapse path)
            c = SpikingSynapse(pre, post; i = [i, 5, 5], j = [1, 2, 2], w = [3.0, 1.0, 1.0], receptor = [k, 1, 2],
                               delaytime = [d, 2, 20] .* dt)
            fill!(M, 0)
            arrived = Int[]
            for t in 0:(d + 3)
                _mr_step!(pre, [c], t == 0 ? [1] : Int[], dt)
                if M[k, i] != 0
                    push!(arrived, t)
                    @test M[k, i] == 3.0f0 && count(!iszero, M) == 1
                end
                fill!(M, 0)
            end
            @test arrived == [d]
        end
        # delay 0 only, and one common delay (the direct paths)
        for dl in (0, 3)
            c = SpikingSynapse(pre, post; i = [2], j = [1], w = [2.0], receptor = [5], delaytime = [dl * dt])
            fill!(M, 0)
            arrived = Int[]
            for t in 0:(dl + 2)
                _mr_step!(pre, [c], t == 0 ? [1] : Int[], dt)
                M[5, 2] != 0 && push!(arrived, t)
                fill!(M, 0)
            end
            @test arrived == [dl]
        end
    end

    @testset "(d) a delay given as steps * dt gives back the steps" begin
        pre = IF(N = 2); post = _mr_post(3, 2)
        for dtv in (0.25, 0.1, 0.125, 0.2, 0.05), FT in (Float32,)
            steps = collect(0:200)
            c = SpikingSynapse(pre, post; i = fill(1, length(steps)), j = fill(1, length(steps)), w = ones(length(steps)),
                               receptor = fill(1, length(steps)), delaytime = steps .* dtv)
            _MR._receptor_tables!(c, c.param, FT(dtv))
            @test c.param.dsteps == Int32.(steps)
        end
    end

    @testset "(e) threaded delivery equals serial" begin
        Np, Nq, nr = 400, 1500, 10
        rng = MersenneTwister(11)
        i, j, w, r, d = _mr_edges(rng, Np, Nq, nr, 60_000)
        runs = Dict()
        for (label, delays) in (("nodelay", nothing), ("const", fill(3 * dt, length(i))), ("delays", d .* dt))
            for npt in (0, 128, 256)
                old_ops = _MR.SYN_MIN_OPS[]
                _MR.SYN_MIN_OPS[] = 0                      # force the threaded kernels
                old = _MR.neurons_per_thread()
                _MR.set_neurons_per_thread!(npt)
                try
                    Random.seed!(3)
                    pre = IF(N = Np, name = "pre"); post = _mr_post(Nq, nr)
                    c = SpikingSynapse(pre, post; i, j, w, receptor = r, delaytime = delays)
                    M = _MR.receptor_matrix(post)
                    srng = MersenneTwister(2)
                    out = Matrix{Float32}[]
                    for step in 1:60
                        _mr_step!(pre, [c], findall(rand(srng, Np) .< 0.1), dt)
                        push!(out, copy(M)); fill!(M, 0)
                    end
                    runs[(label, npt)] = out
                finally
                    _MR.SYN_MIN_OPS[] = old_ops
                    _MR.set_neurons_per_thread!(old)
                end
            end
            @test runs[(label, 128)] == runs[(label, 0)]
            @test runs[(label, 256)] == runs[(label, 0)]
            @test any(!iszero, runs[(label, 0)][end]) || any(any(!iszero, m) for m in runs[(label, 0)])
        end
        Threads.nthreads() == 1 && @info "multi_receptor: one thread, the threaded kernels were not exercised"
    end

    @testset "(e3) the queues follow the present chunks, also when only the width of the chunks changes" begin
        # 1024 targets: neurons_per_thread 512 and 640 give two chunks, of 512 and of 640 neurons
        Np, Nq, nr = 200, 1024, 2
        i, j, w, r, d = _mr_edges(MersenneTwister(12), Np, Nq, nr, 40_000)
        pre = IF(N = Np, name = "pre"); post = _mr_post(Nq, nr)
        c = SpikingSynapse(pre, post; i, j, w, receptor = r, delaytime = d .* dt)
        misplaced, queued = 0, 0
        for (k, npt) in enumerate((512, 640, 512, 896, 0, 640))
            _MR.with_neurons_per_thread(npt) do
                for step in 1:10
                    _mr_step!(pre, [c], collect(k:5:Np), dt)
                    width = npt == 0 ? Nq : npt
                    for (chunk, queues) in enumerate(c.param.pending), slot in queues, s in slot
                        queued += 1
                        misplaced += cld(Int(c.I[s]), width) != chunk
                    end
                end
            end
        end
        @test queued > 0
        @test misplaced == 0
    end

    @testset "(e2) changing the chunking with increments in flight keeps the result" begin
        Np, Nq, nr = 300, 1200, 10
        rng = MersenneTwister(12)
        i, j, w, r, d = _mr_edges(rng, Np, Nq, nr, 40_000)
        out = Dict()
        for switching in (false, true)
            old_ops = _MR.SYN_MIN_OPS[]; old = _MR.neurons_per_thread()
            _MR.SYN_MIN_OPS[] = 0
            try
                pre = IF(N = Np, name = "pre"); post = _mr_post(Nq, nr)
                c = SpikingSynapse(pre, post; i, j, w, receptor = r, delaytime = d .* dt)
                M = _MR.receptor_matrix(post)
                srng = MersenneTwister(8)
                res = Matrix{Float32}[]
                for step in 1:90
                    switching && step % 15 == 1 && _MR.set_neurons_per_thread!((0, 128, 256, 128, 0, 256)[step ÷ 15 + 1])
                    _mr_step!(pre, [c], findall(rand(srng, Np) .< 0.1), dt)
                    push!(res, copy(M)); fill!(M, 0)
                end
                out[switching] = res
            finally
                _MR.SYN_MIN_OPS[] = old_ops; _MR.set_neurons_per_thread!(old)
            end
        end
        @test out[true] == out[false]
    end

    @testset "(f) no allocation per step" begin
        Np, Nq, nr = 300, 600, 10
        rng = MersenneTwister(4)
        i, j, w, r, d = _mr_edges(rng, Np, Nq, nr, 20_000)
        for (label, delays) in (("nodelay", nothing), ("const", fill(3 * dt, length(i))), ("delays", d .* dt))
            pre = IF(N = Np, name = "pre"); post = _mr_post(Nq, nr)
            c = SpikingSynapse(pre, post; i, j, w, receptor = r, delaytime = delays)
            @test isconcretetype(typeof(c))
            M = _MR.receptor_matrix(post)
            lists = [findall(rand(rng, Np) .< 0.1) for _ in 1:200]
            for sp in lists                      # warm-up: compile, build the tables, size the ring
                _mr_step!(pre, [c], sp, dt); fill!(M, 0)
            end
            # forward! alone, with the firing pattern of a step already set (arguments passed, so no global is boxed)
            step!(c, dt, T) = _MR.forward!(c, c.param, dt, T)
            T = Time{Float32}()
            fill!(pre.fire, false); pre.fire[lists[1]] .= true
            _MR._publish_spikes!(pre)
            step!(c, dt, T)
            @test minimum(@allocated(step!(c, dt, T)) for _ in 1:5) == 0
        end
    end

    @testset "(g) construction errors" begin
        pre = IF(N = 5); post = _mr_post(6, 3)
        @test_throws ArgumentError SpikingSynapse(pre, post; i = [1], j = [1], w = [1.0], receptor = [4])          # receptor above n
        @test_throws ArgumentError SpikingSynapse(pre, post; i = [1], j = [1], w = [1.0], receptor = [0])
        @test_throws ArgumentError SpikingSynapse(pre, post; i = [1, 2], j = [1, 1], w = [1.0, 2.0], receptor = [1])   # length mismatch
        @test_throws ArgumentError SpikingSynapse(pre, post; i = [1], j = [1], w = [1.0], receptor = [1], delaytime = [1.0, 2.0])
        @test_throws ArgumentError SpikingSynapse(pre, post; i = [7], j = [1], w = [1.0], receptor = [1])          # post index
        @test_throws ArgumentError SpikingSynapse(pre, post; i = [1], j = [6], w = [1.0], receptor = [1])          # pre index
        @test_throws ArgumentError SpikingSynapse(pre, post; i = [1], j = [1], w = [1.0], receptor = [1], delaytime = [-1.0])
        @test_throws ArgumentError SpikingSynapse(pre, IF(N = 6); i = [1], j = [1], w = [1.0], receptor = [1])      # target without a receptor matrix
        @test_throws ArgumentError SpikingSynapse(pre, post, :r1; conn = (p = 0.5, μ = 1.0), receptor = [1, 2], LTPParam = STDPGerstner())
        @test_throws ArgumentError SpikingSynapse(pre, post, :r1; conn = (p = 0.5, μ = 1.0), receptor = [1, 2])
        c = SpikingSynapse(pre, post; i = [1], j = [1], w = [1.0], receptor = [2])
        @test_throws ArgumentError with_plasticity(c; LTP = STDPGerstner())
        @test_throws ArgumentError _MR.update_sparse_matrix!(c)
        # sparse-matrix form
        A = SparseArrays.sparse([1, 3, 2], [1, 1, 4], Float32[1, 2, 3], 6, 5)
        c = SpikingSynapse(pre, post, :r1; conn = A, receptor = [3, 2, 1])
        @test c.param.receptor == UInt8[3, 2, 1] && c.I == Int32[1, 3, 2]
        c = SpikingSynapse(pre, post, :r1; conn = A, receptor = 2)
        @test all(==(0x02), c.param.receptor)
    end

    @testset "(h) receptor matrix and single-receptor connections" begin
        post = _mr_post(8, 3)
        M = _MR.receptor_matrix(post)
        @test size(M) == (3, 8)
        for k in 1:3
            @test post.receptors[k] isa SubArray && parent(post.receptors[k]) === M
        end
        post.receptors.r2[4] = 5.0f0
        @test M[2, 4] == 5.0f0
        @test _MR.receptor_matrix(IF(N = 3)) === nothing
        # a single-receptor SpikingSynapse and a Poisson stimulus write into a row of the matrix
        pre = IF(N = 8)
        c = SpikingSynapse(pre, post, :r3; conn = (p = 1.0, μ = 2.0))
        fill!(M, 0)
        _mr_step!(pre, [c], [1], dt)
        @test all(M[3, :] .!= 0) || count(!iszero, M[3, :]) >= 6
        @test iszero(M[1, :]) && iszero(M[2, :])
        stim = Stimulus(PoissonFixed(rate = 1000Hz), post, :r1)
        @test stim.g[1] == M[1, 1] && stim.g isa SubArray
        # the model runs
        model = compose(; pop = (pre = pre, post = post), syn = (; c), stim = (; stim))
        sim!(; model, duration = 5ms, dt = 0.25ms)
        @test true
    end
end
true
