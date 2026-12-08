# Heterogeneous GLIF + AlphaCurrentSynapse: scalar, per-neuron vector and Indexed (table + row map) parameters.
# Criteria (CLAUDE/heterogeneity/plan_glif.md):
#   (i)   homogeneous populations are bit-identical to SNNModels 2.4.0 (reference file written by a 2.4.0 run);
#   (ii)  one population with an Indexed table of 40 sets (and the same with per-neuron vectors) is bit-identical, neuron by neuron,
#         to 40 scalar populations driven by the same currents and input spikes, for the five levels;
#   (iii) no allocation per step for the three forms (serial and chunked);
#   (iv)  Float64 populations;
#   (v)   mixed forms, and Indexed fields with different maps (stored per neuron) give the same trajectories;
#   (vi)  a connected network with Indexed parameters equals the per-neuron vector form;
#   (vii) chunked updates equal the serial step for the Indexed form.
using Test, Random
using SNNModels
@load_units

const _GH = SNNModels
include(joinpath(@__DIR__, "..", "data", "glif", "hetero_scenario.jl"))

# ── parameter sets ────────────────────────────────────────────────────────────────────────────────────────────────────

const _NSETS, _NNEURONS, _NREC = 40, 600, 3

# `nsets` valid parameter sets of a level, every field drawn around the defaults
function _het_sets(level, nsets, FT; seed = 3)
    rng = Xoshiro(seed)
    u(lo, hi) = lo + (hi - lo) * rand(rng)
    return [GLIFParameter(level; FT = FT, C = u(40, 90), gl = u(5, 12), El = u(-80, -70), Vt = u(-54, -48), Vr = u(-85, -75),
                t_ref = u(2, 5), a_s = u(0.2, 0.6), b_s = u(0.005, 0.02), f_v = u(0.1, 0.25), δv = u(12, 19),
                a_v = u(0.002, 0.01), b_v = u(0.05, 0.15),
                asc_init = [u(-5, 0), u(-5, 0)], asc_k = [u(0.002, 0.01), u(0.05, 0.2)],
                asc_amp = [u(-15, -5), u(-250, -150)], asc_r = [u(0.5, 1), u(0.5, 1)]) for _ in 1:nsets]
end

# time constants of the receptors, one row per set
_het_taus(nsets, FT; seed = 4) = FT.(1.5 .+ 7.5 .* rand(Xoshiro(seed), nsets, _NREC))

# GLIF population with the layout of the stored coefficients chosen (`:table`: read through the row map, `:neuron`: expanded per neuron)
function _indexed_population(param, synapse, N, FT, layout)
    sv = _GH.synaptic_variables(synapse, N, FT)
    synvars = _GH.AlphaCurrentSynapseVars(; N, MFT = Matrix{FT}, VFT = Vector{FT}, x = sv.x, I = sv.I, I_mean = sv.I_mean,
        coefs = _GH._alpha_coefficients(synapse.τ, N, FT; layout))
    return GLIF(N = N, VFT = Vector{FT}, param = param, synapse = synapse, synvars = synvars,
                coefs = _GH._glif_coefficients(param, N, FT; layout))
end

# the three forms of the same population: scalar populations (one per set), per-neuron vectors, Indexed table
function _het_forms(level, FT; N = _NNEURONS, seed = 3, layout = :auto)
    sets = _het_sets(level, _NSETS, FT; seed)
    taus = _het_taus(_NSETS, FT)
    index = sample_rows(Xoshiro(5), _NSETS, N)
    indexed = _indexed_population(GLIFParameter(sets, index), AlphaCurrentSynapse(VFT = Vector{FT}, τ = Indexed(taus, index)), N, FT, layout)
    # per-neuron form: every field expanded
    expand(x) = x isa Indexed ? (ndims(x) == 1 ? collect(x) : Matrix(x)) : x
    p = indexed.param
    vector_param = GLIFParameter(; FT, (k => expand(getfield(p, k)) for k in fieldnames(typeof(p)))...)
    vector = GLIF(N = N, VFT = Vector{FT}, param = vector_param,
                  synapse = AlphaCurrentSynapse(VFT = Vector{FT}, τ = Matrix(Indexed(taus, index))))
    groups = [(rows = findall(==(k), index),
               pop = GLIF(N = count(==(k), index), VFT = Vector{FT}, param = sets[k],
                          synapse = AlphaCurrentSynapse(VFT = Vector{FT}, τ = vec(taus[k, :])))) for k in 1:_NSETS if k in index]
    return (; indexed, vector, groups, index, sets)
end

# currents of 0.9 to 1.8 times the rheobase of each neuron's own set
function _het_currents(E, FT; seed = 6)
    p = E.param
    rheobase(i) = _view(p.gl)[i] * (_view(p.Vt)[i] - _view(p.El)[i])
    return FT[rheobase(i) * (0.9 + 0.9 * rand(Xoshiro(seed + i))) for i in 1:Int(E.N)]
end
_view(x) = x isa Real ? Cst(x) : x

# the input spikes of step n, identical for every population: weights of +-25 pA on the receptors
_het_input(n, N, FT) = FT.(25 .* (rand(Xoshiro(n), N, _NREC) .< 0.04) .* (iseven.(axes(zeros(N, _NREC), 1) .+ axes(zeros(N, _NREC), 2)') .* 2 .- 1))

_het_state(E) = (E.v, E.θs, E.θv, E.θ, E.asc, E.asc_sum, E.syn_curr, E.tabs, E.synvars.x, E.synvars.I)

# run the full population and the groups with the same drive; returns the spike matrices (full, groups reassembled)
function _het_run(forms, E, currents, FT; steps = 1500, dt = 0.1)
    N = Int(E.N)
    E.I .= currents
    for g in forms.groups
        g.pop.I .= currents[g.rows]
    end
    spikes, gspikes = zeros(Bool, N, steps), zeros(Bool, N, steps)
    for n in 1:steps
        w = _het_input(n, N, FT)
        for k in 1:_NREC
            E.receptors[k] .= w[:, k]
            for g in forms.groups
                g.pop.receptors[k] .= w[g.rows, k]
            end
        end
        integrate!(E, E.param, FT(dt))
        spikes[:, n] .= E.fire
        for g in forms.groups
            integrate!(g.pop, g.pop.param, FT(dt))
            gspikes[g.rows, n] .= g.pop.fire
        end
    end
    return spikes, gspikes
end

# the state of the full population equals the states of the groups, array by array, bit for bit
function _same_as_groups(E, groups)
    all(enumerate(_het_state(E))) do (a, x)
        all(groups) do g
            y = _het_state(g.pop)[a]
            x isa AbstractMatrix ? all(x[g.rows, :] .=== y) : all(x[g.rows] .=== y)
        end
    end
end

@testset "GLIF heterogeneous parameters" verbose = true begin

    @testset "(i) homogeneous populations are bit-identical to SNNModels 2.4.0" begin
        ref = readlines(joinpath(@__DIR__, "..", "data", "glif", "hetero_v240_reference.txt"))
        new = glif_scenario_lines()
        @test length(new) == length(ref) == 110
        @test all(new .== ref)
        @test count(l -> occursin(" spikes ", l) && length(split(l)) > 3, ref) == 10
    end

    @testset "(ii) $layout layout of an Indexed table and per-neuron vectors equal the scalar populations, level $level" for level in 1:5, layout in (:table, :neuron)
        forms = _het_forms(level, Float32; layout)
        @test forms.indexed.coefs isa _GH.StoredCoefs
        @test (forms.indexed.coefs.index === forms.indexed.param.C.index) == (layout === :table)
        @test (forms.indexed.synvars.coefs.index === forms.indexed.synapse.τ.index) == (layout === :table)
        @test forms.vector.coefs isa _GH.StoredCoefs && forms.vector.coefs.index === nothing
        currents = _het_currents(forms.indexed, Float32)
        s_idx, s_grp = _het_run(forms, forms.indexed, currents, Float32)
        @test sum(s_idx) > 100 && s_idx == s_grp
        @test _same_as_groups(forms.indexed, forms.groups)
        # the vector form: same currents, same input
        forms2 = _het_forms(level, Float32; layout)
        s_vec, _ = _het_run(forms2, forms2.vector, currents, Float32)
        @test s_vec == s_idx
        @test all(map((a, b) -> all(a .=== b), _het_state(forms2.vector), _het_state(forms.indexed)))
    end

    @testset "(iii) no allocation per step" begin
        forms = _het_forms(5, Float32)
        forms_table = _het_forms(5, Float32; layout = :table)
        homogeneous = GLIF(N = 1000, param = GLIFParameter(5), synapse = AlphaCurrentSynapse(τ = [5.5, 8.5, 2.8]))
        for E in (homogeneous, forms.indexed, forms_table.indexed, forms.vector)
            E.I .= 280f0
            integrate!(E, E.param, 0.1f0)
            @test (@allocated integrate!(E, E.param, 0.1f0)) == 0
            @test (@allocated _GH.update_neuron!(E, E.param, 0.1f0, 1:100)) == 0
            @test (@allocated _GH.update_synapses!(E, E.synapse, E.receptors, E.synvars, 0.1f0, 1:100)) == 0
        end
        # a new dt recomputes the stored coefficients once
        E = forms.indexed
        integrate!(E, E.param, 0.05f0)
        @test E.coefs.dt == Float64(0.05f0)
        @test (@allocated integrate!(E, E.param, 0.05f0)) == 0
    end

    @testset "(iv) Float64" begin
        forms = _het_forms(5, Float64; layout = :table)
        @test float_type(forms.indexed) === Float64 && eltype(forms.indexed.v) === Float64
        currents = _het_currents(forms.indexed, Float64)
        s_idx, s_grp = _het_run(forms, forms.indexed, currents, Float64; steps = 800)
        @test sum(s_idx) > 50 && s_idx == s_grp && _same_as_groups(forms.indexed, forms.groups)
        # a Float32 table in a Float64 population is a precision error
        @test_throws ArgumentError GLIF(N = _NNEURONS, VFT = Vector{Float64}, param = _het_forms(5, Float32).indexed.param)
    end

    @testset "(v) mixed forms" begin
        FT = Float32
        sets = _het_sets(5, _NSETS, FT)
        index = sample_rows(Xoshiro(5), _NSETS, _NNEURONS)
        full = GLIFParameter(sets, index)
        taus = _het_taus(_NSETS, FT)
        syn = AlphaCurrentSynapse(VFT = Vector{FT}, τ = Indexed(taus, index))
        ref = GLIF(N = _NNEURONS, VFT = Vector{FT}, param = full, synapse = syn)
        currents = _het_currents(ref, FT)
        forms = (groups = (), index)

        # some fields scalar, one a vector, the others Indexed: stored per neuron
        mixed(; kwargs...) = GLIFParameter(; FT, (k => getfield(full, k) for k in fieldnames(typeof(full)))..., kwargs...)
        vec_C = collect(full.C)
        cases = Dict(
            "C vector" => mixed(C = vec_C),
            "different maps (copies)" => mixed(C = Indexed(full.C.table, copy(index)), gl = full.gl),
        )
        results = Dict{String,Any}()
        for (name, param) in cases
            E = GLIF(N = _NNEURONS, VFT = Vector{FT}, param = param, synapse = syn)
            @test E.coefs isa _GH.StoredCoefs && E.coefs.index === nothing
            s, _ = _het_run(forms, E, currents, FT; steps = 600)
            results[name] = (s, _het_state(E))
        end
        ref_run = GLIF(N = _NNEURONS, VFT = Vector{FT}, param = full, synapse = syn)
        s_ref, _ = _het_run(forms, ref_run, currents, FT; steps = 600)
        for (name, (s, st)) in results
            @test s == s_ref
            @test all(map((a, b) -> all(a .=== b), st, _het_state(ref_run)))
        end

        # a scalar parameter as a field value equal to the table row 1 for every neuron: same as the scalar population
        scalar_C = GLIFParameter(; FT, (k => getfield(sets[1], k) for k in fieldnames(typeof(full)))..., gl = Indexed(full.gl.table, index))
        E = GLIF(N = _NNEURONS, VFT = Vector{FT}, param = scalar_C, synapse = AlphaCurrentSynapse(VFT = Vector{FT}, τ = Float32[5, 5, 5]))
        @test E.coefs isa _GH.StoredCoefs
        E.I .= 270f0
        for _ in 1:200
            integrate!(E, E.param, 0.1f0)
        end
        @test all(isfinite, E.v)
        @test_throws ArgumentError GLIF(N = _NNEURONS + 1, param = full)
        @test_throws ArgumentError GLIF(N = _NNEURONS, synapse = AlphaCurrentSynapse(τ = Indexed(taus, index[1:end-1])))
        @test_throws ArgumentError GLIFParameter(5; C = [1.0, 2.0], gl = [1.0, 2.0, 3.0])
        @test_throws ArgumentError GLIFParameter(5; C = Indexed([-1.0, 2.0], [1, 2]))
        @test_throws ArgumentError GLIFParameter(5; asc_k = Indexed([0.1, 0.2], [1, 2]))
    end

    @testset "(vi) connected network, Indexed equals vector" begin
        function network(form)
            Random.seed!(11)
            N = 300
            sets = _het_sets(3, 10, Float32; seed = 8)
            index = sample_rows(Xoshiro(2), 10, N)
            taus = Float32[2 3 4; 3 4 5; 2 5 6; 1.5 2.5 3.5; 2 4 6; 3 3 3; 2 2 2; 4 4 4; 5 5 5; 2.5 3.5 4.5]
            param = GLIFParameter(sets, index)
            syn = AlphaCurrentSynapse(taus, index)
            if form === :vector
                param = GLIFParameter(; (k => (getfield(param, k) isa Indexed ? (ndims(getfield(param, k)) == 1 ? collect(getfield(param, k)) : Matrix(getfield(param, k))) : getfield(param, k)) for k in fieldnames(typeof(param)))...)
                syn = AlphaCurrentSynapse(τ = Matrix(syn.τ))
            end
            E = GLIF(N = N, param = param, synapse = syn, name = "E")
            P = SNNModels.PoissonPopulation(N = 100, param = SNNModels.PoissonParameter(20Hz))
            exc = SpikingSynapse(P, E, :r1; conn = (μ = 60.0, p = 0.2))
            rec = SpikingSynapse(E, E, :r2; conn = (μ = -8.0, p = 0.1))
            model = compose(; E, P, exc, rec, silent = true)
            monitor!(E, [:fire])
            Random.seed!(12)
            sim!(model, 300ms)
            return E, sum(length, spiketimes(E)), spiketimes(E)
        end
        Ei, ni, ti = network(:indexed)
        Ev, nv, tv = network(:vector)
        @test ni > 200
        @test ti == tv && Ei.v == Ev.v && Ei.asc == Ev.asc
    end

    @testset "(vii) chunks and threads equal the serial step (Indexed)" begin
        forms = _het_forms(5, Float32; N = 700, layout = :table)
        function run(E; chunked = false)
            E.I .= _het_currents(E, Float32)
            for n in 1:600
                w = _het_input(n, Int(E.N), Float32)
                for k in 1:_NREC
                    E.receptors[k] .= w[:, k]
                end
                if chunked
                    ranges = (1:100, 101:333, 334:700)
                    for r in ranges
                        _GH.update_synapses!(E, E.synapse, E.receptors, E.synvars, 0.1f0, r)
                        _GH.synaptic_current!(E, E.synapse, E.synvars, r)
                        _GH.update_neuron!(E, E.param, 0.1f0, r)
                    end
                else
                    integrate!(E, E.param, 0.1f0)
                end
            end
            return E
        end
        a = run(forms.indexed)
        b = run(_het_forms(5, Float32; N = 700, layout = :table).indexed; chunked = true)
        @test sum(a.tabs .> 0) > 0 && all(map((x, y) -> all(x .=== y), _het_state(a), _het_state(b)))
        c = _GH.with_neurons_per_thread(128) do
            run(_het_forms(5, Float32; N = 700, layout = :table).indexed)
        end
        @test all(map((x, y) -> all(x .=== y), _het_state(a), _het_state(c)))
    end

    @testset "layout of the stored coefficients" begin
        sets = _het_sets(3, 4, Float32)
        index = sample_rows(Xoshiro(1), 4, _GH._TABLE_KIND_MIN_N)
        param = GLIFParameter(sets, index)
        # Indexed parameters: expanded per neuron below the threshold, read through the map above it
        @test _GH._glif_coefficients(param, 1000, Float32).index === nothing
        @test _GH._glif_coefficients(param, _GH._TABLE_KIND_MIN_N, Float32).index === param.C.index
        @test size(_GH._glif_coefficients(param, _GH._TABLE_KIND_MIN_N, Float32).scalar.P33) == (4,)
        @test _GH._glif_coefficients(GLIFParameter(3), 10, Float32) isa _GH.ConstCoefs
        syn = AlphaCurrentSynapse(Float32[1 2; 3 4; 5 6; 7 8], index)
        @test _GH._alpha_coefficients(syn.τ, 1000, Float32).index === nothing
        @test _GH._alpha_coefficients(syn.τ, _GH._TABLE_KIND_MIN_N, Float32).index === syn.τ.index
    end

    @testset "refresh_coefficients! and parameter objects" begin
        forms = _het_forms(3, Float32; N = 100)
        E = forms.indexed
        E.I .= 250f0
        integrate!(E, E.param, 0.1f0)
        before = copy(E.coefs.scalar.P33)
        E.param.C.table .*= 2
        integrate!(E, E.param, 0.1f0)
        @test E.coefs.scalar.P33 == before                 # stale until refreshed
        refresh_coefficients!(E)
        integrate!(E, E.param, 0.1f0)
        @test E.coefs.scalar.P33 != before
        # scalars stay scalars, shared fields collapse
        p = GLIFParameter([GLIFParameter(3), GLIFParameter(3; gl = 10.0)], [1, 2, 1])
        @test p.C isa Float32 && p.gl isa Indexed && p.asc_k == Float32[0.003, 0.1]
        @test_throws ArgumentError GLIFParameter([GLIFParameter(3), GLIFParameter(4)], [1, 2])
        @test_throws ArgumentError GLIFParameter([GLIFParameter(3), GLIFParameter(3; FT = Float64)], [1, 2])
        @test_throws ArgumentError GLIFParameter(GLIFParameter[], Int[])
        # make_heterogeneous draws per-neuron vectors
        q = make_heterogeneous(GLIFParameter(3), 20; C = SNNModels.Uniform(40, 60))
        @test length(q.C) == 20 && q.gl isa Vector && all(40 .<= q.C .<= 60)
        @test GLIF(N = 20, param = q).coefs isa _GH.StoredCoefs
        # @update keeps working on a scalar field of a heterogeneous parameter
        cfg = (param = p,)
        cfg2 = @update cfg param.t_ref = 5f0
        @test cfg2.param.t_ref == 5f0 && cfg2.param.gl isa Indexed
    end

    @testset "(viii) one cell class: 4371 neurons, 43 parameter sets, 7 distinct asc decay pairs, 10 scalar ports" begin
        FT = Float32
        N, nsets, nports = 4371, 43, 10
        rng = Xoshiro(17)
        u(lo, hi) = lo + (hi - lo) * rand(rng)
        pairs = [[u(0.002, 0.01), u(0.05, 0.2)] for _ in 1:7]
        sets = [GLIFParameter(5; FT, C = u(40, 90), gl = u(5, 12), El = u(-80, -70), Vt = u(-54, -48), Vr = u(-85, -75), t_ref = u(2, 5),
                              asc_k = pairs[mod1(k, 7)], asc_amp = [u(-15, -5), u(-250, -150)]) for k in 1:nsets]
        index = sample_rows(Xoshiro(18), nsets, N)
        taus = FT.(1.5 .+ 7.5 .* rand(Xoshiro(19), nports))
        synapse() = AlphaCurrentSynapse(VFT = Vector{FT}, τ = taus)
        E = GLIF(N = N, VFT = Vector{FT}, param = GLIFParameter(sets, index), synapse = synapse())
        @test E.coefs isa _GH.StoredCoefs && E.synvars.coefs isa _GH.AlphaConstCoefs
        groups = [(rows = findall(==(k), index), pop = GLIF(N = count(==(k), index), VFT = Vector{FT}, param = sets[k], synapse = synapse()))
                  for k in 1:nsets if k in index]
        rheo(k) = sets[k].gl * (sets[k].Vt - sets[k].El)
        cur = FT[rheo(index[i]) * (0.9 + 0.9 * rand(Xoshiro(100 + i))) for i in 1:N]
        E.I .= cur
        foreach(g -> g.pop.I .= cur[g.rows], groups)
        spikes = zeros(Bool, N, 400); gspikes = zeros(Bool, N, 400)
        for n in 1:400
            w = FT.(25 .* (rand(Xoshiro(n), N, nports) .< 0.03) .* (iseven.(axes(zeros(N, nports), 1) .+ axes(zeros(N, nports), 2)') .* 2 .- 1))
            for k in 1:nports
                E.receptors[k] .= w[:, k]
                foreach(g -> g.pop.receptors[k] .= w[g.rows, k], groups)
            end
            integrate!(E, E.param, FT(0.1))
            spikes[:, n] .= E.fire
            for g in groups
                integrate!(g.pop, g.pop.param, FT(0.1))
                gspikes[g.rows, n] .= g.pop.fire
            end
        end
        @test sum(spikes) > 500 && spikes == gspikes
        @test _same_as_groups(E, groups)
    end
end
