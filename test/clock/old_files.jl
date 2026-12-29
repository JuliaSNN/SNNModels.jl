#=
Files written with a Float32 clock
==================================

Purpose: models saved by SNNModels 2.5.0 and 2.6.1 (format 2) load with `SNNload`, are readable as they are, and continue with the exact
clock. The loaded clock starts from the stored time and step counter, which are not corrected.

Inputs: `test/data/clock/data_v250.jld2`, `data_v261.jld2` (made by `make_clock_fixture.jl`: 300 ms at `dt = 0.1` ms, records of 200 to 300
ms of activity, a perturbation store, spikes pending in the spike list) and the values read by the version that wrote them (`.txt`).
Outputs: test results.
=#
using SNNModels
using Test
using JLD2
@load_units

const _CLOCK_DATA = joinpath(@__DIR__, "..", "data", "clock")

# "name value value ..." lines written with the file
_stored_values(tag) = Dict(first(words) => parse.(Float64, words[2:end]) for words in split.(readlines(joinpath(_CLOCK_DATA, "data_$tag.txt"))))

_load_old(tag) = SNNload(path = joinpath(_CLOCK_DATA, "data_$tag.jld2")).model

@testset "Files of SNNModels $tag" for tag in ("v250", "v261")
    stored = _stored_values(tag)
    start = Float64(Float32(stored["time"][1]))
    model = _load_old(tag)
    (; post) = model.pop
    (; syn) = model.syn
    (; stim) = model.stim

    @testset "loaded state" begin
        @test model.time isa Time{Float32}
        @test get_time(model) == start                       # 300.0091: the drift of the old clock is kept
        @test get_step(model.time) == 3000
        @test syn.STPVars.last_spike isa Vector{Float64} && 0 < maximum(syn.STPVars.last_spike) <= start
        @test syn.LTPVars.last_pre isa Vector{Float64} && syn.LTPVars.last_post isa Vector{Float64}
        @test maximum(syn.LTPVars.last_pre) == maximum(syn.STPVars.last_spike)
    end

    @testset "records are readable without being continued" begin
        @test length.(spiketimes(post)) == stored["spikes"]
        @test spiketimes(Float64, post) == spiketimes(post)     # Float32 values
        @test size(getvariable(post, :v)) == (20, 301)
        v, r = record(post, :v; range = true)
        @test eltype(r) == Float64 && last(r) == start
        rates, _ = firing_rate(post; interval = 0:10:300, interpolate = false)
        @test sum(rates) > 0
        window = only(perturbation_windows(post, :v, "kick"))
        @test size(window.data) == (20, 20) && window.tstart isa Float64
        @test 0 < window.tstart < window.tend < start
        @test !isempty(only(perturbation_windows(post, :fire, "kick")).data.times)
        @test length(first(perturbation_record(post, :fire, "kick", 0:1ms:300ms))) == 20
    end

    @testset "continued" begin
        before = spiketimes(Float64, post)
        n_samples = size(getvariable(post, :v), 2)
        window = only(perturbation_windows(post, :v, "kick"))
        kick = (window.tstart, window.tend, copy(window.data))
        times = copy(stim.param.spiketimes)
        first_pending = stim.next_index[1]

        train!(model, 200.0; dt = 0.1f0)
        perturbation_test(model, 20.0; trigger! = m -> (m.pop.post.I .+= 200pA), add_records = "kick", dt = 0.1f0)

        # exact from the stored time
        @test get_time(model) ≈ start + 200 atol = 1e-9
        @test get_step(model.time) == 5000

        # the buffers are widened, the spikes recorded before are unchanged, the new ones lie on the grid of the new clock
        after = spiketimes(Float64, post)
        @test post.records[:fire][:times_buf] isa Vector{Float64}
        @test post.records[:start_time] isa Dict{Symbol,Float64} && post.records[:end_time] isa Dict{Symbol,Float64}
        @test all(map((a, b) -> a[1:length(b)] == b, after, before))
        new = reduce(vcat, map((a, b) -> a[length(b)+1:end], after, before))
        @test !isempty(new) && all(t -> start < t <= start + 200 + 1e-6, new)
        @test all(t -> abs((t - start) * 10 - round((t - start) * 10)) < 1e-6, new)
        @test size(getvariable(post, :v), 2) == n_samples + 200

        # the pending spikes are delivered, each in the first step that ends at or after its time
        delivered = spiketimes(Float64, stim)
        for k in first_pending:findlast(<=(start + 200), times)
            t = Float64(times[k])
            @test count(s -> -1e-6 <= s - t < 0.1 + 1e-6, delivered[stim.param.neurons[k]]) == 1
        end

        # the perturbation store has the old and the new window
        windows = perturbation_windows(post, :v, "kick")
        @test length(windows) == 2
        @test (windows[1].tstart, windows[1].tend, windows[1].data) == kick
        @test windows[2].tend ≈ start + 220 atol = 1e-6
    end

    @testset "saved again and reloaded" begin
        mktempdir() do dir
            SNNsave(model; path = dir, name = "again", info = (n = 1,))
            file = joinpath(SNNModels.SNNfolder(dir, "again", (n = 1,)), SNNModels.SNNfile(:data, 0))
            @test JLD2.load(file; typemap = SNNModels.upgrade_typemap)[SNNModels.FORMAT_KEY] == SNNModels.FORMAT_VERSION == 4
            again = load_data(dir, "again", (n = 1,)).model
            @test spiketimes(Float64, again.pop.post) == spiketimes(Float64, post)
            # the base of the time grid is stored too: both clocks go on together, bit by bit
            foreach(m -> train!(m, 50.0; dt = 0.1f0), (again, model))
            @test get_time(again) == get_time(model) && get_step(again.time) == get_step(model.time)
        end
    end
end

@testset "Round trip in the current format: $FT" for FT in (Float32, Float64)
    E = IF(N = 2, VFT = Vector{FT}, param = IFParameter(; FT), synapse = DoubleExpSynapse(; FT), spike = PostSpike(; FT))
    model = compose(; E, silent = true, time = Time{FT}(2_100_000.0; dt = 0.1))
    sim!(model, 100.3; dt = 0.1)
    sim!(model, 10.0; dt = 0.125)
    mktempdir() do dir
        save_model(; model, path = dir, name = "clock", info = (n = 1,))
        loaded = load_model(dir, "clock", (n = 1,)).model
        @test typeof(loaded.time) == Time{FT}
        for m in (model, loaded)
            sim!(m, 50.0; dt = 0.125)
        end
        @test all(getfield(loaded.time, f) == getfield(model.time, f) for f in fieldnames(Time))
    end
end

@testset "Spike trains saved in Float32" begin
    # a user's file with the `spiketimes` of a version that returned Float32
    trains = Vector{Float32}[[10.5, 20.25, 35], [12, 40.125]]
    mktempdir() do dir
        file = joinpath(dir, "trains.jld2")
        jldsave(file; trains)
        loaded = JLD2.load(file, "trains")
        @test loaded == trains && Spiketimes(loaded) isa Vector{Vector{Float64}}
        for x in (loaded, Spiketimes(loaded))
            @test isi(x) == [[9.75, 14.75], [28.125]]
            @test merge_spiketimes(x) == [10.5, 12, 20.25, 35, 40.125]
            @test vec(sum(first(bin_spiketimes(x; interval = 0:10:50)), dims = 2)) == [3, 2]
            @test SpikeTimeParameter(x).spiketimes == merge_spiketimes(x)
        end
        @test firing_rate(loaded; interval = 0.0:1.0:50.0, time_average = true) == firing_rate(Spiketimes(loaded); interval = 0.0:1.0:50.0, time_average = true)
    end
end

@testset "Legacy spike layout with Float32 times" begin
    # one entry per step with spikes, as recorded without `monitor!` buffers: `:time` and `:neurons`, no `:meta`
    E = IF(N = 3)
    E.records[:fire] = Dict{Symbol,AbstractVector}(:time => Float32[10.3, 20.5], :neurons => [[1, 2], [3]])
    @test spiketimes(E) == [[10.3f0], [10.3f0], [20.5f0]]
    @test spiketimes(E; interval = (10.3f0, 30.0f0)) == [[], [], [20.5f0]]           # strict bounds in the precision of the record

    # continued: widened, with the values unchanged and the new time exact
    SNNModels.record_fire!([true, false, false], E.records[:fire], Time(600_000.1; dt = 0.1f0), Dict{Symbol,Vector{Int}}())
    @test E.records[:fire][:time] == [Float64(10.3f0), 20.5, 600_000.1]
    @test spiketimes(Float64, E)[1] == [Float64(10.3f0), 600_000.1]
    @test spiketimes(E; interval = (600_000, 600_001), origin = 600_000)[1] ≈ [0.1] atol = 1e-9     # Float64 difference
end
