#=
Saving a model that has run in partitions, and continuing a loaded one in partitions.

Inputs    networks run in partitions, with and without `gather!`, saved with `save_model` and loaded with `load_model`.
Outputs   tests: a model whose partitions have run since the last `gather!` is not saved (`ArgumentError`); the gathered model is saved, and the loaded
          model, partitioned and continued, equals the uninterrupted run bit for bit.
=#
@isdefined(test_exact) || include("helpers.jl")

model_of(net, clock) = (; pop = net.P, syn = net.C, stim = net.S, time = clock)
net_of(model) = (; P = collect(AbstractPopulation, model.pop), C = collect(AbstractConnection, model.syn), S = collect(AbstractStimulus, model.stim))

saved_and_loaded(model; name = "partition_model") = mktempdir() do dir
    save_model(; model, path = dir, name, info = (n = 1,))
    return load_model(dir, name, (n = 1,)).model
end

@testset "a model with stale state is not saved" begin
    build() = ei_network(; delay = :het)
    B, clock = build(), Time()
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, time = clock)
    sim!(pm, 5.0f0; workers = available_workers(3), pin = false)
    model = model_of(B, clock)

    mktempdir() do dir
        @test_throws "gather!" save_model(; model, path = dir, name = "stale", info = (n = 1,))
        @test_throws "gather!" SNNsave(model; path = dir, name = "stale", info = (n = 1,), type = :model)
        @test isempty(readdir(dir))                                    # nothing was written

        gather!(pm)
        @test save_model(; model, path = dir, name = "stale", info = (n = 1,)) isa String

        # a new run makes the model stale again; a model of one partition never is
        sim!(pm, 5.0f0; workers = available_workers(3), pin = false)
        @test_throws "gather!" save_model(; model, path = dir, name = "stale", info = (n = 1,), count = 1)
        gather!(pm)
        @test save_model(; model, path = dir, name = "stale", info = (n = 1,), count = 1) isa String
    end

    one, clock = build(), Time()
    single = partition(one.P, one.C, one.S, 1; dt = PDT, time = clock)
    sim!(single, 5.0f0)
    mktempdir() do dir
        @test save_model(; model = model_of(one, clock), path = dir, name = "single", info = (n = 1,)) isa String
    end
end

@testset "load, partition, continue: $(plastic ? "train!" : "sim!"), dt = $dt, from $(start / 1000) s" for plastic in (false, true), dt in TIME_STEPS,
    start in (0.0, 2100e3)

    build() = ei_network(; delay = :het, ltp = STDPGerstner(), stimuli = (E, I) -> poisson_layers(E, I, :ge))
    durations = [Float32(240 * dt), Float32(240 * dt)]

    A, clockA = build(), Time(start; dt)
    foreach(duration -> (plastic ? train! : sim!)(A.P, A.C, A.S; dt, duration, time = clockA), durations)

    for (nparts, owners) in ((2, nothing), (3, random_owners), (8, nothing))
        B, clockB = build(), Time(start; dt)
        pm = partition(B.P, B.C, B.S, nparts; dt, time = clockB, assignment = assign(B, nparts, owners))
        (plastic ? train! : sim!)(pm, durations[1]; workers = available_workers(nparts), pin = false)
        gather!(pm)
        stream = copy(Random.default_rng())                           # the file holds no random stream, as in a serial run

        loaded = saved_and_loaded(model_of(B, clockB))
        L = net_of(loaded)
        copy!(Random.default_rng(), stream)
        pm = partition(L.P, L.C, L.S, nparts; dt, time = loaded.time, assignment = assign(L, nparts, owners))
        (plastic ? train! : sim!)(pm, durations[2]; workers = available_workers(nparts), pin = false)
        gather!(pm)

        clear_records!(model_of(A, clockA)); clear_records!(loaded)             # the loaded model records only its second part
        @test (nparts, serial_differences(A, L; records = false)) == (nparts, String[])
        @test get_time(loaded.time) ≈ get_time(clockA)
    end
end
