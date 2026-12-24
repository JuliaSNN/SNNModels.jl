# Records when something changes between two runs: one variable cleared, another time step, another number of synapses, a reset clock.
using SNNModels, Test, SparseArrays
@load_units

# n neurons with a potential that is recorded every ms
function _recorded_neuron(VFT = Vector{Float32})
    E = IF(N = 1; VFT)
    E.I .= 100
    monitor!(E, [:v]; sr = 1kHz)
    return E, compose(; E, silent = true)
end

@testset "clear_records!(obj, sym): the time axis starts with the new samples" begin
    for VFT in (Vector{Float32}, Vector{Float64})      # dense records, snapshots
        E, model = _recorded_neuron(VFT)
        monitor!(E, [:w, :fire]; sr = 1kHz)
        sim!(model, 20ms)
        clear_records!(E, :v)
        @test_throws ArgumentError record(E, :v)
        sim!(model, 10ms)
        @test record(E, :v; range = true)[2] == 21.0:1.0:30.0
        @test size(getvariable(E, :v)) == (1, 10)
        @test record(E, :w; range = true)[2] == 0.0:1.0:30.0   # the others go on
        clear_records!(E, :fire)
        sim!(model, 1ms)
        @test 30 < E.records[:start_time][:fire] <= 30.125
    end
end

@testset "Another time step starts a new record" begin
    for VFT in (Vector{Float32}, Vector{Float64})
        E, model = _recorded_neuron(VFT)
        sim!(model, 20ms; dt = 0.125f0)
        @test_logs (:warn, r"time step") match_mode = :any sim!(model, 10ms; dt = 0.25f0)
        @test record(E, :v; range = true)[2] == 21.0:1.0:30.0
        @test size(getvariable(E, :v), 2) == 10
        sim!(model, 5ms; dt = 0.25f0)
        @test record(E, :v; range = true)[2] == 21.0:1.0:35.0
    end
end

@testset "The number of synapses changed under a record of :W" begin
    ring = sparse([1, 2, 3], [2, 3, 1], Float32[1, 2, 3], 3, 3)
    one = sparse([1], [2], Float32[9], 3, 3)
    for FT in (Float32, Float64), (before, after) in ((ring, one), (one, ring))
        E = IF(N = 3; VFT = Vector{FT})
        EE = SpikingSynapse(IF(N = 3; VFT = Vector{FT}), E, :ge; conn = before, name = "ring")
        monitor!(EE, [:W])
        model = (pop = (; E), syn = (; EE), stim = (;), name = "m", time = Time())
        sim!(model, 2ms)
        SNNModels.update_sparse_matrix!(EE, after)
        error = try; sim!(model, 2ms); nothing; catch e; e; end
        @test error isa ArgumentError && occursin("ring", error.msg) && occursin(":W", error.msg) && occursin("clear_records!", error.msg)
        @test size(getvariable(EE, :W)) == (nnz(before), 3)    # the old samples are still there
        clear_records!(EE)
        sim!(model, 2ms)
        @test getvariable(EE, :W) == repeat(nonzeros(after), 1, 2)
    end
    # before the first sample nothing has to be cleared
    EE = SpikingSynapse(IF(N = 3), IF(N = 3), :ge; conn = one)
    monitor!(EE, [:W])
    SNNModels.update_sparse_matrix!(EE, ring)
    sim!([IF(N = 3)], [EE]; duration = 1ms)
    @test size(getvariable(EE, :W), 1) == 3
    # recorded synapses that do not exist any more
    EE = SpikingSynapse(IF(N = 3), IF(N = 3), :ge; conn = ring)
    monitor!(EE, [(:W, [1, 3])])
    SNNModels.update_sparse_matrix!(EE, one)
    @test_throws ArgumentError sim!([IF(N = 3)], [EE]; duration = 1ms)
    # a change in the middle of a run is not filled with the single value left
    EE = SpikingSynapse(IF(N = 3), IF(N = 3), :ge; conn = ring)
    monitor!(EE, [:W])
    @test_throws ArgumentError sim!([IF(N = 3)], [EE]; duration = 2ms,
        perturbation! = (; C, t, kw...) -> t == 1 && SNNModels.update_sparse_matrix!(C[1], one))
end

@testset "A spike of the last step before a reset is delivered but not recorded again" begin
    P, Q = Identity(N = 2), IF(N = 2)
    PQ = SpikingSynapse(P, Q, :ge; conn = sparse([1, 2], [1, 2], Float32[1, 1], 2, 2), delay_dist = SNNModels.Dirac(1.0))
    monitor!(P, :fire)
    Q.v .= -60
    monitor!(Q, [:v]; sr = 8kHz)
    response() = maximum(getvariable(Q, :v)[1, :] .- getvariable(Q, :v)[2, :])      # neuron 1 receives the spike, neuron 2 does not
    model = compose(; P, Q, PQ, silent = true)
    sim!(model, 5ms; perturbation! = (; P, t, kw...) -> (P[1].g[1] = t == 4.875))
    @test spiketimes(P) == [[5.0], []]
    @test response() == 0
    reset_time!(model)
    clear_records!(model)
    sim!(model, 5ms)
    @test spiketimes(P) == [[], []]
    @test record(Q, :v; range = true)[2][1] == 0
    @test response() > 0
    # not cleared: the spike keeps its age, once
    sim!(model, 5ms; perturbation! = (; P, t, kw...) -> (P[1].g[2] = t == 4.875))
    reset_time!(model)
    sim!(model, 5ms)
    @test spiketimes(P) == [[], [0.0]]
end

@testset "A record of one sample: the message says how to read it" begin
    P = Identity(N = 2)
    monitor!(P, [:h]; sr = 100Hz)
    P.h .= [3, 4]
    sim!(compose(; P, silent = true), 5ms)
    message = try; record(P, :h); ""; catch e; e.msg; end
    @test occursin("single sample", message) && occursin("getvariable", message)
    @test getvariable(P, :h) == record(P, :h; interpolate = false) == reshape([3, 4], 2, 1)
end

@testset "monitor! again with other indices gives a warning" begin
    warns(f) = @test_logs (:warn, r"indices") match_mode = :any f()
    E = IF(N = 5)
    monitor!(E, [(:v, [1, 2]), (:fire, [3]), :w])
    @test_logs monitor!(E, [(:v, [1, 2]), (:fire, [3]), :w])
    warns(() -> monitor!(E, [(:v, [4])]))
    warns(() -> monitor!(E, [:v]))
    warns(() -> monitor!(E, [(:w, [1])]))
    warns(() -> monitor!(E, [(:fire, [1])]))
    @test E.records[:indices][:v] == [1, 2]
end

@testset "perturbation_record(:fire): first and last step come from the perturbed run" begin
    E = Identity(N = 2)
    model = compose(; E, silent = true)
    monitor!(E, :fire)
    sim!(model, 10ms)
    # neuron 1 fires in every step of the window (10, 15]; neuron 2 in every step of the run without perturbation
    perturbation_test(model, 5ms; train = false, add_records = "k", perturbation! = (; P, t, kw...) -> (P[1].g[1] = 1))
    sim!(model, 10ms; perturbation! = (; P, t, kw...) -> (P[1].g[2] = 1))
    st, _ = perturbation_record(E, :fire, "k", 0:1.0:21.0)
    @test st[1] == 10.125:0.125:15.0
    @test st[2] == 15.125:0.125:20.0
    # only the requested interval, with the bounds of `spiketimes`
    st, _ = perturbation_record(E, :fire, "k", 12.0:1.0:14.0)
    @test st[1] == 12.125:0.125:13.875 && isempty(st[2])
end
