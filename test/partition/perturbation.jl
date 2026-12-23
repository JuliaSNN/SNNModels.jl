#=
`perturbation!` in partitioned runs: a function called before every step with the whole model.

Inputs    networks run with a function that changes the state of the model at given times and logs what it is given.
Outputs   tests: with one partition the function gets what the serial loop gives it and the run equals the serial one; with several partitions the request
          is refused if the function is not declared local (`local_perturbation.jl`), and the same change made between two runs (`gather!`, change, `partition`) equals the serial run with the function.
=#
@isdefined(test_exact) || include("helpers.jl")
@isdefined(serial_differences) || include("helpers.jl")

# The function of the tests: it logs `t`, `dt` and `start_time` at every step, and at the step of `at` (ms since the start of the run) it silences a population
# and strengthens a synapse. `changes!` is the change alone, for the runs made in pieces.
function change_model!(P, C)
    P[1].v .-= 5.0f0
    C[1].W .*= 1.5f0
    return nothing
end
function perturbation_with(log; at)
    return function (; P, C, S, t, dt, start_time)
        push!(log, (t, dt, start_time))
        abs(t - at) < dt / 2 && change_model!(P, C)               # the step at `at`, whatever the rounding of dt
        return nothing
    end
end

@testset "one partition: the serial loop calls it, $(plastic ? "train!" : "sim!"), dt = $dt, from $(start / 1000) s" for plastic in (false, true), dt in TIME_STEPS,
    start in (0.0, 2100e3)

    build() = ei_network(; delay = :het, ltp = STDPGerstner())
    at = 20 * Float64(dt)                                    # the 21st step
    durations = [Float32(50 * dt), Float32(30 * dt)]

    logA, A, clockA = [], build(), Time(start; dt)
    for duration in durations
        (plastic ? train! : sim!)(A.P, A.C, A.S; dt, duration, time = clockA, perturbation! = perturbation_with(logA; at))
    end

    logB, B, clockB = [], build(), Time(start; dt)
    pm = partition(B.P, B.C, B.S, 1; dt, time = clockB)
    for duration in durations
        (plastic ? train! : sim!)(pm, duration; perturbation! = perturbation_with(logB; at))
    end
    gather!(pm)

    @test logB == logA && length(logA) == 80
    @test all(entry -> isapprox(entry[3], start; atol = 1e-6) || isapprox(entry[3], start + 50 * Float64(dt); atol = 1e-3), logA)
    @test serial_differences(A, B) == String[]
    @test A.C[1].W != build().C[1].W                          # the change was made
end

@testset "several partitions: refused, and the run in pieces equals the serial one" begin
    build() = ei_network(; delay = :het)
    workers = available_workers(3)

    refused, clock = build(), Time()
    pm = partition(refused.P, refused.C, refused.S, 3; dt = PDT, time = clock)
    @test_throws "perturbation!" sim!(pm, 5.0f0; workers, pin = false, perturbation! = (; kwargs...) -> nothing)
    @test_throws "gather!" sim!(pm, 5.0f0; workers, pin = false, perturbation! = (; kwargs...) -> nothing)
    @test get_time(clock) == 0                               # nothing ran

    # the change at the 21st step, made between two partitioned runs, as the message says
    A = build()
    sim!(A.P, A.C, A.S; dt = PDT, duration = Float32(50 * PDT), perturbation! = perturbation_with([]; at = 20 * Float64(PDT)))
    B, clock = build(), Time()
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, time = clock)
    sim!(pm, Float32(20 * PDT); workers, pin = false)
    gather!(pm)
    change_model!(B.P, B.C)
    pm = partition(B.P, B.C, B.S, 3; dt = PDT, time = clock)
    sim!(pm, Float32(30 * PDT); workers, pin = false)
    gather!(pm)
    @test serial_differences(A, B) == String[]
end
