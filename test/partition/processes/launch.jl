#=
Starts `program.jl` in MPI processes on this machine, with the project of the session.

Inputs    the package MPI in the project; without it the tests are reported as skipped. `SNN_MPIEXEC_FLAGS`: further options of the launcher, separated by spaces.
Outputs   tests: 1, 2 and 4 processes give the results of the serial run, also if process 1 changes the model between two runs; `advise` gives the same advice in every process; what is refused; a failure in one process ends all of them.
On several nodes the program is started by the script of the job: `mpirun -n 4 --map-by ppr:2:node julia --project=... program.jl`.
=#
using Test

const PROGRAM = joinpath(@__DIR__, "program.jl")

# Exit code and output of `n` processes with `threads` threads each; the processes are stopped after `limit` seconds.
function launch(mode, n, threads; limit = 1800)
    flags = split(get(ENV, "SNN_MPIEXEC_FLAGS", ""))
    command = `$(MPI.mpiexec()) -n $n $flags $(Base.julia_cmd()) -t $threads --project=$(Base.active_project()) $PROGRAM $mode`
    output = IOBuffer()
    process = run(pipeline(ignorestatus(command); stdout = output, stderr = output); wait = false)
    timer = Timer(_ -> kill(process), limit)
    wait(process)
    close(timer)
    return process.exitcode, String(take!(output))
end

if Base.find_package("MPI") === nothing
    @info "skipped, needs the package MPI" what = "partitions in several processes"
    @test_skip "partitions in several processes"
else
    @eval using MPI
    @testset "exact: $n processes, $threads threads" for (n, threads) in ((1, 1), (2, 1), (2, 2), (4, 1))
        code, output = Base.invokelatest(launch, "exact", n, threads)
        code == 0 || print(output)
        @test code == 0 && occursin("OK exact, $n processes, $threads threads", output)
    end
    @testset "changes of the model between two runs" begin
        code, output = Base.invokelatest(launch, "between", 2, 1)
        code == 0 || print(output)
        @test code == 0 && occursin("OK between", output)
    end
    @testset "every plasticity rule" begin
        code, output = Base.invokelatest(launch, "rules", 2, 1)
        code == 0 || print(output)
        @test code == 0 && occursin("OK rules", output)
    end
    @testset "advise" begin
        code, output = Base.invokelatest(launch, "advice", 2, 1)
        code == 0 || print(output)
        @test code == 0 && occursin("OK advice", output)
    end
    @testset "refusals" begin
        code, output = Base.invokelatest(launch, "refusals", 2, 1)
        code == 0 || print(output)
        @test code == 0
    end
    @testset "failure in one process" begin
        code, output = Base.invokelatest(launch, "failure", 2, 1; limit = 300)
        @test code != 0 && occursin("all processes are stopped", output) && !occursin("went on after the failure", output)
    end
end
