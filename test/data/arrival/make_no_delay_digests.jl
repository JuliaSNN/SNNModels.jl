#=
Writes `no_delay_digests.txt`, read by `test/arrival/no_delay_unchanged.jl`.

Run it with the package at the commit whose results are the reference:
    julia -t 1 --project=<environment with that version> make_no_delay_digests.jl <commit>
=#
const WRITE_DIGESTS = true
include(joinpath(@__DIR__, "..", "..", "arrival", "no_delay_unchanged.jl"))

open(DIGESTS, "w") do io
    println(io, "# results of synapses without transmission delay, SNNModels at commit ", only(ARGS))
    println(io, "# cpu ", Sys.CPU_NAME)
    println(io, "# key | SHA-256 of the bits | sums of the weights, the efficacies, the inputs (network: spike times)")
    for (key, (hash, numbers)) in all_runs()
        println(io, key, " | ", hash, " | ", join(numbers, " "))
    end
end
