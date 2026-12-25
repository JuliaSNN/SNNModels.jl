#=
MPI transport of the partitions (`src/partition/transport.jl`).

Inputs    the messages of a process: `Int32` words of spikes in a run, bytes between the runs.
Outputs   `SNNModels.mpi_transport` and the methods of a `PartitionTransport`.

The thread that calls MPI is the first worker of the run, which need not be the thread that has initialised it: the thread level is `:serialized`.
=#
module SNNModelsMPIExt

using SNNModels, MPI
using SNNModels: PartitionTransport

struct MPITransport <: PartitionTransport
    comm::MPI.Comm
    rank::Int
    size::Int
end

function SNNModels.mpi_transport(comm::MPI.Comm = MPI.COMM_WORLD)
    MPI.Initialized() || MPI.Init(; threadlevel = :serialized)
    level = MPI.Query_thread()
    level >= MPI.THREAD_SERIALIZED || Threads.nthreads() == 1 || throw(ArgumentError(
        "mpi_transport: MPI was initialised with the thread level $level; a model with several threads needs `MPI.Init(; threadlevel = :serialized)`"))
    return MPITransport(comm, MPI.Comm_rank(comm), MPI.Comm_size(comm))
end

SNNModels._nprocesses(t::MPITransport) = t.size
SNNModels._process(t::MPITransport) = t.rank + 1
SNNModels._synchronise(t::MPITransport) = MPI.Barrier(t.comm)

SNNModels._allgather!(t::MPITransport, received::Vector{Int32}, sent::Vector{Int32}, n::Int) =
    MPI.Allgather!(MPI.Buffer(sent, Cint(n), MPI.Datatype(Int32)), MPI.UBuffer(received, n), t.comm)

SNNModels._allgatherv!(t::MPITransport, received::Vector{Int32}, sent::Vector{Int32}, n::Int, lengths::Vector{Int32}) =
    MPI.Allgatherv!(MPI.Buffer(sent, Cint(n), MPI.Datatype(Int32)), MPI.VBuffer(received, lengths), t.comm)

# One process after the other, in pieces that the 32-bit counts of MPI can hold.
function SNNModels._allgather_bytes(t::MPITransport, bytes::Vector{UInt8}; piece = 2^30)
    lengths = MPI.Allgather(length(bytes), t.comm)
    return map(0:(t.size-1)) do root
        message = root == t.rank ? bytes : Vector{UInt8}(undef, lengths[root+1])
        for first in 1:piece:length(message)
            MPI.Bcast!(view(message, first:min(first + piece - 1, length(message))), t.comm; root)
        end
        message
    end
end

function SNNModels._abort_processes(t::MPITransport, exception, trace)
    print(stderr, "process $(t.rank + 1) of $(t.size) failed, all processes are stopped\n", sprint(showerror, exception, trace), "\n")
    flush(stderr)
    MPI.Abort(t.comm, 1)
end

end
