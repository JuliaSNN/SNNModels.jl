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

# Name and version of the MPI library.
function SNNModels._mpi_library()
    name, version = MPI.identify_implementation()
    return "$name $version"
end

SNNModels._nprocesses(t::MPITransport) = t.size
SNNModels._process(t::MPITransport) = t.rank + 1
SNNModels._synchronise(t::MPITransport) = MPI.Barrier(t.comm)

SNNModels._allgather!(t::MPITransport, received::Vector{Int32}, sent::Vector{Int32}, n::Int) =
    MPI.Allgather!(MPI.Buffer(sent, Cint(n), MPI.Datatype(Int32)), MPI.UBuffer(received, n), t.comm)

SNNModels._allgatherv!(t::MPITransport, received::Vector{Int32}, sent::Vector{Int32}, n::Int, lengths::Vector{Int32}) =
    MPI.Allgatherv!(MPI.Buffer(sent, Cint(n), MPI.Datatype(Int32)), MPI.VBuffer(received, lengths), t.comm)

# The counts of MPI are 32-bit numbers: long messages go in pieces.
const PIECE = 2^30
_pieces(bytes) = (view(bytes, first:min(first + PIECE - 1, length(bytes))) for first in 1:PIECE:length(bytes))

# The bytes of the process with the rank `root`.
function _broadcast(t::MPITransport, bytes::Vector{UInt8}, root::Int)
    count = [length(bytes)]
    MPI.Bcast!(count, t.comm; root)
    message = root == t.rank ? bytes : Vector{UInt8}(undef, only(count))
    foreach(piece -> MPI.Bcast!(piece, t.comm; root), _pieces(message))
    return message
end

SNNModels._broadcast_bytes(t::MPITransport, bytes::Vector{UInt8}) = _broadcast(t, bytes, 0)
SNNModels._allgather_bytes(t::MPITransport, bytes::Vector{UInt8}) = map(root -> _broadcast(t, bytes, root), 0:(t.size-1))

function SNNModels._send_bytes(t::MPITransport, bytes::Vector{UInt8}, q::Int)
    MPI.Send([length(bytes)], t.comm; dest = q - 1, tag = 0)
    foreach(piece -> MPI.Send(piece, t.comm; dest = q - 1, tag = 1), _pieces(bytes))
    return nothing
end

function SNNModels._receive_bytes(t::MPITransport, q::Int)
    count = [0]
    MPI.Recv!(count, t.comm; source = q - 1, tag = 0)
    bytes = Vector{UInt8}(undef, only(count))
    foreach(piece -> MPI.Recv!(piece, t.comm; source = q - 1, tag = 1), _pieces(bytes))
    return bytes
end

function SNNModels._abort_processes(t::MPITransport, exception, trace)
    print(stderr, "process $(t.rank + 1) of $(t.size) failed, all processes are stopped\n", sprint(showerror, exception, trace), "\n")
    flush(stderr)
    MPI.Abort(t.comm, 1)
end

end
