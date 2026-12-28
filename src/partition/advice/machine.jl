#=
What a run may use: Julia threads, cores, SLURM allocation, MPI processes.

Purpose   `advise` compares what the model can use with what the program has been given.
Inputs    the affinity of the process, `/sys` (Linux), the environment variables of SLURM and of the MPI launcher, the transport.
Outputs   `Machine` (`_describe_machine`), `_time_exchange` (duration of one exchange between the processes).
=#

"""
    ProcessPlace

One Julia process: its node, its threads, the cores that it may use (numbers of the system), and how many physical cores these are.
"""
struct ProcessPlace
    host::String
    threads::Int
    cores::Vector{Int}
    physical::Int
end

"""
    Machine

- `places`: a `ProcessPlace` per process of the transport, that of process 1 first.
- `node_cores`, `sockets`: physical cores and sockets of the node of process 1, also those that the program may not use.
- `slurm`: what the job has been given (`nothing` outside SLURM).
- `launched`: number of processes started by an MPI launcher, by its environment variables (0: none).
- `mpi`: name of the MPI library if the package `MPI` is loaded, otherwise empty.
- `exchange_us`: median duration of an exchange of a short message between the processes, in µs (`NaN` for one process).
"""
struct Machine
    places::Vector{ProcessPlace}
    node_cores::Int
    sockets::Int
    slurm::Union{Nothing,NamedTuple{(:job, :nodes, :cpus_per_task, :tasks),NTuple{4,Int}}}
    launched::Int
    mpi::String
    exchange_us::Float64
end

# Name of the MPI library; the method is in `ext/SNNModelsMPIExt.jl`.
function _mpi_library end

# Collective.
function _describe_machine(transport::PartitionTransport)
    places = ProcessPlace[place for place in _allgather_objects(transport, _this_place())]
    node = _online_cores()
    mpi = isempty(methods(_mpi_library)) ? "" : _mpi_library()
    return Machine(places, _physical_cores(node), _sockets(node), _slurm_job(), _launched_processes(), mpi, _time_exchange(transport))
end

# Outside Linux the affinity cannot be read: all cores of the machine.
function _this_place()
    cores = _cores(_thread_affinity())
    isempty(cores) && (cores = collect(0:(Sys.CPU_THREADS-1)))
    return ProcessPlace(gethostname(), Threads.nthreads(:default), cores, _physical_cores(cores))
end

_topology(core::Int, what::String) = joinpath("/sys/devices/system/cpu", "cpu$core", "topology", what)
_read_topology(core::Int, what::String) = (file = _topology(core, what); isfile(file) ? String(strip(read(file, String))) : "")
_online_cores() = [c for c in 0:1023 if isfile(_topology(c, "core_id"))]

# Two hardware threads of one core count once: they share its arithmetic units.
function _physical_cores(cores)
    isempty(cores) && return Sys.CPU_THREADS
    siblings = [_read_topology(c, "thread_siblings_list") for c in cores]
    return any(isempty, siblings) ? length(cores) : length(unique(siblings))
end
_sockets(cores) = max(1, length(unique(_read_topology(c, "physical_package_id") for c in cores)))

_environment_number(name) = something(tryparse(Int, get(ENV, name, "")), 0)

function _slurm_job()
    job = _environment_number("SLURM_JOB_ID")
    job == 0 && return nothing
    atleast1(name) = max(1, _environment_number(name))
    return (; job, nodes = atleast1("SLURM_JOB_NUM_NODES"), cpus_per_task = atleast1("SLURM_CPUS_PER_TASK"), tasks = atleast1("SLURM_NTASKS"))
end

# Open MPI, then MPICH and Intel MPI.
_launched_processes() = max(_environment_number("OMPI_COMM_WORLD_SIZE"), _environment_number("PMI_SIZE"))

# Collective. Messages of 1 kB, as those of a small network; the first calls open the connections.
function _time_exchange(transport::PartitionTransport; words = 256, calls = 300)
    n = _nprocesses(transport)
    n == 1 && return NaN
    sent, received = zeros(Int32, words), zeros(Int32, words * n)
    _synchronise(transport)
    foreach(_ -> _allgather!(transport, received, sent, words), 1:50)
    durations = map(1:calls) do _
        start = time_ns()
        _allgather!(transport, received, sent, words)
        (time_ns() - start) / 1e3
    end
    return _broadcast_object(transport, sort!(durations)[calls÷2])::Float64
end

# ---- questions ------------------------------------------------------------------------------------------------------------------------------

# Threads of a process that have a physical core each.
_usable(place::ProcessPlace) = min(place.threads, place.physical)

_hosts(machine::Machine) = unique(place.host for place in machine.places)

# Nodes on which the processes have more threads than there are cores for all of them.
function _crowded_hosts(machine::Machine)
    return filter(_hosts(machine)) do host
        here = filter(place -> place.host == host, machine.places)
        sum(place -> place.threads, here) > _physical_cores_of(here)
    end
end
# Processes that are bound to separate cores add up; those that share a set of cores have it once.
_physical_cores_of(places) = sum(cores -> first(p.physical for p in places if p.cores == cores), unique(place.cores for place in places))
