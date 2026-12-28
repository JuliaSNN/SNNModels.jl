"""
    SpikeTimeStimulusParameter(; spiketimes = [], neurons = [])
    SpikeTimeStimulusParameter(spiketimes::Vector{Float64}, neurons::Vector{Int})

List of input spikes for a [`SpikeTimeStimulus`](@ref): spike `k` is emitted by input
neuron `neurons[k]` at time `spiketimes[k]` (ms).

Every index lies between 1 and the number `N` of input neurons of the stimulus: `SpikeTimeStimulus` and `update_spikes!` throw an
`ArgumentError` otherwise, or if the two lists have different lengths.

`SpikeTimeStimulus` walks through the list in order, so `spiketimes` must be sorted in
increasing order. The direct constructors do not sort; prefer [`SpikeTimeParameter`](@ref),
which sorts the spikes by time and converts the times to `Float64`. A `Vector{Float32}` is accepted, but above 1048576 ms (17 min)
neighbouring `Float32` times are 0.125 ms apart.

# Fields
- `spiketimes::VFT = []`: spike times (ms), sorted (`VFT = Vector{Float64}` by default). Independent of the precision of the model.
- `neurons::Vector{Int} = []`: index of the input neuron of each spike (same length).

# Related functions
- `SpikeTimeParameter(spiketimes, neurons)`, `SpikeTimeParameter(; spiketimes, neurons)`,
  `SpikeTimeParameter(st::Spiketimes)`: build a sorted parameter.
- `shift_spikes!(param, delay)`: add `delay` to all spike times.
- `max_neuron(param)`: largest input neuron index (0 if empty).
"""
SpikeTimeStimulusParameter

@snn_kw struct SpikeTimeStimulusParameter{VFT = Vector{Float64},VIT = Vector{Int}} <:
               AbstractStimulusParameter
    spiketimes::VFT=[]
    neurons::VIT=[]
end

"""
    SpikeTimeParameter(spiketimes::Vector, neurons::Vector{Int})
    SpikeTimeParameter(; neurons = Int[], spiketimes = Float64[])
    SpikeTimeParameter(st::Vector{<:Vector{<:Real}})

Build a [`SpikeTimeStimulusParameter`](@ref).

- `SpikeTimeParameter(spiketimes, neurons)`: asserts equal lengths, sorts the pairs by spike
  time and converts the times to `Float64`. A `Float32` time is read as its decimal value (`10.3f0` as 10.3 ms).
- `SpikeTimeParameter(st)` with one vector of spike times per input neuron (`st[i]` are the times of neuron `i`, e.g. a
  `Spiketimes`): flattens them and sorts by time, with the same conversion.
- The keyword form `SpikeTimeParameter(; neurons, spiketimes)` passes the vectors unchanged: it does NOT
  sort, and it keeps their element type.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
param = SNN.SpikeTimeParameter([30ms, 10ms, 20ms], [1, 2, 3])
param.spiketimes, param.neurons   # ([10.0, 20.0, 30.0], [2, 3, 1])
```
"""
SpikeTimeParameter(; neurons = Int[], spiketimes = Float64[]) =
    SpikeTimeStimulusParameter(spiketimes, neurons)

function SpikeTimeParameter(spiketimes::VFT, neurons::Vector{Int}) where {VFT<:Vector}
    @assert length(spiketimes) == length(neurons) "spiketimes and neurons must have the same length"
    _check_spike_rounding(spiketimes)
    order = sort(1:length(spiketimes), by = x -> spiketimes[x])
    return SpikeTimeStimulusParameter(Float64[_ms64(t) for t in spiketimes[order]], neurons[order])
end

function SpikeTimeParameter(spiketimes::Vector{<:Vector{<:Real}})
    foreach(_check_spike_rounding, spiketimes)
    neurons = Int[]
    times = Float64[]
    for i in eachindex(spiketimes)
        for t in spiketimes[i]
            push!(neurons, i)
            push!(times, _ms64(t))
        end
    end
    order = sort(1:length(times), by = x -> times[x])
    return SpikeTimeStimulusParameter(times[order], neurons[order])
end

# The spike times keep their type whatever the precision of the target, and the stimulus shares the object given by the user:
# spikes added to `param.spiketimes` from outside are seen by the stimulus.
convert_precision(param::SpikeTimeStimulusParameter, ::Type{T}) where {T<:AbstractFloat} = param

# One input neuron in `1:N` for every spike time.
function _check_spike_list(spikes, N::Integer, name)
    length(spikes.spiketimes) == length(spikes.neurons) || throw(ArgumentError(
        "SpikeTimeStimulus $name: $(length(spikes.spiketimes)) spike times for $(length(spikes.neurons)) neuron indices"))
    outside = findfirst(n -> !(1 <= n <= N), spikes.neurons)
    outside === nothing || throw(ArgumentError(
        "SpikeTimeStimulus $name: spike $outside is emitted by the input neuron $(spikes.neurons[outside]), the stimulus has $N input neurons"))
    return nothing
end

## SpikeTimeStimulus
@doc raw"""
    SpikeTimeStimulus(post::AbstractPopulation, sym::Symbol, comp = nothing;
                      conn, param::SpikeTimeStimulusParameter, N = nothing, name = "SpikeTime")
    Stimulus(param::SpikeTimeStimulusParameter, post, sym, comp = nothing; conn, kwargs...)

Deliver a predefined list of spikes from `N` virtual input neurons to `post` through a
sparse weight matrix.

`conn` is a connectivity NamedTuple (e.g. `(p = 0.1, μ = 1.0)`, see `sparse_matrix`) or a
weight matrix of size `post.N x N`. `N` defaults to `max_neuron(param)`, the largest input
neuron index in `param`. For one-to-one input use [`SpikeTimeStimulusIdentity`](@ref).

# Equations
At each step, every spike ``k`` with ``t_k \le t`` that has not been delivered yet (spikes
are consumed in order) makes its input neuron ``j = `` `neurons[k]` fire and increments
its targets ``i``:
```math
g_i \leftarrow g_i + W_{ij}
```
Since the clock is advanced before stimuli are called, a spike at ``t_k`` is delivered in
the first step whose end time is ``\ge t_k``; the timing resolution is `dt`. A `Float32` time that differs from the end time of a
step only by its rounding is delivered in that step.

# Integration
No equation is integrated and no random number is drawn. Per step, all pending spikes up to the present time are delivered at once, in
the order of the list; an input neuron with several spikes in one step adds its weights once per spike.

# Fields
- `N::Int`: number of input neurons; `name = "SpikeTime"`; `id`
- `param::SpikeTimeStimulusParameter`
- `rowptr`, `colptr`, `I`, `J`, `index`, `W`: sparse connectivity from `dsparse`.
- `g::VFT`: target variable of `post` (shared); `VFT` follows the precision of `post`, as does `W`.
- `next_spike::VFT`: time of the next spike (`Inf` when exhausted), rounded to the precision of `post`: for information, the
  times compared with the clock are those of `param`, and writing to `next_spike` has no effect.
- `next_index::Vector{Int}`: index of the next spike in `param` (`-1` when exhausted). Set it between two runs, or before the first one, to skip
  or repeat spikes, or to `-1` to mute the stimulus.
- `fire::Vector{Bool}`: input neurons that fired in the last step (recordable with
  `monitor!(stim, :fire)`).
- `records::Dict`, `targets::Dict`
- `spiking`: the input neurons flagged in `fire`, cleared at the next step.
- `inbox`: log of the neurons of `post` written (see `attach_driver!`), or `nothing`.
- `last_call::Vector{Float64}`: time of the clock at the last step (`-Inf` before the first one).

The spike times are times of the model. When the clock goes back, the stimulus goes on with the first spike of the list after the new time, and
from the start of the list after a reset to 0 (see [`reset_time!`](@ref)). This replaces a `next_index` set by the user:

- after `reset_time!(model)` the stimulus is already at the start of the list, and a `next_index` set from then on is kept;
- after `reset_time!(T)`, a write of an earlier time or with a new clock, the stimulus goes back at the first step of the next run, and a
  `next_index` set before this step is lost. Without a model use `reset_time!((; time = T, stim = (; s)))` for a stimulus `s`.

To reuse the stimulus with new spikes call `update_spikes!` or `shift_spikes!`, which also
rewind `next_index`/`next_spike`. Both change the parameter object, which is shared: every stimulus built with the same `param` (e.g. the
elements of a [`MultiCompartmentStimulusGroup`](@ref)) gets the new times, and is not rewound.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
param = SNN.SpikeTimeParameter([10ms, 20ms, 30ms], [1, 2, 1])
stim = SNN.SpikeTimeStimulus(E, :ge; param, conn = (p = 0.5, μ = 2.0))
model = SNN.compose(; E, stim)
SNN.sim!(; model, duration = 50ms)
```
"""
SpikeTimeStimulus

@snn_kw struct SpikeTimeStimulus{VFT = Vector{Float32},PT <: SpikeTimeStimulusParameter,TLT = Nothing,GT = Vector{Float32}} <: AbstractStimulus
    N::Int
    name::String = "SpikeTime"
    id::String = randstring(12)
    param::PT = SpikeTimeStimulusParameter()
    rowptr::VIT # row pointer of sparse W
    colptr::VIT # column pointer of sparse W
    I::VIT      # postsynaptic index of W
    J::VIT      # presynaptic index of W
    index::VIT  # index mapping: W[index[i]] = Wt[i], Wt = sparse(dense(W)')
    W::VFT  # synaptic weight
    g::GT   # target variable of `post` (a Vector, or a row view of a receptor matrix)
    next_spike::VFT = [0]
    next_index::VIT = [0]
    fire::VBT = falses(N)
    records::Dict = Dict()
    targets::Dict = Dict()
    spiking::TouchList = TouchList(0) # input neurons flagged in `fire` in the last step (TouchList used as a growing list)
    inbox::TLT = nothing              # log of the neurons of `post` written (TouchList), if post has a sparse update
    last_call::TimeVector = [-Inf]    # time of the clock at the last step (follow_clock!)
end

function SpikeTimeStimulus(
    post::T,
    sym::Symbol,
    comp = nothing;
    conn::Connectivity,
    N = nothing,
    param::SpikeTimeStimulusParameter,
    name::String = "SpikeTime",
) where {T<:AbstractPopulation}

    # set the synaptic weight matrix
    N = isnothing(N) ? max_neuron(param) : N
    _check_spike_list(param, N, name)

    targets = Dict(:pre => :SpikeTimeStim, :post => post.id)
    g, _ = synaptic_target(targets, post, sym, comp)

    # the stimulus has the precision of the variable it writes into (see `float_type`)
    FT = eltype(g)
    w = sparse_matrix(N, post.N, conn, FT)
    rowptr, colptr, I, J, index, W = dsparse(w)

    next_spike = zeros(FT, 1)
    next_index = zeros(Int, 1)
    next_spike[1] = isempty(param.spiketimes) ? Inf : param.spiketimes[1]
    next_index[1] = isempty(param.spiketimes) ? -1 : 1
    inbox = attach_driver!(post)

    return SpikeTimeStimulus(;
        VFT = Vector{FT},
        GT = typeof(g),
        N = N,
        inbox = inbox,
        TLT = typeof(inbox),
        param = param,
        next_spike = next_spike,
        next_index = next_index,
        g = g,
        targets = targets,
        @symdict(rowptr, colptr, I, J, index, W)...,
        name,
    )
end

"""
    SpikeTimeStimulusIdentity(post::AbstractPopulation, sym::Symbol, comp = nothing;
                              param::SpikeTimeStimulusParameter, kwargs...)

[`SpikeTimeStimulus`](@ref) with one input neuron per neuron of `post` and one-to-one
connections of weight 1: input neuron `j` excites only neuron `j` of `post`, adding 1 to its
target variable per spike. `N = post.N`; the connectivity is a sparse identity matrix
(no dense `N x N` matrix is built). Extra keywords (e.g. `name`) are forwarded.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
stim = SNN.SpikeTimeStimulusIdentity(E, :ge; param = SNN.SpikeTimeParameter([5ms, 10ms], [3, 7]))
```
"""
function SpikeTimeStimulusIdentity(
    post::T,
    sym::Symbol,
    comp = nothing;
    param::SpikeTimeStimulusParameter,
    kwargs...,
) where {T<:AbstractPopulation}
    conn = sparse(1.0f0 * LinearAlgebra.I, post.N, post.N)  # sparse identity, no N x N dense
    return SpikeTimeStimulus(post, sym, comp; conn, N = post.N, param = param, kwargs...)
end

"""
    Stimulus(param::SpikeTimeStimulusParameter, post::AbstractPopulation, sym::Symbol, comp = nothing; kwargs...)

Build a [`SpikeTimeStimulus`](@ref); equivalent to
`SpikeTimeStimulus(post, sym, comp; param, kwargs...)` (the keyword `conn` is required).
"""
function Stimulus(
    param::SpikeTimeStimulusParameter,
    post::T,
    sym::Symbol,
    comp = nothing;
    kwargs...,
) where {T<:AbstractPopulation}
    return SpikeTimeStimulus(post, sym, comp; param, kwargs...)
end

"""
    stimulate!(s::SpikeTimeStimulus, param::SpikeTimeStimulusParameter, time::Time, dt)

Clear the flags of `s.fire` set in the previous step, then deliver every pending spike with time
`<= get_time(time)` (up to the rounding of the spike time, see `_reached`): mark its input neuron in `s.fire`, add the weights of its
outgoing connections to `s.g`, and advance `next_index`/`next_spike` (set to `-1`/`Inf` after the last
spike). `dt` is the time step. Every neuron of `post` whose input is incremented is logged in `s.inbox`
(see `attach_driver!`).
"""
function stimulate!(
    s::SpikeTimeStimulus,
    param::SpikeTimeStimulusParameter,
    time::Time,
    dt::AbstractFloat,
)
    @unpack colptr, I, W, fire, g, next_spike, next_index, spiking, inbox = s
    @unpack spiketimes, neurons = param
    @inbounds for q in 1:spiking.n
        fire[spiking.idx[q]] = false
    end
    spiking.n = 0
    t = get_time(time)
    # The times are read from the list: `next_spike` is rounded to the precision of the target.
    # `next_index == -1` means that no spike is left.
    while 1 <= next_index[1] <= length(spiketimes) && _reached(spiketimes[next_index[1]], t, dt)
        j = neurons[next_index[1]] # loop on presynaptic neurons
        fire[j] = true
        _push!(spiking, j)
        @inbounds for s ∈ colptr[j]:(colptr[j+1]-1)
            i = I[s]
            g[i] += W[s]
            _touch!(inbox, i)
        end
        if next_index[1] < length(spiketimes)
            next_index[1] += 1
            next_spike[1] = spiketimes[next_index[1]]
        else
            next_spike[1] = Inf
            next_index[1] = -1
        end
    end
end

## A clock that goes back (see time/set_back.jl)

# The times of the list are times of the model and stay as they are; the position in the list follows the clock.
function shift_times!(s::SpikeTimeStimulus, shift::Float64, start::ClockReading)
    s.last_call .-= shift
    _requeue!(s, start)
    return nothing
end

@inline function follow_clock!(s::SpikeTimeStimulus, start::ClockReading, now::Float64)
    # before the first step (`last_call = -Inf`) the position in the list is the one set by the constructor or by the user
    _time_back(s.last_call[1], start) > 0 && _requeue!(s, start)
    s.last_call[1] = now
    return nothing
end

# Continue from the first spike after the clock, or from the start of the list at time 0. Only backwards: a spike that is still
# pending stays pending.
function _requeue!(s::SpikeTimeStimulus, start::ClockReading)
    spiketimes = s.param.spiketimes
    start.time <= 0 && return _rewind!(s)
    first_later = findfirst(t -> !_reached(t, start.time, start.dt), spiketimes)
    first_later === nothing && return s
    if s.next_index[1] == -1 || first_later < s.next_index[1]
        s.next_index[1] = first_later
        s.next_spike[1] = spiketimes[first_later]
    end
    return s
end

"""
    next_neuron(p::SpikeTimeStimulus)

Return the input neuron of the next pending spike, `param.neurons[next_index]`; return `[]`
once all spikes have been delivered (`next_index == -1`).
"""
function next_neuron(p::SpikeTimeStimulus)
    @unpack next_spike, next_index, param = p
    if 1 <= next_index[1] <= length(param.spiketimes)
        return param.neurons[next_index[1]]
    else
        return []
    end
end

"""
    shift_spikes!(spiketimes::Vector{<:AbstractFloat}, delay::Number)

Add `delay` (ms, may be negative) to every element of `spiketimes`, in place. The sum is computed in `Float64`. In a `Vector{Float32}`
the result is rounded: a warning (once per session) says so when the times reach 524288 ms (9 min), where the spacing of `Float32`
is 0.06 ms. Use a `Vector{Float64}`, the type built by [`SpikeTimeParameter`](@ref), for longer simulations.
"""
function shift_spikes!(spiketimes::AbstractVector{<:AbstractFloat}, delay::Number)
    delay64 = _ms64(delay)
    @. spiketimes = Float64(spiketimes) + delay64
    _check_spike_rounding(spiketimes)
    return spiketimes
end

# Warn (once) when the times of a Float32 spike list are too large for it, whatever the time step (more than 0.05 ms between neighbours,
# from 2^19 ms).
_check_spike_rounding(spiketimes) = nothing
function _check_spike_rounding(spiketimes::AbstractVector{Float32})
    any(t -> _float32_rounds(t, 0.05), spiketimes) || return nothing
    _warn_float32_times("Float32 spike list of a SpikeTimeStimulus",
                        "Build the parameter with `SpikeTimeParameter(spiketimes, neurons)`, which stores Float64 times.")
    return nothing
end

"""
    shift_spikes!(param::SpikeTimeStimulusParameter, delay::Number)

Add `delay` (ms) to all spike times of `param`, in place. The state of a stimulus that uses
`param` is not rewound; use `shift_spikes!(stimulus, delay)` for that.
"""
function shift_spikes!(param::SpikeTimeStimulusParameter, delay::Number)
    shift_spikes!(param.spiketimes, delay)
end

"""
    shift_spikes!(stimulus::SpikeTimeStimulus, delay::Number)

Add `delay` (ms) to all spike times of `stimulus.param` and rewind the stimulus to the first
spike (`next_index = 1`, `next_spike = spiketimes[1]`). Spikes shifted to times earlier than
the current simulation time are all delivered at the next step. With an empty spike list the
stimulus is marked as exhausted.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
stim = SNN.SpikeTimeStimulusIdentity(E, :ge; param = SNN.SpikeTimeParameter([5ms, 10ms], [3, 7]))
SNN.shift_spikes!(stim, 100ms)
stim.param.spiketimes  # [105.0, 110.0]
```
"""
function shift_spikes!(stimulus::SpikeTimeStimulus, delay::Number)
    shift_spikes!(stimulus.param.spiketimes, delay)
    _rewind!(stimulus)
end

# Point the stimulus at its first spike (or mark it as exhausted if there is none).
function _rewind!(stim)
    if isempty(stim.param.spiketimes)
        stim.next_index[1] = -1
        stim.next_spike[1] = Inf
    else
        stim.next_index[1] = 1
        stim.next_spike[1] = stim.param.spiketimes[1]
    end
    return stim
end

"""
    update_spikes!(stim, spikes, start_time = 0.0)

Replace the spike list of a [`SpikeTimeStimulus`](@ref) with `spikes` and rewind it.

`spikes` must have fields `spiketimes` and `neurons` (e.g. a `SpikeTimeStimulusParameter`).
The new times are `spikes.spiketimes .+ start_time` (any real number, in ms; the sum is computed in `Float64`), sorted by time (with
their neurons). To start the spikes at the current time of a model use `start_time = get_time(model)`.
`stim.next_index` is set to 1 and `stim.next_spike` to the first new spike time (an empty list
marks the stimulus as exhausted). The input-neuron count `stim.N` and the weight matrix are
not changed: a neuron index outside `1:stim.N` is an `ArgumentError`, and the old list is kept. Returns `stim`.

# Example
```julia
using SpikingNeuralNetworks
SNN.@load_units
E = SNN.IF(N = 10)
stim = SNN.SpikeTimeStimulusIdentity(E, :ge; param = SNN.SpikeTimeParameter([5ms], [1]))
SNN.update_spikes!(stim, SNN.SpikeTimeParameter([1ms, 2ms], [4, 5]), 1000ms)
```
"""
function update_spikes!(stim, spikes, start_time = 0.0)
    _check_spike_list(spikes, stim.N, stim.name)
    # new lists first: `spikes` may be the parameter of the stimulus itself
    _check_spike_rounding(spikes.spiketimes)
    order = sortperm(spikes.spiketimes)
    start64 = _ms64(start_time)
    times = Float64[_ms64(t) + start64 for t in spikes.spiketimes[order]]
    neurons = spikes.neurons[order]

    # in place: the parameter object may be shared with the user
    @unpack spiketimes = stim.param
    copyto!(resize!(spiketimes, length(times)), times)
    copyto!(resize!(stim.param.neurons, length(neurons)), neurons)
    _check_spike_rounding(spiketimes)
    return _rewind!(stim)
end

"""
    max_neuron(param::SpikeTimeStimulusParameter)

Largest input neuron index in `param.neurons`, or `0` if there are no spikes. Used as the
default number of input neurons `N` of a `SpikeTimeStimulus`.
"""
max_neuron(param::SpikeTimeStimulusParameter) =
    isempty(param.neurons) ? 0 : maximum(param.neurons)



export SpikeTimeStimulusParameter,
    SpikeTimeStimulus,
    SpikeTimeStimulusIdentity,
    SpikeTimeParameter,
    stimulate!,
    next_neuron,
    max_neuron,
    shift_spikes!,
    update_spikes!
