using Interpolations
using StatsBase
using DSP

# Spike times of one neuron, and of a set of neurons (one vector each). The library returns them in Float64 (`Spiketimes`); every function
# below also takes Float32 trains.
const SpikeTrain = Vector{<:AbstractFloat}
const SpikeTrains = Vector{<:Vector{<:AbstractFloat}}

"""
    spiketimes(p; interval = nothing, origin = nothing) -> Spiketimes
    spiketimes(Float32, p; interval = nothing, origin = nothing) -> Vector{Vector{Float32}}

Return the spike times (ms) of every neuron in `p`, one inner vector per neuron.

The first form returns the recorded times, which are exact (`Float64`, as the clock); `spiketimes(Float64, p)` is the same. The second form
rounds them to `Float32`, which takes half the memory. It is exact below 2097 s at `dt = 0.125` ms; with other time steps, and in longer runs, the
rounding grows with the time (up to 0.06 ms after 17 min and 0.125 ms after 35 min; a warning, once per session, says when it exceeds 0.05
ms). `origin` keeps the precision of `Float32` by returning times relative to a time close to the spikes.

Dispatches on the fire recording format stored in `p.records[:fire]`:
- **COO / dense** (`meta[:mode][:fire] == :dense`): reads the pre-allocated
  `times_buf` / `neurons_buf` flat arrays written by the sim loop. If `interval`
  is given, binary-search on the sorted buffer restricts the scan to
  O(log(N_spikes) + N_spikes_in_interval) instead of a full linear pass.
- **Legacy** (`push!`-based `:time` / `:neurons` dict): used when the population
  was recorded without the dense infrastructure (no `monitor!` call before the sim).

# Arguments
- `p`: an `AbstractPopulation` or `AbstractStimulus` with a `:fire` record.

# Keyword arguments
- `interval`: optional `(t0, t1)` tuple or any `AbstractRange`. Spikes satisfy
  `t > t0` and `t < t1` (both bounds strict, compared with the exact times). Pass `nothing` (default) to return
  all recorded spikes.
- `origin`: optional time (ms) subtracted from every spike time, in `Float64`, before the conversion to the output type.
  `interval` is still given in simulation time.

# Notes
- Neurons are indexed `1:p.N` in the output vector; empty inner vectors mean
  the neuron never fired or fired outside the requested interval.
- The returned vectors are always freshly allocated (safe to mutate).
- In the legacy format fewer than two recorded spike events return empty trains.

# Example
```julia
using SpikingNeuralNetworks
@load_units
E = SNN.PoissonPopulation(N = 10, param = SNN.PoissonParameter(20Hz))
SNN.monitor!(E, [:fire])
model = SNN.compose(; E, silent = true)
sim!(model, 1s)
st = SNN.spiketimes(E)                          # all spikes
st2 = SNN.spiketimes(E; interval = (200ms, 500ms))
st3 = SNN.spiketimes(E; interval = (200ms, 500ms), origin = 200ms)   # times from the start of the window
small = SNN.spiketimes(Float32, E)              # rounded to Float32
```
"""
spiketimes(p::Union{AbstractPopulation,AbstractStimulus}; kwargs...) = spiketimes(Float64, p; kwargs...)

function spiketimes(
    ::Type{T},
    p::Union{AbstractPopulation,AbstractStimulus};
    interval = nothing,
    origin = nothing,
    kwargs...,
) where {T<:Union{Float32,Float64}}
    origin64 = isnothing(origin) ? 0.0 : _ms64(origin)
    rec = p.records[:fire]
    meta = get(p.records, :meta, nothing)
    is_dense = meta !== nothing &&
        get(get(meta, :mode, Dict()), :fire, :legacy) === :dense &&
        haskey(rec, :times_buf)
    trains = [T[] for _ in 1:p.N]
    rounding = is_dense ? _read_coo_trains!(trains, rec, meta, interval, origin64) :
               _read_legacy_trains!(trains, rec, interval, origin64)
    _check_train_rounding(rounding)
    return trains
end

# COO fire format: flat parallel arrays (times_buf, neurons_buf), one entry per spike, in chronological order (the sim writes in
# order), so the interval is found by binary search. Returns the largest rounding error of the times written in `trains`.
function _read_coo_trains!(trains, rec, meta, interval, origin::Float64)
    times_buf = rec[:times_buf]
    written = length(times_buf) - get(meta[:allocated], :fire, 0)
    written <= 0 && return 0.0
    first_spike, last_spike = 1, written
    if !isnothing(interval)
        lo = _time_bound(eltype(times_buf), interval[1])
        hi = _time_bound(eltype(times_buf), interval[end])
        first_spike = searchsortedlast(times_buf, lo, 1, written, Base.Order.Forward) + 1
        last_spike = searchsortedfirst(times_buf, hi, 1, written, Base.Order.Forward) - 1
    end
    return _fill_trains!(trains, times_buf, rec[:neurons_buf], first_spike:last_spike, origin)
end

# function barrier: typed buffers
function _fill_trains!(trains::Vector{Vector{T}}, times_buf, neurons_buf, spikes, origin::Float64) where {T}
    rounding = 0.0
    @inbounds for i in spikes
        t = Float64(times_buf[i]) - origin
        push!(trains[neurons_buf[i]], T(t))
        rounding = max(rounding, abs(T(t) - t))
    end
    return rounding
end

# Legacy format: one entry per step with spikes, `:time` (time of the step) and `:neurons` (vector of neurons).
function _read_legacy_trains!(trains::Vector{Vector{T}}, rec, interval, origin::Float64) where {T}
    firing_time = rec[:time]
    neurons = rec[:neurons]
    length(firing_time) < 2 && return 0.0
    bounds = isnothing(interval) ? (0, firing_time[end] + 1) : (interval[1], interval[end])
    lo, hi = _time_bound.(eltype(firing_time), bounds)
    first_step = findfirst(t -> t > lo, firing_time)
    last_step = findlast(t -> t < hi, firing_time)
    (isnothing(first_step) || isnothing(last_step)) && return 0.0

    rounding = 0.0
    for step in first_step:last_step
        t = Float64(firing_time[step]) - origin
        rounding = max(rounding, abs(T(t) - t))
        for n in neurons[step]
            push!(trains[n], T(t))
        end
    end
    return rounding
end

function _check_train_rounding(rounding::Float64)
    rounding > _FLOAT32_TIME_ERROR || return nothing
    _warn_float32_times("spike times returned in Float32",
                        "Use `spiketimes(p)` for the exact times, or `spiketimes(Float32, p; interval, origin)` for times relative to `origin`.")
    return nothing
end

"""
    spiketimes(Ps; kwargs...) -> Spiketimes
    spiketimes(Float32, Ps; kwargs...) -> Vector{Vector{Float32}}

Concatenate spike times from all populations in `Ps` into a single
vector. Neurons from the first population occupy indices `1:Ps[1].N`, the second
population `Ps[1].N+1 : Ps[1].N+Ps[2].N`, and so on.

`Ps` can be a `NamedTuple` (as returned by `model.pop`) or a `Vector` of
`AbstractPopulation`/`AbstractStimulus`. All `kwargs` are forwarded to the
single-population `spiketimes` dispatch (e.g. `interval`).

See also: `spiketimes_split` to keep each population's trains separate.
"""
spiketimes(Ps::Union{NamedTuple,Vector{<:Union{AbstractPopulation,AbstractStimulus}}}; kwargs...) = spiketimes(Float64, Ps; kwargs...)

function spiketimes(::Type{T}, Ps::Union{NamedTuple,Vector{<:Union{AbstractPopulation,AbstractStimulus}}};
                    kwargs...) where {T<:Union{Float32,Float64}}
    trains = Vector{T}[]
    for p in Ps
        append!(trains, spiketimes(T, p; kwargs...))
    end
    return trains
end

"""
    spiketimes_split(Ps; kwargs...) -> (Vector{Spiketimes}, Vector{String})

Return, for each element of `Ps` that has a `:fire` record, its `spiketimes(p; kwargs...)`,
together with the vector of the population names. Elements without a `:fire` record are skipped.
"""
function spiketimes_split(Ps; kwargs...)
    recorded = _with_fire_record(Ps)
    return Spiketimes[spiketimes(p; kwargs...) for p in recorded], String[p.name for p in recorded]
end

_with_fire_record(Ps) = [p for p in Ps if haskey(p.records, :fire)]

"""
    spikecount(pop::AbstractPopulation, Trange::AbstractVector, neurons::Vector{Int})

Total number of spikes emitted by the neurons `neurons` of `pop` in the interval `Trange`
(open bounds, see `spiketimes`).
"""
function spikecount(
    pop::T,
    Trange::Q,
    neurons::Vector{Int},
) where {T<:AbstractPopulation,Q<:AbstractVector}
    return length.(spiketimes(pop, interval = Trange)[neurons]) |> sum
end

export spikecount

# spikecount(x::Spiketimes) = length.(x)

# function alpha_function(t::T; t0::T, τ::T) where {T<:Float32}
#     return exp64(- (t - t0) / τ) * Θ((t - t0))
# end

# """
#     Θ(x::Float64)

#     Heaviside function
# """
# Θ(x::Float32) = x > 0.0 ? x : 0.0


@doc raw"""
    alpha_function(t::Float32, τ::Float32)

Alpha function ``\alpha(t) = (t/\tau)\,e^{1 - t/\tau}`` for ``t \ge 0`` and ``0`` otherwise
(peak value 1 at ``t = \tau``). Used by `alpha_kernel`.
"""
function alpha_function(t::Float32, τ::Float32)
    if t >= 0
        return (t / τ) * exp(1 - t / τ)
    else
        return 0.0
    end
end

"""
    alpha_kernel(; τ = 25ms, interval, kwargs...)

Causal alpha-function kernel sampled with the step of `interval` on `0:step(interval):10τ`, and
normalised so that `sum(kernel) * step(interval) == 1` (unit area, in 1/ms). Default kernel of
`firing_rate`. If the step is longer than `10τ` the whole kernel lies in one bin: the result is `[1 / step(interval)]`, and
`firing_rate` gives the mean rate in each bin.
"""
function alpha_kernel(;τ=25ms, interval, kwargs...)
    kernel_length = τ * 10  # Length of the kernel in ms
    bin_width = step(interval) # kernel window in ms
    kernel_time = Float32.(0.0:bin_width:kernel_length)
    τ = Float32(τ)
    length(kernel_time) == 1 && return [1 / bin_width]   # the only sample would be α(0) = 0
    alpha_kernel = [alpha_function(t, τ) for t in kernel_time]
    alpha_kernel ./= sum(alpha_kernel) * bin_width
    return alpha_kernel
end
"""
    merge_spiketimes(spikes::Vector{Spiketimes}; start::Real = 0.0f0) -> Spiketimes
    merge_spiketimes(spikes::Spiketimes) -> Vector{Float64}

Merge the spike trains of several simulations of the same network, neuron by neuron.

With `start > 0`, the spikes of the `k`-th element are shifted by `start * (k - 1)` **in place**
(the input is modified) before merging, so that consecutive simulations are placed one after the
other. The result is sorted per neuron. The neurons are split over `Threads.nthreads()` tasks;
the function is not meant to be called from several threads at once.

The `Spiketimes` method returns all spikes of all neurons in one sorted vector. `Float32` trains are accepted; the result is `Float64`, also
where the shifted input is rounded.
"""
function merge_spiketimes(spikes::Vector{<:SpikeTrains}; start::Real=0.0f0)
    delay = start > 0 ? _ms64(start) : 0.0
    neurons = [Float64[] for _ = 1:length(spikes[1])]
    neuron_ids = collect(1:length(spikes[1]))
    sub_indices = k_fold(neuron_ids, Threads.nthreads())
    sub_neurons = [neuron_ids[x] for x in sub_indices]
    Threads.@threads for p in eachindex(sub_indices)
        for (k, trains) in enumerate(spikes)
            for (n, id) in zip(sub_indices[p], sub_neurons[p])
                append!(neurons[n], Float64.(trains[id]) .+ delay * (k - 1))
            end
        end
    end
    # the input is shifted too, in its own precision
    if delay > 0
        for (k, trains) in enumerate(spikes), train in trains
            train .+= delay * (k - 1)
        end
    end
    return sort!.(neurons)
end


function k_fold(vector, k, do_shuffle = false)
    if do_shuffle
        ns = shuffle(1:length(vector))
    else
        ns = 1:length(vector)
    end
    b = length(ns) ÷ k
    indices=Vector{Vector{Int}}()
    for i = 1:(k-1)
        push!(indices, ns[((i-1)*b+1):(b*i)])
    end
    push!(indices, ns[(1+b*(k-1)):end])
    return indices
end


function merge_spiketimes(spikes::SpikeTrains;)
    return sort!(reduce(append!, spikes; init = Float64[]))
end

"""
    firing_rate(spiketimes::Spiketimes; interval, kwargs...) -> (rates, interval)

    firing_rate(p::Union{AbstractPopulation,AbstractStimulus}; kwargs...)
    firing_rate(P, interval::AbstractRange; kwargs...)
    firing_rate(populations; mean_pop = false, kwargs...) -> (rates_per_pop, interval, names)

Estimate per-neuron instantaneous firing rates (Hz) from a `Spiketimes` object by
convolving each binned spike train (bin = `step(interval)`) with a kernel of unit area,
then multiplying by `1s`. Returns `(rates, interval)`.

`interval` should be an `AbstractRange` in milliseconds (e.g. `0:1ms:500ms`). It
sets the time grid for binning and convolution. If it is omitted, it is built as
`tt0:sampling:ttf` with the keyword arguments `sampling = 20ms`, `tt0 = 0` and `ttf` = last spike
time.

A population (or stimulus) gives the result of its `spiketimes(p)`. `Float32` trains are accepted as well. The method for a collection of populations (e.g. `model.pop`) returns one rate object per
population with a `:fire` record (`mean_pop = true` averages each over its neurons), all on the same time grid: without `interval`,
the grid ends at the last spike of all populations.

# Keyword arguments
- `interval`: time grid in ms, e.g. `0f0:1f0:1000f0`.
- `kernel`: kernel function called as `kernel(; interval, kwargs...)` returning a
  `Vector` of weights. Default: `alpha_kernel` (causal alpha function, controlled
  by the `τ` kwarg, default `τ=25ms`).
- `neurons`: neuron subset. `:ALL` (default) processes every neuron; pass an
  `Int` or `Vector{Int}` to select a subset. Indexing is into `spiketimes`.
- `interpolate` (`true`): when `true`, wraps the `(N, T)` rate matrix in a
  `ScaledInterpolation` so rates can be evaluated at arbitrary `(neuron, time)`
  pairs via `rates(n, t)`. When `false`, returns a plain `Matrix{Float64}`
  of shape `(N_neurons, length(interval))`.
- `pop_average` (`false`): if `true`, averages over neurons (dim 1) and returns a
  plain `Vector` of length `length(interval)` regardless of `interpolate`.
- `time_average` (`false`): if `true`, skips convolution entirely and returns the
  mean firing rate per neuron (in Hz) over `interval` as a `Vector{Float32}`
  (spikes with `first(interval) < t <= last(interval)`; the `neurons` selection is not applied).
  Setting both `time_average` and `pop_average` collapses to a single scalar.

# Return types summary

| `interpolate` | `pop_average` | `time_average` | return type of `rates` |
|:---:|:---:|:---:|:---|
| `true`  | `false` | `false` | `ScaledInterpolation` — call as `rates(n, t)` |
| `false` | `false` | `false` | `Matrix{Float64}` shape `(N, T)` |
| any     | `true`  | `false` | `Vector` of length `T` |
| any     | `false` | `true`  | `Vector{Float32}` of length `N` (Hz) |
| any     | `true`  | `true`  | scalar `Float32` (Hz) |

# Example
```julia
using SpikingNeuralNetworks
@load_units
E = SNN.PoissonPopulation(N = 10, param = SNN.PoissonParameter(20Hz))
SNN.monitor!(E, [:fire])
sim!(SNN.compose(; E, silent = true), 2s)
st = SNN.spiketimes(E)
fr, r = SNN.firing_rate(st; interval = 0:1ms:2s, τ = 50ms)
fr(3, 500f0)                                   # neuron 3 at t = 500 ms
fr_avg, r = SNN.firing_rate(st; interval = 0:1ms:2s, pop_average = true)
mean_rates, _ = SNN.firing_rate(E; interval = 0:1ms:2s, time_average = true)
```
"""
function firing_rate(
    spiketimes::SpikeTrains;
    interval::AbstractVector = [],
    interpolate = true,
    pop_average = false,
    time_average = false,
    neurons = :ALL,
    kernel = alpha_kernel,
    kwargs...,
)
    interval = _retrieve_interval(interval, spiketimes; kwargs...)
    neurons =
        neurons == :ALL ? eachindex(spiketimes) : (isa(neurons, Int) ? [neurons] : neurons)
    rates = nothing
    if time_average
        return time_average_fr(spiketimes, interval, pop_average), interval
    end

    if length(spiketimes) < 1
        rates = zeros(Float32, 0, length(interval))
    elseif all(isempty.(spiketimes))
        # keep only the selected neurons so the interpolation axis matches the rows of `rates`
        spiketimes = spiketimes[neurons]
        rates = zeros(Float32, length(spiketimes), length(interval))
    else
        spiketimes = spiketimes[neurons]
        conv_kernel = kernel(;interval, kwargs...)
        my_rates = zeros(length(spiketimes), length(interval))
        Threads.@threads for n in eachindex(spiketimes)
            spike_train, _ = bin_spiketimes(spiketimes[n]; interval = interval, do_sparse = false)
            c = conv(spike_train, conv_kernel)
            @inbounds for t in eachindex(interval)
                my_rates[n, t] = c[t] * s
            end
        end
        rates = my_rates
    end

    if interpolate
        interp = get_interpolator(rates)
        rates = Interpolations.scale(
            Interpolations.interpolate(rates, interp),
            1:length(spiketimes),
            interval,
        )
    else
        rates = copy(rates)
    end

    if pop_average
        rates = mean(rates, dims = 1)[1, :]
    end
    return rates, interval
end

# `st` is the Spiketimes being processed; used to infer the span when the caller
# passes no interval. Previously this function mistakenly captured the exported
# `spiketimes` function from module scope instead of the local spike data.
function _retrieve_interval(interval, st; sampling = 20ms, ttf = -1, tt0 = -1, kwargs...)
    if isempty(interval)
        max_time =
            all(isempty.(st)) ? 1.0f0 : maximum(Iterators.flatten(st))
        # the grid has the precision of the trains
        T = eltype(eltype(st))
        tt0 = tt0 > 0 ? _time_bound(T, tt0) : zero(T)
        ttf = ttf > 0 ? _time_bound(T, ttf) : max_time
        interval = T === Float32 ? (tt0:sampling:ttf) : (tt0:_ms64(sampling):ttf)
    end
    return interval
end

function time_average_fr(spiketimes, interval, pop_average)
    T = eltype(eltype(spiketimes))
    lo = _time_bound(T, interval[1])
    hi = _time_bound(T, interval[end])
    dur_s = Float32(hi - lo) / 1000f0
    rates = Vector{Float32}(undef, length(spiketimes))
    @inbounds for n in eachindex(spiketimes)
        count = 0
        for t in spiketimes[n]
            count += (t > lo) & (t <= hi)
        end
        rates[n] = dur_s > 0 ? Float32(count) / dur_s : 0f0
    end
    if pop_average
        m = mean(rates)
        return isnan(m) ? 0.0f0 : m
    end
    return rates
end

firing_rate(P, interval::T; kwargs...) where {T<:AbstractRange} =
    firing_rate(P; interval, kwargs...)

function firing_rate(
    population::T;
    kwargs...,
) where {T<:Union{AbstractPopulation,AbstractStimulus}}
    return firing_rate(spiketimes(population); kwargs...)
end

function firing_rate(populations; mean_pop = false, interval::AbstractVector = [], kwargs...)
    recorded = _with_fire_record(populations)
    trains = [spiketimes(p) for p in recorded]
    # one time grid for all populations
    interval = _retrieve_interval(interval, reduce(vcat, trains; init = Spiketimes()); kwargs...)
    fr_pop = Any[first(firing_rate(st; pop_average = mean_pop, interval, kwargs...)) for st in trains]
    return fr_pop, interval, String[p.name for p in recorded]
end

"""
    average_firing_rate(spiketimes::Spiketimes; interval = [])
    average_firing_rate(populations; interval)

`Spiketimes` method: a vector with one value per neuron, the time average of the convolved rate returned by
`firing_rate(spiketimes; interval, interpolate = false)` (Hz) over the bins between the first and the last element of `interval`.

The `populations` method (a population, a vector or a `NamedTuple` of populations) returns
the histogram of all spike times over the bin edges `interval` and the left bin edges
`interval[1:end-1]`.
"""
function average_firing_rate(
    spiketimes::SpikeTrains;
    interval::AbstractVector = [],
)
    rates, interval = firing_rate(
        spiketimes;
        interval = interval,
        interpolate = false,
    )
    return vec(mean(rates[:, eachindex(_complete_bins(interval))], dims = 2))
end

function average_firing_rate(populations; interval)
    spikes = sort(vcat(spiketimes(populations)...))
    edges = eltype(spikes) === Float32 ? interval : _ms64_axis(interval)
    return fit(Histogram, spikes, edges).weights, interval[1:(end-1)]
end

"""
    compute_cross_correlogram(spike_times1::Vector{<:AbstractFloat}, spike_times2 = Float32[];
                              bin_width = 1ms, max_lag = 100.0, shift_predictor = false)

Return `(lags, corr)`: the cross-correlogram (`DSP.xcorr`) of the spike trains of two neurons
binned with `bin_width` on the common interval `0:bin_width:(t_last + max_lag)`, or the
autocorrelogram if `spike_times2` is empty (with the zero-lag bin set to 0), for lags up to
`max_lag` ms. `corr[k]` counts the pairs with `t2 - t1` in the lag bin `lags[k]`. With
`shift_predictor = true` the second train is shifted by 1000 ms.
"""
function compute_cross_correlogram(
    spike_times1::SpikeTrain,
    spike_times2::SpikeTrain = similar(spike_times1, 0);
    bin_width = 1.0ms,
    max_lag = 100.0,
    shift_predictor = false,
)
    auto = isempty(spike_times2)
    if !auto && shift_predictor
        spike_times2 = spike_times2 .+ 1000.0f0
    end
    interval = _correlogram_interval(spike_times1, spike_times2, bin_width, max_lag)
    spike_train1, _ = bin_spiketimes(spike_times1; interval, do_sparse = false)
    spike_train2 = auto ? spike_train1 : first(bin_spiketimes(spike_times2; interval, do_sparse = false))

    # xcorr(u, v)[k] = sum_n u[n + k] v[n]: the second train comes first, so that the lag is t2 - t1
    _corr = xcorr(spike_train2, spike_train1)

    # Compute time lags
    bins = length(_corr) ÷ 2
    lags = ((-bins):bins) .* bin_width

    # Trim the lags and auto-correlation to the specified max_lag
    lag_mask = abs.(lags) .<= max_lag
    lags = lags[lag_mask]
    _corr = _corr[lag_mask]

    auto && (_corr[length(lags)÷2+1] = 0)

    return lags, _corr
end

# Common binning interval of two spike trains for the correlogram functions.
function _correlogram_interval(st1, st2, bin_width, max_lag)
    if promote_type(eltype(st1), eltype(st2)) === Float64
        return 0.0:_ms64(bin_width):(maximum(vcat(0.0, st1, st2)) + _ms64(max_lag) + _ms64(bin_width))
    end
    tmax = maximum(vcat(Float32[0], st1, st2)) + Float32(max_lag) + Float32(bin_width)
    return 0.0f0:Float32(bin_width):tmax
end

@doc raw"""
    compute_covariance_density(spike_times1::Vector{<:AbstractFloat}, spike_times2::Vector{<:AbstractFloat};
                               bin_width = 1ms, max_lag = 200ms)

Return `(lags, C)` with the covariance density
``C(\tau) = \mathrm{xcorr}(\tau) - \lambda_x \lambda_y\,\Delta\,(T - |\tau|)``: the cross-correlogram (number of pairs with
``t_2 - t_1`` in the lag bin ``\tau``) minus its expected value for two independent Poisson trains with rates ``\lambda_x, \lambda_y``.

``\Delta`` = `bin_width`. ``T`` is the end of the bin of the last spike of the two trains, which start at 0, and ``\lambda = N / T``
for a train of ``N`` spikes. The chance level is the sum over the ``(T - |\tau|)/\Delta`` pairs of bins at distance ``\tau`` that
exist in ``T``, each with the mean ``\lambda_x\Delta\,\lambda_y\Delta``. ``C`` is a number of pairs per lag bin, not divided by ``T`` or
``\Delta``.
"""
function compute_covariance_density(
    spike_times1::SpikeTrain,
    spike_times2::SpikeTrain;
    bin_width = 1ms,
    max_lag = 200ms,
)
    # Compute the cross-correlogram
    lags, cross_corr =
        compute_cross_correlogram(spike_times1, spike_times2; bin_width, max_lag)
    interval = _correlogram_interval(spike_times1, spike_times2, bin_width, max_lag)
    spike_train1, _ = bin_spiketimes(spike_times1; interval, do_sparse = false)
    spike_train2, _ = bin_spiketimes(spike_times2; interval, do_sparse = false)

    # Bins up to the last spike (the interval goes on for `max_lag` after it), and mean spike count per bin
    n_bins = something(findlast(>(0), spike_train1 .+ spike_train2), 1)
    count_x = sum(spike_train1) / n_bins
    count_y = sum(spike_train2) / n_bins

    # Pairs of bins at the distance of each lag, times the expected number of pairs of spikes in one of them
    lag_bins = round.(Int, abs.(lags) ./ bin_width)
    chance_level = max.(n_bins .- lag_bins, 0) .* (count_x * count_y)

    return lags, cross_corr .- chance_level
end


"""
    bin_spiketimes(spike_times::Vector{<:AbstractFloat}; interval::AbstractRange, do_sparse = true)
    bin_spiketimes(spiketimes::Spiketimes; interval, do_sparse = true)
    bin_spiketimes(p::Union{AbstractPopulation,AbstractStimulus}; kwargs...)
    bin_spiketimes(P, interval::AbstractRange; kwargs...)
    bin_spiketimes(populations::NamedTuple; interval::AbstractRange, do_sparse = true)

Count spikes in the bins of `interval` (bin width `step(interval)`, one bin per element of
`interval`; bin `k` covers `[first(interval) + (k-1)Δ, first(interval) + kΔ)`). Spikes at or
before `first(interval)` are ignored. A population gives the result of its `spiketimes(p)`. In `Float64` trains a spike on a bin edge
(up to rounding) belongs to the bin that starts there; `Float32` trains are compared as they are.

# Returns
- One train: `(counts, interval)` with `counts` a `SparseVector` (`do_sparse = true`) or a dense
  `Vector{Float64}` of length `length(interval)`.
- `Spiketimes` or a population: `(counts::Matrix{Float64}, interval)` of size
  `(N_neurons, length(interval))`, with no rows for an empty list of trains.
- `NamedTuple` of populations: `(counts_per_population, interval, names)`, for the populations with a `:fire` record.

# Example
```julia
using SpikingNeuralNetworks
@load_units
st = SNN.Spiketimes([[1.5f0, 2.2f0, 7.0f0], Float32[3.0]])
counts, r = SNN.bin_spiketimes(st; interval = 0:1ms:10ms)   # 2 x 11 matrix
```
"""
function bin_spiketimes(
    spike_times::SpikeTrain;
    interval::AbstractRange,
    do_sparse = true,
)
    start, bin_width, slack = _bin_grid(eltype(spike_times), interval)
    spike_train = zeros(length(interval))
    st = sort(spike_times) .- start
    first_st = findfirst(x -> x > slack * bin_width, st) |> x-> isnothing(x) ? length(st)+1 : x
    last_st = findlast(x -> x < length(interval)*bin_width, st) |> x-> isnothing(x) ? length(st) : x
    for i in first_st:last_st
        index = floor(Int, st[i] / bin_width + slack) + 1
        if index <= length(spike_train)
            spike_train[index] += 1.0
        end
    end
    if do_sparse
        return sparse(spike_train), interval
    else
        return spike_train, interval
    end
end

# Start and width of the bins, and the fraction of a bin within which a spike is on the edge. Spikes and bin edges are often on the same
# grid of time steps: in Float64, 0.3 / 0.1 is just below 3 and needs the slack to fall in the bin that starts at 0.3.
_bin_grid(::Type{Float32}, interval) = (first(interval), step(interval), zero(step(interval)))
_bin_grid(::Type{<:AbstractFloat}, interval) = (_ms64(first(interval)), _ms64(step(interval)), 1e-6)

# The bins of `bin_spiketimes` that lie between the elements of `interval` taken as bin edges: all but the one that starts at the last
# element. Statistics over the bins (mean, variance, covariance) use these: the last one is empty when `interval` ends with the data.
function _complete_bins(interval::AbstractRange)
    length(interval) > 1 || throw(ArgumentError("the interval $interval holds no complete bin: give at least two bin edges, first:width:last"))
    return interval[1:(end-1)]
end

function bin_spiketimes(spike_times::SpikeTrains; interval::AbstractRange, do_sparse = true)
    bin_array = zeros(length(spike_times), length(interval))
    tmap(eachindex(spike_times)) do n
        bin_array[n, :] = bin_spiketimes(spike_times[n]; interval, do_sparse)[1]
    end
    return bin_array, interval
end

bin_spiketimes(P::AbstractPopulation; kwargs...) = bin_spiketimes(spiketimes(P); kwargs...)
bin_spiketimes(P::AbstractStimulus; kwargs...) = bin_spiketimes(spiketimes(P); kwargs...)
bin_spiketimes(P, interval::T; kwargs...) where {T<:AbstractRange} =
    bin_spiketimes(P; interval, kwargs...)

function bin_spiketimes(populations::NamedTuple; interval::AbstractRange, do_sparse = true)
    recorded = _with_fire_record(populations)
    ss = map(p -> bin_spiketimes(spiketimes(p); interval, do_sparse)[1], recorded)
    return ss, interval, String[p.name for p in recorded]
end

"""
    shift_spikes!(spiketimes::Spiketimes, delay::Number)

Add `delay` (ms) to every spike time, in place. `Float32` trains stay `Float32` (the sum is rounded).
"""
function shift_spikes!(spiketimes::SpikeTrains, delay::Number)
    for n in eachindex(spiketimes)
        spiketimes[n] .+= _ms64(delay)   # added in Float64
    end
end


"""
    isi(spiketimes::Spiketimes) -> Vector{Vector{Float64}}
    isi(spiketimes::Vector{Float64}) -> Vector{Float64}
    isi(pop::AbstractPopulation; interval = nothing) -> Vector{Vector{Float64}}

Inter-spike intervals (ms), i.e. `diff` of each (sorted) spike train, in `Float64` also for `Float32` trains.
"""
isi(spiketimes::SpikeTrains) = Vector{Float64}[isi(train) for train in spiketimes]
isi(spiketimes::SpikeTrain) = diff(convert(Vector{Float64}, spiketimes))
isi(pop::AbstractPopulation; interval = nothing) = isi(spiketimes(pop; interval))

# isi(spiketimes::NNSpikes, pop::Symbol) = read(spiketimes, pop) |> x -> diff.(x)

CV(spikes::SpikeTrains) = _isi_cv_zero(isi(spikes))
CV(pop::AbstractPopulation; interval = nothing) = _isi_cv_zero(isi(pop; interval))

# coefficient of variation of each vector of inter-spike intervals, 0 where undefined
function _isi_cv_zero(intervals)
    cvs = sqrt.(var.(intervals) ./ (mean.(intervals) .^ 2))
    cvs[isnan.(cvs)] .= -0.0
    return cvs
end

"""
    spikes_in_interval(spiketimes::Spiketimes, interval, margin = [0, 0]; collapse = false) -> Spiketimes

Copy (in `Float64`) of the spikes with `interval[1] + margin[1] < t <= interval[end] + margin[2]` (spike
trains must be sorted). `collapse` is accepted and ignored.
"""
function spikes_in_interval(
    spiketimes::SpikeTrains,
    interval,
    margin = [0, 0];
    collapse::Bool = false,
) 
    T = eltype(eltype(spiketimes))
    neurons = [Float64[] for x = 1:length(spiketimes)]
    lo = _time_bound(T, interval[1]) + margin[1]
    hi = _time_bound(T, interval[end]) + margin[2]
    @inbounds @fastmath for n in eachindex(neurons)
        ff = findfirst(x -> x > lo, spiketimes[n])
        ll = findlast(x -> x <= hi, spiketimes[n])
        if !isnothing(ff) && !isnothing(ll)
            append!(neurons[n], spiketimes[n][ff:ll])
        end
    end
    return neurons
end


"""
    spikes_in_intervals(spiketimes::Spiketimes, intervals::Vector{Vector{R}}; margin = [0, 0], floor = true)

Apply `spikes_in_interval` to each interval (in parallel with `tmap`) and return a
`Vector{Spiketimes}`. With `floor = true` the spikes of each interval are expressed relative to
the interval start (`interval_standard_spikes!`).
"""
function spikes_in_intervals(
    spiketimes::SpikeTrains,
    intervals::Vector{Vector{R}};
    margin = [0, 0],
    floor = true,
) where {R<:Real}
    st = tmap(intervals) do interval
        spikes_in_interval(spiketimes, interval, margin)
    end
    (floor) && (interval_standard_spikes!(st, intervals; margin))
    return st
end

"""
    find_interval_indices(intervals::AbstractVector, interval::Vector)

Index range `x1:x2` of the vector of times `intervals`, with `x1` (`x2`) the first index with
value `>= interval[1]` (`>= interval[2]`). An `ArgumentError` is thrown if a bound is above all values.
"""
function find_interval_indices(
    intervals::AbstractVector{T},
    interval::Vector{T},
) where {T<:Real}
    x1 = findfirst(intervals .>= interval[1])
    x2 = findfirst(intervals .>= interval[2])
    (isnothing(x1) || isnothing(x2)) && throw(ArgumentError("no time in the vector reaches the bounds $interval"))
    return x1:x2
end


"""
    interval_standard_spikes(spiketimes::Spiketimes, interval::Vector; margin = [0, 0])

Express spike times relative to the interval start: subtract `interval[1] + margin[1]` from every
spike. Works on a copy in `Float64`; see `interval_standard_spikes!` for the in-place version.
"""
function interval_standard_spikes(spiketimes::SpikeTrains, interval::Vector{R}; margin = [0, 0]) where {R<:Real}
    interval_standard_spikes!(Spiketimes([copy(train) for train in spiketimes]), interval; margin)
end

"""
    interval_standard_spikes!(spiketimes, interval::Vector; margin = [0, 0])
    interval_standard_spikes!(spiketimes::Vector{Spiketimes}, intervals::Vector{Vector}; margin = [0, 0])

In-place version of `interval_standard_spikes`: subtract `interval[1] + margin[1]` from every
spike time; for a `Vector{Spiketimes}`, element `i` is shifted by `intervals[i]`. `Float32` trains stay `Float32`.
"""
function interval_standard_spikes!(
    spiketimes::Vector{<:SpikeTrains},
    intervals::Vector{Vector{R}};
    margin = [0, 0]
) where {R<:Real}
    @assert length(spiketimes) == length(intervals)
    for i in eachindex(spiketimes)
        interval_standard_spikes!(spiketimes[i], intervals[i]; margin)
    end
end

function interval_standard_spikes!(spiketimes, interval::Vector{R}; margin = [0, 0]) where {R<:Real}
    for i in eachindex(spiketimes)
        spiketimes[i] .-= _ms64(interval[1]) + margin[1]   # subtracted in Float64
    end
    return spiketimes
end

# function gaussian_smooth(xs, signal; σ, n, padding=false)
#     Δx = step(xs)
#     gaussian_filter = gaussian(n, σ / Δx / 2) # Adjust σ based on bin size
#     gaussian_filter ./= sum(gaussian_filter)
#     @assert n % 2 == 1 "n must be odd for symmetric smoothing"
#     if padding
#         signal = vcat(fill(signal[1], n), signal, fill(signal[end], n))
#     end
#     n_start = (n - 1) ÷ 2 +1
#     n_end = n - n_start
#     new_pps = (n_start):length(signal)-n_end
#     smoothed_signal  = zeros(length(new_pps))
#     for i in new_pps
#         zz = 1+i-n_start:i+n_end
#         xx = i - n_start + 1
#         smoothed_signal[xx] = sum(signal[zz] .* gaussian_filter)
#     end

#     xvals = xs[n_start:length(xs)-n_start+1]
#     return smoothed_signal, xvals
# end
"""
    gaussian_smooth(xs, x, σ; skewed = :none) -> Vector

Apply a normalized Gaussian kernel to signal `x` sampled on grid `xs`.
Kernel half-width is `3σ` (truncated); boundary bins are renormalized by
accumulated kernel weight so edge values are not biased toward zero.

# Arguments
- `xs`: sample-position grid (used only for its step size `xs[2]-xs[1]`)
- `x`: signal to smooth, length `n`
- `sigma`: Gaussian standard deviation in the same units as `xs`
- `skewed`: `:none` (symmetric), `:left` (causal — uses only past samples),
  `:right` (anti-causal — uses only future samples)

# Returns
- smoothed signal, same length as `x`

"""
function gaussian_smooth(xs::RT, x::T, σ::R; skewed::Symbol=:none) where {T<:AbstractVector, R<:Real, RT<:AbstractVector}
    iszero(σ) && return copy(x)
    step_x = xs[2] - xs[1]
    half = ceil(Int, 3σ / step_x)
    offsets = if skewed === :left
        -half:0       # causal: only past samples
    elseif skewed === :right
        0:half        # anti-causal: only future samples
    else
        -half:half    # symmetric
    end
    kernel = exp.(.-(Float64.(offsets) .* step_x).^2 ./ (2σ^2))
    kernel ./= sum(kernel)
    n = length(x)
    out = similar(x)
    lo = first(offsets)
    s = 0.0
    w = 0.0
    @inbounds for i in 1:n
        s = 0.0
        w = 0.0
        @fastmath for (j, k) in enumerate(kernel)
            idx = i + lo + (j - 1)
            idx < 1 && continue
            idx > n && continue
            s += k * x[idx]
            w += k
        end
        out[i] = s / w
    end
    @assert length(out) == length(x)
    return out
end




@doc raw"""
    ISI_CV2(spiketime::Vector{<:AbstractFloat}; interval = nothing)
    ISI_CV2(spiketimes::Spiketimes; interval = nothing)
    ISI_CV2(pop::AbstractPopulation; interval = nothing)

Local coefficient of variation of the inter-spike intervals,
```math
CV_2 = \left\langle \frac{2\,|I_{i+1} - I_i|}{I_{i+1} + I_i} \right\rangle_i ,
```
averaged over consecutive ISI pairs of one train (0 if undefined, e.g. fewer than three
spikes). The `Spiketimes` method returns one value per neuron; the population method first
restricts the spikes to `interval`, the other methods ignore `interval`.

# References
Holt, G. R., Softky, W. R., Koch, C., & Douglas, R. J. (1996). Comparison of discharge
variability in vitro and in vivo in cat visual cortex neurons. Journal of Neurophysiology,
75(5), 1806–1814. https://doi.org/10.1152/jn.1996.75.5.1806
"""
ISI_CV2(spiketime::SpikeTrain; interval=nothing) = _cv2(isi(spiketime))

# CV2 of one vector of inter-spike intervals
function _cv2(ISI)
    CV2 = Float32[]
    for i in eachindex(ISI)
        i == 1 && continue
        x = 2(abs(ISI[i] - ISI[i-1]) / (ISI[i] + ISI[i-1]))
        push!(CV2, x)
    end
    _cv = mean(CV2)

    # _cv = sqrt(var(intervals)/mean(intervals)^2)
    return isnan(_cv) ? 0.0 : _cv
end



function ISI_CV2(x::SpikeTrains; interval = nothing) 
    return ISI_CV2.(x, ; interval)
end

ISI_CV2(pop::T; interval = nothing) where {T<:AbstractPopulation} =
    _cv2.(isi(pop; interval))


export ISI_CV2


##

@doc raw"""
    ISI_CV(spiketime::Vector{<:AbstractFloat}; interval = nothing)
    ISI_CV(spiketimes::Spiketimes; interval = nothing)
    ISI_CV(pop::AbstractPopulation; interval = nothing)

Coefficient of variation of the inter-spike intervals, ``CV = \sigma_{ISI} / \mu_{ISI}``
(0 if undefined). The `Spiketimes` method returns one value per neuron; the population method first restricts the spikes to
`interval`, the other methods ignore `interval`.

# Example
```julia
using SpikingNeuralNetworks
SNN.ISI_CV(Float32[0, 10, 20, 30])   # 0.0 (regular train)
```
"""
ISI_CV(spiketime::SpikeTrain; interval=nothing) = _cv(isi(spiketime))
ISI_CV(pop::AbstractPopulation; interval=nothing) = _cv.(isi(pop; interval))

# CV of one vector of inter-spike intervals
function _cv(ISI)
    cv = sqrt(var(ISI) / mean(ISI)^2)
    return isnan(cv) ? 0.0 : cv
end

function ISI_CV(spiketimes::SpikeTrains; interval=nothing)
    return ISI_CV.(spiketimes; interval)    
end

export ISI_CV

"""
    FanoFactor(spiketime::Vector{<:AbstractFloat}; interval::AbstractRange)
    FanoFactor(spiketimes::Spiketimes; interval::AbstractRange)
    FanoFactor(pop::AbstractPopulation; interval)

Fano factor `var(counts) / mean(counts)` of the spike counts in the bins between the elements of `interval`, 0 if undefined.
The `Spiketimes` and population methods return one value per neuron.

`interval` is a required keyword, an `AbstractRange` whose elements are the bin edges: `0:100ms:1s` gives 10 bins of 100 ms (an
`ArgumentError` for fewer than two edges).

# References
Softky, W. R., & Koch, C. (1993). The highly irregular firing of cortical cells is inconsistent
with temporal integration of random EPSPs. Journal of Neuroscience, 13(1), 334–350.
https://doi.org/10.1523/JNEUROSCI.13-01-00334.1993

# Example
```julia
using SpikingNeuralNetworks
@load_units
st = SNN.Spiketimes([Float32.(sort(rand(50) .* 1000))])
SNN.FanoFactor(st; interval = 0:100ms:1s)
```
"""
function FanoFactor(spiketime::SpikeTrain; interval::AbstractRange)
    bins, _ = bin_spiketimes(spiketime; interval = _complete_bins(interval))
    ff  = var(bins) / mean(bins)
    isnan(ff) && (ff = 0.0)
    return ff
end

function FanoFactor(spiketimes::SpikeTrains; interval::AbstractRange)
    return FanoFactor.(spiketimes; interval)
end

function FanoFactor(pop::T; interval::AbstractRange) where {T<:AbstractPopulation}
    return FanoFactor.(spiketimes(pop); interval)
end

export FanoFactor

"""
    st_order(spiketimes::Vector)
    st_order(spiketimes::Spiketimes, pop::Vector{Int}, intervals)
    st_order(spiketimes::Spiketimes, populations::Vector{Vector{Int}}, intervals, unique_pop = false)

Indices that sort the elements of `spiketimes` (`sort(eachindex(spiketimes), by = x -> spiketimes[x])`;
for a `Spiketimes`, trains are compared lexicographically, i.e. by first spike).

The methods with `pop`/`populations` sort the neurons of `pop` (each vector of
`populations`) by the time of their first spike inside `intervals` (a vector of `[start, end]`
pairs; neurons without such a spike come last) and return the sorted neuron indices.
"""
function st_order(spiketimes::T) where {T<:Vector{}}
    ii = sort(eachindex(1:length(spiketimes)), by = x -> spiketimes[x])
    return ii
end

function st_order(spiketimes::SpikeTrains, pop::Vector{Int}, intervals)
    T = eltype(eltype(spiketimes))
    first_spike = map(pop) do n
        t = T(Inf)
        for iv in intervals, s in spiketimes[n]
            _time_bound(T, iv[1]) <= s <= _time_bound(T, iv[end]) && (t = min(t, s))
        end
        t
    end
    ii = sortperm(first_spike)
    return pop[ii]
end

function st_order(
    spiketimes::SpikeTrains,
    populations::Vector{Vector{Int}},
    intervals::Vector{Vector{T}},
    unique_pop::Bool = false,
) where {T<:Real}
    return [st_order(spiketimes, population, intervals) for population in populations]
end

"""
    relative_time!(spiketimes::Spiketimes, start_time)

Subtract `start_time` from every spike time (the vectors are replaced in place) and return
`spiketimes`. `Float32` trains stay `Float32`.
"""
function relative_time!(spiketimes::SpikeTrains, start_time)
    neurons = 1:length(spiketimes)
    for n in neurons
        spiketimes[n] = spiketimes[n] .- _ms64(start_time)   # subtracted in Float64
    end
    return spiketimes
end



# Legacy rolling-window firing rate (disabled):
# function firing_rate(P, τ; dt = 0.1ms)
#     spikes = hcat(P.records[:fire]...)
#     time_span = round(Int, size(spikes, 2) * dt)
#     rates = zeros(P.N, time_span)
#     L = round(Int, time_span - τ) * 10
#     my_spikes = Matrix{Int}(spikes)
#     @fastmath @inbounds for s in axes(spikes, 1)
#         T = round(Int, τ / dt)
#         rates[s, round(Int, τ)+1:end] =
#             trolling_mean((@view my_spikes[s, :]), T)[1:10:L] ./ (dt / 1000)
#     end
#     return rates
# end

"""
    resample_spikes(X, Y)

If there are more than 200 000 points, return a random subsample (without replacement) of
200 000 pairs `(X[i], Y[i])` and warn; otherwise return `(X, Y)`. Used for raster plots.
"""
function resample_spikes(X, Y)
    if length(X) > 200_000
        s = ceil(Int, length(X) / 200_000)
        points = Vector{Int}(eachindex(X))
        points = sample(points, 200_000, replace = false)
        X = X[points]
        Y = Y[points]
        @warn "Subsampling raster plot, 1 out of $s spikes"
    end
    return X, Y
end


function rolling_mean(a, n::Int)
    @assert 1 <= n <= length(a)
    out = similar(a, length(a) - n + 1)
    out[1] = sum(a[1:n])
    for i in eachindex(out)[2:end]
        out[i] = out[i-1] - a[i-1] + a[i+n-1]
    end
    return out ./ n
end

function trolling_mean(a, n::Int)
    @assert 1 <= n <= length(a)
    nseg = Threads.nthreads()
    if nseg * n >= length(a)
        return rolling_mean(a, n)
    else
        out = similar(a, length(a) - n + 1)
        lseg = (length(out) - 1) ÷ nseg + 1
        segments = [(i * lseg + 1, min(length(out), (i + 1) * lseg)) for i = 0:(nseg-1)]
        for (start, stop) in segments
            out[start] = sum(a[start:(start+n-1)])
            for i = (start+1):stop
                out[i] = out[i-1] - a[i-1] + a[i+n-1]
            end
        end
        return out ./ n
    end
end


# ---- Spikes in bins of time
#
# A rate or a count is given for every bin of `interval`; the spikes are at the ends of sub-steps of `dt`, counted from the start of the first bin.
# A bin can hold a fractional number of sub-steps (bins of 1 ms, dt = 0.3 ms): a sub-step then overlaps two bins or more.

# Length of a bin in sub-steps: the nearest integer if they agree up to rounding (10 ms / 0.1f0), else a fraction.
function _substeps_per_bin(interval::AbstractRange, dt64::Float64)
    ratio = _ms64(step(interval)) / dt64
    ratio > 0 || throw(ArgumentError("the bins of the interval must have a positive length, got $(step(interval)) ms"))
    return abs(ratio - round(ratio)) <= 1e-6 * ratio && ratio > 0.5 ? round(ratio) : ratio
end

# Sum over the bins of `rate` times the part of the sub-step `k`, from `k - 1` to `k`, that lies in the bin.
function _rate_in_substep(rate, k::Int, per_bin::Float64)
    total = 0.0
    i = floor(Int, (k - 1) / per_bin) + 1
    while i <= length(rate) && (i - 1) * per_bin < k
        overlap = min(k, i * per_bin) - max(k - 1, (i - 1) * per_bin)
        total += rate[i] * max(overlap, 0.0)
        i += 1
    end
    return total
end

"""
    sample_spikes(N, rate::Vector, interval::AbstractRange; rate_factor = 1.0f0, dt = 0.125f0) -> Spiketimes

Draw spike trains for `N` independent neurons from a time-varying rate (Bernoulli
approximation of an inhomogeneous Poisson process).

`rate[i]` is the rate in Hz (a plain number, multiplied by `Hz` internally) from `interval[i]` to `interval[i] + step(interval)`. Time is divided in
sub-steps of `dt` from `first(interval)`, and in every sub-step each neuron spikes with probability `rate * Hz * dt * rate_factor`. A bin does not need to
be a whole number of sub-steps: the rate of a sub-step that overlaps several bins is their mean, weighted by the overlap, so the expected number of
spikes is the integral of the rate. Spike times (`Float64`) are the ends of the sub-steps, from `first(interval) + dt` to the end of the last bin.

`length(rate) == length(interval)` is required, and rates must be finite and not negative (`ArgumentError`). A warning is given if a probability is above 1.

# Example
```julia
using SpikingNeuralNetworks
@load_units
st = SNN.sample_spikes(5, fill(10.0, 100), 0:10ms:990ms)   # 5 neurons at 10 Hz for 1 s
```
"""
function sample_spikes(
    N,
    rate::Vector,
    interval::R;
    rate_factor = 1.0f0,
    dt = 0.125f0,
) where {R<:AbstractRange}
    length(rate) == length(interval) ||
        throw(ArgumentError("sample_spikes: $(length(rate)) rates for $(length(interval)) bins, one rate per bin is needed"))
    grid = _time_grid(dt)
    _check_bernoulli("sample_spikes", rate .* (Hz * rate_factor), grid[1])

    spiketimes = Vector{Float64}[[] for _ = 1:N]
    isempty(rate) && return spiketimes
    per_bin = _substeps_per_bin(interval, grid[1])
    start = _ms64(first(interval))
    stop = start + length(interval) * _ms64(step(interval))
    for k = 1:ceil(Int, length(interval) * per_bin)
        p = _rate_in_substep(rate, k, per_bin) * Hz * dt * rate_factor
        # the time is computed from the number of sub-steps, not accumulated; the last sub-step may be cut by the end of the interval
        t = k > length(interval) * per_bin ? stop : start + _elapsed(k, grid...)
        for n = 1:N
            rand() < p && push!(spiketimes[n], t)
        end
    end
    return spiketimes
end

"""
    infer_spikes(n_spikes::Vector{<:Integer}, interval::AbstractRange; dt = 0.125f0)

Place exactly `n_spikes[i]` spikes, at distinct random sub-steps of size `dt`, inside the `i`-th
bin of `interval` (`(interval[i], interval[i] + step(interval)]`). The sub-steps are counted from `first(interval)` and belong to the bin in which they
end. Returns a one-element `Spiketimes`. An `ArgumentError` is thrown for more spikes than sub-steps in a bin.
"""
function infer_spikes(
    n_spikes::Vector{In},
    interval::R;
    dt = 0.125f0,
) where {R<:AbstractRange, In<:Integer}
    length(n_spikes) == length(interval) ||
        throw(ArgumentError("infer_spikes: $(length(n_spikes)) counts for $(length(interval)) bins, one count per bin is needed"))
    spiketimes = Vector{Float64}[[]]
    isempty(interval) && return spiketimes
    grid = _time_grid(dt)
    per_bin = _substeps_per_bin(interval, grid[1])
    start = _ms64(first(interval))
    # last sub-step that ends before the end of bin `i`; the margin is the rounding error of the product
    last_substep(i) = floor(Int, i * per_bin + 1e-6)
    for i in eachindex(interval)
        n_spikes[i] > 0 || continue
        substeps = (last_substep(i - 1)+1):last_substep(i)
        n_spikes[i] <= length(substeps) || throw(ArgumentError(
            "infer_spikes: $(n_spikes[i]) spikes in bin $i, which holds $(length(substeps)) sub-steps of $(grid[1]) ms"))
        for k in sample(substeps, n_spikes[i]; replace = false)
            push!(spiketimes[1], start + _elapsed(k, grid...))
        end
    end
    return spiketimes
end

"""
    infer_spiketimes(rate::Matrix{<:Integer}, interval::AbstractRange; dt = 0.125f0, seed = nothing)

Apply `infer_spikes` to each row of the spike-count matrix `rate` (rows = neurons, columns = bins
of `interval`) and return one spike train per row. `seed` seeds the global RNG.
"""
function infer_spiketimes(
    rate::Matrix{In},
    interval::R;
    dt = 0.125f0,
    seed = nothing,
) where {R<:AbstractRange, In<:Integer}
    !isnothing(seed) && (Random.seed!(seed))
    inputs = Vector{Float64}[]
    for i = 1:size(rate, 1)
        for n in infer_spikes(rate[i, :], interval; dt = dt)
            push!(inputs, n)
        end
    end
    inputs
end

"""
    sample_inputs(N, rate::Matrix{<:Integer}, interval; dt = 0.125f0, rate_factor = 1.0f0, seed = nothing)
    sample_inputs(N, rate::Matrix{<:Real}, interval; dt = 0.125f0, rate_factor = 1.0f0, seed = nothing)
    sample_inputs(N, spikes::BitMatrix, interval; rate_factor, dt = 0.125f0, seed = nothing)

Build input spike trains from a matrix sampled on `interval` (columns = time bins):

- integer matrix: spike counts per bin, converted with `infer_spikes` (one train per row; `N`
  and `rate_factor` are ignored);
- real matrix: rates in Hz, converted with `sample_spikes(N, row, interval)` (`N` trains per row,
  concatenated);
- `BitMatrix`: spike indicators; each row gives the train `interval[findall(row)]`.

`seed` seeds the global RNG. Returns `Spiketimes`.
"""
function sample_inputs(
    N::Int, 
    rate::Matrix{In},
    interval::R;
    dt = 0.125f0,  
    rate_factor = 1.0f0,
    seed = nothing,
) where {R<:AbstractRange, In<:Integer}
    !isnothing(seed) && (Random.seed!(seed))
    inputs = Vector{Float64}[]
    for i = 1:size(rate, 1)
        for n in infer_spikes(rate[i, :], interval; dt = dt)
            push!(inputs, n)
        end
    end
    inputs
end


function sample_inputs(
    N,
    rate::Matrix{F},
    interval::R;
    dt = 0.125f0,
    rate_factor = 1.0f0,
    seed = nothing,
) where {R<:AbstractRange,F<:Real}
    !isnothing(seed) && (Random.seed!(seed))
    inputs = Vector{Float64}[]
    for i = 1:size(rate, 1)
        for n in sample_spikes(N, rate[i, :], interval; dt = dt, rate_factor = rate_factor)
            push!(inputs, n)
        end
    end
    inputs
end

function sample_inputs(
    N,
    spikes::BitMatrix,
    interval::R;
    rate_factor,
    dt = 0.125f0,
    seed = nothing,
) where {R<:AbstractRange}
    !isnothing(seed) && (Random.seed!(seed))
    inputs = Vector{Float64}[]
    @assert size(spikes, 2) == length(interval)
    for i = 1:size(spikes, 1)
        st_n = findall(spikes[i, :])
        push!(inputs, _ms64.(interval[st_n]))
    end
    inputs
end



export spiketimes,
    merge_spiketimes,
    alpha_function,
    alpha_kernel,
    bin_spiketimes,
    compute_covariance_density,
    isi,
    ISI_CV2,
    firing_rate,
    average_firing_rate,
    spikes_in_interval,
    spikes_in_intervals,
    find_interval_indices,
    interval_standard_spikes,
    interval_standard_spikes!,
    relative_time!,
    st_order,
    sample_spikes,
    sample_inputs,
    infer_spiketimes,
    infer_spikes,
    resample_spikes,
    gaussian_smooth

