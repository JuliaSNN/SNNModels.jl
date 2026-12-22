#=
Random streams of the stimuli of a partition.

Purpose   decide from which stream a stimulus draws, and derive the private streams of `partition(...; streams = :independent)`.
Inputs    the common stream of the model, the partition and the position of the stimulus in the model.
Outputs   `_stimulus_draws` (whose numbers a stimulus draws), `_private_seed` and `_seed_private_streams!`.

Two kinds of draws. Those of a layer or of a turnover event reach neurons of several partitions: they are common, always made on the
common stream, of which every partition holds an equal copy. Those of private noise belong to one postsynaptic neuron. With
`streams = :replay` they are on the common stream too, so every partition makes all of them. With `streams = :independent` a partition
makes only those of its own neurons, on a private stream per stimulus, and the common stream does not contain them: a private draw on it
would be made by one partition alone and the copies would no longer be equal.
=#

"""
    PrivateDraws
    CommonDraws

Whose numbers a stimulus draws, see [`_stimulus_draws`](@ref): one postsynaptic neuron per number, or the whole model.
"""
struct PrivateDraws end
struct CommonDraws end

"""
    _stimulus_draws(stimulus, param) -> PrivateDraws() | CommonDraws() | nothing

Kind of the random numbers drawn by `stimulate!(stimulus, param, ...)`. `nothing`: not declared, the partition runner refuses the
stimulus. Every supported pair of types is declared: a parameter type of the user may have its own `stimulate!`, with draws that are not
known here. A stimulus without draws is `CommonDraws`: it runs in the same way in every partition.
"""
_stimulus_draws(s, param) = nothing
_stimulus_draws(::PoissonStimulus, ::Union{PoissonFixed,PoissonInterval,PoissonVariable}) = PrivateDraws()
_stimulus_draws(::CurrentStimulus, ::CurrentNoise) = PrivateDraws()
_stimulus_draws(::PoissonStimulusLayer, ::Union{PoissonLayer,PoissonLayerHet}) = CommonDraws()
_stimulus_draws(::SpikeTimeStimulus, ::SpikeTimeStimulusParameter) = CommonDraws()

function _check_streams(streams::Symbol)
    streams in (:replay, :independent) && return nothing
    throw(ArgumentError("partition: streams must be :replay or :independent, got $(repr(streams))"))
end

# ---- private streams ------------------------------------------------------------------------------------------------------------

# Words that determine the draws of a stream. The fifth one (`s4`) only serves to start tasks.
_stream_words(rng::Random.Xoshiro) = UInt64[rng.s0, rng.s1, rng.s2, rng.s3]

"""
    _private_seed(common, partition, stimulus) -> Vector{UInt64}

Seed of the private stream of a stimulus in a partition; `common` is not advanced. `Random.seed!` hashes the seed (SHA-256) into the 256
bits of the state. Neighbouring partitions and stimuli therefore start at unrelated points of the period 2^256 - 1: `n` streams of `L`
draws overlap with a probability of at most about `2 n^2 L / 2^256`.
"""
_private_seed(common::Random.Xoshiro, partition::Integer, stimulus::Integer) =
    push!(_stream_words(common), UInt64(partition), UInt64(stimulus))

# Start the private streams `noise` (position of the stimulus => stream) of a partition from the common stream.
function _seed_private_streams!(noise, common::Random.Xoshiro, partition::Integer)
    for (stimulus, rng) in noise
        Random.seed!(rng, _private_seed(common, partition, stimulus))
    end
    return nothing
end

"""
    _stream_after(parts) -> Xoshiro

Stream with which the model goes on after the partitions `parts`. Without private streams it is the common stream. Otherwise it is
derived from all the streams of the model: the common one does not advance with the private noise, and a model partitioned again from it
would receive the same noise again.
"""
function _stream_after(parts)
    common = first(parts).rng
    all(part -> isempty(part.noise), parts) && return copy(common)

    words = _stream_words(common)
    for part in parts, (_, rng) in part.noise
        append!(words, _stream_words(rng))
    end
    return Random.Xoshiro(words)
end
