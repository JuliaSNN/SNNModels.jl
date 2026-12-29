#=
Random streams of the stimuli and populations of a partition.

Purpose   derive the private streams of `partition(...; streams = :independent)`.
Inputs    the common stream of the model, the partition and the position of the stimulus or population in the model.
Outputs   `_private_seed`, `_seed_private_streams!`, `_stream_after`.

Two kinds of draws, declared as `draws` in the layout of a stimulus or of a population. Those of a layer or of a turnover event reach neurons of several
partitions (`CommonDraws`): they are always made on the common stream, of which every partition holds an equal copy. Those of private noise
belong to one neuron (`PrivateDraws`). With `streams = :replay` they are on the common stream too, so every partition makes all of
them. With `streams = :independent` a partition makes only those of its own neurons, on a private stream per stimulus and per population, and the
common stream does not contain them: a private draw on it would be made by one partition alone and the copies would no longer be equal.
=#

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

# Seed of the private stream of a population: one word more than that of the stimulus at the same position, hence another hash.
_population_seed(common::Random.Xoshiro, partition::Integer, population::Integer) = push!(_private_seed(common, partition, population), UInt64(1))

# Start the private streams `noise` (position in the model => stream) of a partition from the common stream. `seed_of`: `_private_seed` for those of
# the stimuli, `_population_seed` for those of the populations.
function _seed_private_streams!(noise, common::Random.Xoshiro, partition::Integer, seed_of::F = _private_seed) where {F}
    for (position, rng) in noise
        Random.seed!(rng, seed_of(common, partition, position))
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
    all(part -> isempty(part.noise) && isempty(part.population_noise), parts) && return copy(common)

    words = _stream_words(common)
    for part in parts, (_, rng) in Iterators.flatten((part.noise, part.population_noise))
        append!(words, _stream_words(rng))
    end
    return Random.Xoshiro(words)
end
