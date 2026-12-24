# Homogeneous GLIF + AlphaCurrentSynapse scenario used to compare the current code with a run of SNNModels 2.4.0.
#
# `glif_scenario(level, FT)` drives 40 neurons for 2000 steps of 0.1 ms with a constant current of 0.8 to 1.6 times the rheobase and
# random spikes of weight +-20 pA on the four receptors, and returns the spike matrix and the final state as raw bit patterns.
# `hetero_v240_reference.txt` holds the output of this function run with SNNModels 2.4.0
# (regenerate with `write_glif_reference(path)` in a 2.4.0 environment). The Float32 lines were written with the refractory period of 38 steps
# (`refractory_steps`: 3.75 ms at 0.1 ms is 37.5 steps, rounded to 37 by the Float32 `dt` of 2.4.0), the only change to that code; the
# Float64 lines, 38 steps in both, are those of the unchanged 2.4.0.
using Random
using SNNModels

function glif_scenario(level::Int, ::Type{FT}; N = 40, steps = 2000, dt = 0.1) where {FT}
    rng = Xoshiro(1000 + level)
    param = GLIFParameter(level; FT = FT)
    synapse = AlphaCurrentSynapse(VFT = Vector{FT}, τ = [5.5, 8.5, 2.8, 5.8])
    E = GLIF(N = N, VFT = Vector{FT}, param = param, synapse = synapse)
    rheobase = FT(param.gl * (param.Vt - param.El))
    E.I .= rheobase .* FT.(0.8 .+ 0.8 .* rand(rng, N))
    spikes = zeros(Bool, N, steps)
    for n in 1:steps
        for k in 1:4
            buf = E.receptors[k]
            for i in 1:N
                rand(rng) < 0.05 && (buf[i] += FT(20) * (iseven(i + k) ? 1 : -1))
            end
        end
        integrate!(E, E.param, FT(dt))
        spikes[:, n] .= E.fire
    end
    state = (E.v, E.θs, E.θv, E.θ, vec(E.asc), E.asc_sum, E.syn_curr, vec(E.synvars.x), vec(E.synvars.I), E.synvars.I_mean)
    return spikes, state
end

# raw bits of a float array, as hexadecimal words
_hex_bits(x::AbstractArray{Float32}) = join(string.(reinterpret(UInt32, vec(x)); base = 16), " ")
_hex_bits(x::AbstractArray{Float64}) = join(string.(reinterpret(UInt64, vec(x)); base = 16), " ")

# one line per array: `level precision name bits`
function glif_scenario_lines(levels = 1:5, types = (Float32, Float64))
    lines = String[]
    for FT in types, level in levels
        spikes, state = glif_scenario(level, FT)
        push!(lines, "$level $FT spikes " * join(findall(vec(spikes)), " "))
        for (name, x) in zip(("v", "θs", "θv", "θ", "asc", "asc_sum", "syn_curr", "x", "I", "I_mean"), state)
            push!(lines, "$level $FT $name " * _hex_bits(x))
        end
    end
    return lines
end

write_glif_reference(path) = write(path, join(glif_scenario_lines(), "\n") * "\n")
