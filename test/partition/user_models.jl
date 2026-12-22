#=
Populations and rules of a user, defined outside SNNModels with what the package exports: the material of `layout.jl`.

Inputs    none.
Outputs   the module `UserModels`: `Leaky` (needs no declaration), `GainLeaky` (one parameter per neuron), populations that break one of the rules
          of `partition_layout`, `Flicker` (draws random numbers), and the trace rule `CountingRule`.
=#
module UserModels

using SNNModels
using SNNModels: @snn_kw, AbstractPopulation, AbstractPopulationParameter, LTPParameter, LTPVariables, PartitionLayout, SpikeIndex,
                 Time, owned_spike_index
import SNNModels: integrate!, plasticity!, plasticityvariables, synaptic_target

# ---- parameters -----------------------------------------------------------------------------------------------------------------

@snn_kw struct LeakyParameter <: AbstractPopulationParameter
    τm::Float32 = 20.0f0
    threshold::Float32 = 0.9f0
end

# `gains` has one entry per neuron, `table` is common to the neurons
@snn_kw struct GainParameter{VFT = Vector{Float32}} <: AbstractPopulationParameter
    τm::Float32 = 20.0f0
    threshold::Float32 = 0.9f0
    gains::VFT = Float32[]
    table::VFT = Float32[1, 2, 4]
end
# the same fields, not declared
@snn_kw struct UndeclaredGainParameter{VFT = Vector{Float32}} <: AbstractPopulationParameter
    τm::Float32 = 20.0f0
    threshold::Float32 = 0.9f0
    gains::VFT = Float32[]
    table::VFT = Float32[1, 2, 4]
end
SNNModels.partition_layout(::GainParameter) =
    PartitionLayout(; roles = (; gains = SNNModels.PerNeuron(), table = SNNModels.Shared()))

# ---- populations ----------------------------------------------------------------------------------------------------------------

# State in a struct of its own, with its number of neurons.
@snn_kw struct Adaptation{VFT = Vector{Float32}}
    n::Int = 100
    a::VFT = zeros(Float32, n)
    increment::Float32 = 0.1f0
end

# A leaky neuron with an adaptation, two input buffers in a matrix, and a clock common to all neurons. No declaration.
@snn_kw mutable struct Leaky{VFT = Vector{Float32},MFT = Matrix{Float32},VIT = Vector{Int},VBT = Vector{Bool},PT<:AbstractPopulationParameter,
                             AT<:Adaptation} <: AbstractPopulation
    id::String = "leaky"
    name::String = "Leaky"
    param::PT = LeakyParameter()
    N::Int32 = 100
    v::VFT = rand(Float32, N)
    g::VFT = zeros(Float32, N)
    filtered::MFT = zeros(Float32, N, 2)
    adaptation::AT = Adaptation(; n = Int(N))
    weights::VFT = Float32[0.75, 0.25]
    phase::Float32 = 0.0f0
    ticks::VIT = [0]
    fire::VBT = zeros(Bool, N)
    spikes::SpikeIndex = owned_spike_index(N)
    records::Dict = Dict()
end

_gain(param, i) = 1.0f0
_gain(param::Union{GainParameter,UndeclaredGainParameter}, i) = param.gains[i] * param.table[1]

function integrate!(p::Leaky, param::AbstractPopulationParameter, dt::Float32)
    (; v, g, filtered, adaptation, weights, fire, ticks) = p
    ticks[1] += 1
    p.phase = mod(p.phase + dt / 25.0f0, 1.0f0)
    drive = 1.0f0 + 0.2f0 * sin(2.0f0 * Float32(pi) * p.phase)
    for i in 1:adaptation.n
        filtered[i, 1] += dt * (g[i] - filtered[i, 1]) / 2.0f0
        filtered[i, 2] += dt * (g[i] - filtered[i, 2]) / 10.0f0
        input = weights[1] * filtered[i, 1] + weights[2] * filtered[i, 2]
        v[i] += dt * (_gain(param, i) * (drive + input) - v[i] - adaptation.a[i]) / param.τm
        adaptation.a[i] -= dt * adaptation.a[i] / 50.0f0
        g[i] = 0.0f0
        fire[i] = v[i] > param.threshold
        fire[i] && (v[i] = 0.0f0; adaptation.a[i] += adaptation.increment)
    end
    return nothing
end

function synaptic_target(targets::Dict, post::Leaky, sym::Symbol, target)
    targets[:sym] = sym
    return getfield(post, sym), post.v
end

# Populations that differ from a plain one in a single field `extra`, of the type parameter `XT`, and in the update that uses it.
macro population_with(name, extra, update)
    quote
        @snn_kw mutable struct $name{VFT = Vector{Float32},VBT = Vector{Bool},XT} <: AbstractPopulation
            id::String = "id"
            name::String = "E"
            param::LeakyParameter = LeakyParameter()
            N::Int32 = 100
            v::VFT = zeros(Float32, N)
            fire::VBT = zeros(Bool, N)
            spikes::SpikeIndex = owned_spike_index(N)
            records::Dict = Dict()
            $extra
        end
        function integrate!(p::$name, param::LeakyParameter, dt::Float32)
            p.v .+= dt .* (1.0f0 .- p.v)
            $update(p, dt)
            return nothing
        end
    end |> esc
end
unchanged(p, dt) = nothing

# --- refused by their layout ---
# the user gives a table whose length is by chance the number of neurons
@population_with(Tabled, table::XT = zeros(Float32, 4), unchanged)
# the neurons are the second dimension
@population_with(Transposed, buffer::XT = zeros(Float32, 2, N), unchanged)
# two entries per neuron
@population_with(Doubled, pairs::XT = zeros(Float32, 2N), unchanged)
# no default for `size_of_pool`: the population cannot be built with another number of neurons
@population_with(Required, size_of_pool::XT, unchanged)
# a state with its number of neurons, in a population that cannot be built with another one: only the array is declared
struct CountedState
    n::Int
    a::Vector{Float32}
end
SNNModels.partition_layout(::CountedState) = PartitionLayout(; roles = (; a = SNNModels.PerNeuron()))
@snn_kw mutable struct Counted{VBT = Vector{Bool}} <: AbstractPopulation
    id::String = "id"
    name::String = "E"
    param::LeakyParameter = LeakyParameter()
    N::Int32 = 100
    state::CountedState
    fire::VBT = zeros(Bool, N)
    records::Dict = Dict()
end
SNNModels.partition_layout(::Counted) = PartitionLayout(; roles = (; state = SNNModels.Nested(), fire = SNNModels.PerNeuron()))
# a view of another field
@population_with(Viewed, shown::XT = view(v, 1:Int(N)), unchanged)
# lists of neurons in a container
@population_with(Contained, groups::XT = Dict(:all => zeros(Float32, N)), unchanged)
# a generator of its own
@population_with(OwnStream, rng::XT = SNNModels.Random.Xoshiro(1), unchanged)

# --- refused at run time ---
# the mean activity is stored in a common array, or in a number
@population_with(Pooled, mean::XT = [0.0f0], (p, dt) -> (p.mean[1] = sum(p.v) / length(p.v) + p.v[1]))
@population_with(PooledNumber, total::XT = 0.0f0, (p, dt) -> (p.total = sum(p.v)))
# a list that is empty at first and gets one entry per neuron
@population_with(Growing, history::XT = Float32[], (p, dt) -> (p.history = copy(p.v)))
# noise that is not declared
@population_with(Noisy, σ::XT = 0.1f0, (p, dt) -> (p.v .+= p.σ .* randn(Float32, length(p.v))))

# ---- populations that draw random numbers --------------------------------------------------------------------------------------

# State of `Flicker` in a struct of its own.
struct FlickerState
    drive::Vector{Float32}
    total::Vector{Float32}                    # sum over the neurons: common
end
SNNModels.partition_layout(::FlickerState) =
    PartitionLayout(; roles = (; drive = SNNModels.PerNeuron(), total = SNNModels.Shared()))

# Neurons that fire at random, with every kind of state that a partition has to follow: a struct, a matrix with a column per neuron, two blocks of values in
# one vector, an array that is replaced at every step, a number, a dictionary. `param.draws` is the kind of draws that the layout declares, `rng` where
# they come from (`nothing`: the default generator).
struct FlickerParameter{DT} <: AbstractPopulationParameter
    draws::DT
end
@snn_kw mutable struct Flicker{PT<:FlickerParameter,VFT = Vector{Float32},MFT = Matrix{Float32},VBT = Vector{Bool},CT<:Dict,RT} <: AbstractPopulation
    id::String = "flicker"
    name::String = "F"
    param::PT = FlickerParameter(SNNModels.PrivateDraws())
    N::Int32 = 100
    v::VFT = zeros(Float32, N)
    state::FlickerState = FlickerState(zeros(Float32, N), [0.0f0])
    columns::MFT = zeros(Float32, 2, N)
    blocks::VFT = zeros(Float32, 2N)
    replaced::VFT = zeros(Float32, N)
    phase::Float32 = 0.0f0
    counts::CT = Dict(:steps => 0)
    fire::VBT = zeros(Bool, N)
    spikes::SpikeIndex = owned_spike_index(N)
    records::Dict = Dict()
    rng::RT = nothing
end
SNNModels.partition_layout(p::Flicker) = PartitionLayout(; draws = p.param.draws, roles = (;
    state = SNNModels.Nested(), columns = SNNModels.PerNeuronColumn(), blocks = SNNModels.PerNeuronSlots(),
    replaced = SNNModels.PerNeuron()))

function integrate!(p::Flicker, param::FlickerParameter, dt::Float32)
    (; N, v, state, columns, blocks, fire) = p
    rng = p.rng === nothing ? SNNModels.Random.default_rng() : p.rng
    p.phase += dt
    p.counts[:steps] += 1
    p.replaced = rand(rng, Float32, N)
    for i in 1:N
        state.drive[i] = 0.9f0 * state.drive[i] + randn(rng, Float32)
        v[i] = 0.5f0 * v[i] + state.drive[i] + p.replaced[i]
        columns[1, i], columns[2, i] = v[i], -v[i]
        blocks[i], blocks[N+i] = 2v[i], 3v[i]
        fire[i] = v[i] > 7.0f0
    end
    state.total[1] = sum(v)
    return nothing
end
function synaptic_target(targets::Dict, post::Flicker, sym::Symbol, target)
    targets[:sym] = sym
    return getfield(post, sym), post.v
end

# ---- a plasticity rule ----------------------------------------------------------------------------------------------------------

# Potentiation of the synapses of the neurons that fire, with a state per postsynaptic and per presynaptic neuron and a common counter.
@snn_kw struct CountingRule <: LTPParameter
    increment::Float32 = 0.01f0
    pooled::Bool = false                      # store the number of postsynaptic spikes in the common counter
end
@snn_kw struct CountingState{VFT = Vector{Float32},MFT = Matrix{Float32},VIT = Vector{Int},VBT = Vector{Bool}} <: LTPVariables
    Npost::Int
    Npre::Int
    post::MFT = zeros(Float32, Npost, 2)
    pre::VFT = zeros(Float32, Npre)
    counter::VIT = [0]
    active::VBT = [true]
end
plasticityvariables(::CountingRule, Npre, Npost) = CountingState(; Npre, Npost)
SNNModels.needs_transpose(::CountingRule) = false

function plasticity!(c::SNNModels.SpikingSynapse, param::CountingRule, vars::CountingState, dt::Float32, T::Time)
    (; post, pre, counter) = vars
    counter[1] += param.pooled ? sum(c.fireI) : 1
    pre .+= c.fireJ
    for i in 1:vars.Npost
        post[i, 1] += c.fireI[i]
        post[i, 2] = 0.9f0 * post[i, 2] + c.fireI[i]
    end
    for j in 1:(length(c.colptr)-1), s in c.colptr[j]:(c.colptr[j+1]-1)
        c.W[s] += param.increment * post[c.I[s], 2] * c.fireJ[j]
    end
    return nothing
end

end
