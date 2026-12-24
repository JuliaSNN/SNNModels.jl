#=
Selection of the stimulated neurons, and length of the per-neuron parameters
===========================================================================

Purpose: the `neurons` of a stimulus are indices or a Boolean mask of the population. Everything else is an error at construction, because
the inner loops of the stimuli do not check their indices.

Inputs: small populations; the targets are views in the middle of a longer vector, so that a write outside the population is seen.
Outputs: test results.
=#
using SNNModels
using Test
using Random
@load_units

# a target of `N` neurons with 5 guard entries on each side
function guarded_target(N)
    buffer = zeros(Float32, N + 10)
    return view(buffer, 6:(N+5)), buffer
end

@testset "Boolean mask: the selected neurons, for every stimulus" begin
    N = 10
    mask = [i in (2, 3, 7) for i in 1:N]
    for selection in (mask, BitVector(mask), Any[mask...], [2, 3, 7], Int32[2, 3, 7])
        E = IF(; N)
        poisson = Stimulus(PoissonFixed(rate = 8.0f0), E, :ge; neurons = selection)
        current = Stimulus(CurrentNoise(E; I_base = 100pA), E; neurons = selection)
        @test poisson.neurons == current.neurons == SNNModels.neurons(poisson) == [2, 3, 7]
        @test poisson.neurons isa Vector{Int}

        sim!([E], AbstractConnection[], AbstractStimulus[current]; duration = 1ms)
        @test findall(!iszero, E.I) == [2, 3, 7]
        for _ in 1:200
            stimulate!(poisson, poisson.param, Time(), 0.125f0)
        end
        @test findall(!iszero, E.receptors.glu) == [2, 3, 7]
    end

    # the keyword constructor of the struct, with a target inside a longer vector
    g, buffer = guarded_target(N)
    param = PoissonFixed(rate = 8.0f0)
    stim = PoissonStimulus(; param, neurons = mask, g, VFT = typeof(g), PT = typeof(param))
    foreach(_ -> stimulate!(stim, param, Time(), 0.125f0), 1:1000)
    @test findall(!iszero, buffer) == [2, 3, 7] .+ 5
    @test isempty(Stimulus(param, IF(; N), :ge; neurons = falses(N)).neurons)
    @test isempty(Stimulus(param, IF(; N), :ge; neurons = Int[]).neurons)
end

@testset "Wrong selections are errors at construction" begin
    N = 10
    E = IF(; N)
    wrong = ([0, 1], [1, 11], [-1], trues(9), trues(11), Bool[], [1.5], :all, 3)
    for selection in wrong
        @test_throws ArgumentError Stimulus(PoissonFixed(rate = 1.0f0), E, :ge; neurons = selection)
        @test_throws ArgumentError Stimulus(PoissonInterval(rate = 1.0f0), E, :ge; neurons = selection)
        @test_throws ArgumentError Stimulus(CurrentNoise(E), E; neurons = selection)
        @test_throws ArgumentError MultiCompartmentStimulusGroup(PoissonFixed(rate = 1.0f0), E, :ge, [nothing]; neurons = selection)
    end
    # the message names the neuron and the size of the population
    message = try
        Stimulus(PoissonFixed(rate = 1.0f0), E, :ge; neurons = [3, 11])
    catch err
        sprint(showerror, err)
    end
    @test occursin("11", message) && occursin("10 neurons", message)

    # several entries for one neuron: independent spike trains add up, but there is one current per neuron
    @test Stimulus(PoissonFixed(rate = 1.0f0), E, :ge; neurons = [5, 5]).neurons == [5, 5]
    @test_throws ArgumentError Stimulus(CurrentNoise(E), E; neurons = [5, 5])
end

@testset "Vector parameters of CurrentNoise have one entry per neuron" begin
    E = IF(N = 100)
    @test_throws ArgumentError Stimulus(CurrentNoise(8; I_base = 100pA), E)
    @test_throws ArgumentError Stimulus(CurrentNoise(I_base = fill(100.0f0, 100)), E)                      # α left empty
    @test_throws ArgumentError Stimulus(CurrentNoise(I_base = fill(100.0f0, 3), α = zeros(Float32, 100)), E)
    @test_throws ArgumentError Stimulus(CurrentNoise(I_base = fill(100.0f0, 100), α = zeros(Float32, 101)), E; neurons = [1])
    @test_throws ArgumentError CurrentStimulus(; param = CurrentNoise(8), neurons = 1:100, I = E.I)

    stim = Stimulus(CurrentNoise(I_base = Float32.(1:100), α = zeros(Float32, 100)), E; neurons = [4, 90])
    stimulate!(stim, stim.param, Time(), 0.125f0)
    @test E.I[[4, 90]] == [4, 90] && count(!iszero, E.I) == 2
end

@testset "Spike lists: indices of the input neurons" begin
    E = IF(N = 10)
    identity_list(neurons) = SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeParameter(fill(1.0, length(neurons)), neurons))
    @test identity_list([1, 10]) isa SpikeTimeStimulus
    @test_throws ArgumentError identity_list([0])
    @test_throws ArgumentError identity_list([1, 11])
    @test_throws ArgumentError SpikeTimeStimulus(E, :ge; param = SpikeTimeParameter([1.0], [0]), conn = (p = 1.0, μ = 1.0))
    # lists of different lengths
    @test_throws ArgumentError SpikeTimeStimulusIdentity(E, :ge; param = SpikeTimeStimulusParameter([1.0, 2.0], [1]))

    # a wrong new list leaves the old one
    stim = identity_list([1, 2])
    @test_throws ArgumentError update_spikes!(stim, SpikeTimeParameter([1.0], [11]))
    @test_throws ArgumentError update_spikes!(stim, (spiketimes = [1.0, 2.0], neurons = [1]))
    @test stim.param.neurons == [1, 2]
    @test update_spikes!(stim, SpikeTimeParameter([3.0], [10])).param.neurons == [10]
end

@testset "Rows and columns of a connection: masks and wrong indices" begin
    A, B = IF(N = 6), IF(N = 5)
    c = SpikingSynapse(A, B, :ge; conn = (p = 1.0, μ = 1.0))
    pre, post = [1, 4], [2, 5]
    pre_mask, post_mask = [i in pre for i in 1:6], [i in post for i in 1:5]
    @test postsynaptic(c, pre_mask) == postsynaptic(c, pre)
    @test presynaptic(c, post_mask) == presynaptic(c, post)
    @test indices(c, pre_mask, post_mask) == indices(c, pre, post)
    @test length(indices(c, pre, post)) == 4
    update_weights!(c, pre_mask, post_mask, 3.0)
    expected = ones(5, 6)
    expected[post, pre] .= 3
    @test Matrix(matrix(c)) == expected
    @test_throws ArgumentError indices(c, [7], [1])
    @test_throws ArgumentError indices(c, [1], [0])
    @test_throws ArgumentError update_weights!(c, [1], [6], 1.0)
    @test_throws ArgumentError presynaptic(c, trues(6))
end

@testset "A current into an Identity population, together with a spike list" begin
    spike_counts(p, stims) = (monitor!(p, :fire); sim!([p], AbstractConnection[], stims; duration = 10ms); length.(spiketimes(p)))
    current(p) = Stimulus(CurrentNoise(4; I_base = 1.0f0), p, :g; neurons = [3])
    list(p) = SpikeTimeStimulusIdentity(p, :g; param = SpikeTimeParameter([1.0], [1]))
    for order in (p -> AbstractStimulus[list(p), current(p)], p -> AbstractStimulus[current(p), list(p)])
        p = Identity(N = 4)
        @test spike_counts(p, order(p)) == [1, 0, 80, 0]          # 10 ms are 80 steps of 0.125 ms
    end
    # without a current, the population keeps its sparse update
    p = Identity(N = 4)
    list(p)
    @test p.nwriters == p.ndrivers == 1
end
true
