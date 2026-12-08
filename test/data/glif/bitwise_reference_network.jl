# Reference network for the bit-identity of the single-receptor paths with SNNModels 2.4.0.
#
# `reference_network_hash(; steps)` builds IF, GLIF and Poisson populations with single-receptor SpikingSynapse objects (no delay, constant delay,
# per-synapse delays, STDP, iSTDP, STP; connections onto the receptors of an AlphaCurrentSynapse; Poisson stimuli) with fixed seeds, runs `steps`
# steps of 0.25 ms and returns the SHA-256 (hexadecimal) of the spike trains of every step and of the final state, and the number of spikes.
# The value for `steps = 6000` run with SNNModels 2.4.0 is `REFERENCE_NETWORK_HASH_V240`.
# The same network is the one of papers/JuliaSNN_publication/validation/multi_receptor/bitwise_single_receptor.jl.
using SNNModels, Random, SHA
@load_units

const REFERENCE_NETWORK_HASH_V240 = "027db74f4e21c5ddb367ee2452f0fb0cedf1e6bcfa90f02816db09599cc21584"
const REFERENCE_NETWORK_SPIKES_V240 = 78075

function reference_network_hash(; steps = 6000)
    M = SNNModels
    D = SNNModels.Distributions
    Random.seed!(2024)
    E = IF(N = 300, name = "E")
    I = IF(N = 75, name = "I")
    G = GLIF(N = 100, param = GLIFParameter(3), synapse = AlphaCurrentSynapse(τ = [2.0, 5.0, 8.0, 3.0]), name = "G")
    P = SNNModels.PoissonPopulation(N = 80, param = PoissonParameter(20Hz), name = "P")
    EE = SpikingSynapse(E, E, :ge; conn = (p = 0.1, μ = 3.0), delay_dist = D.Uniform(0.5, 3.0), LTPParam = STDPGerstner())
    EI = SpikingSynapse(E, I, :ge; conn = (p = 0.2, μ = 4.0))
    IE = SpikingSynapse(I, E, :gi; conn = (p = 0.2, μ = 5.0), delay_dist = D.Dirac(0.8), LTPParam = iSTDPRate(r = 5Hz))
    PE = SpikingSynapse(P, E, :ge; conn = (p = 0.3, μ = 2.0), STPParam = MarkramSTPParameter())
    PG1 = SpikingSynapse(P, G, :r1; conn = (p = 0.3, μ = 60.0))
    EG2 = SpikingSynapse(E, G, :r2; conn = (p = 0.1, μ = 40.0), delay_dist = D.Uniform(0.5, 3.0))
    EG3 = SpikingSynapse(E, G, :r3; conn = (p = 0.1, μ = -30.0), delay_dist = D.Dirac(1.0))
    IG4 = SpikingSynapse(I, G, :r4; conn = (p = 0.2, μ = -50.0))
    stim = Stimulus(PoissonFixed(rate = 2kHz, μ = 20.0), G, :r2)
    stim_e = Stimulus(PoissonFixed(rate = 1kHz, μ = 2.0), E, :ge)
    pops = AbstractPopulation[E, I, G, P]
    conns = AbstractConnection[EE, EI, IE, PE, PG1, EG2, EG3, IG4]
    stims = AbstractStimulus[stim, stim_e]
    dt = 0.25f0
    T = Time{Float32}()
    ctx = SHA.SHA256_CTX()
    nspikes = 0
    for step in 1:steps
        M.train!(pops, conns, stims, dt, T)
        for p in pops
            SHA.update!(ctx, reinterpret(UInt8, p.fire))
            nspikes += count(p.fire)
        end
    end
    for p in pops[1:3]
        SHA.update!(ctx, reinterpret(UInt8, p.v))
    end
    for c in conns
        SHA.update!(ctx, reinterpret(UInt8, c.W))
    end
    for r in values(pops[3].receptors)
        SHA.update!(ctx, reinterpret(UInt8, collect(r)))
    end
    return bytes2hex(SHA.digest!(ctx)), nspikes
end
