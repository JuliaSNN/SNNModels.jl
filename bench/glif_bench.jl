# Benchmark of GLIF (levels 1-5) against IF: cost of one integrate! per neuron and step (not part of the test suite).
#
# Usage (any env that develops SNNModels; pin the process, e.g. `taskset -c 2`):
#   julia --project=<env> -t 1 bench/glif_bench.jl
#
# Setup: N = 10 000 neurons, dt = 0.1 ms, one thread, Float32 and Float64. Every neuron gets a constant current between 1.05 and
# 1.5 times its rheobase (all neurons spike) and, at every step, a spike of weight 20 pA on receptor 1 with probability 0.05
# (pre-drawn patterns, cycled). Models: IF with CurrentSynapse and with AlphaCurrentSynapse (one receptor), GLIF levels 1 to 5
# with AlphaCurrentSynapse (one receptor) and level 5 with the four BMTK receptors.
# Reported: ns per neuron-step (median of 5 repeats of 2000 steps), mean rate (Hz), bytes allocated by the timed loop.
# Pass rule of the plan (CLAUDE/plan_glif.md): no allocation, GLIF level 5 at most 5 times IF (CurrentSynapse).

using SNNModels
using Random
using Printf
using Statistics
@load_units

const N = 10_000
const DT = 0.1
const STEPS = 2000
const REPEATS = 5
const PATTERNS = 50

# ── models ────────────────────────────────────────────────────────────────────────────────────────────────────────────

rheobase(p::IFParameter) = p.gl * (p.Vt - p.El)
rheobase(p::GLIFParameter) = p.gl * (p.Vt - p.El)

function make_if(FT, synapse)
    E = IF(N = N, VFT = Vector{FT}, synapse = synapse, param = IFParameter(FT = FT))
    E.v .= E.param.El
    return E
end

make_glif(FT, level, synapse) = GLIF(N = N, VFT = Vector{FT}, param = GLIFParameter(level; FT = FT), synapse = synapse)

# receptor 1 buffer: `:glu` for CurrentSynapse, `:r1` for AlphaCurrentSynapse
input_buffer(E) = first(values(E.receptors))

# ── timing ────────────────────────────────────────────────────────────────────────────────────────────────────────────

function drive!(E, inputs, nsteps, dt)
    buf = input_buffer(E)
    fired = 0
    for k in 1:nsteps
        copyto!(buf, inputs[mod1(k, length(inputs))])
        integrate!(E, E.param, dt)
        fired += count(E.fire)
    end
    return fired
end

function bench(name, E)
    FT = eltype(E.v)
    Random.seed!(1)
    E.I .= FT.(rheobase(E.param) .* (1.05 .+ 0.45 .* rand(N)))
    inputs = [FT.(20 .* (rand(N) .< 0.05)) for _ in 1:PATTERNS]
    dt = FT(DT)

    drive!(E, inputs, 500, dt)                       # warm-up (compilation, transient)
    times = Float64[]
    fired = 0
    bytes = 0
    for _ in 1:REPEATS
        stats = @timed drive!(E, inputs, STEPS, dt)
        push!(times, stats.time)
        fired = stats.value
        bytes = stats.bytes
    end
    ns = median(times) / (N * STEPS) * 1e9
    rate = fired / N / (STEPS * DT * 1e-3)
    @printf("%-34s %-8s %8.2f ns/neuron-step  %7.1f Hz  %d bytes\n", name, FT, ns, rate, bytes)
    return ns
end

# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

println("GLIF benchmark, N = $N, dt = $DT ms, threads = $(Threads.nthreads())")
for FT in (Float32, Float64)
    alpha1 = AlphaCurrentSynapse(VFT = Vector{FT}, τ = [5.5])
    alpha4 = AlphaCurrentSynapse(VFT = Vector{FT}, τ = [5.5, 8.5, 2.8, 5.8])
    t_if = bench("IF, CurrentSynapse", make_if(FT, CurrentSynapse(FT = FT)))
    bench("IF, AlphaCurrentSynapse(1)", make_if(FT, alpha1))
    t5 = 0.0
    for level in 1:5
        t5 = bench("GLIF level $level, AlphaCurrentSynapse(1)", make_glif(FT, level, alpha1))
    end
    bench("GLIF level 5, AlphaCurrentSynapse(4)", make_glif(FT, 5, alpha4))
    @printf("ratio GLIF level 5 / IF (%s): %.2f\n", FT, t5 / t_if)
end
