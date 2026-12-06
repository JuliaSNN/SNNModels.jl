# multiscale.jl — two-way coupling of a rate unit and a spiking population (test T20).
#
# Purpose
#     A `SigmoidRate` unit RE drives 200 IF neurons E through `RateSpikeSynapse` and reads their spikes back through
#     `SpikeRateSynapse`. A twin with both coupling weights set to 0 (same seeds, same structure) is the control.
#     Three 300 ms segments: (1) baseline, (2) step of the external input of RE, (3) step off and an extra Poisson
#     "probe" input on E. Checks: the rate step raises the E rate (rate → spikes), the probe raises RE.x (spikes →
#     rate), and without coupling RE does not see the probe at all.
# Inputs
#     none (seeded). Parameters chosen from a pilot so that E fires about 10 Hz at baseline and RE is not saturated:
#     external drive 2 kHz × 0.5 nS on :ge, RE → E weight 3 nS per unit, E → RE total weight 100 (input units · ms).
# Outputs
#     Test results only.

using SNNModels
using Test
using Random
@load_units

# ── Model ─────────────────────────────────────────────────────────────────────

const _MS_N = 200                  # spiking neurons
const _MS_DRIVE = 2kHz             # external Poisson rate per neuron
const _MS_WX = 0.5                 # external weight (nS)
const _MS_W_RE = 3.0               # RateSpikeSynapse weight (nS per unit spike)
const _MS_A = 100.0                # SpikeRateSynapse total weight: RE.x is driven by A × mean E rate (kHz)
const _MS_STEP = 6.0               # step of RE.I in segment 2
const _MS_DT = 0.1f0
const _MS_STEPS = 3000             # 300 ms per segment

function _multiscale_network(; coupled::Bool, seed = 20)
    Random.seed!(seed)
    E = IF(N = _MS_N, name = "E")
    drive = PoissonStimulus(E, :ge; param = PoissonFixed(rate = _MS_DRIVE, μ = _MS_WX))
    probe = PoissonStimulus(E, :ge; param = PoissonFixed(rate = 0.5 * _MS_DRIVE, μ = _MS_WX, active = [false]))
    RE = SigmoidRate(N = 1, name = "RE")
    re = RateSpikeSynapse(RE, E, :ge; conn = fill(_MS_W_RE, _MS_N, 1))
    er = SpikeRateSynapse(E, RE; conn = fill(_MS_A / _MS_N, 1, _MS_N))

    # the control keeps the same structure (and so the same random streams) with zero weights
    if !coupled
        re.W .= 0
        er.W .= 0
    end
    return (; E, RE, re, er, drive, probe)
end

# ── Protocol ──────────────────────────────────────────────────────────────────

# runs the three segments step by step; returns the E rate (Hz) and the mean RE.x of each segment, and the RE.x trace
function _run_segments!(net; probe_on::Bool = true)
    P = SNNModels.AbstractPopulation[net.RE, net.E]
    C = SNNModels.AbstractConnection[net.re, net.er]
    S = SNNModels.AbstractStimulus[net.drive, net.probe]
    T = SNNModels.Time()
    rates, xmeans, xtrace = Float64[], Float64[], Float64[]

    for segment in 1:3
        # segment 2: rate step; segment 3: step off, probe on
        segment == 2 && (net.RE.I .+= _MS_STEP)
        segment == 3 && (net.RE.I .-= _MS_STEP; net.probe.param.active[1] = probe_on)

        nspikes, xsum = 0, 0.0
        for _ in 1:_MS_STEPS
            sim!(P, C, S, _MS_DT, T)
            nspikes += count(net.E.fire)
            xsum += net.RE.x[1]
            push!(xtrace, net.RE.x[1])
        end
        push!(rates, nspikes / (_MS_N * _MS_STEPS * _MS_DT) / Hz)
        push!(xmeans, xsum / _MS_STEPS)
    end
    return (; rates, xmeans, xtrace)
end

# ── T20 ───────────────────────────────────────────────────────────────────────

@testset "T20 two-way rate-spiking coupling" begin
    coupled = _run_segments!(_multiscale_network(coupled = true))
    control = _run_segments!(_multiscale_network(coupled = false))
    control_noprobe = _run_segments!(_multiscale_network(coupled = false); probe_on = false)

    # rate → spikes: during the rate step the coupled E population fires more than the control by more than 20 %
    @test coupled.rates[2] > 1.2 * control.rates[2]
    @test coupled.rates[2] - coupled.rates[1] > control.rates[2] - control.rates[1]

    # spikes → rate: the probe raises RE.x of the coupled model, relative to its baseline and to the control, by more than
    # 20 % of the step response of RE (measured on the control, where RE has no other input)
    step_response = control.xmeans[2] - control.xmeans[1]
    @test step_response > 0
    probe_effect = (coupled.xmeans[3] - coupled.xmeans[1]) - (control.xmeans[3] - control.xmeans[1])
    @test probe_effect > 0.2 * step_response
    @test coupled.xmeans[3] - control.xmeans[3] > 0.2 * step_response

    # without coupling RE receives no spiking input: its trajectory does not depend on the probe at all
    @test control.xtrace == control_noprobe.xtrace

    # the coupled model also runs under train!
    net = _multiscale_network(coupled = true)
    model = compose(; net.E, net.RE, net.re, net.er, net.drive, silent = true)
    @test train!(model, 10ms) isa Real
end
