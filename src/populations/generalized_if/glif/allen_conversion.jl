#=
Conversion of published GLIF parameter sets to `GLIFParameter`.

Inputs (already parsed, e.g. with `JSON.parsefile`; no file IO here, so SNNModels needs no JSON dependency):
- an Allen Cell Types Database `neuron_config` dictionary (SI units, potentials relative to `El_reference`);
- a NEST `glif_psc` / BMTK `dynamics_params` dictionary (mV, pF, nS, ms, pA, 1/ms).
Outputs: a `GLIFParameter`, and for NEST dictionaries the `AlphaCurrentSynapse` of the `tau_syn` receptors.
The Allen -> NEST unit mapping is the one of BMTK `glif_utils.converter_builtin`.
=#

## Dictionary access

# value of `key` in a dictionary with String or Symbol keys; `default` when absent (`nothing` -> required)
function _cfg(d::AbstractDict, key::AbstractString, default = nothing)
    haskey(d, key) && return d[key]
    haskey(d, Symbol(key)) && return d[Symbol(key)]
    default === nothing && throw(ArgumentError("GLIF configuration: missing key \"$key\""))
    return default
end

_cfg_method_name(d, key) = String(_cfg(_cfg(d, key), "name"))
_cfg_method_params(d, key) = _cfg(_cfg(d, key), "params", Dict{String,Any}())

## Allen neuron_config

@doc raw"""
    glif_parameter_from_allen(config::AbstractDict; FT = Float32) -> GLIFParameter

`GLIFParameter` of an Allen Cell Types Database GLIF `neuron_config` (the `*_neuron_config.json` file of a model, parsed by
the caller, e.g. `JSON.parsefile(path)`). Units are converted from SI to mV, pF, nS, ms, pA and 1/ms; the fitted correction
factors `coeffs` are applied; potentials become absolute with `El_reference`.

The level is read from the methods of the configuration:
- R: `threshold_dynamics_method` is `spike_component` or `three_components_exact` (then `voltage_reset_method` is `v_before`);
- ASC: `AScurrent_reset_method` is `sum`;
- A: `threshold_dynamics_method` is `three_components_exact`.

| `GLIFParameter` | Allen expression |
|:--|:--|
| `El` | `1e3 (El + El_reference)` |
| `Vt` | `1e3 (coeffs.th_inf th_inf + El_reference)` |
| `Vr` | `1e3 El_reference` (reset `zero`) |
| `gl` | `1e9 coeffs.G / R_input` |
| `C` | `1e12 coeffs.C C` |
| `t_ref` | `1e3 spike_cut_length dt` |
| `a_s`, `b_s` | `1e3 a_spike`, `1e-3 b_spike` |
| `f_v`, `δv` | `voltage_reset_method.params.a`, `1e3 voltage_reset_method.params.b` |
| `a_v`, `b_v` | `1e-3 coeffs.a a_voltage`, `1e-3 coeffs.b b_voltage` |
| `asc_init`, `asc_amp` | `1e12 init_AScurrents`, `1e12 coeffs.asc_amp_array asc_amp_array` |
| `asc_k`, `asc_r` | `1e-3 / asc_tau_array`, `AScurrent_reset_method.params.r` |

The synaptic time constants are not part of the Allen model; choose them with the synapse (e.g. `AlphaCurrentSynapse`).
"""
function glif_parameter_from_allen(config::AbstractDict; FT::Type{<:AbstractFloat} = Float32)
    coeffs = _cfg(config, "coeffs", Dict{String,Any}())
    coef(name) = Float64(_cfg(coeffs, name, 1.0))

    # mechanisms
    threshold_method = _cfg_method_name(config, "threshold_dynamics_method")
    R = threshold_method in ("spike_component", "three_components_exact")
    A = threshold_method == "three_components_exact"
    ASC = _cfg_method_name(config, "AScurrent_reset_method") == "sum"
    reset_method = _cfg_method_name(config, "voltage_reset_method")
    R && reset_method != "v_before" && throw(ArgumentError(
        "GLIF configuration: a spike-dependent threshold needs the voltage reset `v_before`, got `$reset_method`"))

    # membrane (SI -> mV, nS, pF, ms)
    El_reference = Float64(_cfg(config, "El_reference"))
    El = 1e3 * (Float64(_cfg(config, "El", 0.0)) + El_reference)
    Vt = 1e3 * (coef("th_inf") * Float64(_cfg(config, "th_inf")) + El_reference)
    gl = 1e9 * coef("G") / Float64(_cfg(config, "R_input"))
    C = 1e12 * coef("C") * Float64(_cfg(config, "C"))
    t_ref = 1e3 * Float64(_cfg(config, "spike_cut_length")) * Float64(_cfg(config, "dt"))

    # voltage reset: `v_before` (V <- a V + b, El-relative) or `zero` (V <- El_reference)
    reset_params = _cfg_method_params(config, "voltage_reset_method")
    f_v = R ? Float64(_cfg(reset_params, "a")) : 0.2
    δv = R ? 1e3 * Float64(_cfg(reset_params, "b")) : 18.51

    # threshold components (rates 1/s -> 1/ms, amplitudes V -> mV)
    th_params = merge(Dict{String,Any}(string(k) => v for (k, v) in _cfg_method_params(config, "threshold_dynamics_method")),
                      Dict{String,Any}(string(k) => v for (k, v) in _cfg_method_params(config, "threshold_reset_method")))
    a_s = R ? 1e3 * Float64(th_params["a_spike"]) : 0.37
    b_s = R ? 1e-3 * Float64(th_params["b_spike"]) : 0.009
    a_v = A ? 1e-3 * coef("a") * Float64(th_params["a_voltage"]) : 0.005
    b_v = A ? 1e-3 * coef("b") * Float64(th_params["b_voltage"]) : 0.09

    # after-spike currents (A -> pA, s -> 1/ms); none when the model has no ASC
    if ASC
        asc_init = 1e12 .* Float64.(_cfg(config, "init_AScurrents"))
        asc_k = 1e-3 ./ Float64.(_cfg(config, "asc_tau_array"))
        asc_amp = 1e12 .* Float64.(_cfg(config, "asc_amp_array")) .* Float64.(_cfg(coeffs, "asc_amp_array", ones(length(asc_k))))
        asc_r = Float64.(_cfg(_cfg_method_params(config, "AScurrent_reset_method"), "r", ones(length(asc_k))))
    else
        asc_init = asc_k = asc_amp = asc_r = Float64[]
    end

    return GLIFParameter(; FT = FT, VFT = Vector{FT}, C, gl, El, Vt, Vr = 1e3 * El_reference, t_ref,
        a_s, b_s, f_v, δv, a_v, b_v, asc_init, asc_k, asc_amp, asc_r,
        spike_dependent_threshold = R, after_spike_currents = ASC, adapting_threshold = A)
end

## NEST glif_psc / BMTK dynamics_params

@doc raw"""
    glif_parameter_from_nest(params::AbstractDict; FT = Float32) -> GLIFParameter

`GLIFParameter` of a NEST `glif_psc` parameter dictionary (as in the BMTK `dynamics_params` files of `nest:glif_psc` nodes,
parsed by the caller). Missing keys take the NEST defaults (the defaults of `GLIFParameter`); missing flags are `false`.

| `GLIFParameter` | NEST |
|:--|:--|
| `C`, `gl`, `El`, `Vt`, `Vr`, `t_ref` | `C_m`, `g`, `E_L`, `V_th`, `V_reset`, `t_ref` |
| `a_s`, `b_s`, `f_v`, `δv` | `th_spike_add`, `th_spike_decay`, `voltage_reset_fraction`, `voltage_reset_add` |
| `a_v`, `b_v` | `th_voltage_index`, `th_voltage_decay` |
| `asc_init`, `asc_k`, `asc_amp`, `asc_r` | `asc_init`, `asc_decay`, `asc_amps`, `asc_r` |
| flags | `spike_dependent_threshold`, `after_spike_currents`, `adapting_threshold` |

The initial potential `V_m` is not a parameter: set the state `v` of the population. The receptors `tau_syn` are read by
[`glif_synapse_from_nest`](@ref).
"""
function glif_parameter_from_nest(params::AbstractDict; FT::Type{<:AbstractFloat} = Float32)
    d = GLIFParameter(FT = Float64)                     # NEST defaults
    get_scalar(key, default) = Float64(_cfg(params, key, default))
    get_vector(key, default) = Float64.(collect(_cfg(params, key, default)))
    get_flag(key) = Bool(_cfg(params, key, false))

    asc_k = get_vector("asc_decay", d.asc_k)
    return GLIFParameter(; FT = FT, VFT = Vector{FT},
        C = get_scalar("C_m", d.C), gl = get_scalar("g", d.gl), El = get_scalar("E_L", d.El),
        Vt = get_scalar("V_th", d.Vt), Vr = get_scalar("V_reset", d.Vr), t_ref = get_scalar("t_ref", d.t_ref),
        a_s = get_scalar("th_spike_add", d.a_s), b_s = get_scalar("th_spike_decay", d.b_s),
        f_v = get_scalar("voltage_reset_fraction", d.f_v), δv = get_scalar("voltage_reset_add", d.δv),
        a_v = get_scalar("th_voltage_index", d.a_v), b_v = get_scalar("th_voltage_decay", d.b_v),
        asc_init = get_vector("asc_init", zeros(length(asc_k))), asc_k = asc_k,
        asc_amp = get_vector("asc_amps", d.asc_amp), asc_r = get_vector("asc_r", ones(length(asc_k))),
        spike_dependent_threshold = get_flag("spike_dependent_threshold"),
        after_spike_currents = get_flag("after_spike_currents"),
        adapting_threshold = get_flag("adapting_threshold"))
end

"""
    glif_synapse_from_nest(params::AbstractDict; FT = Float32) -> AlphaCurrentSynapse

`AlphaCurrentSynapse` with the receptors `tau_syn` (ms) of a NEST `glif_psc` dictionary (default `[2.0]`, the NEST default).
Receptor `k` of NEST (`receptor_type = k`) is the buffer `:rk`.
"""
function glif_synapse_from_nest(params::AbstractDict; FT::Type{<:AbstractFloat} = Float32)
    τ = Float64.(collect(_cfg(params, "tau_syn", [2.0])))
    return AlphaCurrentSynapse(VFT = Vector{FT}, τ = τ)
end

export glif_parameter_from_allen, glif_parameter_from_nest, glif_synapse_from_nest
