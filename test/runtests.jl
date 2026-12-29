# runtests.jl — SNNModels.jl regression suite
# Usage:  julia --project test/runtests.jl   (or Pkg.test())

using SNNModels
using Test
using SNNModels.Logging
using SNNModels.Interpolations
using Printf
@load_units

const _D = @__DIR__
const _section_times = Pair{String,Float64}[]

function _ts(label::String, relpath::String)
    t = time()
    @testset "$label" begin
        include(joinpath(_D, relpath))
    end
    push!(_section_times, label => time() - t)
end

function _inc(label::String, relpath::String)
    t = time()
    @test include(joinpath(_D, relpath))
    push!(_section_times, label => time() - t)
end

with_logger(ConsoleLogger(stderr, Logging.Error)) do

@testset "SNNModels — Full Test Suite" verbose = true begin

_suite_t0 = time()

# ── Utils ─────────────────────────────────────────────────────────────────────
@testset "Utils" verbose = true begin
    _ts("ctors",          "ctors.jl")
    _ts("macros",         "macros.jl")
    _ts("records",        "records.jl")
    _ts("record_api",     "utils/record_test.jl")
    _ts("record_extend",  "utils/record_extend_test.jl")
    _ts("record_cleared", "utils/record_cleared_test.jl")
    _ts("monitor_update", "utils/monitor_update_test.jl")
    _ts("record_203",     "utils/record_203_test.jl")
    _ts("record_spikeindex", "utils/record_spikeindex_test.jl")
    _ts("record_lifecycle", "utils/record_lifecycle_test.jl")
    _ts("perturbation_compact", "utils/perturbation_compact_test.jl")
    _ts("modelcopy_records", "utils/modelcopy_records_test.jl")
    _ts("structs",        "utils/structs_test.jl")
    _ts("het",            "utils/het_test.jl")
    _ts("rebuild_parameter", "utils/rebuild_parameter_test.jl")
    _ts("util",           "utils/util_test.jl")
    _ts("units",          "utils/units_test.jl")
    _ts("model_checks",   "utils/model_checks_test.jl")
    _ts("readme",         "utils/readme_test.jl")
    _ts("inline_math",    "utils/inline_math_test.jl")
    _ts("io",             "utils/io_test.jl")
    _ts("saved_models",   "utils/saved_models_test.jl")
    _ts("sparse_matrix",  "utils/sparse_matrix_test.jl")
    _ts("sparse_gen",     "utils/sparse_matrix_gen_test.jl")
    _ts("spatial",        "utils/spatial_test.jl")
    _ts("spatial_connections", "utils/spatial_connections.jl")
    _ts("weight_distributions", "utils/weight_distributions.jl")
end

# ── Clock ─────────────────────────────────────────────────────────────────────
# exact time and step counter in runs of any length, and everything that reads them
@testset "Clock" verbose = true begin
    _ts("clock",           "clock/clock.jl")
    _ts("periodic_events", "clock/periodic_events.jl")
    _ts("user_times",      "clock/user_times.jl")
    _ts("start_times",     "clock/start_times.jl")
    _ts("old_files",       "clock/old_files.jl")
    _ts("reset",           "clock/reset.jl")
    _ts("late_trains",     "clock/late_trains.jl")
    _ts("limits",          "clock/limits.jl")
end

# ── Populations ───────────────────────────────────────────────────────────────
@testset "Populations" verbose = true begin
    _ts("parameters",   "pop/parameters.jl")
    _ts("membrane_pair", "pop/membrane_pair.jl")
    _ts("parameter_checks", "pop/parameter_checks.jl")
    _ts("exponential_term", "pop/exponential_term.jl")
    _ts("time_step_limits", "pop/time_step_limits.jl")
    _ts("poisson",      "pop/poisson.jl")
    _ts("poisson_population", "pop/poisson_population.jl")
    _ts("dendrite",     "pop/dendrite.jl")
    _ts("spiketime",    "pop/spiketime.jl")
    _ts("morrislecar",  "pop/morrislecar.jl")
    _ts("wilsoncowan",  "pop/wilsoncowan.jl")
    _ts("sigmoid_rate", "pop/sigmoid_rate.jl")
    _ts("hetrec",       "pop/hetrec.jl")
    _inc("if_neuron",    "pop/if_neuron.jl")
    _ts("integer_n",     "pop/integer_n.jl")
    _inc("if_update_loop", "pop/if_update_loop.jl")
    _inc("adex_update_loop", "pop/adex_update_loop.jl")
    _inc("extendedif_update_loop", "pop/extendedif_update_loop.jl")
    _inc("hh_iz_update_loop", "pop/hh_iz_update_loop.jl")
    _inc("ml_rate_update_loop", "pop/ml_rate_update_loop.jl")
    _inc("multicompartment_update_loop", "pop/multicompartment_update_loop.jl")
    _inc("adex_neuron",  "pop/adex_neuron.jl")
    _ts("adex_firing_patterns", "pop/adex_firing_patterns.jl")
    _inc("iz_neuron",    "pop/iz_neuron.jl")
    _ts("iz_stability",  "pop/iz_stability.jl")
    _inc("hh_neuron",    "pop/hh_neuron.jl")
    _ts("hh_fi",         "pop/hh_fi.jl")
    _inc("tripod",       "pop/tripod.jl")
    _ts("tripod_adaptation", "pop/tripod_adaptation.jl")
    _inc("ballandstick", "pop/ballandstick.jl")
    _ts("multicompartment_numerics", "pop/multicompartment_numerics.jl")
    _ts("tripod_21",     "pop/tripod_21.jl")
    _ts("tripod_parameter_real", "pop/tripod_parameter_real.jl")
    _ts("multipod",      "pop/multipod.jl")
    _ts("multipod_tripod_equivalence", "pop/multipod_tripod_equivalence.jl")
    _ts("multipod_io",   "pop/multipod_io.jl")
    _ts("multipod_multireceptor", "pop/multipod_multireceptor.jl")
    _ts("glif_parameter", "pop/glif_parameter.jl")
    _ts("glif",           "pop/glif.jl")
    _ts("glif_hetero",    "pop/glif_hetero.jl")
    _ts("glif_io",        "utils/glif_io_test.jl")
end

# ── Stimuli ───────────────────────────────────────────────────────────────────
@testset "Stimuli" verbose = true begin
    _ts("poisson",        "stim/poisson.jl")
    _ts("poisson_layer",  "stim/poisson_layer.jl")
    _ts("poisson_sparse", "stim/poisson_sparse.jl")
    _ts("poisson_pop_sparse", "stim/poisson_pop_sparse.jl")
    _ts("current",        "stim/current.jl")
    _ts("current_subset", "stim/current_subset_and_receptors.jl")
    _ts("timed",          "stim/timed.jl")
    _ts("balanced",       "stim/balanced.jl")
    _ts("neuron_selection", "stim/neuron_selection.jl")
    _ts("rate_checks",    "stim/rate_checks.jl")
end

# ── Synapses ──────────────────────────────────────────────────────────────────
@testset "Synapses" verbose = true begin
    _ts("spiking_synapse",   "syn/spiking_synapse.jl")
    _ts("plasticity_params", "syn/plasticity_params.jl")
    _ts("with_plasticity",   "syn/with_plasticity.jl")
    _ts("float32",           "syn/float32.jl")
    _ts("receptor_threads",  "syn/receptor_threads.jl")
    _ts("exact_receptor",    "syn/exact_receptor.jl")
    _ts("receptor_checks",   "syn/receptor_checks.jl")
    _ts("synaptic_charge",   "syn/synaptic_charge.jl")
    _ts("alpha_current",     "syn/alpha_current.jl")
    _ts("alpha_hetero",      "syn/alpha_hetero.jl")
    _ts("alpha_polarity",    "syn/alpha_polarity.jl")
    _ts("double_alpha",      "syn/double_alpha.jl")
    _ts("multi_receptor",    "syn/multi_receptor.jl")
    _ts("glif_network",      "syn/glif_network.jl")
    _ts("stdp_event",        "syn/stdp_event.jl")
    _ts("spike_index",       "syn/spike_index.jl")
    _ts("delay_uniform",     "syn/delay_uniform.jl")
    _ts("spike_handoff",     "syn/spike_handoff.jl")
    _ts("population_spike_list", "syn/population_spike_list.jl")
    _ts("lazy_traces",       "syn/lazy_traces.jl")
    _ts("lazy_traces_euler", "syn/lazy_traces_euler.jl")
    _ts("vstdp",       "syn/vstdp.jl")
    _ts("vstdp_tripod", "syn/vstdp_tripod.jl")
    _ts("vstdp_delay", "syn/vstdp_delay.jl")
    _ts("vstdp_rebase", "syn/vstdp_rebase.jl")
    _ts("vstdp_ivdep",  "syn/vstdp_ivdep.jl")
    _ts("stdp_triplet", "syn/stdp_triplet.jl")
    _ts("lazy_weights", "syn/lazy_weights.jl")
    _ts("precision",   "syn/precision.jl")
    _ts("precision_populations", "pop/precision_populations.jl")
    _ts("istdp_kernel",      "syn/istdp_kernel.jl")
    _ts("stp_mongillo",      "syn/stp_mongillo.jl")
    _ts("metaplasticity",    "syn/metaplasticity.jl")
    _ts("turnover",          "syn/turnover.jl")
    _ts("normalization_csc", "syn/normalization_csc.jl")
    _ts("synapse_footprint", "syn/synapse_footprint.jl")
    _ts("turnover_reference", "syn/turnover_reference.jl")
    _ts("shuffle_targets",   "syn/shuffle_targets.jl")
    _ts("plasticity_switch", "syn/plasticity_switch.jl")
    _ts("change_plasticity", "syn/change_plasticity.jl")
    _ts("rate_connections",  "syn/rate_connections.jl")
    _ts("receptor_views",    "syn/receptor_views.jl")
    _ts("rate_precision_regression", "syn/rate_precision_regression.jl")
    _ts("plasticity_pause", "syn/plasticity_pause.jl")
    _ts("rule_checks", "syn/rule_checks.jl")
    _ts("set_delays", "syn/set_delays.jl")
    _ts("vstdp_rewire", "syn/vstdp_rewire.jl")
    _ts("normalization_sign", "syn/normalization_sign.jl")
    _ts("aggregate_scaling_bounds", "syn/aggregate_scaling_bounds.jl")
    _ts("sim_after_train", "syn/sim_after_train.jl")
end

# ── Transmission delays and plasticity ────────────────────────────────────────
# the rules see a presynaptic spike when it arrives at the synapse
@testset "Arrival" verbose = true begin
    _ts("hand_computed",      "arrival/hand_computed.jl")
    _ts("common_delay",       "arrival/common_delay.jl")
    _ts("short_term",         "arrival/short_term.jl")
    _ts("pair_delays",        "arrival/pair_delays.jl")
    _ts("pair_services",      "arrival/pair_services.jl")
    _ts("arrival_vstdp",      "arrival/vstdp.jl")
    _ts("rewired_delays",     "arrival/rewired_delays.jl")
    _ts("random_changes",     "arrival/random_changes.jl")
    _ts("arrival_refusals",   "arrival/refusals.jl")
    _ts("arrival_allocations", "arrival/allocations.jl")
    _ts("arrival_old_files",  "arrival/old_files.jl")
    _ts("arrival_failed_step", "arrival/failed_step.jl")
    _ts("arrival_delay_limit", "arrival/delay_limit.jl")
    _ts("no_delay_unchanged", "arrival/no_delay_unchanged.jl")
    _ts("pause_and_intervals", "arrival/pause_and_intervals.jl")
end

# ── Analysis ──────────────────────────────────────────────────────────────────
@testset "Analysis" verbose = true begin
    _ts("sttc",        "analysis/sttc.jl")
    _ts("spikes",      "analysis/spikes_test.jl")
    _ts("targets",     "analysis/targets_test.jl")
    _ts("bins_and_lags", "analysis/bins_and_lags_test.jl")
    _ts("train_precision", "analysis/train_precision_test.jl")
    _ts("spike_generators", "analysis/spike_generators.jl")
    _ts("populations", "analysis/populations_test.jl")
end

# ── Simulation control ────────────────────────────────────────────────────────
_ts("sim_control", "sim/sim_control.jl")
_ts("run_checks", "sim/run_checks.jl")
_ts("random_stream", "sim/random_stream.jl")
_ts("sweep_fixes", "sim/sweep_fixes.jl")
_ts("subnormals", "sim/subnormals.jl")
_ts("allocations", "sim/allocations.jl")

# ── Networks ──────────────────────────────────────────────────────────────────
@testset "Networks" verbose = true begin
    _ts("ei_network", "network/ei_network.jl")
    _inc("if_net",     "network/if_net.jl")
    _inc("chain",      "network/chain.jl")
    _inc("iz_net",     "network/iz_net.jl")
    _inc("hh_net",     "network/hh_net.jl")
    _inc("oja",        "network/oja.jl")
    _inc("rate_net",   "network/rate_net.jl")
    _ts("multiscale",  "network/multiscale.jl")
    _inc("stdp_demo",  "network/stdp_demo.jl")
end

# ── Threading (off by default; the checks that need workers run with `julia -t N`, N > 1) ──
@testset "Threading" verbose = true begin
    _ts("threading",           "threading.jl")
    _ts("threading_synapses",  "threading_synapses.jl")
    _ts("threading_gate",      "threading_gate.jl")
    _ts("concurrent_runs",     "sim/concurrent_runs.jl")
end

# ── Partitioned runs (the checks that need several workers run with `julia -t N`, N > 1) ────
@testset "Partition" verbose = true begin
    _ts("partition_full_differences", "partition/full_differences_test.jl")
    _ts("partition_requests",     "partition/requests.jl")
    _ts("partition_correspondence", "partition/correspondence.jl")
    _ts("partition_threads",      "partition/threads.jl")
    _ts("partition_layout",       "partition/layout.jl")
    _ts("partition_identifiers",  "partition/checks/identifiers.jl")
    _ts("partition_shared",       "partition/checks/shared_objects.jl")
    _ts("partition_targets",      "partition/checks/targets.jl")
    _ts("partition_slices",       "partition/checks/slices.jl")
    _ts("partition_neurons",      "partition/neurons.jl")
    _ts("partition_exactness",    "partition/exactness.jl")
    _ts("partition_scattered",    "partition/scattered.jl")
    _ts("partition_heterogeneous", "partition/heterogeneous.jl")
    _ts("vstdp_dense_slices",     "partition/vstdp_dense_slices.jl")
    _ts("partition_populations",  "partition/every_population.jl")
    _ts("random_populations",     "partition/random_populations.jl")
    _ts("independent_populations", "partition/independent_populations.jl")
    _ts("partition_relay",        "partition/relay.jl")
    _ts("partition_rates",        "partition/rate_connections.jl")
    _ts("partition_sent_values",  "partition/sent_values.jl")
    _ts("partition_receptors",    "partition/multi_receptor.jl")
    _ts("partition_precision",    "partition/mixed_precision.jl")
    _ts("partition_monitors",     "partition/monitors.jl")
    _ts("partition_progress",     "partition/progress.jl")
    _ts("partition_component_monitors", "partition/component_monitors.jl")
    _ts("replayed_stimuli",       "partition/replayed_stimuli.jl")
    _ts("balanced_stimulus",      "partition/balanced_stimulus.jl")
    _ts("independent_streams",    "partition/independent_streams.jl")
    _ts("partition_turnover",     "partition/turnover.jl")
    _ts("activity_turnover",      "partition/activity_turnover.jl")
    _ts("partition_shuffle_targets", "partition/shuffle_targets.jl")
    _ts("partition_continuation", "partition/continuation.jl")
    _ts("partition_gather_block", "partition/gather_block.jl")
    _ts("partition_gather_block_receptors", "partition/gather_block_receptors.jl")
    _ts("partition_arrival_plasticity", "partition/arrival_plasticity.jl")
    _ts("partition_perturbation", "partition/perturbation.jl")
    _ts("partition_local_perturbation", "partition/local_perturbation.jl")
    _ts("partition_parallel",     "partition/parallel.jl")
    _ts("partition_advice",       "partition/advice.jl")
    _ts("perturbation_conditions", "partition/perturbation_conditions.jl")
    _ts("partition_save_load",    "partition/save_load.jl")
    _ts("partition_clock",        "partition/clock.jl")
    _ts("partition_single",       "partition/single_partition.jl")
    _ts("partition_records",      "partition/records.jl")
    _ts("partition_random_models", "partition/random_models.jl")
    _ts("partition_allocations",  "partition/allocations.jl")
    _ts("partition_processes",    "partition/processes/launch.jl")
end

# ── Timing report ─────────────────────────────────────────────────────────────
_total = time() - _suite_t0
println("\n", "─"^55)
println("  TIMING REPORT  (slowest first)")
println("─"^55)
for (lbl, dt) in sort(_section_times; by = x -> x.second, rev = true)
    bar = "█" ^ clamp(round(Int, dt * 3), 0, 30)
    @printf("  %-24s %6.2f s  %s\n", lbl, dt, bar)
end
println("─"^55)
@printf("  %-24s %6.2f s\n", "TOTAL", _total)
println("─"^55, "\n")

end # @testset

end # with_logger
