#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

results=results_teacher_revision
run_analysis() {
  python3 "analysis/$1.py" "${@:2}"
}

run_analysis recalculate_manuscript_tables
run_analysis day1_recheck_v10c
run_analysis analyze_teacher_targeted_experiments
run_analysis analyze_route_b_horizon "$results/route_b_horizon/console_logs/20261122_152737"
run_analysis analyze_lookback_weight "$results/lookback_weight/console_logs/20261122_162359"
run_analysis analyze_lookback_midpoint
run_analysis analyze_lookback_timing_shift "$results/lookback_timing_shift/forward/console_logs/20261124_140226"
run_analysis analyze_lookback_timing_shift "$results/lookback_timing_shift/reverse/console_logs/20261124_143742"
run_analysis analyze_lookback_timing_shift "$results/complex_route_c/timing/console_logs/20261125_210826"
run_analysis audit_route_c_complete_cycles
run_analysis analyze_lookback_signal_robustness "$results/lookback_signal_robustness/console_logs/20261128_204632"
run_analysis generate_temporal_selectivity_figure
