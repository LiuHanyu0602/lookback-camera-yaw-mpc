#!/usr/bin/env bash
set -euo pipefail

if [[ "${ROS_DISTRO:-}" != "noetic" ]]; then
  echo "Please run this script inside tools/noetic_shell.sh" >&2
  exit 2
fi

project_dir="$(rospack find my_sim_worlds)"
batch_id="$(date +%Y%m%d_%H%M%S)"
console_dir="$project_dir/results_teacher_revision/complex_route_c/timing/console_logs/$batch_id"
mkdir -p "$console_dir"

manifest="$console_dir/manifest.csv"
printf 'replicate,method,lambda_lock,lambda_lock_lookback,lookback_period,lookback_duration,lookback_phase,weight_phase_offset,horizon_steps,run_id\n' > "$manifest"

sha256sum \
  "$project_dir/launch/teacher_smoke_test.launch" \
  "$project_dir/launch/teacher_complex_route_c.launch" \
  "$project_dir/src/fixed_target_route_cmdvel.py" \
  "$project_dir/src/gt_follow_simple.py" \
  "$project_dir/src/active_camera_full_mpc_logger.py" \
  "$project_dir/src/common_experiment_evaluator.py" \
  "$project_dir/analysis/analyze_lookback_timing_shift.py" \
  > "$console_dir/inputs.sha256"

run_one() {
  local rep="$1"
  local method="$2"
  local offset="$3"
  local run_id="route_c_${method}_r${rep}_${batch_id}"

  printf '%s,%s,0.25,2.0,8.0,1.5,3.0,%s,3,%s\n' \
    "$rep" "$method" "$offset" "$run_id" >> "$manifest"

  echo "===== Route C replicate=$rep method=$method weight_phase_offset=$offset ====="
  roslaunch my_sim_worlds teacher_complex_route_c.launch \
    run_id:="$run_id" method:="$method" \
    start_full_mpc:=true horizon_steps:=3 \
    lambda_lock:=0.25 lambda_lock_lookback:=2.0 \
    lookback_phase:=3.0 fixation_weight_phase_offset:="$offset" \
    2>&1 | tee "$console_dir/${run_id}.log"

  sleep 8
}

# Paired and order-balanced. Both methods receive the same low/high weights,
# number and duration of high-weight windows, route, and look-back phase.
run_one 1 timing_aligned 0.0
run_one 1 timing_shifted_nonlookback 4.0
run_one 2 timing_shifted_nonlookback 4.0
run_one 2 timing_aligned 0.0
run_one 3 timing_aligned 0.0
run_one 3 timing_shifted_nonlookback 4.0

echo "All Route C timing runs completed. Manifest: $manifest"
echo "Analyze with: python3 $project_dir/analysis/analyze_lookback_timing_shift.py $console_dir"
