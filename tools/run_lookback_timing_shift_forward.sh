#!/usr/bin/env bash
set -euo pipefail

if [[ "${ROS_DISTRO:-}" != "noetic" ]]; then
  echo "Please run this script inside tools/noetic_shell.sh" >&2
  exit 2
fi

project_dir="$(rospack find my_sim_worlds)"
batch_id="$(date +%Y%m%d_%H%M%S)"
console_dir="$project_dir/results_teacher_revision/lookback_timing_shift/forward/console_logs/$batch_id"
mkdir -p "$console_dir"

manifest="$console_dir/manifest.csv"
printf 'replicate,method,lambda_lock,lambda_lock_lookback,lookback_period,lookback_duration,weight_phase_offset,horizon_steps,run_id\n' > "$manifest"

sha256sum \
  "$project_dir/launch/teacher_smoke_test.launch" \
  "$project_dir/launch/teacher_continuous_turn_full.launch" \
  "$project_dir/src/active_camera_full_mpc_logger.py" \
  "$project_dir/src/common_experiment_evaluator.py" \
  > "$console_dir/inputs.sha256"

run_one() {
  local rep="$1"
  local method="$2"
  local offset="$3"
  local run_id="timing_${method}_r${rep}_${batch_id}"

  printf '%s,%s,0.25,2.0,8.0,1.5,%s,3,%s\n' \
    "$rep" "$method" "$offset" "$run_id" >> "$manifest"

  echo "===== replicate=$rep method=$method weight_phase_offset=$offset ====="
  roslaunch my_sim_worlds teacher_continuous_turn_full.launch \
    run_id:="$run_id" method:="$method" \
    start_full_mpc:=true horizon_steps:=3 \
    lambda_lock:=0.25 lambda_lock_lookback:=2.0 \
    fixation_weight_phase_offset:="$offset" \
    2>&1 | tee "$console_dir/${run_id}.log"

  sleep 8
}

# Same 8-s period and 1.5-s high-weight duration. The 4-s shift places the
# high-weight window fully outside the true look-back interval.
run_one 1 timing_aligned 0.0
run_one 1 timing_shifted_nonlookback 4.0
run_one 2 timing_shifted_nonlookback 4.0
run_one 2 timing_aligned 0.0
run_one 3 timing_aligned 0.0
run_one 3 timing_shifted_nonlookback 4.0

echo "All forward timing-shift runs completed. Manifest: $manifest"
