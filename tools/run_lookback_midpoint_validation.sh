#!/usr/bin/env bash
set -euo pipefail

if [[ "${ROS_DISTRO:-}" != "noetic" ]]; then
  echo "Please run this script inside tools/noetic_shell.sh" >&2
  exit 2
fi

project_dir="$(rospack find my_sim_worlds)"
batch_id="$(date +%Y%m%d_%H%M%S)"
console_dir="$project_dir/results_teacher_revision/lookback_midpoint/console_logs/$batch_id"
mkdir -p "$console_dir"

# Geometric midpoint of the previously fixed low/high weights: sqrt(0.25*2.0).
lambda_mid="0.7071"
manifest="$console_dir/manifest.csv"
printf 'replicate,route,method,lambda_lock,lambda_lock_lookback,horizon_steps,run_id\n' > "$manifest"

sha256sum \
  "$project_dir/launch/teacher_smoke_test.launch" \
  "$project_dir/launch/teacher_continuous_turn_full.launch" \
  "$project_dir/launch/teacher_continuous_turn_route_b.launch" \
  "$project_dir/src/active_camera_full_mpc_logger.py" \
  "$project_dir/src/common_experiment_evaluator.py" \
  > "$console_dir/inputs.sha256"

run_one() {
  local rep="$1"
  local route="$2"
  local launch_file="$3"
  local method="lb_uniform_mid_${route}"
  local run_id="midpoint_${route}_r${rep}_${batch_id}"

  printf '%s,%s,%s,%s,%s,3,%s\n' \
    "$rep" "$route" "$method" "$lambda_mid" "$lambda_mid" "$run_id" \
    >> "$manifest"

  echo "===== replicate=$rep route=$route uniform_weight=$lambda_mid ====="
  roslaunch my_sim_worlds "$launch_file" \
    run_id:="$run_id" method:="$method" \
    start_full_mpc:=true horizon_steps:=3 \
    lambda_lock:="$lambda_mid" \
    lambda_lock_lookback:="$lambda_mid" \
    2>&1 | tee "$console_dir/${run_id}.log"

  sleep 8
}

# Alternate route order to reduce systematic run-order effects.
run_one 1 route_a teacher_continuous_turn_full.launch
run_one 1 route_b teacher_continuous_turn_route_b.launch
run_one 2 route_b teacher_continuous_turn_route_b.launch
run_one 2 route_a teacher_continuous_turn_full.launch
run_one 3 route_a teacher_continuous_turn_full.launch
run_one 3 route_b teacher_continuous_turn_route_b.launch

echo "All midpoint validation runs completed. Manifest: $manifest"
