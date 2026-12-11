#!/usr/bin/env bash
set -euo pipefail

if [[ "${ROS_DISTRO:-}" != "noetic" ]]; then
  echo "Please run this script inside tools/noetic_shell.sh" >&2
  exit 2
fi

project_dir="$(rospack find my_sim_worlds)"
batch_id="$(date +%Y%m%d_%H%M%S)"
console_dir="$project_dir/results_teacher_revision/route_b_horizon/console_logs/$batch_id"
mkdir -p "$console_dir"

manifest="$console_dir/manifest.csv"
printf 'replicate,method,horizon_steps,fixed_offset,lambda_lock_lookback,run_id\n' > "$manifest"

sha256sum \
  "$project_dir/launch/teacher_smoke_test.launch" \
  "$project_dir/launch/teacher_continuous_turn_route_b.launch" \
  "$project_dir/src/active_camera_full_mpc_logger.py" \
  "$project_dir/src/active_camera_fixed_offset_logger.py" \
  "$project_dir/src/common_experiment_evaluator.py" \
  > "$console_dir/inputs.sha256"

run_one() {
  local rep="$1"
  local method="$2"
  local horizon="$3"
  local fixed_offset="0.45"
  local lambda_lb="2.0"
  local run_id="route_b_${method}_r${rep}_${batch_id}"

  printf '%s,%s,%s,%s,%s,%s\n' \
    "$rep" "$method" "$horizon" "$fixed_offset" "$lambda_lb" "$run_id" \
    >> "$manifest"

  echo "===== replicate=$rep method=$method horizon=$horizon run_id=$run_id ====="
  if [[ "$method" == "fixed_offset_045" ]]; then
    roslaunch my_sim_worlds teacher_continuous_turn_route_b.launch \
      run_id:="$run_id" method:="$method" \
      start_fixed_offset:=true fixed_offset:="$fixed_offset" \
      2>&1 | tee "$console_dir/${run_id}.log"
  else
    roslaunch my_sim_worlds teacher_continuous_turn_route_b.launch \
      run_id:="$run_id" method:="$method" \
      start_full_mpc:=true horizon_steps:="$horizon" \
      lambda_lock_lookback:="$lambda_lb" \
      2>&1 | tee "$console_dir/${run_id}.log"
  fi

  sleep 8
}

# Latin-square ordering reduces systematic run-order effects.
run_one 1 fixed_offset_045 0
run_one 1 one_step_active_n1 1
run_one 1 full_mpc_n3 3

run_one 2 one_step_active_n1 1
run_one 2 full_mpc_n3 3
run_one 2 fixed_offset_045 0

run_one 3 full_mpc_n3 3
run_one 3 fixed_offset_045 0
run_one 3 one_step_active_n1 1

echo "All Route B horizon runs completed. Manifest: $manifest"
