#!/usr/bin/env bash
set -euo pipefail

if [[ "${ROS_DISTRO:-}" != "noetic" ]]; then
  echo "Please run this script inside tools/noetic_shell.sh" >&2
  exit 2
fi

project_dir="$(rospack find my_sim_worlds)"
batch_id="$(date +%Y%m%d_%H%M%S)"
console_dir="$project_dir/results_teacher_revision/lookback_weight/console_logs/$batch_id"
mkdir -p "$console_dir"

manifest="$console_dir/manifest.csv"
printf 'replicate,method,lambda_lock,lambda_lock_lookback,horizon_steps,run_id\n' > "$manifest"

sha256sum \
  "$project_dir/launch/teacher_smoke_test.launch" \
  "$project_dir/launch/teacher_continuous_turn_full.launch" \
  "$project_dir/src/active_camera_full_mpc_logger.py" \
  "$project_dir/src/common_experiment_evaluator.py" \
  > "$console_dir/inputs.sha256"

run_one() {
  local rep="$1"
  local method="$2"
  local lambda_normal="$3"
  local lambda_lookback="$4"
  local run_id="lookback_${method}_r${rep}_${batch_id}"

  printf '%s,%s,%s,%s,3,%s\n' \
    "$rep" "$method" "$lambda_normal" "$lambda_lookback" "$run_id" \
    >> "$manifest"

  echo "===== replicate=$rep method=$method lambda=($lambda_normal,$lambda_lookback) ====="
  roslaunch my_sim_worlds teacher_continuous_turn_full.launch \
    run_id:="$run_id" method:="$method" \
    start_full_mpc:=true horizon_steps:=3 \
    lambda_lock:="$lambda_normal" \
    lambda_lock_lookback:="$lambda_lookback" \
    2>&1 | tee "$console_dir/${run_id}.log"

  sleep 8
}

# Latin-square ordering reduces systematic run-order effects.
run_one 1 lb_uniform_low 0.25 0.25
run_one 1 lb_event_conditioned 0.25 2.0
run_one 1 lb_uniform_high 2.0 2.0

run_one 2 lb_event_conditioned 0.25 2.0
run_one 2 lb_uniform_high 2.0 2.0
run_one 2 lb_uniform_low 0.25 0.25

run_one 3 lb_uniform_high 2.0 2.0
run_one 3 lb_uniform_low 0.25 0.25
run_one 3 lb_event_conditioned 0.25 2.0

echo "All look-back weight runs completed. Manifest: $manifest"
