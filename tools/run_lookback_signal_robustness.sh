#!/usr/bin/env bash
set -euo pipefail

if [[ "${ROS_DISTRO:-}" != "noetic" ]]; then
  echo "Please run this script inside tools/noetic_shell.sh" >&2
  exit 2
fi

project_dir="$(rospack find my_sim_worlds)"
batch_id="$(date +%Y%m%d_%H%M%S)"
console_dir="$project_dir/results_teacher_revision/lookback_signal_robustness/console_logs/$batch_id"
mkdir -p "$console_dir"

manifest="$console_dir/manifest.csv"
printf 'replicate,route,method,lookback_signal_delay_s,lookback_event_miss_rate,lookback_event_seed,weight_phase_offset,horizon_steps,run_id\n' > "$manifest"

sha256sum \
  "$project_dir/launch/teacher_smoke_test.launch" \
  "$project_dir/launch/teacher_continuous_turn_route_b.launch" \
  "$project_dir/launch/teacher_complex_route_c.launch" \
  "$project_dir/src/active_camera_full_mpc_logger.py" \
  "$project_dir/src/common_experiment_evaluator.py" \
  "$project_dir/analysis/analyze_lookback_signal_robustness.py" \
  > "$console_dir/inputs.sha256"

run_one() {
  local rep="$1"
  local route="$2"
  local method="$3"
  local delay="$4"
  local miss_rate="$5"
  local seed="$6"
  local launch_file
  local run_id="signal_${route}_${method}_r${rep}_${batch_id}"

  if [[ "$route" == "complex_c" ]]; then
    launch_file="teacher_complex_route_c.launch"
  elif [[ "$route" == "reverse" ]]; then
    launch_file="teacher_continuous_turn_route_b.launch"
  else
    echo "Unknown route: $route" >&2
    exit 2
  fi

  printf '%s,%s,%s,%s,%s,%s,0.0,3,%s\n' \
    "$rep" "$route" "$method" "$delay" "$miss_rate" "$seed" "$run_id" \
    >> "$manifest"

  echo "===== route=$route replicate=$rep method=$method delay=$delay miss=$miss_rate seed=$seed ====="
  roslaunch my_sim_worlds "$launch_file" \
    run_id:="$run_id" method:="$method" \
    start_full_mpc:=true horizon_steps:=3 \
    lambda_lock:=0.25 lambda_lock_lookback:=2.0 \
    fixation_weight_phase_offset:=0.0 \
    lookback_signal_delay_s:="$delay" \
    lookback_event_miss_rate:="$miss_rate" \
    lookback_event_seed:="$seed" \
    2>&1 | tee "$console_dir/${run_id}.log"

  sleep 8
}

# Complex Route C: two delay levels and an event-level 50% miss condition.
# The order is balanced across replicates.
run_one 1 complex_c delay_0p5 0.5 0.0 1101
run_one 1 complex_c delay_1p0 1.0 0.0 1101
run_one 1 complex_c miss_50 0.0 0.5 1101
run_one 2 complex_c miss_50 0.0 0.5 1102
run_one 2 complex_c delay_1p0 1.0 0.0 1102
run_one 2 complex_c delay_0p5 0.5 0.0 1102
run_one 3 complex_c delay_1p0 1.0 0.0 1103
run_one 3 complex_c delay_0p5 0.5 0.0 1103
run_one 3 complex_c miss_50 0.0 0.5 1103

# Reverse route: validate the stronger delay and miss conditions.
run_one 1 reverse delay_1p0 1.0 0.0 1101
run_one 1 reverse miss_50 0.0 0.5 1101
run_one 2 reverse miss_50 0.0 0.5 1102
run_one 2 reverse delay_1p0 1.0 0.0 1102
run_one 3 reverse delay_1p0 1.0 0.0 1103
run_one 3 reverse miss_50 0.0 0.5 1103

echo "All look-back signal robustness runs completed."
echo "Manifest: $manifest"
echo "Analyze with: python3 $project_dir/analysis/analyze_lookback_signal_robustness.py $console_dir"
