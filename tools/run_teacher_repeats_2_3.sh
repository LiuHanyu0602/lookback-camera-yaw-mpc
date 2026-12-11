#!/usr/bin/env bash
set -euo pipefail

if [[ "${ROS_DISTRO:-}" != "noetic" ]]; then
  echo "Please run this script inside tools/noetic_shell.sh" >&2
  exit 2
fi

project_dir="$(rospack find my_sim_worlds)"
batch_id="$(date +%Y%m%d_%H%M%S)"
console_dir="$project_dir/results_teacher_revision/console_logs/$batch_id"
mkdir -p "$console_dir"

manifest="$console_dir/manifest.csv"
printf 'replicate,method,fixed_offset,lambda_lock_lookback,run_id\n' > "$manifest"

run_one() {
  local rep="$1"
  local method="$2"
  local fixed_offset="$3"
  local lambda_lb="$4"
  local run_id="${method}_r${rep}_${batch_id}"

  printf '%s,%s,%s,%s,%s\n' \
    "$rep" "$method" "$fixed_offset" "$lambda_lb" "$run_id" >> "$manifest"

  echo "===== replicate=$rep method=$method run_id=$run_id ====="
  if [[ "$method" == "fixed_offset_045" ]]; then
    roslaunch my_sim_worlds teacher_continuous_turn_full.launch \
      run_id:="$run_id" method:="$method" \
      start_fixed_offset:=true fixed_offset:="$fixed_offset" \
      2>&1 | tee "$console_dir/${run_id}.log"
  else
    roslaunch my_sim_worlds teacher_continuous_turn_full.launch \
      run_id:="$run_id" method:="$method" \
      start_full_mpc:=true lambda_lock_lookback:="$lambda_lb" \
      2>&1 | tee "$console_dir/${run_id}.log"
  fi

  # Give Gazebo/ROS master time to release ports before the next clean run.
  sleep 8
}

for rep in 2 3; do
  run_one "$rep" fixed_offset_045 0.45 2.0
  run_one "$rep" proposed_full_mpc 0.45 2.0
  run_one "$rep" mpc_lambda_lb_0 0.45 0.0
done

echo "All repeats completed. Manifest: $manifest"
