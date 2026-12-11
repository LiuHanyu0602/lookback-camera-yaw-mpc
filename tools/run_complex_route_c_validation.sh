#!/usr/bin/env bash
set -euo pipefail

if [[ "${ROS_DISTRO:-}" != "noetic" ]]; then
  echo "Please run this script inside tools/noetic_shell.sh" >&2
  exit 2
fi

project_dir="$(rospack find my_sim_worlds)"
batch_id="$(date +%Y%m%d_%H%M%S)"
console_dir="$project_dir/results_teacher_revision/complex_route_c/validation/$batch_id"
mkdir -p "$console_dir"

sha256sum \
  "$project_dir/launch/teacher_smoke_test.launch" \
  "$project_dir/launch/teacher_complex_route_c.launch" \
  "$project_dir/src/fixed_target_route_cmdvel.py" \
  "$project_dir/src/gt_follow_simple.py" \
  > "$console_dir/inputs.sha256"

run_id="route_c_validation_${batch_id}"
roslaunch my_sim_worlds teacher_complex_route_c.launch \
  run_id:="$run_id" method:=complex_route_c_validation \
  start_full_mpc:=false lookback_phase:=3.0 \
  2>&1 | tee "$console_dir/${run_id}.log"

echo "Route C validation completed. Log: $console_dir/${run_id}.log"
