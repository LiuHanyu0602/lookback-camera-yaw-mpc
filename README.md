# Look-Back-Aware Target Following with Task-Driven Camera-Yaw MPC

This repository contains simulation code and numerical run logs for a camera-yaw controller that uses a scheduled look-back signal during mobile-robot target following. The phase-shift comparison changes the timing of the main fixation weight while retaining the original schedule for the auxiliary terms.

## Recalculate the results without ROS

Use Python 3.10 or later with NumPy and Matplotlib. From the repository root, run:

```bash
python3 -m pip install numpy matplotlib
MPLBACKEND=Agg bash tools/reproduce_results.sh
```

The script recalculates the tables and generates the paired-angle figure in `figures/`. The CSVs in the repository are simulation measurements and batch manifests. The `console_logs` directories contain only manifests. Each row identifies the corresponding measurement files by `run_id`.

| Comparison | Analysis and outputs |
| --- | --- |
| Historical camera-yaw baselines | `analysis/recalculate_manuscript_tables.py` → `results_teacher_revision/historical_tables_recalculated/` |
| Matched-route fixed offset and look-back weight ablation | `analysis/analyze_teacher_targeted_experiments.py` → `results_teacher_revision/targeted_comparisons/` |
| Prediction horizon and fixed intermediate weight | `analysis/analyze_route_b_horizon.py` and `analysis/analyze_lookback_midpoint.py` → `analysis/` under the corresponding result folders |
| Forward, reverse, and Route C phase-shift comparisons | `analysis/analyze_lookback_timing_shift.py` → `analysis/` under `lookback_timing_shift/{forward,reverse}/` and `complex_route_c/timing/` |
| Route C common-window check | `analysis/audit_route_c_complete_cycles.py` → `results_teacher_revision/complex_route_c/timing/common_complete_cycles/` |
| Scheduled signal delay and missed events | `analysis/analyze_lookback_signal_robustness.py` → `results_teacher_revision/lookback_signal_robustness/analysis/` |

The Route C common-window check uses the shared interval `[11, 411)` in simulation time. The robustness analysis uses the full post-initialization interval and reuses the matching ideal and phase-shifted runs. The two historical Proposed MPC rows use the same underlying CSV. Some metrics were unavailable in historical logs, and the recalculation preserves those missing values.

## Run the simulation

The simulation uses ROS 1 Noetic, Gazebo Classic, system Python 3, and a TurtleBot3 Waffle. Use a separate catkin workspace. The following upstream revisions were used in the study workspace:

| Dependency | Git revision |
| --- | --- |
| [TurtleBot3](https://github.com/ROBOTIS-GIT/turtlebot3) | `4ae959ea6a52415c90bf752d2b76e3e28f8a87e2` |
| [TurtleBot3 messages](https://github.com/ROBOTIS-GIT/turtlebot3_msgs) | `76e78b0a34e07cf1dd16dafdc54c44f35c5b83eb` |
| [AWS RoboMaker Small House](https://github.com/aws-robotics/aws-robomaker-small-house-world) | `dd44be6205b2e6577bf641300dacc1699cb2ca81` |
| [RTAB-Map](https://github.com/introlab/rtabmap) | `832eaaff2444282789cdfc9eef2332c5a7830f7b` |
| [RTAB-Map ROS](https://github.com/introlab/rtabmap_ros) | `f1fcbb0af966abda7bab5a86435e62a8f471411c` |
| [ROS navigation messages](https://github.com/ros-planning/navigation_msgs) | `18fc8567a6ff86ca3b48370c610b2300c3f561f2` |

Place this repository under the workspace `src/` directory as `my_sim_worlds` and check out the dependencies alongside it. Apply the camera pan patch to the pinned TurtleBot3 checkout. With a Noetic installation and initialized rosdep:

```bash
cd ~/lookback_ws
git -C src/turtlebot3 apply "$PWD/src/my_sim_worlds/patches/turtlebot3-waffle-camera-pan.patch"
source /opt/ros/noetic/setup.bash
rosdep install --from-paths src --ignore-src --rosdistro noetic -y
catkin_make_isolated --cmake-args -DPYTHON_EXECUTABLE=/usr/bin/python3 \
  -DCMAKE_CXX_STANDARD=17 -DCMAKE_CXX_STANDARD_REQUIRED=ON -DCMAKE_BUILD_TYPE=Release
source devel_isolated/setup.bash
export TURTLEBOT3_MODEL=waffle
export GAZEBO_MODEL_PATH="$(rospack find aws_robomaker_small_house_world)/models${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
```

Open a shell outside Conda and other ROS distributions before sourcing Noetic. The RTAB-Map database in this checkout is recreated for each run. The evaluator writes new CSVs under `results_teacher_revision/runs/`, so use a separate checkout for new runs if you also want to regenerate the archived comparisons.

To run the phase-aligned case on Route C:

```bash
roslaunch my_sim_worlds teacher_complex_route_c.launch \
  start_full_mpc:=true method:=timing_aligned run_id:=route_c_demo
```

Set `fixation_weight_phase_offset:=4.0` and choose a new method name and run ID for the phase-shifted case. `tools/run_complex_route_c_timing_repeats.sh` runs the three paired repetitions. The forward, reverse, and signal-robustness batches are also provided in `tools/`. For the forward route, use `teacher_continuous_turn_full.launch`; for the reverse route, use `teacher_continuous_turn_route_b.launch`.

The controller, evaluator, target route executor, and follower are under `src/`. The historical baseline nodes and their CSVs are included for reference and offline recalculation. The repeatable launch scripts cover the later controlled comparisons.

The TurtleBot3 camera patch targets the upstream Apache-2.0 TurtleBot3 source. Its upstream license is included in `patches/`. External dependencies are distributed by their respective projects. The study code and measurements are publicly viewable; an open-source redistribution license has not been assigned to them.
