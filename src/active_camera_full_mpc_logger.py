#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
active_camera_full_mpc_logger.py

Fuller formula-aligned camera-yaw MPC logger for look-back-aware target following.

This node upgrades the previous one-step candidate search into a multi-step
receding-horizon beam-search MPC with:
  - target FOV/range/LOS visibility cost
  - map information gain
  - frontier keypoint freshness gain
  - fixation / lock penalty
  - dynamic look-back weighting
  - visibility guard
  - first-order smoothness / pan-rate cost
  - second-order smoothness / pan-acceleration cost
  - hard pan angle, velocity, and acceleration constraints
  - timing and constraint diagnostics in CSV

Inputs:
  /gazebo/model_states
  /rtabmap/grid_map

Output:
  /camera_pan_position_controller/command
"""

import rospy
import math
import csv
import os
import time
from datetime import datetime

import numpy as np
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Float64


class ActiveCameraFullMPCLogger:
    def __init__(self):
        rospy.init_node("active_camera_full_mpc_logger")

        # ==========================================================
        # Names and topics
        # ==========================================================
        self.main_name = rospy.get_param("~main_name", "turtlebot3_waffle")
        self.target_name = rospy.get_param("~target_name", "target_bot")

        self.grid_topic = rospy.get_param("~grid_topic", "/rtabmap/grid_map")
        self.pan_topic = rospy.get_param(
            "~pan_topic",
            "/camera_pan_position_controller/command"
        )

        # ==========================================================
        # Camera / joint limits
        # ==========================================================
        self.pan_min = rospy.get_param("~pan_min", -1.05)
        self.pan_max = rospy.get_param("~pan_max", 1.05)

        self.omega_max = rospy.get_param("~omega_max", 0.8)     # rad/s
        self.alpha_max = rospy.get_param("~alpha_max", 4.0)     # rad/s^2

        self.fov_deg = rospy.get_param("~fov_deg", 60.0)
        self.half_fov = math.radians(self.fov_deg / 2.0)

        # Zero observation cost is only inside the safety FOV.
        # Full visibility violation is checked using the physical FOV.
        self.fov_margin_deg = rospy.get_param("~fov_margin_deg", 5.0)
        self.fov_margin = math.radians(self.fov_margin_deg)
        self.safe_half_fov = max(0.01, self.half_fov - self.fov_margin)

        self.r_min = rospy.get_param("~r_min", 0.25)
        self.r_max = rospy.get_param("~r_max", 4.0)

        # Approximate size-aware LOS inflation.
        self.robot_radius = rospy.get_param("~robot_radius", 0.18)
        self.target_radius = rospy.get_param("~target_radius", 0.15)
        self.unknown_occludes = rospy.get_param("~unknown_occludes", False)
        self.los_penalty = rospy.get_param("~los_penalty", 2.0)

        # ==========================================================
        # MPC search parameters
        # ==========================================================
        self.rate_hz = rospy.get_param("~rate", 10.0)
        self.horizon_steps = int(rospy.get_param("~horizon_steps", 3))
        self.horizon_dt = rospy.get_param("~horizon_dt", 0.1)
        self.candidate_count = int(rospy.get_param("~candidate_count", 61))
        self.beam_width = int(rospy.get_param("~beam_width", 20))

        self.candidate_angles = np.linspace(
            self.pan_min,
            self.pan_max,
            max(3, self.candidate_count)
        )

        # ==========================================================
        # Cost weights
        # ==========================================================
        self.lambda_obs = rospy.get_param("~lambda_obs", 4.0)
        self.lambda_map = rospy.get_param("~lambda_map", 1.0)
        self.lambda_key = rospy.get_param("~lambda_key", 1.0)
        self.keypoint_gain_scale = rospy.get_param("~keypoint_gain_scale", 30.0)

        self.lambda_smooth = rospy.get_param("~lambda_smooth", 0.5)
        self.lambda_rate = rospy.get_param("~lambda_rate", 0.05)
        self.lambda_accel = rospy.get_param("~lambda_accel", 0.02)

        self.lambda_lock = rospy.get_param("~lambda_lock", 0.25)
        self.lambda_lock_lookback = rospy.get_param("~lambda_lock_lookback", 2.0)

        self.lambda_det = rospy.get_param("~lambda_det", 0.5)
        self.lambda_unc = rospy.get_param("~lambda_unc", 0.2)
        self.lambda_reid = rospy.get_param("~lambda_reid", 0.0)
        self.lambda_dyn = rospy.get_param("~lambda_dyn", 0.0)
        self.lambda_sud = rospy.get_param("~lambda_sud", 0.0)

        # Visibility guard.
        self.obs_hard_th = rospy.get_param("~obs_hard_th", 0.10)
        self.obs_hard_penalty = rospy.get_param("~obs_hard_penalty", 80.0)

        # Fixation / detection risk.
        self.fixation_sigma_deg = rospy.get_param("~fixation_sigma_deg", 12.0)
        self.fixation_sigma = math.radians(self.fixation_sigma_deg)
        self.fixation_th_deg = rospy.get_param("~fixation_th_deg", 8.0)
        self.fixation_th = math.radians(self.fixation_th_deg)

        self.lock_clock_gain = rospy.get_param("~lock_clock_gain", 0.15)
        self.fixation_clock = 0.0

        # ==========================================================
        # Look-back event model
        # ==========================================================
        self.enable_lookback = rospy.get_param("~enable_lookback", True)
        self.lookback_period = rospy.get_param("~lookback_period", 8.0)
        self.lookback_duration = rospy.get_param("~lookback_duration", 1.5)
        self.lookback_phase = rospy.get_param("~lookback_phase", 0.0)
        # Experimental control: shift only the high fixation-weight window
        # while leaving the semantic look-back state and all other costs fixed.
        self.fixation_weight_phase_offset = rospy.get_param(
            "~fixation_weight_phase_offset", 0.0
        )
        # Robustness controls. The semantic/ground-truth look-back state is
        # kept unchanged for evaluation, while the controller can receive a
        # delayed signal or miss complete periodic events.
        self.lookback_signal_delay_s = max(
            0.0, float(rospy.get_param("~lookback_signal_delay_s", 0.0))
        )
        self.lookback_event_miss_rate = min(
            1.0,
            max(0.0, float(rospy.get_param("~lookback_event_miss_rate", 0.0)))
        )
        self.lookback_event_seed = int(
            rospy.get_param("~lookback_event_seed", 0)
        )

        # If true, target yaw is also used: target is looking back when the
        # follower lies inside target sensing FOV.
        self.use_target_yaw_lookback = rospy.get_param("~use_target_yaw_lookback", False)
        self.target_fov_deg = rospy.get_param("~target_fov_deg", 90.0)
        self.target_half_fov = math.radians(self.target_fov_deg / 2.0)
        self.target_r_min = rospy.get_param("~target_r_min", 0.0)
        self.target_r_max = rospy.get_param("~target_r_max", 5.0)

        # ==========================================================
        # OccupancyGrid convention
        # ==========================================================
        self.occupied_th = rospy.get_param("~occupied_th", 50)
        self.unknown_value = rospy.get_param("~unknown_value", -1)

        # Map-gain sampling resolution.
        self.map_angle_samples = int(rospy.get_param("~map_angle_samples", 9))
        self.map_range_samples = int(rospy.get_param("~map_range_samples", 18))

        # Keypoint extraction.
        self.keypoint_stride = int(rospy.get_param("~keypoint_stride", 2))
        self.max_keypoints = int(rospy.get_param("~max_keypoints", 500))
        self.keypoint_update_period = rospy.get_param("~keypoint_update_period", 1.0)
        self.keypoint_cell_size = rospy.get_param("~keypoint_cell_size", 0.25)
        self.keypoint_age_scale = rospy.get_param("~keypoint_age_scale", 0.15)

        # Target uncertainty/reacquisition simplified memory.
        self.target_uncertainty = 0.0
        self.target_unc_growth = rospy.get_param("~target_unc_growth", 0.08)
        self.target_unc_decay = rospy.get_param("~target_unc_decay", 0.5)
        self.target_unc_max = rospy.get_param("~target_unc_max", 5.0)
        self.last_seen_target_xy = None

        # ==========================================================
        # Logging
        # ==========================================================
        self.log_dir = rospy.get_param(
            "~log_dir",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
        )
        self.experiment_name = rospy.get_param(
            "~experiment_name",
            "full_formula_mpc"
        )

        os.makedirs(self.log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(
            self.log_dir,
            "{}_{}.csv".format(self.experiment_name, timestamp)
        )

        self.csv_file = open(self.log_path, "w", newline="", buffering=1)
        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow([
            "ros_time",
            "wall_time",
            "target_rel",
            "target_dist",
            "desired_xi",
            "cmd_xi",
            "camera_omega",
            "camera_alpha",
            "cost",
            "obs",
            "map_gain",
            "keypoint_gain",
            "smooth",
            "rate_cost",
            "accel_cost",
            "lock",
            "det",
            "unc",
            "reid",
            "dyn",
            "sud",
            "guard",
            "visible",
            "visibility_violation",
            "fixation_indicator",
            "lookback_indicator",
            "perceived_lookback_indicator",
            "high_weight_indicator",
            "los_clear",
            "num_keypoints",
            "target_uncertainty",
            "solve_ms",
            "deadline_miss",
            "sequences_evaluated",
            "feasible_expansions",
            "horizon_steps",
            "horizon_dt",
            "candidate_count",
            "beam_width",
            "main_x",
            "main_y",
            "main_yaw",
            "target_x",
            "target_y",
            "target_yaw",
            "lambda_obs",
            "lambda_map",
            "lambda_key",
            "lambda_smooth",
            "lambda_rate",
            "lambda_accel",
            "lambda_lock",
            "lambda_lock_lookback",
            "fixation_weight_phase_offset",
            "lookback_signal_delay_s",
            "lookback_event_miss_rate",
            "lookback_event_seed",
            "lambda_det",
            "lambda_unc"
        ])

        # ==========================================================
        # Runtime state
        # ==========================================================
        self.main_pose = None
        self.target_pose = None
        self.main_twist = None
        self.target_twist = None
        self.grid = None

        self.current_pan = 0.0
        self.current_omega = 0.0

        self.keypoints = []
        self.keypoint_memory = {}
        self.last_keypoint_update = rospy.Time(0)

        rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_cb)
        rospy.Subscriber(self.grid_topic, OccupancyGrid, self.grid_cb)

        self.pan_pub = rospy.Publisher(self.pan_topic, Float64, queue_size=1)

        rospy.loginfo("active_camera_full_mpc_logger started")
        rospy.loginfo("grid_topic=%s", self.grid_topic)
        rospy.loginfo("pan_topic=%s", self.pan_topic)
        rospy.loginfo(
            "MPC: N=%d dt=%.3f candidates=%d beam=%d omega_max=%.3f alpha_max=%.3f",
            self.horizon_steps,
            self.horizon_dt,
            self.candidate_count,
            self.beam_width,
            self.omega_max,
            self.alpha_max
        )
        rospy.loginfo("CSV log path: %s", self.log_path)

    # ==============================================================
    # Basic utilities
    # ==============================================================
    def shutdown(self):
        try:
            self.csv_file.flush()
            self.csv_file.close()
            rospy.loginfo("CSV log saved: %s", self.log_path)
        except Exception:
            pass

    def model_cb(self, msg):
        try:
            main_idx = msg.name.index(self.main_name)
            target_idx = msg.name.index(self.target_name)

            self.main_pose = msg.pose[main_idx]
            self.target_pose = msg.pose[target_idx]

            self.main_twist = msg.twist[main_idx]
            self.target_twist = msg.twist[target_idx]
        except ValueError:
            rospy.logwarn_throttle(
                2.0,
                "Cannot find %s or %s in /gazebo/model_states",
                self.main_name,
                self.target_name
            )

    def grid_cb(self, msg):
        self.grid = msg
        now = rospy.Time.now()
        if (now - self.last_keypoint_update).to_sec() >= self.keypoint_update_period:
            self.update_keypoints()
            self.last_keypoint_update = now

    @staticmethod
    def clamp(x, lo, hi):
        return max(lo, min(hi, x))

    @staticmethod
    def wrap(angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    @staticmethod
    def yaw_from_quat(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def get_current_state(self):
        if self.main_pose is None or self.target_pose is None:
            return None

        rx = self.main_pose.position.x
        ry = self.main_pose.position.y
        ryaw = self.yaw_from_quat(self.main_pose.orientation)

        tx = self.target_pose.position.x
        ty = self.target_pose.position.y
        tyaw = self.yaw_from_quat(self.target_pose.orientation)

        return rx, ry, ryaw, tx, ty, tyaw

    def predict_state(self, tau):
        """
        Constant-velocity short-horizon prediction from Gazebo model state.
        This is enough for camera-yaw MPC timing experiments and avoids adding
        a separate target estimator.
        """
        s = self.get_current_state()
        if s is None:
            return None

        rx, ry, ryaw, tx, ty, tyaw = s

        if self.main_twist is not None:
            rx += self.main_twist.linear.x * tau
            ry += self.main_twist.linear.y * tau
            ryaw = self.wrap(ryaw + self.main_twist.angular.z * tau)

        if self.target_twist is not None:
            tx += self.target_twist.linear.x * tau
            ty += self.target_twist.linear.y * tau
            tyaw = self.wrap(tyaw + self.target_twist.angular.z * tau)

        dx = tx - rx
        dy = ty - ry
        dist = math.sqrt(dx * dx + dy * dy)
        target_global = math.atan2(dy, dx)
        target_rel = self.wrap(target_global - ryaw)

        return rx, ry, ryaw, tx, ty, tyaw, target_rel, dist

    # ==============================================================
    # Map utilities
    # ==============================================================
    def world_to_map(self, wx, wy):
        if self.grid is None:
            return None

        origin = self.grid.info.origin.position
        res = self.grid.info.resolution

        mx = int((wx - origin.x) / res)
        my = int((wy - origin.y) / res)

        if mx < 0 or my < 0:
            return None
        if mx >= self.grid.info.width or my >= self.grid.info.height:
            return None
        return mx, my

    def map_to_world(self, mx, my):
        origin = self.grid.info.origin.position
        res = self.grid.info.resolution
        wx = origin.x + (mx + 0.5) * res
        wy = origin.y + (my + 0.5) * res
        return wx, wy

    def map_value(self, mx, my):
        idx = my * self.grid.info.width + mx
        return self.grid.data[idx]

    def is_occupied_value(self, val):
        if val >= self.occupied_th:
            return True
        if self.unknown_occludes and val == self.unknown_value:
            return True
        return False

    def is_frontier_cell(self, mx, my):
        if self.grid is None:
            return False

        val = self.map_value(mx, my)
        if val != self.unknown_value:
            return False

        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx = mx + dx
            ny = my + dy
            if nx < 0 or ny < 0:
                continue
            if nx >= self.grid.info.width or ny >= self.grid.info.height:
                continue

            nval = self.map_value(nx, ny)
            if 0 <= nval < self.occupied_th:
                return True

        return False

    def line_of_sight_clear(self, rx, ry, tx, ty):
        """
        OccupancyGrid LOS test with a simple size-aware inflation.
        This approximates O_m plus Minkowski disk inflation in the document.
        """
        if self.grid is None:
            return True

        start = self.world_to_map(rx, ry)
        end = self.world_to_map(tx, ty)
        if start is None or end is None:
            return True

        mx0, my0 = start
        mx1, my1 = end
        dx = mx1 - mx0
        dy = my1 - my0
        steps = int(max(abs(dx), abs(dy)))
        if steps <= 1:
            return True

        res = self.grid.info.resolution
        inflation_cells = int(math.ceil((self.robot_radius + self.target_radius) / max(res, 1e-6)))

        for i in range(1, steps):
            t = float(i) / float(steps)
            mx = int(round(mx0 + t * dx))
            my = int(round(my0 + t * dy))

            for ox in range(-inflation_cells, inflation_cells + 1):
                for oy in range(-inflation_cells, inflation_cells + 1):
                    nx = mx + ox
                    ny = my + oy
                    if nx < 0 or ny < 0:
                        continue
                    if nx >= self.grid.info.width or ny >= self.grid.info.height:
                        continue
                    val = self.map_value(nx, ny)
                    if self.is_occupied_value(val):
                        return False

        return True

    # ==============================================================
    # Keypoints / frontier freshness
    # ==============================================================
    def key_id(self, wx, wy):
        qx = int(round(wx / self.keypoint_cell_size))
        qy = int(round(wy / self.keypoint_cell_size))
        return qx, qy

    def update_keypoints(self):
        if self.grid is None:
            return

        points = []
        width = self.grid.info.width
        height = self.grid.info.height

        for my in range(1, height - 1, max(1, self.keypoint_stride)):
            for mx in range(1, width - 1, max(1, self.keypoint_stride)):
                if self.is_frontier_cell(mx, my):
                    points.append(self.map_to_world(mx, my))

        if len(points) > self.max_keypoints:
            step = max(1, int(len(points) / self.max_keypoints))
            points = points[::step][:self.max_keypoints]

        self.keypoints = points

    # ==============================================================
    # Event / visibility checks
    # ==============================================================
    def target_sensing_indicator(self, rx, ry, tx, ty, tyaw, dist):
        if dist < self.target_r_min or dist > self.target_r_max:
            return 0

        gamma = self.wrap(math.atan2(ry - ty, rx - tx) - tyaw)
        if abs(gamma) > self.target_half_fov:
            return 0

        # Use same map LOS approximation.
        if not self.line_of_sight_clear(tx, ty, rx, ry):
            return 0

        return 1

    def lookback_indicator_at(self, now_sec, rx, ry, tx, ty, tyaw, dist):
        """Return the semantic/ground-truth look-back state."""
        if not self.enable_lookback:
            return 0

        periodic = 0
        if self.lookback_period > 1e-6:
            phase_time = (now_sec - self.lookback_phase) % self.lookback_period
            if 0.0 <= phase_time <= self.lookback_duration:
                periodic = 1

        yaw_based = 0
        if self.use_target_yaw_lookback:
            yaw_based = self.target_sensing_indicator(rx, ry, tx, ty, tyaw, dist)

        return 1 if (periodic or yaw_based) else 0

    def periodic_event_is_missed(self, event_index):
        """Deterministically drop complete events for reproducible trials."""
        if self.lookback_event_miss_rate <= 0.0:
            return False
        if self.lookback_event_miss_rate >= 1.0:
            return True
        value = (
            (int(event_index) & 0xFFFFFFFF)
            ^ ((self.lookback_event_seed * 0x9E3779B9) & 0xFFFFFFFF)
        )
        value ^= value >> 16
        value = (value * 0x7FEB352D) & 0xFFFFFFFF
        value ^= value >> 15
        value = (value * 0x846CA68B) & 0xFFFFFFFF
        value ^= value >> 16
        uniform = value / float(0x100000000)
        return uniform < self.lookback_event_miss_rate

    def perceived_lookback_indicator_at(
        self, now_sec, rx, ry, tx, ty, tyaw, dist
    ):
        """Return the delayed/event-dropped signal available to control."""
        if not self.enable_lookback:
            return 0

        # Preserve the original behavior exactly in the ideal-signal case,
        # including the optional target-yaw geometric indicator.
        if (
            self.lookback_signal_delay_s <= 1e-9
            and self.lookback_event_miss_rate <= 1e-12
        ):
            return self.lookback_indicator_at(
                now_sec, rx, ry, tx, ty, tyaw, dist
            )

        perceived = 0
        if self.lookback_period > 1e-6:
            delayed_time = now_sec - self.lookback_signal_delay_s
            relative_time = delayed_time - self.lookback_phase
            event_index = math.floor(relative_time / self.lookback_period)
            phase_time = relative_time % self.lookback_period
            active = 0.0 <= phase_time <= self.lookback_duration
            if active and not self.periodic_event_is_missed(event_index):
                perceived = 1

        # Current robustness experiments use the periodic supplied signal.
        # Retain the instantaneous yaw-based hook if separately enabled.
        if self.use_target_yaw_lookback:
            perceived = max(
                perceived,
                self.target_sensing_indicator(rx, ry, tx, ty, tyaw, dist),
            )
        return int(perceived)

    def high_weight_indicator_at(self, now_sec, rx, ry, tx, ty, tyaw, dist):
        """Return when the high fixation weight is active.

        A zero offset reproduces event-conditioned weighting exactly. A
        nonzero offset shifts only the periodic high-weight window; the true
        look-back indicator used by detection cost and evaluation is unchanged.
        """
        if abs(self.fixation_weight_phase_offset) <= 1e-9:
            return self.perceived_lookback_indicator_at(
                now_sec, rx, ry, tx, ty, tyaw, dist
            )
        if not self.enable_lookback or self.lookback_period <= 1e-6:
            return 0
        phase_time = (
            now_sec - self.lookback_phase - self.fixation_weight_phase_offset
        ) % self.lookback_period
        return 1 if 0.0 <= phase_time <= self.lookback_duration else 0

    def visibility_info(self, xi, pred):
        rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred

        err = self.wrap(xi - target_rel)
        angle_in_full_fov = abs(err) <= self.half_fov
        range_ok = (self.r_min <= dist <= self.r_max)
        los_clear = self.line_of_sight_clear(rx, ry, tx, ty)

        visible = bool(angle_in_full_fov and range_ok and los_clear)
        violation = 0 if visible else 1

        return visible, violation, los_clear, err

    # ==============================================================
    # Cost terms
    # ==============================================================
    def fov_penalty_G(self, phi):
        """
        Zero inside safety FOV; quadratic outside.
        Physical visibility violation is evaluated separately.
        """
        phi = abs(self.wrap(phi))
        if phi <= self.safe_half_fov:
            return 0.0
        return phi * phi - self.safe_half_fov * self.safe_half_fov

    def obs_cost(self, xi, pred):
        rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred

        err = self.wrap(xi - target_rel)
        cost = self.fov_penalty_G(err)

        if dist < self.r_min:
            cost += (self.r_min - dist) ** 2 + 0.5
        elif dist > self.r_max:
            cost += (dist - self.r_max) ** 2 + 0.5

        if not self.line_of_sight_clear(rx, ry, tx, ty):
            cost += self.los_penalty

        return cost

    def map_gain(self, xi, pred):
        if self.grid is None:
            return 0.0

        rx, ry, ryaw, _, _, _, _, _ = pred
        cam_yaw = ryaw + xi

        unknown_count = 0
        occupied_count = 0
        frontier_count = 0
        total_count = 0

        angle_samples = np.linspace(-self.half_fov, self.half_fov, max(3, self.map_angle_samples))
        range_samples = np.linspace(self.r_min, self.r_max, max(3, self.map_range_samples))

        for a in angle_samples:
            theta = cam_yaw + a
            c = math.cos(theta)
            s = math.sin(theta)

            for r in range_samples:
                wx = rx + r * c
                wy = ry + r * s

                cell = self.world_to_map(wx, wy)
                if cell is None:
                    continue

                mx, my = cell
                val = self.map_value(mx, my)
                total_count += 1

                if val == self.unknown_value:
                    unknown_count += 1
                    if self.is_frontier_cell(mx, my):
                        frontier_count += 1
                elif val >= self.occupied_th:
                    occupied_count += 1

        if total_count == 0:
            return 0.0

        unknown_ratio = float(unknown_count) / float(total_count)
        occupied_ratio = float(occupied_count) / float(total_count)
        frontier_ratio = float(frontier_count) / float(total_count)

        return 1.5 * frontier_ratio + 0.8 * unknown_ratio + 0.4 * occupied_ratio

    def keypoint_gain(self, xi, pred, now_sec):
        if not self.keypoints:
            return 0.0

        rx, ry, ryaw, _, _, _, _, _ = pred
        cam_yaw = ryaw + xi

        gain = 0.0
        for wx, wy in self.keypoints:
            dx = wx - rx
            dy = wy - ry
            dist = math.sqrt(dx * dx + dy * dy)

            if dist < self.r_min or dist > self.r_max:
                continue

            rel = self.wrap(math.atan2(dy, dx) - cam_yaw)
            if abs(rel) <= self.half_fov:
                kid = self.key_id(wx, wy)
                last_seen = self.keypoint_memory.get(kid, None)

                if last_seen is None:
                    age_weight = 1.0
                else:
                    age = max(0.0, now_sec - last_seen)
                    age_weight = 1.0 - math.exp(-self.keypoint_age_scale * age)

                dist_weight = 1.0 / max(dist, 0.3)
                gain += age_weight * dist_weight

        return gain / float(max(1, len(self.keypoints)))

    def update_keypoint_memory_after_command(self, xi):
        if not self.keypoints:
            return

        pred = self.predict_state(0.0)
        if pred is None:
            return

        rx, ry, ryaw, _, _, _, _, _ = pred
        cam_yaw = ryaw + xi
        now = rospy.Time.now().to_sec()

        for wx, wy in self.keypoints:
            dx = wx - rx
            dy = wy - ry
            dist = math.sqrt(dx * dx + dy * dy)

            if dist < self.r_min or dist > self.r_max:
                continue

            rel = self.wrap(math.atan2(dy, dx) - cam_yaw)
            if abs(rel) <= self.half_fov:
                self.keypoint_memory[self.key_id(wx, wy)] = now

    def lock_penalty(self, xi, pred):
        _, _, _, _, _, _, target_rel, dist = pred
        if dist > self.r_max:
            return 0.0

        err = abs(self.wrap(xi - target_rel))
        return math.exp(-(err * err) / (2.0 * self.fixation_sigma * self.fixation_sigma))

    def detection_cost(self, xi, pred, now_sec):
        rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred
        lookback = self.perceived_lookback_indicator_at(
            now_sec, rx, ry, tx, ty, tyaw, dist
        )

        target_sensing = self.target_sensing_indicator(rx, ry, tx, ty, tyaw, dist)
        lock = self.lock_penalty(xi, pred)

        # Pdet + prolonged fixation risk. In current Gazebo setting, this is a
        # geometry/event proxy, not a learned detector.
        return float(target_sensing) + float(lookback) * lock + self.lock_clock_gain * self.fixation_clock * lock

    def uncertainty_cost(self, xi, pred):
        visible, _, _, _ = self.visibility_info(xi, pred)
        if visible:
            return 0.5 * self.target_uncertainty
        return 2.0 * self.target_uncertainty

    def reid_cost(self, xi, pred):
        """
        Simplified hook for multi-hypothesis reacquisition.
        If the target was lost, encourage looking toward the last-seen direction.
        With Gazebo ground truth this is usually zero, but the term is present
        and timed.
        """
        if self.last_seen_target_xy is None:
            return 0.0

        if self.target_uncertainty < 0.5:
            return 0.0

        rx, ry, ryaw, _, _, _, _, _ = pred
        lx, ly = self.last_seen_target_xy
        d_last = self.wrap(math.atan2(ly - ry, lx - rx) - ryaw)
        err = abs(self.wrap(xi - d_last))
        return err * err

    def dynamic_obstacle_cost(self, xi, pred):
        """
        Placeholder-compatible dynamic obstacle term.
        No dynamic-object topic is currently supplied; keep zero so timing
        includes the function call but not fake perception.
        """
        return 0.0

    def sud_cost(self, xi, pred):
        """
        Scene uncertainty/detection proxy hook. Current implementation returns
        zero to avoid double-counting map_gain.
        """
        return 0.0

    def step_cost_terms(self, xi, prev_xi, omega, prev_omega, pred, now_sec):
        c_obs = self.obs_cost(xi, pred)
        g_map = self.map_gain(xi, pred)
        g_key = self.keypoint_gain(xi, pred, now_sec)

        c_smooth = (xi - prev_xi) ** 2
        c_rate = omega * omega
        alpha = (omega - prev_omega) / max(self.horizon_dt, 1e-6)
        c_accel = alpha * alpha

        c_lock = self.lock_penalty(xi, pred)
        c_det = self.detection_cost(xi, pred, now_sec)
        c_unc = self.uncertainty_cost(xi, pred)
        c_reid = self.reid_cost(xi, pred)
        c_dyn = self.dynamic_obstacle_cost(xi, pred)
        c_sud = self.sud_cost(xi, pred)

        rx, ry, ryaw, tx, ty, tyaw, target_rel, dist = pred
        lookback = self.perceived_lookback_indicator_at(
            now_sec, rx, ry, tx, ty, tyaw, dist
        )
        high_weight = self.high_weight_indicator_at(
            now_sec, rx, ry, tx, ty, tyaw, dist
        )
        lock_weight = self.lambda_lock_lookback if high_weight else self.lambda_lock

        c_guard = 0.0
        if c_obs > self.obs_hard_th:
            c_guard = self.obs_hard_penalty * (c_obs - self.obs_hard_th)

        total = (
            self.lambda_obs * c_obs
            - self.lambda_map * g_map
            - self.lambda_key * self.keypoint_gain_scale * g_key
            + self.lambda_smooth * c_smooth
            + self.lambda_rate * c_rate
            + self.lambda_accel * c_accel
            + lock_weight * c_lock
            + self.lambda_det * c_det
            + self.lambda_unc * c_unc
            + self.lambda_reid * c_reid
            + self.lambda_dyn * c_dyn
            + self.lambda_sud * c_sud
            + c_guard
        )

        return {
            "total": total,
            "obs": c_obs,
            "map_gain": g_map,
            "keypoint_gain": g_key,
            "smooth": c_smooth,
            "rate_cost": c_rate,
            "accel_cost": c_accel,
            "lock": c_lock,
            "det": c_det,
            "unc": c_unc,
            "reid": c_reid,
            "dyn": c_dyn,
            "sud": c_sud,
            "guard": c_guard,
            "lookback": lookback,
            "high_weight": high_weight
        }

    # ==============================================================
    # MPC solver
    # ==============================================================
    def choose_best_sequence(self):
        """
        Beam-search over xi_0 ... xi_N-1.
        Hard constraints:
          pan_min <= xi <= pan_max
          |omega| <= omega_max
          |alpha| <= alpha_max
        """
        now_base = rospy.Time.now().to_sec()

        # Beam entries:
        # (cost, sequence, prev_xi, prev_omega, last_terms)
        beam = [(0.0, [], self.current_pan, self.current_omega, None)]

        sequences_evaluated = 0
        feasible_expansions = 0

        for h in range(self.horizon_steps):
            tau = (h + 1) * self.horizon_dt
            pred = self.predict_state(tau)
            if pred is None:
                break

            now_pred = now_base + tau
            new_beam = []

            for partial_cost, seq, prev_xi, prev_omega, _ in beam:
                for xi in self.candidate_angles:
                    xi = float(xi)
                    sequences_evaluated += 1

                    if xi < self.pan_min or xi > self.pan_max:
                        continue

                    omega = (xi - prev_xi) / max(self.horizon_dt, 1e-6)
                    alpha = (omega - prev_omega) / max(self.horizon_dt, 1e-6)

                    if abs(omega) > self.omega_max + 1e-9:
                        continue
                    if abs(alpha) > self.alpha_max + 1e-9:
                        continue

                    feasible_expansions += 1

                    terms = self.step_cost_terms(
                        xi=xi,
                        prev_xi=prev_xi,
                        omega=omega,
                        prev_omega=prev_omega,
                        pred=pred,
                        now_sec=now_pred
                    )

                    total_cost = partial_cost + terms["total"]
                    new_beam.append((total_cost, seq + [xi], xi, omega, terms))

            if not new_beam:
                break

            new_beam.sort(key=lambda item: item[0])
            beam = new_beam[:max(1, self.beam_width)]

        if not beam or not beam[0][1]:
            # Fallback: stay as close as possible to current angle.
            fallback_xi = self.clamp(self.current_pan, self.pan_min, self.pan_max)
            pred0 = self.predict_state(0.0)
            if pred0 is not None:
                terms = self.step_cost_terms(
                    fallback_xi,
                    self.current_pan,
                    self.current_omega,
                    self.current_omega,
                    pred0,
                    rospy.Time.now().to_sec()
                )
                return fallback_xi, [fallback_xi], terms["total"], terms, sequences_evaluated, feasible_expansions

            return 0.0, [0.0], 0.0, None, sequences_evaluated, feasible_expansions

        best_cost, best_seq, _, _, _ = beam[0]

        # Recompute first-step terms against current state for logging.
        pred0 = self.predict_state(0.0)
        xi0 = best_seq[0]
        omega0 = (xi0 - self.current_pan) / max(self.horizon_dt, 1e-6)
        if pred0 is not None:
            first_terms = self.step_cost_terms(
                xi0,
                self.current_pan,
                omega0,
                self.current_omega,
                pred0,
                rospy.Time.now().to_sec()
            )
        else:
            first_terms = None

        return xi0, best_seq, best_cost, first_terms, sequences_evaluated, feasible_expansions

    def apply_rate_acc_limits(self, desired_xi, dt):
        """
        Runtime safety layer. The MPC already applies hard constraints, but
        this prevents controller command spikes if parameters are inconsistent.
        """
        desired_xi = self.clamp(desired_xi, self.pan_min, self.pan_max)

        desired_omega = (desired_xi - self.current_pan) / max(dt, 1e-6)
        desired_omega = self.clamp(desired_omega, -self.omega_max, self.omega_max)

        desired_alpha = (desired_omega - self.current_omega) / max(dt, 1e-6)
        desired_alpha = self.clamp(desired_alpha, -self.alpha_max, self.alpha_max)

        cmd_omega = self.current_omega + desired_alpha * dt
        cmd_omega = self.clamp(cmd_omega, -self.omega_max, self.omega_max)

        cmd_xi = self.current_pan + cmd_omega * dt
        cmd_xi = self.clamp(cmd_xi, self.pan_min, self.pan_max)

        cmd_alpha = (cmd_omega - self.current_omega) / max(dt, 1e-6)

        return cmd_xi, cmd_omega, cmd_alpha

    # ==============================================================
    # Logging / state memory
    # ==============================================================
    def update_target_memory(self, visible, dt):
        s = self.get_current_state()
        if s is None:
            return

        _, _, _, tx, ty, _ = s

        if visible:
            self.last_seen_target_xy = (tx, ty)
            self.target_uncertainty = max(
                0.0,
                self.target_uncertainty - self.target_unc_decay * dt
            )
        else:
            self.target_uncertainty = min(
                self.target_unc_max,
                self.target_uncertainty + self.target_unc_growth * dt
            )

    def update_fixation_clock(self, fixation, dt):
        if fixation:
            self.fixation_clock += dt
        else:
            self.fixation_clock = 0.0

    def write_csv_row(
        self,
        desired_xi,
        cmd_xi,
        cmd_omega,
        cmd_alpha,
        best_cost,
        terms,
        solve_ms,
        sequences_evaluated,
        feasible_expansions,
        dt
    ):
        pred0 = self.predict_state(0.0)
        if pred0 is None:
            return

        rx, ry, ryaw, tx, ty, tyaw, target_rel, target_dist = pred0
        visible, visibility_violation, los_clear, err = self.visibility_info(cmd_xi, pred0)
        fixation_indicator = 1 if abs(self.wrap(cmd_xi - target_rel)) <= self.fixation_th else 0
        lookback_indicator = self.lookback_indicator_at(
            rospy.Time.now().to_sec(),
            rx, ry, tx, ty, tyaw, target_dist
        )
        perceived_lookback_indicator = self.perceived_lookback_indicator_at(
            rospy.Time.now().to_sec(),
            rx, ry, tx, ty, tyaw, target_dist
        )
        high_weight_indicator = self.high_weight_indicator_at(
            rospy.Time.now().to_sec(),
            rx, ry, tx, ty, tyaw, target_dist
        )

        deadline_ms = 1000.0 / max(self.rate_hz, 1e-6)
        deadline_miss = 1 if solve_ms > deadline_ms else 0

        if terms is None:
            terms = {
                "obs": 0.0,
                "map_gain": 0.0,
                "keypoint_gain": 0.0,
                "smooth": 0.0,
                "rate_cost": 0.0,
                "accel_cost": 0.0,
                "lock": 0.0,
                "det": 0.0,
                "unc": 0.0,
                "reid": 0.0,
                "dyn": 0.0,
                "sud": 0.0,
                "guard": 0.0
            }

        self.csv_writer.writerow([
            rospy.Time.now().to_sec(),
            datetime.now().isoformat(),
            target_rel,
            target_dist,
            desired_xi,
            cmd_xi,
            cmd_omega,
            cmd_alpha,
            best_cost,
            terms["obs"],
            terms["map_gain"],
            terms["keypoint_gain"],
            terms["smooth"],
            terms["rate_cost"],
            terms["accel_cost"],
            terms["lock"],
            terms["det"],
            terms["unc"],
            terms["reid"],
            terms["dyn"],
            terms["sud"],
            terms["guard"],
            int(visible),
            visibility_violation,
            fixation_indicator,
            lookback_indicator,
            perceived_lookback_indicator,
            high_weight_indicator,
            int(los_clear),
            len(self.keypoints),
            self.target_uncertainty,
            solve_ms,
            deadline_miss,
            sequences_evaluated,
            feasible_expansions,
            self.horizon_steps,
            self.horizon_dt,
            self.candidate_count,
            self.beam_width,
            rx,
            ry,
            ryaw,
            tx,
            ty,
            tyaw,
            self.lambda_obs,
            self.lambda_map,
            self.lambda_key,
            self.lambda_smooth,
            self.lambda_rate,
            self.lambda_accel,
            self.lambda_lock,
            self.lambda_lock_lookback,
            self.fixation_weight_phase_offset,
            self.lookback_signal_delay_s,
            self.lookback_event_miss_rate,
            self.lookback_event_seed,
            self.lambda_det,
            self.lambda_unc
        ])

    # ==============================================================
    # Main loop
    # ==============================================================
    def run(self):
        rospy.on_shutdown(self.shutdown)

        rate = rospy.Rate(self.rate_hz)
        dt = 1.0 / max(self.rate_hz, 1e-6)

        while not rospy.is_shutdown():
            if self.main_pose is None or self.target_pose is None:
                rospy.logwarn_throttle(2.0, "Waiting for model states...")
                rate.sleep()
                continue

            if self.grid is None:
                rospy.logwarn_throttle(2.0, "Waiting for grid map...")
                rate.sleep()
                continue

            t0 = time.perf_counter()
            desired_xi, best_seq, best_cost, terms, sequences_evaluated, feasible_expansions = self.choose_best_sequence()
            solve_ms = (time.perf_counter() - t0) * 1000.0

            prev_pan = self.current_pan
            prev_omega = self.current_omega

            cmd_xi, cmd_omega, cmd_alpha = self.apply_rate_acc_limits(desired_xi, dt)

            self.current_pan = cmd_xi
            self.current_omega = cmd_omega
            self.pan_pub.publish(Float64(cmd_xi))

            pred0 = self.predict_state(0.0)
            if pred0 is not None:
                visible, _, _, _ = self.visibility_info(cmd_xi, pred0)
                _, _, _, _, _, _, target_rel, target_dist = pred0
                fixation = abs(self.wrap(cmd_xi - target_rel)) <= self.fixation_th
                self.update_target_memory(visible, dt)
                self.update_fixation_clock(fixation, dt)
            else:
                target_rel, target_dist = 0.0, 999.0

            self.update_keypoint_memory_after_command(cmd_xi)

            self.write_csv_row(
                desired_xi=desired_xi,
                cmd_xi=cmd_xi,
                cmd_omega=cmd_omega,
                cmd_alpha=cmd_alpha,
                best_cost=best_cost,
                terms=terms,
                solve_ms=solve_ms,
                sequences_evaluated=sequences_evaluated,
                feasible_expansions=feasible_expansions,
                dt=dt
            )

            rospy.loginfo_throttle(
                1.0,
                "full_mpc | rel=%.2f dist=%.2f | desired=%.2f cmd=%.2f omega=%.2f alpha=%.2f | cost=%.3f obs=%.3f map=%.3f key=%.4f lock=%.3f lb=%d | solve=%.2fms eval=%d feas=%d log=%s",
                target_rel,
                target_dist,
                desired_xi,
                cmd_xi,
                cmd_omega,
                cmd_alpha,
                best_cost,
                terms["obs"] if terms else 0.0,
                terms["map_gain"] if terms else 0.0,
                terms["keypoint_gain"] if terms else 0.0,
                terms["lock"] if terms else 0.0,
                terms["lookback"] if terms and "lookback" in terms else 0,
                solve_ms,
                sequences_evaluated,
                feasible_expansions,
                self.log_path
            )

            rate.sleep()


if __name__ == "__main__":
    node = ActiveCameraFullMPCLogger()
    node.run()
