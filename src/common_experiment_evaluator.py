#!/usr/bin/env python3
"""Method-independent evaluator for the teacher-requested experiments.

The node observes Gazebo ground truth, the physical camera-pan joint and the
published occupancy grid.  It never publishes control commands, so the same
evaluator can be used with every camera-yaw method.
"""

import csv
import json
import math
import os
import threading
from datetime import datetime

import rospy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import JointState


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quat(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class CommonExperimentEvaluator:
    def __init__(self):
        rospy.init_node("common_experiment_evaluator")

        self.method = rospy.get_param("~method", "unknown_method")
        self.run_id = rospy.get_param("~run_id", datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.main_name = rospy.get_param("~main_name", "turtlebot3_waffle")
        self.target_name = rospy.get_param("~target_name", "target_bot")
        self.pan_joint_name = rospy.get_param("~pan_joint_name", "camera_pan_joint")
        self.map_topic = rospy.get_param("~map_topic", "/grid_map")
        self.rate_hz = float(rospy.get_param("~rate", 10.0))

        self.fov_deg = float(rospy.get_param("~fov_deg", 60.0))
        self.fixation_deg = float(rospy.get_param("~fixation_deg", 8.0))
        self.lookback_period = float(rospy.get_param("~lookback_period", 8.0))
        self.lookback_duration = float(rospy.get_param("~lookback_duration", 1.5))
        self.lookback_phase = float(rospy.get_param("~lookback_phase", 0.0))

        default_log_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "results_teacher_revision",
            "runs",
        )
        self.log_dir = os.path.abspath(rospy.get_param("~log_dir", default_log_dir))
        os.makedirs(self.log_dir, exist_ok=True)
        safe_method = self.method.replace(" ", "_").replace("/", "-")
        stem = "{}_{}".format(safe_method, self.run_id)
        self.csv_path = os.path.join(self.log_dir, stem + "_common.csv")
        self.summary_path = os.path.join(self.log_dir, stem + "_summary.json")

        self.main_pose = None
        self.target_pose = None
        self.pan_angle = None
        self.previous_pan = None
        self.previous_omega = 0.0
        self.previous_sample_time = None
        self.start_time = None

        self.map_lock = threading.Lock()
        self.map_received = False
        self.map_resolution = None
        self.current_known_cells = 0
        self.current_free_cells = 0
        self.current_occupied_cells = 0
        self.unique_known_cells = set()
        self.initial_unique_known_cells = None
        self.new_known_cells_last_update = 0

        self.total_samples = 0
        self.fov_violation_samples = 0
        self.fixation_samples = 0
        self.lookback_samples = 0
        self.lookback_fixation_samples = 0

        self.csv_file = open(self.csv_path, "w", newline="", buffering=1)
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow([
            "ros_time", "elapsed_time", "wall_time", "method", "run_id",
            "target_rel", "target_dist", "camera_pan", "angular_error",
            "angular_margin_rad", "fov_violation", "fixation_indicator",
            "lookback_indicator", "lookback_fixation_indicator",
            "camera_omega", "camera_alpha",
            "main_x", "main_y", "main_yaw",
            "target_x", "target_y", "target_yaw",
            "map_received", "map_resolution",
            "current_known_cells", "current_free_cells", "current_occupied_cells",
            "new_known_cells_last_update", "new_known_cells_total",
            "new_known_area_total_m2",
        ])

        rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_cb, queue_size=1)
        rospy.Subscriber("/joint_states", JointState, self.joint_cb, queue_size=1)
        rospy.Subscriber(self.map_topic, OccupancyGrid, self.map_cb, queue_size=1)
        rospy.on_shutdown(self.shutdown)

        rospy.loginfo("Common evaluator started: method=%s run_id=%s", self.method, self.run_id)
        rospy.loginfo("Common evaluator CSV: %s", self.csv_path)
        rospy.loginfo("Waiting for map topic: %s", self.map_topic)

    def model_cb(self, msg):
        try:
            self.main_pose = msg.pose[msg.name.index(self.main_name)]
            self.target_pose = msg.pose[msg.name.index(self.target_name)]
        except ValueError:
            rospy.logwarn_throttle(2.0, "Evaluator cannot find both Gazebo models")

    def joint_cb(self, msg):
        try:
            self.pan_angle = msg.position[msg.name.index(self.pan_joint_name)]
        except ValueError:
            # Other robots may also publish to /joint_states. Ignore messages
            # that do not contain the active-camera joint.
            pass

    def map_cb(self, msg):
        resolution = float(msg.info.resolution)
        if resolution <= 0.0:
            return

        width = int(msg.info.width)
        origin_x = msg.info.origin.position.x
        origin_y = msg.info.origin.position.y
        origin_yaw = yaw_from_quat(msg.info.origin.orientation)
        cos_yaw = math.cos(origin_yaw)
        sin_yaw = math.sin(origin_yaw)

        current_keys = set()
        free_count = 0
        occupied_count = 0
        for index, value in enumerate(msg.data):
            if value < 0:
                continue
            if value >= 50:
                occupied_count += 1
            else:
                free_count += 1

            mx = index % width
            my = index // width
            local_x = (mx + 0.5) * resolution
            local_y = (my + 0.5) * resolution
            world_x = origin_x + cos_yaw * local_x - sin_yaw * local_y
            world_y = origin_y + sin_yaw * local_x + cos_yaw * local_y
            current_keys.add((round(world_x / resolution), round(world_y / resolution)))

        with self.map_lock:
            before = len(self.unique_known_cells)
            self.unique_known_cells.update(current_keys)
            after = len(self.unique_known_cells)
            self.new_known_cells_last_update = max(0, after - before)
            if self.initial_unique_known_cells is None:
                self.initial_unique_known_cells = after
            self.map_received = True
            self.map_resolution = resolution
            self.current_known_cells = len(current_keys)
            self.current_free_cells = free_count
            self.current_occupied_cells = occupied_count

    def is_lookback(self, now_sec):
        if self.lookback_period <= 0.0:
            return 0
        phase = (now_sec - self.lookback_phase) % self.lookback_period
        return int(0.0 <= phase <= self.lookback_duration)

    def sample(self, _event):
        if self.main_pose is None or self.target_pose is None or self.pan_angle is None:
            rospy.logwarn_throttle(2.0, "Evaluator waiting for model states and camera pan joint")
            return

        now = rospy.Time.now().to_sec()
        if self.start_time is None:
            self.start_time = now

        rx = self.main_pose.position.x
        ry = self.main_pose.position.y
        ryaw = yaw_from_quat(self.main_pose.orientation)
        tx = self.target_pose.position.x
        ty = self.target_pose.position.y
        tyaw = yaw_from_quat(self.target_pose.orientation)
        target_rel = wrap(math.atan2(ty - ry, tx - rx) - ryaw)
        target_dist = math.hypot(tx - rx, ty - ry)
        error = abs(wrap(self.pan_angle - target_rel))
        half_fov = math.radians(self.fov_deg / 2.0)
        angular_margin = half_fov - error
        fov_violation = int(error > half_fov)
        fixation = int(error <= math.radians(self.fixation_deg))
        lookback = self.is_lookback(now)
        lookback_fixation = int(lookback and fixation)

        omega = 0.0
        alpha = 0.0
        if self.previous_sample_time is not None and self.previous_pan is not None:
            dt = now - self.previous_sample_time
            if dt > 1e-6:
                omega = wrap(self.pan_angle - self.previous_pan) / dt
                alpha = (omega - self.previous_omega) / dt
        self.previous_sample_time = now
        self.previous_pan = self.pan_angle
        self.previous_omega = omega

        with self.map_lock:
            map_received = int(self.map_received)
            resolution = self.map_resolution
            current_known = self.current_known_cells
            current_free = self.current_free_cells
            current_occupied = self.current_occupied_cells
            new_last = self.new_known_cells_last_update
            initial = self.initial_unique_known_cells
            unique_total = len(self.unique_known_cells)
            new_total = max(0, unique_total - initial) if initial is not None else 0
            new_area = new_total * resolution * resolution if resolution is not None else 0.0
            self.new_known_cells_last_update = 0

        self.writer.writerow([
            now, now - self.start_time, datetime.now().isoformat(), self.method, self.run_id,
            target_rel, target_dist, self.pan_angle, error, angular_margin,
            fov_violation, fixation, lookback, lookback_fixation,
            omega, alpha,
            rx, ry, ryaw, tx, ty, tyaw,
            map_received, resolution if resolution is not None else "",
            current_known, current_free, current_occupied,
            new_last, new_total, new_area,
        ])

        self.total_samples += 1
        self.fov_violation_samples += fov_violation
        self.fixation_samples += fixation
        self.lookback_samples += lookback
        self.lookback_fixation_samples += lookback_fixation

    def shutdown(self):
        try:
            self.csv_file.flush()
            self.csv_file.close()
        except Exception:
            pass

        conditional_lb_fix = (
            self.lookback_fixation_samples / self.lookback_samples
            if self.lookback_samples else None
        )
        with self.map_lock:
            initial = self.initial_unique_known_cells
            final_unique = len(self.unique_known_cells)
            new_cells = max(0, final_unique - initial) if initial is not None else 0
            resolution = self.map_resolution

        summary = {
            "method": self.method,
            "run_id": self.run_id,
            "csv_path": self.csv_path,
            "samples": self.total_samples,
            "fov_violation_ratio": (
                self.fov_violation_samples / self.total_samples if self.total_samples else None
            ),
            "fixation_ratio": (
                self.fixation_samples / self.total_samples if self.total_samples else None
            ),
            "lookback_samples": self.lookback_samples,
            "lookback_fixation_conditional": conditional_lb_fix,
            "initial_unique_known_cells": initial,
            "final_unique_known_cells": final_unique,
            "new_known_cells_total": new_cells,
            "new_known_area_total_m2": (
                new_cells * resolution * resolution if resolution is not None else None
            ),
            "definitions": {
                "lookback_fixation_conditional": "sum(fixation*lookback)/sum(lookback)",
                "map_gain": "cumulative unique occupancy-grid cells changing from unseen-at-first-map to known",
                "fov_violation": "abs(wrap(camera_pan-target_rel)) > fov_deg/2",
            },
            "parameters": {
                "fov_deg": self.fov_deg,
                "fixation_deg": self.fixation_deg,
                "lookback_period": self.lookback_period,
                "lookback_duration": self.lookback_duration,
                "lookback_phase": self.lookback_phase,
                "map_topic": self.map_topic,
            },
        }
        try:
            with open(self.summary_path, "w") as stream:
                json.dump(summary, stream, indent=2, sort_keys=True)
            rospy.loginfo("Common evaluator summary: %s", self.summary_path)
        except Exception as exc:
            rospy.logerr("Failed to save evaluator summary: %s", exc)

    def run(self):
        rospy.Timer(rospy.Duration(1.0 / max(self.rate_hz, 1e-6)), self.sample)
        rospy.spin()


if __name__ == "__main__":
    CommonExperimentEvaluator().run()
