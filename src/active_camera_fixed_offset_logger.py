#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
active_camera_fixed_offset_logger.py

Fixed-offset camera baseline:
  desired_xi = target_rel + fixed_offset

This baseline is needed to compare against:
  1) target-only
  2) fixed-offset / rule-based
  3) normal MPC
  4) proposed full MPC
"""

import rospy
import math
import csv
import os
from datetime import datetime

from gazebo_msgs.msg import ModelStates
from std_msgs.msg import Float64


class ActiveCameraFixedOffsetLogger:
    def __init__(self):
        rospy.init_node("active_camera_fixed_offset_logger")

        self.main_name = rospy.get_param("~main_name", "turtlebot3_waffle")
        self.target_name = rospy.get_param("~target_name", "target_bot")

        self.pan_topic = rospy.get_param(
            "~pan_topic",
            "/camera_pan_position_controller/command"
        )

        self.pan_min = rospy.get_param("~pan_min", -1.05)
        self.pan_max = rospy.get_param("~pan_max", 1.05)

        self.omega_max = rospy.get_param("~omega_max", 0.8)
        self.alpha_max = rospy.get_param("~alpha_max", 4.0)
        self.rate_hz = rospy.get_param("~rate", 10.0)

        # Positive: keep target on one side of the image.
        self.fixed_offset = rospy.get_param("~fixed_offset", 0.45)

        self.fov_deg = rospy.get_param("~fov_deg", 60.0)
        self.half_fov = math.radians(self.fov_deg / 2.0)
        self.fixation_th_deg = rospy.get_param("~fixation_th_deg", 8.0)
        self.fixation_th = math.radians(self.fixation_th_deg)

        self.log_dir = rospy.get_param(
            "~log_dir",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
        )
        self.experiment_name = rospy.get_param(
            "~experiment_name",
            "fixed_offset_camera"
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
            "offset_abs",
            "visibility_violation",
            "fixation_indicator",
            "main_x",
            "main_y",
            "main_yaw",
            "target_x",
            "target_y",
            "fixed_offset"
        ])

        self.main_pose = None
        self.target_pose = None
        self.current_pan = 0.0
        self.current_omega = 0.0

        rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_cb)
        self.pan_pub = rospy.Publisher(self.pan_topic, Float64, queue_size=1)

        rospy.loginfo("active_camera_fixed_offset_logger started")
        rospy.loginfo("fixed_offset=%.3f", self.fixed_offset)
        rospy.loginfo("CSV log path: %s", self.log_path)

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
        except ValueError:
            rospy.logwarn_throttle(
                2.0,
                "Cannot find %s or %s in /gazebo/model_states",
                self.main_name,
                self.target_name
            )

    @staticmethod
    def yaw_from_quat(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    @staticmethod
    def wrap(angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    @staticmethod
    def clamp(x, lo, hi):
        return max(lo, min(hi, x))

    def get_state(self):
        if self.main_pose is None or self.target_pose is None:
            return None

        rx = self.main_pose.position.x
        ry = self.main_pose.position.y
        ryaw = self.yaw_from_quat(self.main_pose.orientation)

        tx = self.target_pose.position.x
        ty = self.target_pose.position.y

        dx = tx - rx
        dy = ty - ry
        dist = math.sqrt(dx * dx + dy * dy)
        target_rel = self.wrap(math.atan2(dy, dx) - ryaw)

        return rx, ry, ryaw, tx, ty, target_rel, dist

    def apply_rate_acc_limits(self, desired_xi, dt):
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

    def write_csv_row(self, desired_xi, cmd_xi, cmd_omega, cmd_alpha):
        s = self.get_state()
        if s is None:
            return

        rx, ry, ryaw, tx, ty, target_rel, target_dist = s

        offset_abs = abs(self.wrap(cmd_xi - target_rel))
        visibility_violation = 1 if offset_abs > self.half_fov else 0
        fixation_indicator = 1 if offset_abs <= self.fixation_th else 0

        self.csv_writer.writerow([
            rospy.Time.now().to_sec(),
            datetime.now().isoformat(),
            target_rel,
            target_dist,
            desired_xi,
            cmd_xi,
            cmd_omega,
            cmd_alpha,
            offset_abs,
            visibility_violation,
            fixation_indicator,
            rx,
            ry,
            ryaw,
            tx,
            ty,
            self.fixed_offset
        ])

    def run(self):
        rospy.on_shutdown(self.shutdown)

        rate = rospy.Rate(self.rate_hz)
        dt = 1.0 / max(self.rate_hz, 1e-6)

        while not rospy.is_shutdown():
            s = self.get_state()
            if s is None:
                rospy.logwarn_throttle(2.0, "Waiting for model states...")
                rate.sleep()
                continue

            rx, ry, ryaw, tx, ty, target_rel, target_dist = s

            desired_xi = self.clamp(target_rel + self.fixed_offset, self.pan_min, self.pan_max)
            cmd_xi, cmd_omega, cmd_alpha = self.apply_rate_acc_limits(desired_xi, dt)

            self.current_pan = cmd_xi
            self.current_omega = cmd_omega
            self.pan_pub.publish(Float64(cmd_xi))

            self.write_csv_row(desired_xi, cmd_xi, cmd_omega, cmd_alpha)

            rospy.loginfo_throttle(
                1.0,
                "fixed_offset | rel=%.2f dist=%.2f offset=%.2f | desired=%.2f cmd=%.2f omega=%.2f alpha=%.2f | log=%s",
                target_rel,
                target_dist,
                self.fixed_offset,
                desired_xi,
                cmd_xi,
                cmd_omega,
                cmd_alpha,
                self.log_path
            )

            rate.sleep()


if __name__ == "__main__":
    node = ActiveCameraFixedOffsetLogger()
    node.run()
