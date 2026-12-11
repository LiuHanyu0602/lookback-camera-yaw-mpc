#!/usr/bin/env python3
import rospy
import math
import csv
import os
from datetime import datetime

from gazebo_msgs.msg import ModelStates
from std_msgs.msg import Float64


class ActiveCameraTargetOnlyLogger:
    def __init__(self):
        rospy.init_node("active_camera_target_only_logger")

        self.main_name = rospy.get_param("~main_name", "turtlebot3_waffle")
        self.target_name = rospy.get_param("~target_name", "target_bot")

        self.pan_topic = rospy.get_param(
            "~pan_topic",
            "/camera_pan_position_controller/command"
        )

        self.pan_min = rospy.get_param("~pan_min", -1.05)
        self.pan_max = rospy.get_param("~pan_max", 1.05)

        self.omega_max = rospy.get_param("~omega_max", 0.8)
        self.rate_hz = rospy.get_param("~rate", 5.0)

        self.log_dir = rospy.get_param(
            "~log_dir",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
        )
        self.experiment_name = rospy.get_param(
            "~experiment_name",
            "target_only_camera"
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
            "tracking_error",
            "main_x",
            "main_y",
            "main_yaw",
            "target_x",
            "target_y"
        ])

        self.main_pose = None
        self.target_pose = None
        self.current_pan = 0.0

        rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_cb)
        self.pan_pub = rospy.Publisher(self.pan_topic, Float64, queue_size=1)

        rospy.loginfo("active_camera_target_only_logger started")
        rospy.loginfo("main_name=%s target_name=%s", self.main_name, self.target_name)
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

    def yaw_from_quat(self, q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def wrap(self, angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def clamp(self, x, lo, hi):
        return max(lo, min(hi, x))

    def get_robot_state(self):
        if self.main_pose is None:
            return None

        x = self.main_pose.position.x
        y = self.main_pose.position.y
        yaw = self.yaw_from_quat(self.main_pose.orientation)

        return x, y, yaw

    def get_target_state(self):
        if self.target_pose is None:
            return None

        x = self.target_pose.position.x
        y = self.target_pose.position.y

        return x, y

    def compute_target_pan(self):
        robot_state = self.get_robot_state()
        target_state = self.get_target_state()

        if robot_state is None or target_state is None:
            return 0.0, 0.0, 999.0

        rx, ry, ryaw = robot_state
        tx, ty = target_state

        dx = tx - rx
        dy = ty - ry

        dist = math.sqrt(dx * dx + dy * dy)

        target_global_angle = math.atan2(dy, dx)
        target_rel = self.wrap(target_global_angle - ryaw)

        desired_xi = self.clamp(target_rel, self.pan_min, self.pan_max)

        return desired_xi, target_rel, dist

    def rate_limit(self, desired, dt):
        max_step = self.omega_max * dt
        diff = desired - self.current_pan

        if diff > max_step:
            desired = self.current_pan + max_step
        elif diff < -max_step:
            desired = self.current_pan - max_step

        return self.clamp(desired, self.pan_min, self.pan_max)

    def write_csv_row(self, desired_xi, cmd_xi, target_rel, target_dist):
        robot_state = self.get_robot_state()
        target_state = self.get_target_state()

        if robot_state is None or target_state is None:
            return

        rx, ry, ryaw = robot_state
        tx, ty = target_state

        tracking_error = abs(self.wrap(cmd_xi - target_rel))

        self.csv_writer.writerow([
            rospy.Time.now().to_sec(),
            datetime.now().isoformat(),
            target_rel,
            target_dist,
            desired_xi,
            cmd_xi,
            tracking_error,
            rx,
            ry,
            ryaw,
            tx,
            ty
        ])

    def run(self):
        rospy.on_shutdown(self.shutdown)

        rate = rospy.Rate(self.rate_hz)
        dt = 1.0 / self.rate_hz

        while not rospy.is_shutdown():
            if self.main_pose is None or self.target_pose is None:
                rospy.logwarn_throttle(2.0, "Waiting for model states...")
                rate.sleep()
                continue

            desired_xi, target_rel, target_dist = self.compute_target_pan()
            cmd_xi = self.rate_limit(desired_xi, dt)

            self.current_pan = cmd_xi
            self.pan_pub.publish(Float64(cmd_xi))

            self.write_csv_row(
                desired_xi,
                cmd_xi,
                target_rel,
                target_dist
            )

            rospy.loginfo_throttle(
                1.0,
                "target_only_logger | target_rel=%.2f dist=%.2f | desired=%.2f cmd=%.2f | log=%s",
                target_rel,
                target_dist,
                desired_xi,
                cmd_xi,
                self.log_path
            )

            rate.sleep()


if __name__ == "__main__":
    node = ActiveCameraTargetOnlyLogger()
    node.run()
