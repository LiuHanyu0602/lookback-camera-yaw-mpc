#!/usr/bin/env python3
import rospy
import math
import numpy as np
import csv
import os
from datetime import datetime

from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Float64


class ActiveCameraMPCLogger:
    def __init__(self):
        rospy.init_node("active_camera_mpc_logger")

        # =============================
        # Names and topics
        # =============================
        self.main_name = rospy.get_param("~main_name", "turtlebot3_waffle")
        self.target_name = rospy.get_param("~target_name", "target_bot")

        self.grid_topic = rospy.get_param("~grid_topic", "/rtabmap/grid_map")
        self.pan_topic = rospy.get_param(
            "~pan_topic",
            "/camera_pan_position_controller/command"
        )

        # =============================
        # Camera parameters
        # =============================
        self.pan_min = rospy.get_param("~pan_min", -1.05)
        self.pan_max = rospy.get_param("~pan_max", 1.05)
        self.omega_max = rospy.get_param("~omega_max", 0.8)

        self.fov_deg = rospy.get_param("~fov_deg", 60.0)
        self.half_fov = math.radians(self.fov_deg / 2.0)

        self.r_min = rospy.get_param("~r_min", 0.25)
        self.r_max = rospy.get_param("~r_max", 3.0)

        # =============================
        # Optimization weights
        # =============================
        self.lambda_obs = rospy.get_param("~lambda_obs", 2.0)
        self.lambda_map = rospy.get_param("~lambda_map", 1.0)
        self.lambda_smooth = rospy.get_param("~lambda_smooth", 0.5)
        self.lambda_lock = rospy.get_param("~lambda_lock", 0.25)

        # OccupancyGrid values
        self.occupied_th = rospy.get_param("~occupied_th", 50)
        self.unknown_value = rospy.get_param("~unknown_value", -1)

        # Runtime
        self.rate_hz = rospy.get_param("~rate", 5.0)
        self.candidate_angles = np.linspace(self.pan_min, self.pan_max, 9)

        # =============================
        # CSV logging parameters
        # =============================
        self.log_dir = rospy.get_param(
            "~log_dir",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
        )
        self.experiment_name = rospy.get_param(
            "~experiment_name",
            "mpc_active_camera"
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
            "cost",
            "obs",
            "map_gain",
            "smooth",
            "lock",
            "main_x",
            "main_y",
            "main_yaw",
            "target_x",
            "target_y",
            "lambda_obs",
            "lambda_map",
            "lambda_smooth",
            "lambda_lock"
        ])

        # =============================
        # Buffers
        # =============================
        self.main_pose = None
        self.target_pose = None
        self.grid = None
        self.current_pan = 0.0

        rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_cb)
        rospy.Subscriber(self.grid_topic, OccupancyGrid, self.grid_cb)

        self.pan_pub = rospy.Publisher(self.pan_topic, Float64, queue_size=1)

        rospy.loginfo("active_camera_mpc_logger started")
        rospy.loginfo("main_name=%s target_name=%s", self.main_name, self.target_name)
        rospy.loginfo("grid_topic=%s", self.grid_topic)
        rospy.loginfo("pan_topic=%s", self.pan_topic)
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

    def grid_cb(self, msg):
        self.grid = msg

    def wrap(self, angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def clamp(self, x, lo, hi):
        return max(lo, min(hi, x))

    def yaw_from_quat(self, q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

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

    def get_target_relative_angle(self):
        robot_state = self.get_robot_state()
        target_state = self.get_target_state()

        if robot_state is None or target_state is None:
            return 0.0, 999.0

        rx, ry, ryaw = robot_state
        tx, ty = target_state

        dx = tx - rx
        dy = ty - ry

        dist = math.sqrt(dx * dx + dy * dy)
        target_global_angle = math.atan2(dy, dx)
        target_rel_angle = self.wrap(target_global_angle - ryaw)

        return target_rel_angle, dist

    def fov_penalty_G(self, phi):
        phi = abs(self.wrap(phi))

        if phi <= self.half_fov:
            return 0.0

        return phi * phi - self.half_fov * self.half_fov

    def f_obs(self, xi):
        target_rel, dist = self.get_target_relative_angle()

        angle_error = self.wrap(xi - target_rel)
        cost = self.fov_penalty_G(angle_error)

        if dist > self.r_max:
            cost += 0.5

        return cost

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

    def map_value(self, mx, my):
        idx = my * self.grid.info.width + mx
        return self.grid.data[idx]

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

            if nval >= 0 and nval < self.occupied_th:
                return True

        return False

    def map_gain(self, xi):
        if self.grid is None or self.main_pose is None:
            return 0.0

        robot_state = self.get_robot_state()

        if robot_state is None:
            return 0.0

        rx, ry, ryaw = robot_state
        cam_yaw = ryaw + xi

        unknown_count = 0
        occupied_count = 0
        frontier_count = 0
        total_count = 0

        angle_samples = np.linspace(-self.half_fov, self.half_fov, 9)
        range_samples = np.linspace(self.r_min, self.r_max, 18)

        for a in angle_samples:
            theta = cam_yaw + a

            for r in range_samples:
                wx = rx + r * math.cos(theta)
                wy = ry + r * math.sin(theta)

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

        unknown_ratio = float(unknown_count) / total_count
        occupied_ratio = float(occupied_count) / total_count
        frontier_ratio = float(frontier_count) / total_count

        gain = (
            1.5 * frontier_ratio
            + 0.8 * unknown_ratio
            + 0.4 * occupied_ratio
        )

        return gain

    def smooth_cost(self, xi):
        return (xi - self.current_pan) ** 2

    def lock_penalty(self, xi):
        target_rel, dist = self.get_target_relative_angle()

        if dist > self.r_max:
            return 0.0

        err = abs(self.wrap(xi - target_rel))
        sigma = math.radians(12.0)

        return math.exp(-(err * err) / (2.0 * sigma * sigma))

    def total_cost(self, xi):
        c_obs = self.f_obs(xi)
        g_map = self.map_gain(xi)
        c_smooth = self.smooth_cost(xi)
        c_lock = self.lock_penalty(xi)

        cost = (
            self.lambda_obs * c_obs
            - self.lambda_map * g_map
            + self.lambda_smooth * c_smooth
            + self.lambda_lock * c_lock
        )

        return cost, c_obs, g_map, c_smooth, c_lock

    def choose_best_xi(self):
        best_xi = 0.0
        best_cost = 1e9
        best_terms = None

        for xi in self.candidate_angles:
            cost, c_obs, g_map, c_smooth, c_lock = self.total_cost(xi)

            if cost < best_cost:
                best_cost = cost
                best_xi = xi
                best_terms = (c_obs, g_map, c_smooth, c_lock)

        return best_xi, best_cost, best_terms

    def rate_limit(self, desired, dt):
        max_step = self.omega_max * dt
        diff = desired - self.current_pan

        if diff > max_step:
            desired = self.current_pan + max_step
        elif diff < -max_step:
            desired = self.current_pan - max_step

        return self.clamp(desired, self.pan_min, self.pan_max)

    def write_csv_row(self, desired_xi, cmd_xi, cost, c_obs, g_map, c_smooth, c_lock):
        robot_state = self.get_robot_state()
        target_state = self.get_target_state()

        if robot_state is None or target_state is None:
            return

        rx, ry, ryaw = robot_state
        tx, ty = target_state

        target_rel, target_dist = self.get_target_relative_angle()

        self.csv_writer.writerow([
            rospy.Time.now().to_sec(),
            datetime.now().isoformat(),
            target_rel,
            target_dist,
            desired_xi,
            cmd_xi,
            cost,
            c_obs,
            g_map,
            c_smooth,
            c_lock,
            rx,
            ry,
            ryaw,
            tx,
            ty,
            self.lambda_obs,
            self.lambda_map,
            self.lambda_smooth,
            self.lambda_lock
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

            if self.grid is None:
                rospy.logwarn_throttle(2.0, "Waiting for grid map...")
                rate.sleep()
                continue

            desired_xi, best_cost, terms = self.choose_best_xi()
            cmd_xi = self.rate_limit(desired_xi, dt)

            self.current_pan = cmd_xi
            self.pan_pub.publish(Float64(cmd_xi))

            c_obs, g_map, c_smooth, c_lock = terms

            self.write_csv_row(
                desired_xi,
                cmd_xi,
                best_cost,
                c_obs,
                g_map,
                c_smooth,
                c_lock
            )

            target_rel, target_dist = self.get_target_relative_angle()

            rospy.loginfo_throttle(
                1.0,
                "active_camera_mpc_logger | target_rel=%.2f dist=%.2f | desired=%.2f cmd=%.2f | cost=%.3f obs=%.3f map_gain=%.3f smooth=%.3f lock=%.3f | log=%s",
                target_rel,
                target_dist,
                desired_xi,
                cmd_xi,
                best_cost,
                c_obs,
                g_map,
                c_smooth,
                c_lock,
                self.log_path
            )

            rate.sleep()


if __name__ == "__main__":
    node = ActiveCameraMPCLogger()
    node.run()
