#!/usr/bin/env python3
import rospy
import math

from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist


class GTFollowSimple:
    def __init__(self):
        rospy.init_node("gt_follow_simple")

        self.main_name = rospy.get_param("~main_name", "turtlebot3_waffle")
        self.target_name = rospy.get_param("~target_name", "target_bot")

        self.follow_dist = rospy.get_param("~follow_dist", 0.75)

        self.k_lin = rospy.get_param("~k_lin", 0.35)
        self.k_ang = rospy.get_param("~k_ang", 1.2)

        self.max_linear = rospy.get_param("~max_linear", 0.12)
        self.max_angular = rospy.get_param("~max_angular", 0.8)

        self.deadband_dist = rospy.get_param("~deadband_dist", 0.05)
        self.stop_dist = rospy.get_param("~stop_dist", 0.45)

        self.rate_hz = rospy.get_param("~rate", 10.0)

        self.main_pose = None
        self.target_pose = None

        rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_cb)
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)

        rospy.loginfo("gt_follow_simple started")
        rospy.loginfo("main_name=%s target_name=%s", self.main_name, self.target_name)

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

    def compute_cmd(self):
        cmd = Twist()

        if self.main_pose is None or self.target_pose is None:
            return cmd, None

        mx = self.main_pose.position.x
        my = self.main_pose.position.y
        tx = self.target_pose.position.x
        ty = self.target_pose.position.y

        main_yaw = self.yaw_from_quat(self.main_pose.orientation)

        dx = tx - mx
        dy = ty - my

        dist = math.sqrt(dx * dx + dy * dy)

        target_global_angle = math.atan2(dy, dx)
        target_rel_angle = self.wrap(target_global_angle - main_yaw)

        dist_error = dist - self.follow_dist

        # Too close: stop forward motion
        if dist < self.stop_dist:
            linear = 0.0
        elif abs(dist_error) < self.deadband_dist:
            linear = 0.0
        else:
            # Reduce forward speed when target is far to the side
            heading_factor = max(0.0, math.cos(target_rel_angle))
            linear = self.k_lin * dist_error * heading_factor

        angular = self.k_ang * target_rel_angle

        linear = self.clamp(linear, -0.03, self.max_linear)
        angular = self.clamp(angular, -self.max_angular, self.max_angular)

        cmd.linear.x = linear
        cmd.angular.z = angular

        info = {
            "dist": dist,
            "angle": target_rel_angle,
            "linear": linear,
            "angular": angular
        }

        return cmd, info

    def run(self):
        rate = rospy.Rate(self.rate_hz)

        while not rospy.is_shutdown():
            cmd, info = self.compute_cmd()

            self.cmd_pub.publish(cmd)

            if info is not None:
                rospy.loginfo_throttle(
                    1.0,
                    "gt_follow_simple | dist=%.2f angle=%.2f | cmd=(%.2f, %.2f)",
                    info["dist"],
                    info["angle"],
                    info["linear"],
                    info["angular"]
                )
            else:
                rospy.logwarn_throttle(2.0, "Waiting for model states...")

            rate.sleep()


if __name__ == "__main__":
    node = GTFollowSimple()
    node.run()
