#!/usr/bin/env python3
import math
import rospy

from geometry_msgs.msg import Twist
from gazebo_msgs.msg import ModelStates
from tf.transformations import euler_from_quaternion


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def parse_waypoints(s):
    pts = []
    for item in s.split(";"):
        item = item.strip()
        if not item:
            continue
        x, y = item.split(",")
        pts.append((float(x), float(y)))
    return pts


class TargetRouteCmdVel:
    def __init__(self):
        rospy.init_node("fixed_target_route_cmdvel")

        self.model_name = rospy.get_param("~model_name", "target_bot")
        self.cmd_topic = rospy.get_param("~cmd_vel_topic", "/target_bot/cmd_vel")

        wp_str = rospy.get_param("~waypoints", "-5.40,-3.35;-4.35,-3.35")
        self.waypoints = parse_waypoints(wp_str)

        self.speed = float(rospy.get_param("~speed", 0.12))
        self.pause = float(rospy.get_param("~pause_at_waypoint", 0.4))
        self.goal_tol = float(rospy.get_param("~goal_tolerance", 0.15))

        self.k_yaw = float(rospy.get_param("~k_yaw", 1.8))
        self.max_angular = float(rospy.get_param("~max_angular", 0.9))
        self.rate_hz = float(rospy.get_param("~rate", 20.0))
        self.loop = bool(rospy.get_param("~loop", False))
        self.start_delay = float(rospy.get_param("~start_delay", 0.0))

        self.pose = None

        self.pub = rospy.Publisher(self.cmd_topic, Twist, queue_size=1)
        self.sub = rospy.Subscriber("/gazebo/model_states", ModelStates, self.cb, queue_size=1)

        rospy.loginfo("Target cmd_vel route controller started.")
        rospy.loginfo("model_name=%s cmd_topic=%s", self.model_name, self.cmd_topic)
        rospy.loginfo("waypoints=%d speed=%.3f", len(self.waypoints), self.speed)

    def cb(self, msg):
        if self.model_name not in msg.name:
            return
        i = msg.name.index(self.model_name)
        p = msg.pose[i].position
        q = msg.pose[i].orientation
        yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
        self.pose = (p.x, p.y, yaw)

    def stop(self):
        self.pub.publish(Twist())

    def run(self):
        rate = rospy.Rate(self.rate_hz)

        rospy.loginfo("Waiting for model state of %s ...", self.model_name)
        while not rospy.is_shutdown() and self.pose is None:
            rate.sleep()

        if self.start_delay > 0.0:
            rospy.loginfo("Waiting %.1f s before starting target route.", self.start_delay)
            rospy.sleep(self.start_delay)

        if not self.waypoints:
            rospy.logerr("No waypoints.")
            return

        idx = 0

        while not rospy.is_shutdown():
            if idx >= len(self.waypoints):
                if self.loop:
                    idx = 0
                else:
                    rospy.loginfo("Route finished.")
                    self.stop()
                    return

            x, y, yaw = self.pose
            gx, gy = self.waypoints[idx]

            dx = gx - x
            dy = gy - y
            dist = math.hypot(dx, dy)

            if dist < self.goal_tol:
                rospy.loginfo("Reached waypoint %d/%d: %.2f, %.2f", idx + 1, len(self.waypoints), gx, gy)
                self.stop()
                rospy.sleep(self.pause)
                idx += 1
                continue

            desired_yaw = math.atan2(dy, dx)
            yaw_err = wrap(desired_yaw - yaw)

            cmd = Twist()

            # 如果朝向偏差太大，先原地转，避免机器人横着蹭墙
            if abs(yaw_err) > 0.8:
                cmd.linear.x = 0.0
            else:
                cmd.linear.x = self.speed * max(0.0, math.cos(yaw_err))

            cmd.angular.z = clamp(self.k_yaw * yaw_err, -self.max_angular, self.max_angular)

            self.pub.publish(cmd)
            rate.sleep()


if __name__ == "__main__":
    node = TargetRouteCmdVel()
    try:
        node.run()
    finally:
        node.stop()
