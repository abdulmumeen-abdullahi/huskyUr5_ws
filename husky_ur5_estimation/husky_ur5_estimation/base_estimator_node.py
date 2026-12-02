"""ROS 2 node wrapper for the latency-compensated Unicycle Extended Kalman Filter.

Bridges ROS 2 odometry and delayed absolute position topics to `UnicycleEKF`,
publishing planar state estimates [x, y, yaw] and filter consistency diagnostics.

Subscriptions:
    - `odom_topic` (nav_msgs/msg/Odometry): High-rate velocity inputs (v, w).
      Lazily initializes the EKF on the first received message and propagates
      the state forward on subsequent steps.
    - `fix_topic` (geometry_msgs/msg/PoseWithCovarianceStamped): Asynchronous,
      delayed 2D position measurements z = [x, y] with 2x2 covariance R
      extracted from the upper-left block of the message covariance matrix.

Publications:
    - `/base_estimator/pose` (geometry_msgs/msg/PoseWithCovarianceStamped):
      Posterior planar pose estimate in `world_frame`, mapping the 3x3 EKF
      covariance onto the (x, y, yaw) entries (indices 0, 1, 5) of the 6x6
      ROS covariance array.
    - `/base_estimator/diagnostics` (std_msgs/msg/Float64MultiArray): Per-fix
      telemetry vector formatted as `[t_now, nis, trace(P_xy), delay_s,
      n_fixes, n_too_old]`.

Parameters:
    - `odom_topic` (str, default: '/base/odom_noisy'): Input odometry topic.
    - `fix_topic` (str, default: '/base/fix_delayed'): Input delayed fix topic.
    - `world_frame` (str, default: 'world'): Output pose header frame ID.
    - `initial_pose` (list[float], default: [0.0, 0.0, 0.0]): Initial [x, y, yaw].
    - `p0_std` (list[float], default: [0.05, 0.05, 0.05]): Initial state std devs.
    - `sigma_v` (float, default: 0.05): Linear velocity process noise std dev (m/s).
    - `sigma_w` (float, default: 0.05): Angular velocity process noise std dev (rad/s).
    - `buffer_s` (float, default: 10.0): History window for delayed fix replay (s).
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from husky_ur5_estimation.base_ekf import UnicycleEKF


def to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class BaseEstimator(Node):
    def __init__(self):
        super().__init__('base_estimator')
        self.declare_parameter('odom_topic', '/base/odom_noisy')
        self.declare_parameter('fix_topic', '/base/fix_delayed')
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('initial_pose', [0.0, 0.0, 0.0])
        self.declare_parameter('p0_std', [0.05, 0.05, 0.05])
        self.declare_parameter('sigma_v', 0.05)
        self.declare_parameter('sigma_w', 0.05)
        self.declare_parameter('buffer_s', 10.0)
        self.ekf, self.n_fix, self.n_old = None, 0, 0
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/base_estimator/pose', 10)
        self.diag_pub = self.create_publisher(
            Float64MultiArray, '/base_estimator/diagnostics', 10)
        self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.odom_cb, 50)
        self.create_subscription(
            PoseWithCovarianceStamped, self.get_parameter('fix_topic').value,
            self.fix_cb, 50)

    def odom_cb(self, msg):
        t = to_sec(msg.header.stamp)
        if self.ekf is None:
            x0 = np.array(self.get_parameter('initial_pose').value, float)
            P0 = np.diag(np.square(self.get_parameter('p0_std').value))
            self.ekf = UnicycleEKF(
                x0, P0, t, self.get_parameter('sigma_v').value,
                self.get_parameter('sigma_w').value,
                self.get_parameter('buffer_s').value)
            return
        if self.ekf.propagate(t, msg.twist.twist.linear.x, msg.twist.twist.angular.z):
            self.publish_pose()

    def fix_cb(self, msg):
        if self.ekf is None:
            return
        c = msg.pose.covariance
        R = np.array([[c[0], c[1]], [c[6], c[7]]])
        z = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        t_m = to_sec(msg.header.stamp)
        res = self.ekf.add_fix(t_m, z, R)
        if res is None:
            self.n_old += 1
            return
        self.n_fix += 1
        _, _, P = self.ekf.estimate()
        delay = to_sec(self.get_clock().now().to_msg()) - t_m
        out = Float64MultiArray()
        # [t_now, nis, trace(P_xy), delay_s, n_fixes, n_too_old]
        out.data = [to_sec(self.get_clock().now().to_msg()), res['nis'],
                    float(np.trace(P[:2, :2])), delay,
                    float(self.n_fix), float(self.n_old)]
        self.diag_pub.publish(out)
        self.publish_pose()

    def publish_pose(self):
        t, x, P = self.ekf.estimate()
        msg = PoseWithCovarianceStamped()
        sec = int(math.floor(t))
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = int((t - sec) * 1e9)
        msg.header.frame_id = self.get_parameter('world_frame').value
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(x[0]), float(x[1])
        msg.pose.pose.orientation.z = math.sin(0.5 * x[2])
        msg.pose.pose.orientation.w = math.cos(0.5 * x[2])
        idx = [0, 1, 5]                              # x, y, yaw in the 6x6 layout
        for a in range(3):
            for b in range(3):
                msg.pose.covariance[idx[a] * 6 + idx[b]] = float(P[a, b])
        self.pose_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = BaseEstimator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()