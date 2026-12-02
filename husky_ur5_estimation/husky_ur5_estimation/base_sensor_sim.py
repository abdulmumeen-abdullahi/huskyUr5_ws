"""Simulate noisy wheel odometry and delayed, degraded absolute position fixes.

Bridges clean simulator topics into realistic, imperfect sensor streams so the state estimator can be evaluated against unmodeled drift, 
measurement latency, out-of-order arrivals, and unannounced sensor degradation.

Core simulation components:
    1. Corrupted odometry (/base/odom_noisy): Applies additive white noise (odom_sigma_v, odom_sigma_w), multiplicative scale errors (odom_scale_v, 
        odom_scale_w), and a constant turn-rate bias (odom_bias_w) to incoming wheel odometry. Because the EKF only models white noise, the scale error 
        and yaw bias act as deliberate model mismatch that causes dead reckoning to drift without external fixes.

    2. Degraded absolute position fixes (/base/fix_delayed): Samples 2D ground-truth poses at fix_rate with random packet drops (drop_prob), nominal 
        Gaussian noise (fix_sigma), spatially amplified noise inside an axis-aligned bounding box (degraded_zone multiplied by zone_sigma_gain; disabled 
        when all zeros), and sporadic large errors (outlier_prob, outlier_scale). The published message covariance stays fixed at the nominal 
        fix_sigma ** 2 regardless of zone or outlier state; this intentional mismatch causes Normalized Innovation Squared (NIS) to spike during degradation 
        so downstream NIS gating is properly exercised.

    3. Latency and out-of-order release queue: Fixes retain their true measurement timestamp in header.stamp but are held in a min-heap priority queue 
        and published later according to the
        selected latency profile:
           - none: Released immediately with zero added latency.
           - constant: Delayed by a fixed offset (delay_mean).
           - jitter: Delayed by clamped Gaussian noise around delay_mean (std delay_std), allowing fixes to arrive out of order.
           - burst: Withholds fixes during the final burst_duration seconds of each burst_period and flushes them together at the next period.

    4. Ground-truth relay (/base/truth_pose): Extracts the transform matching truth_frame_id from truth_topic and republishes it as a PoseStamped 
        in world_frame for evaluation.
"""
import heapq
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_msgs.msg import TFMessage


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class BaseSensorSim(Node):
    def __init__(self):
        super().__init__('base_sensor_sim')
        defaults = {
            'odom_in': '/diff_drive_controller/odom',
            'truth_topic': '/truth/pose_info',
            'truth_frame_id': 'husky_ur5',
            'world_frame': 'world',
            'seed': 1,
            'odom_sigma_v': 0.02, 'odom_sigma_w': 0.02,
            'odom_scale_v': 0.03, 'odom_scale_w': 0.03, 'odom_bias_w': 0.005,
            'fix_rate': 5.0, 'fix_sigma': 0.10, 'drop_prob': 0.0,
            'profile': 'constant',          # none | constant | jitter | burst
            'delay_mean': 0.3, 'delay_std': 0.1,
            'burst_period': 20.0, 'burst_duration': 3.0,

            'degraded_zone': [0.0, 0.0, 0.0, 0.0],   # [xmin, xmax, ymin, ymax]; zeros disable
            'zone_sigma_gain': 4.0,                  # noise multiplier inside the zone
            'outlier_prob': 0.0,                     # chance a fix gets a large error
            'outlier_scale': 1.0,                    # std of the extra error in metres
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {n: self.get_parameter(n).value for n in defaults}
        self.rng = np.random.default_rng(int(self.p['seed']))
        self.truth = None
        self.queue, self.count = [], 0

        self.create_subscription(Odometry, self.p['odom_in'], self.odom_cb, 10)
        self.create_subscription(TFMessage, self.p['truth_topic'], self.truth_cb, 10)
        self.odom_pub = self.create_publisher(Odometry, '/base/odom_noisy', 10)
        self.fix_pub = self.create_publisher(PoseWithCovarianceStamped,
                                             '/base/fix_delayed', 10)
        self.truth_pub = self.create_publisher(PoseStamped, '/base/truth_pose', 10)
        self.create_timer(1.0 / self.p['fix_rate'], self.sample_fix)
        self.create_timer(0.01, self.flush)

    def odom_cb(self, msg):
        p, rng = self.p, self.rng
        out = Odometry()
        out.header, out.child_frame_id = msg.header, msg.child_frame_id
        v, w = msg.twist.twist.linear.x, msg.twist.twist.angular.z
        out.twist.twist.linear.x = ((1.0 + p['odom_scale_v']) * v
                                    + rng.normal(0.0, p['odom_sigma_v']))
        out.twist.twist.angular.z = ((1.0 + p['odom_scale_w']) * w + p['odom_bias_w']
                                     + rng.normal(0.0, p['odom_sigma_w']))
        self.odom_pub.publish(out)

    def truth_cb(self, msg):
        for tf in msg.transforms:
            if tf.child_frame_id == self.p['truth_frame_id']:
                tr, q = tf.transform.translation, tf.transform.rotation
                self.truth = (tr.x, tr.y, yaw_from_quat(q))
                out = PoseStamped()
                out.header.stamp = self.get_clock().now().to_msg()
                out.header.frame_id = self.p['world_frame']
                out.pose.position.x, out.pose.position.y = tr.x, tr.y
                out.pose.orientation = q
                self.truth_pub.publish(out)
                return
            
    def in_zone(self):
        x0, x1, y0, y1 = self.p['degraded_zone']
        if x0 == x1 and y0 == y1:          # all-zero default means "no zone"
            return False
        x, y, _ = self.truth
        return x0 <= x <= x1 and y0 <= y <= y1

    def release_time(self, t):
        p, prof = self.p, self.p['profile']
        if prof == 'none':
            return t
        if prof == 'constant':
            return t + p['delay_mean']
        if prof == 'jitter':
            return t + max(0.0, self.rng.normal(p['delay_mean'], p['delay_std']))
        if prof == 'burst':                     # blackout at the end of each period
            phase = t % p['burst_period']
            if phase >= p['burst_period'] - p['burst_duration']:
                return t - phase + p['burst_period'] + p['delay_mean']
            return t + p['delay_mean']
        return t

    def sample_fix(self):
        if self.truth is None or self.rng.random() < self.p['drop_prob']:
            return
        now = self.get_clock().now()
        sigma = self.p['fix_sigma']
        true_sigma = sigma * (self.p['zone_sigma_gain'] if self.in_zone() else 1.0)
        ex, ey = self.rng.normal(0.0, true_sigma, 2)
        if self.rng.random() < self.p['outlier_prob']:
            ex += self.rng.normal(0.0, self.p['outlier_scale'])
            ey += self.rng.normal(0.0, self.p['outlier_scale'])

        msg = PoseWithCovarianceStamped()
        msg.header.stamp = now.to_msg()             # measurement time, kept on purpose
        msg.header.frame_id = self.p['world_frame']
        msg.pose.pose.position.x = self.truth[0] + ex
        msg.pose.pose.position.y = self.truth[1] + ey
        msg.pose.pose.orientation.w = 1.0
        msg.pose.covariance[0] = msg.pose.covariance[7] = sigma ** 2   # nominal, on purpose
        t = now.nanoseconds * 1e-9
        heapq.heappush(self.queue, (self.release_time(t), self.count, msg))
        self.count += 1

    def flush(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        while self.queue and self.queue[0][0] <= now:
            self.fix_pub.publish(heapq.heappop(self.queue)[2])


def main(args=None):
    rclpy.init(args=args)
    node = BaseSensorSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()