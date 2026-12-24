import heapq
import math
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Int32


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SyncGateNode(Node):
    def __init__(self):
        super().__init__('sync_gate_node')
        self.declare_parameter('profile', 'none')
        self.declare_parameter('delay_mean', 0.0)
        self.declare_parameter('delay_std', 0.0)
        self.declare_parameter('burst_period', 20.0)
        self.declare_parameter('burst_duration', 3.0)
        self.declare_parameter('seed', 1)
        self.declare_parameter('arm_noise_std', 0.01)
        self.declare_parameter('fix_sigma', 0.10)
        self.declare_parameter('degraded_zone', [0.0, 0.0, 0.0, 0.0])
        self.declare_parameter('zone_sigma_gain', 4.0)
        self.declare_parameter('sync_cooldown_s', 1.0)

        self.profile = str(self.get_parameter('profile').value)
        self.delay_mean = float(self.get_parameter('delay_mean').value)
        self.delay_std = float(self.get_parameter('delay_std').value)
        self.burst_period = float(self.get_parameter('burst_period').value)
        self.burst_duration = float(self.get_parameter('burst_duration').value)
        self.arm_noise_std = float(self.get_parameter('arm_noise_std').value)
        self.fix_sigma = float(self.get_parameter('fix_sigma').value)
        self.degraded_zone = [float(v) for v in self.get_parameter('degraded_zone').value]
        self.zone_sigma_gain = float(self.get_parameter('zone_sigma_gain').value)
        self.sync_cooldown_s = float(self.get_parameter('sync_cooldown_s').value)

        seed = int(self.get_parameter('seed').value)
        self.rng = np.random.default_rng(seed + 1000)

        self.arm_queue = []
        self.seq = 0
        self.latest_truth_base = None
        self.latest_raw_js = None
        self.last_sync_t = -1e9
        self.sync_count = 0

        self.create_subscription(PoseWithCovarianceStamped, '/base/fix_delayed', self._cb_fix_delayed, 50)
        self.create_subscription(PoseStamped, '/base/truth_pose', self._cb_truth_base, 20)
        self.create_subscription(JointState, '/platform/joint_states', self._cb_joint_states, 50)
        self.create_subscription(Bool, '/supervisor/sync_request', self._cb_sync_req, 10)

        self.pub_fix_gated = self.create_publisher(PoseWithCovarianceStamped, '/base/fix_gated', 50)
        self.pub_arm_gated = self.create_publisher(JointState, '/arm/joint_states_gated', 50)
        self.pub_sync_count = self.create_publisher(Int32, '/supervisor/sync_count', 10)

        self.create_timer(0.01, self._flush)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _release_time(self, t: float) -> float:
        if self.profile == 'none':
            return t
        if self.profile == 'constant':
            return t + self.delay_mean
        if self.profile == 'jitter':
            return t + max(0.0, float(self.rng.normal(self.delay_mean, self.delay_std)))
        if self.profile == 'burst':
            phase = t % self.burst_period
            if phase >= self.burst_period - self.burst_duration:
                return t - phase + self.burst_period + self.delay_mean
            return t + self.delay_mean
        return t

    def _in_zone(self, x: float, y: float) -> bool:
        x0, x1, y0, y1 = self.degraded_zone
        if x0 == x1 and y0 == y1:
            return False
        return x0 <= x <= x1 and y0 <= y <= y1

    def _make_noisy_js(self, raw_msg: JointState, stamp_msg) -> JointState:
        out = JointState()
        out.header.stamp = stamp_msg
        out.header.frame_id = raw_msg.header.frame_id
        out.name = list(raw_msg.name)
        noise = self.rng.normal(0.0, self.arm_noise_std, len(raw_msg.position))
        out.position = [float(p + n) for p, n in zip(raw_msg.position, noise)]
        out.velocity = list(raw_msg.velocity)
        out.effort = list(raw_msg.effort)
        return out

    def _cb_fix_delayed(self, msg: PoseWithCovarianceStamped):
        self.pub_fix_gated.publish(msg)

    def _cb_truth_base(self, msg: PoseStamped):
        p = msg.pose.position
        self.latest_truth_base = (float(p.x), float(p.y), yaw_from_quat(msg.pose.orientation))

    def _cb_joint_states(self, msg: JointState):
        self.latest_raw_js = msg
        now_t = self._now_sec()
        noisy_msg = self._make_noisy_js(msg, msg.header.stamp)
        heapq.heappush(self.arm_queue, (self._release_time(now_t), self.seq, noisy_msg))
        self.seq += 1

    def _flush(self):
        now_t = self._now_sec()
        while self.arm_queue and self.arm_queue[0][0] <= now_t:
            _, _, msg = heapq.heappop(self.arm_queue)
            self.pub_arm_gated.publish(msg)

    def _cb_sync_req(self, msg: Bool):
        if not msg.data:
            return
        now_ros = self.get_clock().now()
        now_t = now_ros.nanoseconds * 1e-9
        if (now_t - self.last_sync_t) < self.sync_cooldown_s:
            return
        self.last_sync_t = now_t
        stamp = now_ros.to_msg()

        # Immediate fresh base fix (bypasses network delay/burst blackout)
        if self.latest_truth_base is not None:
            tx, ty, _ = self.latest_truth_base
            true_sig = self.fix_sigma * (self.zone_sigma_gain if self._in_zone(tx, ty) else 1.0)
            ex, ey = self.rng.normal(0.0, true_sig, 2)
            fix_msg = PoseWithCovarianceStamped()
            fix_msg.header.stamp = stamp
            fix_msg.header.frame_id = 'world'
            fix_msg.pose.pose.position.x = float(tx + ex)
            fix_msg.pose.pose.position.y = float(ty + ey)
            fix_msg.pose.pose.orientation.w = 1.0
            fix_msg.pose.covariance[0] = fix_msg.pose.covariance[7] = self.fix_sigma ** 2
            self.pub_fix_gated.publish(fix_msg)

        # Immediate fresh arm joint state
        if self.latest_raw_js is not None:
            self.pub_arm_gated.publish(self._make_noisy_js(self.latest_raw_js, stamp))

        self.sync_count += 1
        c_msg = Int32()
        c_msg.data = self.sync_count
        self.pub_sync_count.publish(c_msg)


def main(args=None):
    rclpy.init(args=args)
    node = SyncGateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
