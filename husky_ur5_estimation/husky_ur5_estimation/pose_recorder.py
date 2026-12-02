"""Record teleoperated Husky poses and stationary dwell durations to YAML."""
import math
import os

import rclpy
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
import yaml

DEFAULT_FILE = os.path.expanduser(
    '~/Projects/huskyUr5_ws/src/husky_ur5_estimation/config/waypoints.yaml'
)


def yaw_from_quat(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class PoseRecorder(Node):
    def __init__(self):
        super().__init__('pose_recorder')
        self.set_parameters([
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        self.declare_parameter('file', DEFAULT_FILE)
        self.declare_parameter('model_name', 'husky_ur5')
        self.declare_parameter('spacing', 0.75)       # m between transit waypoints
        self.declare_parameter('yaw_spacing', 0.5)    # rad turn threshold for transit points
        self.declare_parameter('move_tol', 0.03)      # m movement deadband for dwell detection
        self.declare_parameter('yaw_tol', 0.03)       # rad rotation deadband for dwell detection
        self.declare_parameter('min_hold_s', 1.0)     # minimum stop duration to log as a dwell

        g = lambda n: self.get_parameter(n).value
        self.file = os.path.expanduser(g('file'))
        self.model_name = g('model_name')
        self.spacing = float(g('spacing'))
        self.yaw_spacing = float(g('yaw_spacing'))
        self.move_tol = float(g('move_tol'))
        self.yaw_tol = float(g('yaw_tol'))
        self.min_hold_s = float(g('min_hold_s'))

        self.initial_pose = None
        self.waypoints = []          # list of dicts: {x, y, yaw, hold_s}
        self.anchor_pose = None      # (x, y, yaw) where current stationary check began
        self.anchor_time = None      # sim time (s) when robot entered anchor_pose
        self.latest_pose = None
        self.latest_time = None

        self.create_subscription(TFMessage, '/truth/pose_info', self.tf_cb, 20)
        self.get_logger().info(
            f'PoseRecorder ready (spacing={self.spacing}m, min_hold={self.min_hold_s}s). '
            f'Drive with teleop, then press Ctrl+C to save -> {self.file}'
        )

    def _extract_model_pose(self, msg: TFMessage):
        for tf in msg.transforms:
            if tf.child_frame_id == self.model_name:
                t = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
                p = tf.transform.translation
                yaw = yaw_from_quat(tf.transform.rotation)
                return t, (float(p.x), float(p.y), float(yaw))
        return None, None

    def _append_wp(self, pose, hold_s=0.0):
        x, y, yaw = pose
        entry = {
            'x': round(x, 4),
            'y': round(y, 4),
            'yaw': round(yaw, 4),
            'hold_s': round(hold_s, 2),
        }
        self.waypoints.append(entry)
        tag = f'STATION (hold={entry["hold_s"]}s)' if hold_s > 0.0 else 'transit'
        self.get_logger().info(
            f'[{len(self.waypoints)}] {tag}: x={entry["x"]}, y={entry["y"]}, yaw={entry["yaw"]}'
        )

    def tf_cb(self, msg: TFMessage):
        t, pose = self._extract_model_pose(msg)
        if pose is None or t <= 0.0:
            return

        self.latest_pose = pose
        self.latest_time = t

        # First pose initializes route origin and stationary anchor
        if self.initial_pose is None:
            self.initial_pose = [round(pose[0], 4), round(pose[1], 4), round(pose[2], 4)]
            self.anchor_pose = pose
            self.anchor_time = t
            self.get_logger().info(f'Initial spawn pose captured: {self.initial_pose}')
            return

        ax, ay, ayaw = self.anchor_pose
        x, y, yaw = pose
        moved = math.hypot(x - ax, y - ay) > self.move_tol or abs(wrap(yaw - ayaw)) > self.yaw_tol

        if not moved:
            # Still stationary at anchor_pose; keep accumulating dwell time
            return

        # Robot just started moving away from anchor_pose
        dwell = t - self.anchor_time
        if dwell >= self.min_hold_s:
            # Finalize the stationary dwell waypoint at the exact station pose
            if (
                self.waypoints
                and self.waypoints[-1]['hold_s'] == 0.0
                and math.hypot(ax - self.waypoints[-1]['x'], ay - self.waypoints[-1]['y']) < 0.25
            ):
                # Upgrade redundant nearby transit point into this station stop
                self.waypoints[-1] = {
                    'x': round(ax, 4),
                    'y': round(ay, 4),
                    'yaw': round(ayaw, 4),
                    'hold_s': round(dwell, 2),
                }
                self.get_logger().info(
                    f'[{len(self.waypoints)}] Updated to STATION (hold={round(dwell, 2)}s): '
                    f'x={round(ax, 4)}, y={round(ay, 4)}, yaw={round(ayaw, 4)}'
                )
            else:
                self._append_wp(self.anchor_pose, hold_s=dwell)
        else:
            # Robot was in continuous transit; record spatial/heading breadcrumb if spaced far enough
            if not self.waypoints:
                self._append_wp(pose, hold_s=0.0)
            else:
                last = self.waypoints[-1]
                dist_last = math.hypot(x - last['x'], y - last['y'])
                dyaw_last = abs(wrap(yaw - last['yaw']))
                if dist_last >= self.spacing or dyaw_last >= self.yaw_spacing:
                    self._append_wp(pose, hold_s=0.0)

        # Reset stationary anchor to current pose
        self.anchor_pose = pose
        self.anchor_time = t

    def save(self):
        # Flush any final stationary period if user stopped at the end before pressing Ctrl+C
        if self.anchor_pose is not None and self.latest_time is not None:
            final_dwell = self.latest_time - self.anchor_time
            if final_dwell >= self.min_hold_s:
                self._append_wp(self.anchor_pose, hold_s=final_dwell)
            elif self.latest_pose is not None:
                self._append_wp(self.latest_pose, hold_s=0.0)

        if not self.waypoints:
            self.get_logger().warn('No waypoints recorded; nothing saved.')
            return

        os.makedirs(os.path.dirname(self.file), exist_ok=True)
        payload = {
            'initial_pose': self.initial_pose,
            'waypoints': self.waypoints,
        }
        with open(self.file, 'w') as f:
            yaml.safe_dump(payload, f, sort_keys=False)
        self.get_logger().info(
            f'Saved {len(self.waypoints)} waypoints (initial_pose={self.initial_pose}) -> {self.file}'
        )


def main(args=None):
    rclpy.init(args=args)
    node = PoseRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()
