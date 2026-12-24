"""Closed-loop warehouse waypoint and station-dwell driver for Husky A200.

Node `base_driver` (`BaseDriver`) executes a YAML `waypoints` sequence
(default: `waypoints.yaml`, resolved via `ament_index_python` +
`os.path.realpath`) at 10 Hz (0.1 s timer) using ground-truth TF poses. Each
waypoint supports `x`, `y`, optional `yaw` (default 0.0), `hold_s` (default
0.0), and `task` (default '').

State Machine (`GOTO -> ALIGN -> DWELL`):
    - `GOTO`: Advances directly if `dist <= pos_tol` and `hold_s == 0.0`, else
      stops and enters `ALIGN`. Uses spin-in-place hysteresis (`spinning=True`
      above `turn_thresh`, cleared below `0.10 rad`): spinning sends `v=0.0`
      and `w = clamp(1.2 * heading_err, w_max)` with minimum magnitude
      `0.15 rad/s`; near-straight driving sends
      `v = clamp(1.2 * dist, v_max)` and `w = clamp(1.0 * heading_err, 0.20)`.
    - `ALIGN`: Rotates in place with `w = clamp(1.2 * yaw_err, w_max)` until
      `|yaw_err| <= yaw_tol`, then enters `DWELL`, logs
      `Waypoint <N> [(<task>)] aligned; holding for <hold_s>s`, and publishes
      `task` on `/station/start` when present.
    - `DWELL`: Holds zero velocity until both `waited >= hold_s` and the arm
      task completes (acknowledged on `/station/done` matching `current_task`,
      or forced complete after `task_timeout` with a warning).
    - If `state != 'DWELL'` and elapsed waypoint time exceeds `wp_timeout`,
      logs a warning and advances. On route completion, wraps to waypoint 1 if
      `loop=True`, else remains idle. Sends `(0.0, 0.0)` on shutdown.

ROS Interfaces:
    Pub:    /platform/cmd_vel (geometry_msgs/msg/TwistStamped, frame 'base_link')
            /station/start (std_msgs/msg/String, depth 10)
    Sub:    /truth/pose_info (tf2_msgs/msg/TFMessage, depth 20)
            /station/done (std_msgs/msg/String, depth 10)

Parameters:
    use_sim_time (bool, forced True): uses Gazebo simulation clock.
    file (str, default <husky_ur5_estimation share>/config/waypoints.yaml):
        YAML waypoint file (expanded via `os.path.expanduser`; symlink-resolved).
    model_name (str, default 'husky_ur5'): `child_frame_id` tracked in TF.
    loop (bool, default False): restart from waypoint 1 after finishing route.
    v_max (float, default 0.65): max linear speed (m/s).
    w_max (float, default 0.50): max angular speed (rad/s) for turning/align.
    pos_tol (float, default 0.20): position arrival tolerance (m).
    yaw_tol (float, default 0.05): heading alignment tolerance (rad).
    wp_timeout (float, default 60.0): max time (s) in GOTO/ALIGN per waypoint.
    turn_thresh (float, default 0.35): heading error (rad) to trigger spinning.
    task_timeout (float, default 90.0): max wait (s) for `/station/done`.
"""

import math
import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
from std_msgs.msg import String
import yaml

DEFAULT_FILE = os.path.realpath(
    os.path.join(
        get_package_share_directory('husky_ur5_estimation'),
        'config',
        'waypoints.yaml',
    )
)



def yaw_from_quat(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(val, lim):
    return max(-lim, min(lim, val))


class BaseDriver(Node):
    def __init__(self):
        super().__init__('base_driver')
        self.set_parameters([
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        self.declare_parameter('file', DEFAULT_FILE)
        self.declare_parameter('model_name', 'husky_ur5')
        # self.declare_parameter('loop', True)
        self.declare_parameter('loop', False)
        self.declare_parameter('v_max', 0.65)
        self.declare_parameter('w_max', 0.50)

        # self.declare_parameter('v_max', 0.4)
        # self.declare_parameter('w_max', 0.4)
        self.declare_parameter('pos_tol', 0.20)
        self.declare_parameter('yaw_tol', 0.05)
        self.declare_parameter('wp_timeout', 60.0)
        self.declare_parameter('turn_thresh', 0.35)     # rad: above this, spin in place

        ### Added parameter for UR5 task timeout
        self.declare_parameter('task_timeout', 90.0)
        self.task_timeout = float(self.get_parameter('task_timeout').value)
        self.current_task, self.task_done = '', True
        self.start_pub = self.create_publisher(String, '/station/start', 10)
        self.create_subscription(String, '/station/done', self.done_cb, 10)
        ### ===================================================

        g = lambda n: self.get_parameter(n).value
        self.file = os.path.expanduser(g('file'))
        self.model_name = g('model_name')
        self.loop = bool(g('loop'))
        self.v_max = float(g('v_max'))
        self.w_max = float(g('w_max'))
        self.pos_tol = float(g('pos_tol'))
        self.yaw_tol = float(g('yaw_tol'))
        self.wp_timeout = float(g('wp_timeout'))
        self.wp_start = None

        
        self.turn_thresh = float(self.get_parameter('turn_thresh').value)
        self.spinning = False
        


        with open(self.file) as f:
            self.wps = yaml.safe_load(f)['waypoints']

        self.pose = None
        self.idx = 0
        self.state = 'GOTO'        # GOTO -> ALIGN -> DWELL
        self.dwell_start = None

        self.pub = self.create_publisher(TwistStamped, '/platform/cmd_vel', 10)
        self.create_subscription(TFMessage, '/truth/pose_info', self.tf_cb, 20)
        self.create_timer(0.1, self.step)
        self.get_logger().info(f'Loaded {len(self.wps)} waypoints from {self.file}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def tf_cb(self, msg: TFMessage):
        for tf in msg.transforms:
            if tf.child_frame_id == self.model_name:
                p = tf.transform.translation
                self.pose = (
                    float(p.x),
                    float(p.y),
                    float(yaw_from_quat(tf.transform.rotation)),
                )
                return

    def send(self, v, w):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.twist.linear.x = float(v)
        m.twist.angular.z = float(w)
        self.pub.publish(m)

    def _advance_wp(self):
        self.idx += 1
        self.state = 'GOTO'
        self.dwell_start = None
        self.wp_start = None
        if self.idx >= len(self.wps):
            if self.loop:
                self.idx = 0
                self.get_logger().info('Completed route loop; restarting from waypoint 1.')
            else:
                self.get_logger().info('Route completed.')

    def step(self):
        if self.pose is None or self.idx >= len(self.wps):
            return

        if self.wp_start is None:
            self.wp_start = self.now()
        elif self.state != 'DWELL' and (self.now() - self.wp_start) > self.wp_timeout:
            self.get_logger().warn(f'Waypoint {self.idx + 1} timed out; advancing.')
            self._advance_wp()
            return


        x, y, yaw = self.pose
        wp = self.wps[self.idx]
        tx, ty, tyaw = float(wp['x']), float(wp['y']), float(wp.get('yaw', 0.0))
        hold_s = float(wp.get('hold_s', 0.0))


        if self.state == 'GOTO':
            dist = math.hypot(tx - x, ty - y)
            if dist <= self.pos_tol:
                if hold_s > 0.0:
                    self.state = 'ALIGN'
                    self.send(0.0, 0.0)
                else:
                    self._advance_wp()
                return

            heading_err = wrap(math.atan2(ty - y, tx - x) - yaw)
            if self.spinning and abs(heading_err) < 0.10:
                self.spinning = False
            elif not self.spinning and abs(heading_err) > self.turn_thresh:
                self.spinning = True

            if self.spinning:                       # spin in place
                w = clamp(1.2 * heading_err, self.w_max)
                self.send(0.0, math.copysign(max(abs(w), 0.15), w))
            else:                                   # near-straight drive
                self.send(clamp(1.2 * dist, self.v_max),
                          clamp(1.0 * heading_err, 0.20))

        elif self.state == 'ALIGN':
            yaw_err = wrap(tyaw - yaw)
            if abs(yaw_err) <= self.yaw_tol:
                self.state = 'DWELL'
                self.dwell_start = self.now()
                self.send(0.0, 0.0)

                ### ADDED: Start the UR5 task if specified in the waypoint
                self.current_task = wp.get('task', '')
                self.task_done = not self.current_task

                # include the task name when present
                label = f'Waypoint {self.idx + 1} ({self.current_task})' if self.current_task else f'Waypoint {self.idx + 1}'
                self.get_logger().info(
                    f'{label} aligned; holding for {hold_s:.1f}s')
                if self.current_task:
                    self.start_pub.publish(String(data=self.current_task))
                #===============================

                return
            self.send(0.0, clamp(1.2 * yaw_err, self.w_max))

        ### REPLACE for UR5 task
        elif self.state == 'DWELL':
            self.send(0.0, 0.0)
            waited = self.now() - self.dwell_start
            if not self.task_done and waited > self.task_timeout:
                self.get_logger().warn('Arm task timed out; continuing.')
                self.task_done = True
            if waited >= hold_s and self.task_done:
                self._advance_wp()
        #===============================


    def done_cb(self, msg):
        if msg.data == self.current_task:
            self.task_done = True


def main(args=None):
    rclpy.init(args=args)
    node = BaseDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.send(0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()
