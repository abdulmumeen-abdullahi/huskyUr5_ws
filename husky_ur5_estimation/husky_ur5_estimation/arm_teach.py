"""Keyboard tuner for the UR5 station poses (Cartesian nudging, tool orientation held).

Node `arm_tune` (`ArmTune`) runs an interactive terminal utility for teaching,
nudging, playing back, and saving 6-DOF UR5 joint poses in a task YAML file
(default: `arm_tasks.yaml`). It computes UR5 forward kinematics from DH
parameters matching the URDF and uses damped least-squares inverse kinematics
to translate the end-effector along arm-frame axes while holding tool
orientation constant.

Kinematics & Trajectory Timing:
    - `fk(q)` evaluates the UR5 DH chain (`D`, `A`, `ALPHA`); `tool_in_arm_frame`
      maps DH base coordinates `(x, y, z)` to `(-x, -y, z)` (`forward`, `left`,
      `up`).
    - `move_tool(q, dp)` runs up to 8 damped least-squares IK iterations using a
      6x6 forward finite-difference Jacobian (`eps=1e-6`), skew-symmetric
      orientation error (`rotvec_err`), damping `1e-3`, convergence tolerance
      `1e-5`, and max joint step norm `0.3` rad, then clips to `LIMITS`
      (`[±2*pi, ±2*pi, ±pi, ±2*pi, ±2*pi, ±2*pi]` rad).
    - All published `JointTrajectoryPoint` commands set velocities to zero.
      Default duration is `max(0.4, max_delta / 1.0)` s for nudges (`send`) and
      `max(2.0, max_delta / 0.5)` s for named moves (`goto`, falling back to
      `ready` if the requested pose is unset).

Keyboard Controls (cbreak stdin polled every 0.05 s; restored on exit):
    - `i` / `,`: nudge tool up / down (`+z` / `-z` in arm frame).
    - `j` / `l`: nudge tool left / right (`-y` / `+y` in DH base frame).
    - `u` / `o`: nudge tool forward / back (`-x` / `+x` in DH base frame).
    - `[` / `]`: halve / double Cartesian step size, clamped to `[0.002, 0.2]` m.
    - `1`–`9`: switch active task (for index `<= len(tasks)`) and reset pose
      selection to the first editable pose.
    - `n` / `p`: cycle next / previous editable pose in the active task
      (`FIXED` presets `stowed`, `home_up`, and `ready` are skipped).
    - `g`: move to the currently selected editable pose.
    - `h` / `t` / `y`: move to `home_up` / `stowed` / `ready`.
    - `space`: play the active task sequence with cumulative step durations
      (aborts if any referenced pose is unset).
    - `s`: save current joints (rounded to 3 decimals) to `poses[<sel>]` and, if
      available, latest base `(x, y, yaw)` to `stations[<task>]`, overwriting
      `file` via `yaml.safe_dump(..., sort_keys=False, default_flow_style=None)`.
      Refuses if no pose is editable or `max(|current - target|) > 0.03` rad.
    - `q`: quit cleanly and restore terminal attributes (`termios`).

ROS Interfaces:
    Pub:    /<controller>/joint_trajectory (trajectory_msgs/msg/JointTrajectory)
    Sub:    <joint_states> (sensor_msgs/msg/JointState): tracks `JOINTS` and
                initializes `target` once all 6 positions are received.
            /truth/pose_info (tf2_msgs/msg/TFMessage): captures base `(x, y, yaw)`
                for `model_name` when saving station entries.

Parameters:
    file (str, default: <husky_ur5_estimation share>/config/arm_tasks.yaml):
        YAML configuration containing `tasks` (required), `poses`, and
        `stations`, resolved via `ament_index_python` + `os.path.realpath`.
        Missing or non-6-element `DEFAULTS` poses are filled in.
    controller (str, default 'ur_arm_controller'): controller prefix for the
        command topic.
    joint_states (str, default '/platform/joint_states'): joint feedback topic.
    model_name (str, default 'husky_ur5'): `child_frame_id` matched in TF.
    step (float, default 0.02): initial Cartesian nudge step in meters.

Utilities:
    `fk_selftest()` prints `tool_in_arm_frame` at `zero` and `ready` against
    expected reference values for manual verification (not invoked by `main()`).
"""

import math
import os
import select
import sys
import termios
import tty

import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
from ament_index_python.packages import get_package_share_directory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LIMITS = np.array([2 * math.pi, 2 * math.pi, math.pi, 2 * math.pi, 2 * math.pi, 2 * math.pi])
DEFAULTS = {'stowed': [0.000, -1.596, 1.545, 0.034, -1.460, 0.000],
            'home_up': [0.0, -1.571, 0.0, -1.571, 0.0, 0.0],
            'ready': [0.0, -1.571, 1.571, -1.571, -1.571, 0.0]}
FIXED = set(DEFAULTS)
HELP = """
 i , up/down    j l left/right    u o forward/back    [ ] step size
 1-9 task   n p next/prev pose   g go to pose   s SAVE pose   space play task
 h home_up   t stowed   y ready   q quit
"""

# UR5 DH parameters (same as your URDF)
D = [0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823]
A = [0.0, -0.425, -0.39225, 0.0, 0.0, 0.0]
ALPHA = [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]


def fk(q):
    T = np.eye(4)
    for i in range(6):
        ct, st = math.cos(q[i]), math.sin(q[i])
        ca, sa = math.cos(ALPHA[i]), math.sin(ALPHA[i])
        T = T @ np.array([[ct, -st * ca, st * sa, A[i] * ct],
                          [st, ct * ca, -ct * sa, A[i] * st],
                          [0.0, sa, ca, D[i]],
                          [0.0, 0.0, 0.0, 1.0]])
    return T


def rotvec_err(R_target, R_cur):
    Re = R_target @ R_cur.T
    return 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])


def jacobian(q, eps=1e-6):
    T0 = fk(q)
    J = np.zeros((6, 6))
    for i in range(6):
        dq = np.array(q, float)
        dq[i] += eps
        T1 = fk(dq)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / eps
        J[3:, i] = rotvec_err(T1[:3, :3], T0[:3, :3]) / eps
    return J


def move_tool(q, dp):
    """Joint vector that moves the tool by dp (DH base frame) and holds its orientation."""
    q = np.array(q, float)
    T0 = fk(q)
    goal, R0 = T0[:3, 3] + dp, T0[:3, :3]
    for _ in range(8):
        T = fk(q)
        err = np.r_[goal - T[:3, 3], rotvec_err(R0, T[:3, :3])]
        if np.linalg.norm(err) < 1e-5:
            break
        J = jacobian(q)
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        n = np.linalg.norm(dq)
        q += dq if n < 0.3 else dq * 0.3 / n
    return np.clip(q, -LIMITS, LIMITS)


def tool_in_arm_frame(q):
    p = fk(q)[:3, 3]
    return -p[0], -p[1], p[2]            # forward, left, up from the arm base


def fk_selftest():
    for name, q in (('zero', [0.0] * 6), ('ready', DEFAULTS['ready'])):
        print(name, 'forward/left/up = %.3f %.3f %.3f' % tool_in_arm_frame(q))
    print('expect:  zero 0.817 0.191 -0.005   ready 0.487 0.109 0.432')


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ArmTune(Node):
    def __init__(self):
        super().__init__('arm_tune')
        default_file = os.path.realpath(
            os.path.join(
                get_package_share_directory('husky_ur5_estimation'),
                'config',
                'arm_tasks.yaml',
            )
        )
        self.declare_parameter('file', default_file)
        self.declare_parameter('controller', 'ur_arm_controller')
        self.declare_parameter('joint_states', '/platform/joint_states')
        self.declare_parameter('model_name', 'husky_ur5')
        self.declare_parameter('step', 0.02)
        g = lambda n: self.get_parameter(n).value
        self.file = os.path.expanduser(g('file'))
        self.model, self.step = g('model_name'), float(g('step'))
        with open(self.file) as f:
            self.cfg = yaml.safe_load(f)
        self.poses = self.cfg.setdefault('poses', {})
        for k, v in DEFAULTS.items():
            if len(self.poses.get(k) or []) != 6:
                self.poses[k] = list(v)
        self.tasks = self.cfg['tasks']
        self.stations = self.cfg.setdefault('stations', {})
        self.names = list(self.tasks)
        self.ti, self.pi = 0, 0
        self.q, self.target, self.base, self.done = {}, None, None, False
        self.pub = self.create_publisher(JointTrajectory, '/%s/joint_trajectory' % g('controller'), 10)
        self.create_subscription(JointState, g('joint_states'), self.js_cb, 10)
        self.create_subscription(TFMessage, '/truth/pose_info', self.tf_cb, 20)
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.create_timer(0.05, self.poll)
        print(HELP)
        print('tasks:', ', '.join('%d=%s' % (i + 1, n) for i, n in enumerate(self.names)))

    def editable(self):
        seen = []
        for pose, _ in self.tasks[self.names[self.ti]]:
            if pose not in FIXED and pose not in seen:
                seen.append(pose)
        return seen

    @property
    def sel(self):
        e = self.editable()
        return e[self.pi % len(e)] if e else None

    def value(self, name):
        v = self.poses.get(name)
        return list(v) if v and len(v) == 6 else None

    def js_cb(self, m):
        for n, p in zip(m.name, m.position):
            if n in JOINTS:
                self.q[n] = p
        if self.target is None and len(self.q) == 6:
            self.target = [self.q[j] for j in JOINTS]
            self.status()

    def tf_cb(self, msg):
        for tf in msg.transforms:
            if tf.child_frame_id == self.model:
                t = tf.transform
                self.base = (t.translation.x, t.translation.y, yaw_from_quat(t.rotation))
                return

    def cur(self):
        return [self.q[j] for j in JOINTS]

    def send(self, q, seconds=None):
        q = [float(v) for v in q]
        if seconds is None:
            seconds = max(0.4, max(abs(a - b) for a, b in zip(q, self.cur())) / 1.0)
        msg = JointTrajectory()
        msg.joint_names = JOINTS
        p = JointTrajectoryPoint()
        p.positions, p.velocities = q, [0.0] * 6
        p.time_from_start = Duration(sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9))
        msg.points = [p]
        self.pub.publish(msg)
        self.target = q

    def goto(self, name):
        q = self.value(name) or self.value('ready')
        self.send(q, max(2.0, max(abs(a - b) for a, b in zip(q, self.cur())) / 0.5))

    def play(self):
        steps = self.tasks[self.names[self.ti]]
        missing = sorted({p for p, _ in steps if self.value(p) is None})
        if missing:
            print('Not set yet: %s' % missing)
            return
        msg = JointTrajectory()
        msg.joint_names = JOINTS
        t = 0.0
        for pose, secs in steps:
            t += float(secs)
            pt = JointTrajectoryPoint()
            pt.positions, pt.velocities = self.value(pose), [0.0] * 6
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1.0) * 1e9))
            msg.points.append(pt)
        self.pub.publish(msg)
        self.target = self.value(steps[-1][0])

    def save(self):
        name = self.sel
        if name is None:
            print('This task has no editable pose.')
            return
        if max(abs(a - b) for a, b in zip(self.cur(), self.target)) > 0.03:
            print('Arm still moving. Wait a moment, then press s again.')
            return
        self.poses[name] = [round(v, 3) for v in self.cur()]
        if self.base:
            self.stations[self.names[self.ti]] = [round(v, 3) for v in self.base]
        with open(self.file, 'w') as f:
            yaml.safe_dump(self.cfg, f, sort_keys=False, default_flow_style=None)
        print('SAVED %s = %s' % (name, self.poses[name]))

    def poll(self):
        while select.select([self.fd], [], [], 0)[0]:
            ch = os.read(self.fd, 1).decode(errors='ignore')
            if ch:
                self.key(ch)

    def key(self, ch):
        if self.target is None:
            print('Waiting for joint states...')
            return
        move = {'i': (0, 0, 1), ',': (0, 0, -1), 'j': (0, 1, 0), 'l': (0, -1, 0),
                'u': (1, 0, 0), 'o': (-1, 0, 0)}
        if ch in move:
            fwd, left, up = move[ch]
            self.send(move_tool(self.target, np.array([-fwd, -left, up]) * self.step))
        elif ch == '[':
            self.step = max(0.002, self.step / 2)
        elif ch == ']':
            self.step = min(0.2, self.step * 2)
        elif ch == 'n':
            self.pi += 1
        elif ch == 'p':
            self.pi -= 1
        elif ch.isdigit() and 1 <= int(ch) <= len(self.names):
            self.ti, self.pi = int(ch) - 1, 0
        elif ch == 'g' and self.sel:
            self.goto(self.sel)
        elif ch == 's':
            self.save()
        elif ch == ' ':
            self.play()
        elif ch == 'h':
            self.goto('home_up')
        elif ch == 't':
            self.goto('stowed')
        elif ch == 'y':
            self.goto('ready')
        elif ch == 'q':
            self.done = True
        self.status()

    def status(self):
        f, l, u = tool_in_arm_frame(self.cur())
        name = self.sel
        state = 'set' if name and self.value(name) else 'EMPTY'
        print('[%d] %s | pose %s (%s) | step %.3f m | tool fwd %.2f left %.2f up %.2f' % (
            self.ti + 1, self.names[self.ti], name, state, self.step, f, l, u), flush=True)


def main():
    rclpy.init()
    node = ArmTune()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(node.fd, termios.TCSADRAIN, node.old)
        node.destroy_node()
        rclpy.try_shutdown()