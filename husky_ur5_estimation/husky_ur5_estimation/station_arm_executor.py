"""Run a named arm task (taught joint poses) when the base driver reaches a station.

Node `station_arm_executor` (`StationArm`) loads taught 6-DOF UR5 poses and
named task sequences from YAML (default: `arm_tasks.yaml`, resolved via
`ament_index_python` + `os.path.realpath`), validates them on startup, and
executes requested sequences over the arm trajectory action server.

Behavior:
    - Startup validation (`validate`) raises `RuntimeError` if any pose lacks
      6 values, exceeds URDF `LIMITS` (`[±2*pi, ±2*pi, ±pi, ±2*pi, ±2*pi,
      ±2*pi]` rad), or any task references an undefined pose.
    - Blocks on `wait_for_server()` until the arm action server is available.
    - On `/station/start`, rejects unknown task names or requests arriving
      while `busy` (logging an error and immediately echoing the task name on
      `/station/done`).
    - Otherwise builds a `FollowJointTrajectory.Goal` over `JOINTS` with zero
      joint velocities and cumulative `time_from_start` from `(pose, dur)`
      steps, sets `busy=True`, and dispatches it asynchronously.
    - Resets `busy=False`, logs `'rejected'` or `'finished'`, and publishes
      the task name on `/station/done` upon rejection or result completion.

ROS Interfaces:
    Sub:    /station/start (std_msgs/msg/String, depth 10)
    Pub:    /station/done (std_msgs/msg/String, depth 10)
    Action: <action_topic> (control_msgs/action/FollowJointTrajectory)

Parameters:
    file (str, default <husky_ur5_estimation share>/config/arm_tasks.yaml):
        YAML task/pose file expanded via `os.path.expanduser` (bug: declared
        as `'file'` but read as `'tasks_file'` in `__init__`).
    action_topic (str, default '/ur_arm_controller/follow_joint_trajectory'):
        FollowJointTrajectory action server topic name.
"""

import math
import os

import rclpy
import yaml
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from ament_index_python.packages import get_package_share_directory
from trajectory_msgs.msg import JointTrajectoryPoint

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LIMITS = [2 * math.pi, 2 * math.pi, math.pi, 2 * math.pi, 2 * math.pi, 2 * math.pi]  # URDF


class StationArm(Node):
    def __init__(self):
        super().__init__('station_arm_executor')
        default_file = os.path.realpath(
            os.path.join(
                get_package_share_directory('husky_ur5_estimation'),
                'config',
                'arm_tasks.yaml',
            )
        )
        self.declare_parameter('file', default_file)
        self.declare_parameter('action_topic', '/ur_arm_controller/follow_joint_trajectory')
        with open(os.path.expanduser(self.get_parameter('tasks_file').value)) as f:
            cfg = yaml.safe_load(f)
        self.poses, self.tasks = cfg['poses'], cfg['tasks']
        self.validate()
        self.busy = False
        self.client = ActionClient(self, FollowJointTrajectory,
                                   self.get_parameter('action_topic').value)
        self.done_pub = self.create_publisher(String, '/station/done', 10)
        self.create_subscription(String, '/station/start', self.start_cb, 10)
        self.get_logger().info('Waiting for the arm action server...')
        self.client.wait_for_server()
        self.get_logger().info('Ready. Tasks: %s' % list(self.tasks))

    def validate(self):
        for name, q in self.poses.items():
            if len(q) != 6:
                raise RuntimeError("pose '%s' is not taught yet (needs 6 values)" % name)
            for v, lim, j in zip(q, LIMITS, JOINTS):
                if abs(v) > lim:
                    raise RuntimeError("pose '%s': %s = %.2f exceeds the URDF limit" % (name, j, v))
        for task, steps in self.tasks.items():
            for pose, _ in steps:
                if pose not in self.poses:
                    raise RuntimeError("task '%s' uses unknown pose '%s'" % (task, pose))

    def start_cb(self, msg):
        task = msg.data
        if task not in self.tasks or self.busy:
            self.get_logger().error("Cannot run '%s' (known=%s, busy=%s)"
                                    % (task, task in self.tasks, self.busy))
            self.done_pub.publish(String(data=task))
            return
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        t = 0.0
        for pose, dur in self.tasks[task]:
            t += float(dur)
            p = JointTrajectoryPoint()
            p.positions = [float(v) for v in self.poses[pose]]
            p.velocities = [0.0] * 6
            p.time_from_start = Duration(sec=int(t), nanosec=int((t % 1.0) * 1e9))
            goal.trajectory.points.append(p)
        self.busy = True
        self.client.send_goal_async(goal).add_done_callback(lambda f: self.accepted(f, task))

    def accepted(self, fut, task):
        handle = fut.result()
        if not handle.accepted:
            self.finish(task, 'rejected')
            return
        handle.get_result_async().add_done_callback(lambda f: self.finish(task, 'finished'))

    def finish(self, task, status):
        self.busy = False
        self.get_logger().info("Task '%s' %s" % (task, status))
        self.done_pub.publish(String(data=task))


def main():
    rclpy.init()
    node = StationArm()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()