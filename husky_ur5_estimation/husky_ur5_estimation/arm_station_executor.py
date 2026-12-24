"""Self-activating UR5 station trajectory executor compatible with any launch file.

Node `arm_station_executor` drives the 6-DOF UR5 manipulator through
reach-dwell-return trajectories at predefined warehouse stations (`station1`–
`station5` in `STATIONS`). On a 0.5 s startup timer, it homes the arm to
`HOME_POSE` (2.5 s) once the action server is ready; otherwise it queries
controllers once, spawns `ur_arm_controller` if not active (30 s manager / 20 s
switch timeouts), and terminates that subprocess on shutdown.

On `/station/start`, duplicate task labels are disambiguated by minimum 2D
distance to the latest `model_name` pose (falling back to the first match if no
pose has arrived). Each task executes a 4-point zero-velocity trajectory:
`(HOME_POSE, 0.5 s) -> (reach_pose, t_reach_s) -> (reach_pose, t_dwell_s) ->
(HOME_POSE, t_return_s)`. `/station/done` echoes the task name on completion,
goal rejection, unknown task, or action-server timeout (5.0 s).

ROS Interfaces:
    Sub:    /truth/pose_info (tf2_msgs/msg/TFMessage)
            /station/start (std_msgs/msg/String: shelf_to_deck,
                            deck_to_door, deck_to_shelf)
    Pub:    /station/done (std_msgs/msg/String)
    Srv:    /controller_manager/list_controllers (ListControllers)
    Action: /ur_arm_controller/follow_joint_trajectory (FollowJointTrajectory)

Parameters:
    use_sim_time (bool, forced True): Uses Gazebo simulation clock.
    model_name (str, default 'husky_ur5'): child_frame_id tracked for pose.
"""

import math
import subprocess
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

HOME_POSE = [0.000, -1.596, 1.545, 0.034, -1.460, 0.000]

# (station_id, expected_task, x, y, reach_pose, t_reach_s, t_dwell_s, t_return_s)
STATIONS = [
    ('station1', 'shelf_to_deck', -0.6077,  -0.8655, [ 1.10, -1.15, 1.15, 0.0, -1.57, 0.0], 3.0, 5.5,  8.5),
    ('station2', 'deck_to_door',   1.9275, -25.8128, [ 0.00, -0.95, 0.95, 0.0, -1.57, 0.0], 4.0, 9.0, 13.0),
    ('station3', 'shelf_to_deck', 11.9690, -22.1598, [-0.96, -1.10, 1.10, 0.0, -1.57, 0.0], 4.0, 9.0, 13.0),
    ('station4', 'deck_to_shelf',  7.8499, -10.5520, [ 0.69, -1.10, 1.10, 0.0, -1.57, 0.0], 3.5, 6.5,  9.5),
    ('station5', 'shelf_to_deck',  9.5310,   2.1434, [-1.28, -1.15, 1.15, 0.0, -1.57, 0.0], 2.5, 4.2,  6.5),
]

JOINT_NAMES = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


def _dur(sec: float) -> Duration:
    whole = int(sec)
    return Duration(sec=whole, nanosec=int(round((sec - whole) * 1e9)))


class ArmStationExecutor(Node):
    def __init__(self):
        super().__init__('arm_station_executor')
        self.set_parameters([
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])
        self.declare_parameter('model_name', 'husky_ur5')
        self.model_name = self.get_parameter('model_name').value

        self.pose = None
        self.active_task = None
        self.ctrl_checked = False
        self.initial_homed = False
        self.spawner_proc = None

        self.list_ctrl_cli = self.create_client(
            ListControllers, '/controller_manager/list_controllers'
        )
        self.action_cli = ActionClient(
            self, FollowJointTrajectory, '/ur_arm_controller/follow_joint_trajectory'
        )
        self.done_pub = self.create_publisher(String, '/station/done', 10)
        self.create_subscription(TFMessage, '/truth/pose_info', self._tf_cb, 20)
        self.create_subscription(String, '/station/start', self._start_cb, 10)
        self.create_timer(0.5, self._startup_tick)

    def _tf_cb(self, msg: TFMessage):
        for tf in msg.transforms:
            if tf.child_frame_id == self.model_name:
                p = tf.transform.translation
                self.pose = (float(p.x), float(p.y))
                return

    def _startup_tick(self):
        # 1. Once ur_arm_controller is active, move UR5 into HOME_POSE immediately
        if not self.initial_homed and self.action_cli.server_is_ready():
            self.initial_homed = True
            self.get_logger().info('ur_arm_controller ready; moving UR5 to HOME_POSE.')
            self._send_goal([(HOME_POSE, 2.5)], is_station_task=False)
            return

        # 2. Otherwise check controller_manager once and spawn ur_arm_controller if missing
        if not self.ctrl_checked and self.list_ctrl_cli.service_is_ready():
            self.ctrl_checked = True
            fut = self.list_ctrl_cli.call_async(ListControllers.Request())
            fut.add_done_callback(self._on_controllers)

    def _on_controllers(self, fut):
        try:
            controllers = fut.result().controller
            active = any(
                c.name == 'ur_arm_controller' and c.state == 'active'
                for c in controllers
            )
            if not active:
                self.get_logger().info('Spawning ur_arm_controller automatically...')
                self.spawner_proc = subprocess.Popen([
                    'ros2', 'run', 'controller_manager', 'spawner',
                    'ur_arm_controller',
                    '--controller-manager', '/controller_manager',
                    '--controller-manager-timeout', '30.0',
                    '--switch-timeout', '20.0',
                ])
        except Exception as exc:
            self.get_logger().warn(f'Could not query controllers: {exc}')

    def _send_goal(self, waypoints_with_times, is_station_task: bool):
        traj = JointTrajectory()
        traj.joint_names = JOINT_NAMES
        for positions, t_sec in waypoints_with_times:
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in positions]
            pt.velocities = [0.0] * len(positions)
            pt.time_from_start = _dur(t_sec)
            traj.points.append(pt)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        fut = self.action_cli.send_goal_async(goal)
        fut.add_done_callback(
            lambda f: self._on_goal_response(f, is_station_task)
        )

    def _on_goal_response(self, fut, is_station_task: bool):
        goal_handle = fut.result()
        if not goal_handle.accepted:
            self.get_logger().error('UR5 trajectory goal rejected by ur_arm_controller.')
            if is_station_task:
                self._finish_task()
            return
        goal_handle.get_result_async().add_done_callback(
            lambda f: self._on_result(f, is_station_task)
        )

    def _on_result(self, fut, is_station_task: bool):
        res = fut.result().result
        self.get_logger().info(
            f'UR5 trajectory finished (error_code={res.error_code})'
        )
        if is_station_task:
            self._finish_task()

    def _finish_task(self):
        if self.active_task:
            self.done_pub.publish(String(data=self.active_task))
            self.active_task = None

    def _start_cb(self, msg: String):
        task = msg.data.strip()
        if not task:
            return

        candidates = [s for s in STATIONS if s[1] == task]
        if not candidates:
            self.done_pub.publish(String(data=task))
            return

        if self.pose is not None:
            rx, ry = self.pose
            chosen = min(candidates, key=lambda s: math.hypot(rx - s[2], ry - s[3]))
        else:
            chosen = candidates[0]

        st_id, _, _, _, reach_pose, t1, t2, t3 = chosen
        if not self.action_cli.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('/ur_arm_controller/follow_joint_trajectory unavailable!')
            self.done_pub.publish(String(data=task))
            return

        self.active_task = task
        self.get_logger().info(f'Executing UR5 trajectory for {st_id} ({task})')
        self._send_goal(
            [(HOME_POSE, 0.5), (reach_pose, t1), (reach_pose, t2), (HOME_POSE, t3)],
            is_station_task=True,
        )

    def destroy_node(self):
        if self.spawner_proc and self.spawner_proc.poll() is None:
            self.spawner_proc.terminate()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArmStationExecutor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
