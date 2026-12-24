"""Launch parallel digital-twin (DT) and ground-truth (GT) visualization in RViz.

Fetches the active URDF from a running simulation via `_fetch_urdf()`, spawns
dual `robot_state_publisher` instances prefixed `gt/` and `dt/`, launches the
companion `dt_ghost_bridge.py` script in `SCRIPT_DIR`, and opens RViz with the
ghost display configuration.

Behavior:
    - `_fetch_urdf()`: Temporarily initializes `rclpy` (`urdf_fetcher_tmp`),
      subscribes to `/robot_description` (`std_msgs/msg/String`) with
      `KEEP_LAST` (depth 1), `RELIABLE`, and `TRANSIENT_LOCAL` QoS, and spins
      in 0.1 s intervals for up to 5.0 s before destroying the node and shutting
      down `rclpy`. Raises `RuntimeError` on timeout.
    - `generate_launch_description()` starts (all with `output='screen'`):
        - `gt_robot_state_publisher` (`robot_state_publisher`): uses fetched
          `robot_description` with `frame_prefix='gt/'`, remapping
          `joint_states` to `/gt/joint_states`.
        - `dt_ghost_state_publisher` (`robot_state_publisher`): uses fetched
          `robot_description` with `frame_prefix='dt/'`, remapping
          `joint_states` to `/dt/joint_states`.
        - `dt_ghost_bridge.py` (`ExecuteProcess`): runs
          `python3 <SCRIPT_DIR>/dt_ghost_bridge.py`.
        - `dt_ghost_rviz` (`rviz2`): launched with `-d <rviz_cfg>` (bug: local
          `rviz_cfg` shadows module-level `<SCRIPT_DIR>/dt_ghost.rviz` with the
          script directory path itself).

Launch Arguments:
    use_sim_time (str, default 'true'): Passed to both `robot_state_publisher`
        nodes and `rviz2`.
"""

import os
import time
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
rviz_cfg = os.path.join(SCRIPT_DIR, 'dt_ghost.rviz')

def _fetch_urdf() -> str:
    rclpy.init()
    node = rclpy.create_node('urdf_fetcher_tmp')
    box = {'xml': ''}
    qos = QoSProfile(
        depth=1,
        history=HistoryPolicy.KEEP_LAST,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    node.create_subscription(String, '/robot_description', lambda m: box.update(xml=m.data), qos)
    deadline = time.time() + 5.0
    while not box['xml'] and time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    if not box['xml']:
        raise RuntimeError('Timed out waiting for /robot_description from Terminal 1')
    return box['xml']


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    rviz_cfg = os.path.expanduser(os.path.dirname(os.path.abspath(__file__)))
    urdf_xml = _fetch_urdf()

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='gt_robot_state_publisher',
            parameters=[{
                'robot_description': urdf_xml,
                'frame_prefix': 'gt/',
                'use_sim_time': use_sim_time,
            }],
            remappings=[('joint_states', '/gt/joint_states')],
            output='screen',
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='dt_ghost_state_publisher',
            parameters=[{
                'robot_description': urdf_xml,
                'frame_prefix': 'dt/',
                'use_sim_time': use_sim_time,
            }],
            remappings=[('joint_states', '/dt/joint_states')],
            output='screen',
        ),
        ExecuteProcess(
            cmd=['python3', os.path.join(SCRIPT_DIR, 'dt_ghost_bridge.py')],
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='dt_ghost_rviz',
            arguments=['-d', rviz_cfg],
            parameters=[{'use_sim_time': use_sim_time}],
            output='screen',
        ),
    ])
