"""Launch parallel digital-twin (DT) and ground-truth (GT) visualization in RViz.

Fetches the active URDF from a running simulation via `_fetch_urdf()`, spawns
dual `robot_state_publisher` instances prefixed `gt/` and `dt/`, launches the
`dt_ghost_bridge` node from `husky_ur5_uncertainty`, and opens RViz with
`rviz/dt_ghost.rviz` from the package share directory.

Requires an active simulation publishing `/robot_description` (TRANSIENT_LOCAL)
before launching.
"""

import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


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
    rviz_cfg = os.path.join(
        get_package_share_directory('husky_ur5_uncertainty'),
        'rviz',
        'dt_ghost.rviz',
    )
    urdf_xml = _fetch_urdf()
    robot_desc = ParameterValue(urdf_xml, value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='gt_robot_state_publisher',
            parameters=[{
                'robot_description': robot_desc,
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
                'robot_description': robot_desc,
                'frame_prefix': 'dt/',
                'use_sim_time': use_sim_time,
            }],
            remappings=[('joint_states', '/dt/joint_states')],
            output='screen',
        ),
        Node(
            package='husky_ur5_uncertainty',
            executable='dt_ghost_bridge',
            name='dt_ghost_bridge',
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
