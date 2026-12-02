import json
import os

from datetime import datetime
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(ctx):
    pkg = get_package_share_directory('husky_ur5_estimation')
    cfg = LaunchConfiguration('config').perform(ctx) or os.path.join(
        pkg, 'config', 'base_estimation.yaml')
    with open(cfg) as f:
        y = yaml.safe_load(f)
    sim = y['base_sensor_sim']['ros__parameters']
    est = y['base_estimator']['ros__parameters']
    log = y['base_logger']['ros__parameters']

    prof = sim.get('profile', 'constant')
    dm, seed = sim.get('delay_mean', 0.3), sim.get('seed', 1)
    if prof == 'none':
        auto = 'none_s{}'.format(seed)
    elif prof == 'constant':
        auto = 'constant_d{}ms_s{}'.format(round(dm * 1000), seed)
    elif prof == 'jitter':
        auto = 'jitter_d{}ms_std{}ms_s{}'.format(
            round(dm * 1000), round(sim.get('delay_std', 0.1) * 1000), seed)
    else:
        auto = 'burst_p{}_b{}_d{}ms_s{}'.format(
            sim.get('burst_period', 20.0), sim.get('burst_duration', 3.0),
            round(dm * 1000), seed)




    drop = sim.get('drop_prob', 0.0)
    out_p = sim.get('outlier_prob', 0.0)
    out_s = sim.get('outlier_scale', 1.0)
    zone = sim.get('degraded_zone', [0.0, 0.0, 0.0, 0.0])
    z_gain = sim.get('zone_sigma_gain', 4.0)

    init_pose = est.get('initial_pose', [0.0, 0.0, 0.0])

    # Append extra tags to folder name only when those features are active
    tags = []
    if drop > 0:
        tags.append(f'drop{drop}')
    if out_p > 0:
        tags.append(f'out{out_p}x{out_s}')
    if any(v != 0.0 for v in zone):
        tags.append(f'zone{z_gain}')
    tags.append(datetime.now().strftime('%Y%m%d_%H%M%S'))  # prevents same-config overwrites

    auto = f"{auto}_{'_'.join(tags)}"

    meta = {
        'profile': prof, 'delay_mean': dm,
        'delay_std': sim.get('delay_std', 0.1),
        'burst_period': sim.get('burst_period', 20.0),
        'burst_duration': sim.get('burst_duration', 3.0),
        'seed': seed, 'drop_prob': drop,
        'fix_rate': sim.get('fix_rate', 5.0),
        'fix_sigma': sim.get('fix_sigma', 0.1),
        'odom_sigma_v': sim.get('odom_sigma_v', 0.02),
        'odom_sigma_w': sim.get('odom_sigma_w', 0.02),
        'odom_scale_v': sim.get('odom_scale_v', 0.03),
        'odom_scale_w': sim.get('odom_scale_w', 0.03),
        'odom_bias_w': sim.get('odom_bias_w', 0.005),
        'degraded_zone': zone, 'zone_sigma_gain': z_gain,
        'outlier_prob': out_p, 'outlier_scale': out_s,
        'sigma_v': est.get('sigma_v'), 'sigma_w': est.get('sigma_w'),
        'buffer_s': est.get('buffer_s'), 'initial_pose': init_pose,
        }


#     meta = {'profile': prof, 'delay_mean': dm,
#             'delay_std': sim.get('delay_std', 0.1),
#             'burst_period': sim.get('burst_period', 20.0),
#             'burst_duration': sim.get('burst_duration', 3.0),
#             'seed': seed, 'sigma_v': est.get('sigma_v'),
#             'sigma_w': est.get('sigma_w'), 'fix_sigma': sim.get('fix_sigma', 0.1)}
    return [
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             arguments=['/model/husky_ur5/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V'],
             remappings=[('/model/husky_ur5/pose', '/truth/pose_info')],
             output='screen'),
        Node(package='husky_ur5_estimation', executable='base_sensor_sim',
             name='base_sensor_sim', parameters=[cfg], output='screen'),
        Node(package='husky_ur5_estimation', executable='base_estimator',
             name='base_estimator', parameters=[cfg], output='screen'),
        Node(package='husky_ur5_estimation', executable='base_logger',
             name='base_logger', output='screen', on_exit=Shutdown(),
             parameters=[cfg, {'run_name': log.get('run_name') or auto,
                               'meta': json.dumps(meta), 'initial_pose': init_pose}]),
    ]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('config', default_value=''),
                              OpaqueFunction(function=setup)])




# import os

# from ament_index_python.packages import get_package_share_directory
# from launch import LaunchDescription
# from launch.actions import DeclareLaunchArgument
# from launch.conditions import IfCondition
# from launch.substitutions import LaunchConfiguration
# from launch_ros.actions import Node
# from launch_ros.parameter_descriptions import ParameterValue


# def generate_launch_description():
#     params = os.path.join(get_package_share_directory('husky_ur5_estimation'),
#                           'config', 'base_estimation.yaml')
#     world = LaunchConfiguration('world_name')
#     overrides = {
#         'profile': LaunchConfiguration('profile'),
#         'delay_mean': ParameterValue(LaunchConfiguration('delay_mean'), value_type=float),
#     }
#     return LaunchDescription([
#         DeclareLaunchArgument('world_name', default_value='warehouse'),
#         DeclareLaunchArgument('profile', default_value='constant'),
#         DeclareLaunchArgument('delay_mean', default_value='0.3'),
#         DeclareLaunchArgument('bridge_truth', default_value='true'),
#      #    Node(package='ros_gz_bridge', executable='parameter_bridge',
#      #         arguments=[['/world/', world,
#      #                     '/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V']],
#      #         remappings=[(['/world/', world, '/dynamic_pose/info'], '/truth/pose_info')],
#      #         condition=IfCondition(LaunchConfiguration('bridge_truth')),
#      #         output='screen'),

#         Node(package='ros_gz_bridge', executable='parameter_bridge',
#              arguments=['/model/husky_ur5/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V'],
#              remappings=[('/model/husky_ur5/pose', '/truth/pose_info')],
#              condition=IfCondition(LaunchConfiguration('bridge_truth')), output='screen'),
#         Node(package='husky_ur5_estimation', executable='base_sensor_sim',
#              name='base_sensor_sim', parameters=[params, overrides], output='screen'),
#         Node(package='husky_ur5_estimation', executable='base_estimator',
#              name='base_estimator', parameters=[params], output='screen'),
#     ])