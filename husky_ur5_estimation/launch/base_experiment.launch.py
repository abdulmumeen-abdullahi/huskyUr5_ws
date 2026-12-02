"""End-to-end launch file for automated Husky base EKF simulation experiments."""
from datetime import datetime
import json
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
    TimerAction,
    ExecuteProcess,
)
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
import yaml


def setup(ctx):
    est_pkg = get_package_share_directory('husky_ur5_estimation')
    desc_pkg = get_package_share_directory('husky_ur5_description')
    gazebo_pkg = get_package_share_directory('ros_gz_sim')
    my_gazebo_pkg = get_package_share_directory('husky_ur5_gazebo')

    cfg = LaunchConfiguration('config').perform(ctx) or os.path.join(
        est_pkg, 'config', 'base_estimation.yaml'
    )

    with open(cfg) as f:
        y = yaml.safe_load(f)
    sim = y['base_sensor_sim']['ros__parameters']
    est = y['base_estimator']['ros__parameters']
    log = y['base_logger']['ros__parameters']

    # --- Build run metadata & auto run_name ---
    prof = sim.get('profile', 'constant')
    dm, seed = sim.get('delay_mean', 0.3), sim.get('seed', 1)
    if prof == 'none':
        auto = f'none_s{seed}'
    elif prof == 'constant':
        auto = f'constant_d{round(dm * 1000)}ms_s{seed}'
    elif prof == 'jitter':
        auto = f'jitter_d{round(dm * 1000)}ms_std{round(sim.get("delay_std", 0.1) * 1000)}ms_s{seed}'
    else:
        auto = (
            f'burst_p{sim.get("burst_period", 20.0)}'
            f'_b{sim.get("burst_duration", 3.0)}'
            f'_d{round(dm * 1000)}ms_s{seed}'
        )

    drop = sim.get('drop_prob', 0.0)
    out_p = sim.get('outlier_prob', 0.0)
    out_s = sim.get('outlier_scale', 1.0)
    zone = sim.get('degraded_zone', [0.0, 0.0, 0.0, 0.0])
    z_gain = sim.get('zone_sigma_gain', 4.0)
    init_pose = est.get('initial_pose', [-4.0, 1.0, 0.0])

    tags = []
    if drop > 0:
        tags.append(f'drop{drop}')
    if out_p > 0:
        tags.append(f'out{out_p}x{out_s}')
    if any(v != 0.0 for v in zone):
        tags.append(f'zone{z_gain}')
    tags.append(datetime.now().strftime('%Y%m%d_%H%M%S'))
    auto = f"{auto}_{'_'.join(tags)}"

    meta = {
        'profile': prof,
        'delay_mean': dm,
        'delay_std': sim.get('delay_std', 0.1),
        'burst_period': sim.get('burst_period', 20.0),
        'burst_duration': sim.get('burst_duration', 3.0),
        'seed': seed,
        'drop_prob': drop,
        'fix_rate': sim.get('fix_rate', 5.0),
        'fix_sigma': sim.get('fix_sigma', 0.1),
        'odom_sigma_v': sim.get('odom_sigma_v', 0.02),
        'odom_sigma_w': sim.get('odom_sigma_w', 0.02),
        'odom_scale_v': sim.get('odom_scale_v', 0.03),
        'odom_scale_w': sim.get('odom_scale_w', 0.03),
        'odom_bias_w': sim.get('odom_bias_w', 0.005),
        'degraded_zone': zone,
        'zone_sigma_gain': z_gain,
        'outlier_prob': out_p,
        'outlier_scale': out_s,
        'sigma_v': est.get('sigma_v'),
        'sigma_w': est.get('sigma_w'),
        'buffer_s': est.get('buffer_s'),
        'initial_pose': init_pose,
    }

    # --- 1. Gazebo & Robot Spawn ---
    xacro_file = os.path.join(desc_pkg, 'urdf', 'husky', 'husky_a200.urdf.xacro')
    world_file = os.path.join(my_gazebo_pkg, 'worlds', 'clearpath_warehouse.sdf')

    set_env_var = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', os.path.join(desc_pkg, '..')
    )

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_pkg, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r -v 4 {world_file}'}.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': Command(['xacro ', xacro_file]),
            'use_sim_time': True,
        }],
    )

    # Spawn pose automatically matches `initial_pose` from base_estimation.yaml
    gazebo_spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'husky_ur5',
            '-x', str(init_pose[0]),
            '-y', str(init_pose[1]),
            '-z', '0.15',
            '-Y', str(init_pose[2]),
        ],
    )

    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        output='screen',
    )

    joint_state_broadcaster = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'joint_state_broadcaster',
            '--controller-manager', '/controller_manager',
            '--switch-timeout', '20.0',
        ],
    )

    platform_velocity_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'platform_velocity_controller',
            '--controller-manager', '/controller_manager',
            '--switch-timeout', '20.0',
        ],
    )

    # --- 2. Estimation & Logging Nodes (started once controller is active) ---
    pose_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['/model/husky_ur5/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V'],
        remappings=[('/model/husky_ur5/pose', '/truth/pose_info')],
        output='screen',
    )

    sensor_sim = Node(
        package='husky_ur5_estimation',
        executable='base_sensor_sim',
        name='base_sensor_sim',
        parameters=[cfg],
        output='screen',
    )

    estimator = Node(
        package='husky_ur5_estimation',
        executable='base_estimator',
        name='base_estimator',
        parameters=[cfg],
        output='screen',
    )

    logger = Node(
        package='husky_ur5_estimation',
        executable='base_logger',
        name='base_logger',
        output='screen',
        on_exit=Shutdown(),  # Terminates Gazebo, bridges, estimators & cmd_vel on completion
        parameters=[
            cfg,
            {
                'run_name': log.get('run_name') or auto,
                'meta': json.dumps(meta),
                'initial_pose': init_pose,
            },
        ],
    )

    # --- 3. Auto-Drive Command ---
    warehouse_driver = Node(
        package='husky_ur5_estimation',
        executable='warehouse_driver',
        name='warehouse_driver',
        parameters=[{'use_sim_time': True}],
        output='screen',
        )

    start_estimation_after_controllers = RegisterEventHandler(
        OnProcessExit(
            target_action=platform_velocity_controller,
            on_exit=[
                pose_bridge,
                sensor_sim,
                estimator,
                logger,
                TimerAction(period=1.0, actions=[warehouse_driver]),
            ],
        )
    )

    cleanup_gazebo = RegisterEventHandler(
        OnShutdown(
            on_shutdown=[
                ExecuteProcess(cmd=['pkill', '-9', '-f', 'gz sim']),
            ]
        )
        )


    return [
        set_env_var,
        gazebo_launch,
        robot_state_publisher,
        gazebo_spawn_entity,
        clock_bridge,
        joint_state_broadcaster,
        platform_velocity_controller,
        start_estimation_after_controllers,
        cleanup_gazebo,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=''),
        OpaqueFunction(function=setup),
    ])
