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


from launch_ros.parameter_descriptions import ParameterValue
import xacro

ARM_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
              'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']

STOWED = [0.000, -1.596, 1.545, 0.034, -1.460, 0.000]


def build_description(xacro_file, stowed):
    """Process the xacro, then overwrite the UR5 initial joint values."""
    doc = xacro.process_file(xacro_file)
    pose = dict(zip(ARM_JOINTS, stowed))
    changed = 0
    for joint in doc.getElementsByTagName('joint'):
        name = joint.getAttribute('name')
        if name not in pose:
            continue
        for si in joint.getElementsByTagName('state_interface'):
            if si.getAttribute('name') != 'position':
                continue
            for p in si.getElementsByTagName('param'):
                if p.getAttribute('name') == 'initial_value':
                    for child in list(p.childNodes):
                        p.removeChild(child)
                    p.appendChild(doc.createTextNode(str(pose[name])))
                    changed += 1
    if changed != len(ARM_JOINTS):
        raise RuntimeError('Expected 6 UR5 initial_value entries, changed %d' % changed)
    return doc.toxml()

def setup(ctx):
    est_pkg = get_package_share_directory('husky_ur5_estimation')
    desc_pkg = get_package_share_directory('husky_ur5_description')
    gazebo_pkg = get_package_share_directory('ros_gz_sim')
    my_gazebo_pkg = get_package_share_directory('husky_ur5_gazebo')

    # 
    ukf_pkg = get_package_share_directory('ukf_dt_sync')
    ukf_cfg = os.path.join(ukf_pkg, 'config', 'default_config.yaml')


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

    d_ms = 0 if prof == 'none' else round(float(dm) * 1000)
    burst_tag = f'_b{round(float(sim.get("burst_duration", 0.0)))}s' if prof == 'burst' else ''
    scenario_tag = f'{prof}_{d_ms}ms{burst_tag}'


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
    policy = LaunchConfiguration('policy').perform(ctx)
    periodic_sync_s = float(LaunchConfiguration('periodic_sync_s').perform(ctx))
    sod_delta_m = float(LaunchConfiguration('sod_delta_m').perform(ctx))
    auto = f"{policy}_{auto}_{'_'.join(tags)}"

    run_id = log.get('run_name') or auto
    out_dir = os.path.expanduser(
        log.get('out_dir', '~/Projects/huskyUr5_ws/src/experiment_results/mm_results')
    )
    ee_out_file = os.path.join(out_dir, run_id, 'ee.csv')


    meta = {
        'policy': policy,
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

    # --- Gazebo & Robot Spawn ---
    xacro_file = os.path.join(desc_pkg, 'urdf', 'huskyur5.urdf.xacro')
    description = build_description(xacro_file, STOWED)
    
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
            'robot_description': ParameterValue(description, value_type=str),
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

    arm_controller = Node(
        package='controller_manager',
        executable='spawner',
        output='screen',
        arguments=[
            'ur_arm_controller',
            '--controller-manager', '/controller_manager',
            '--switch-timeout', '20.0',
        ],
    )

    # --- Estimation & Logging Nodes (started once controller is active) ---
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
        remappings=[('/base/fix_delayed', '/base/fix_gated')],
        output='screen',
    )

    # Define delay for UKF nodes based on the profile
    ukf_delay_ms = 0 if prof == 'none' else int(round(dm * 1000))

    ukf_injector = Node(
        package='ukf_dt_sync',
        executable='injector',
        name='injector',
        parameters=[ukf_cfg, {'use_sim_time': True, 'delay_ms': ukf_delay_ms}],
        remappings=[('/joint_states', '/platform/joint_states'), ('/delayed_joint_states', '/arm/joint_states_gated')],
        output='screen',
    )

    ukf_predictor = Node(
        package='ukf_dt_sync',
        executable='ukf_predictor',
        name='ukf_predictor',
        parameters=[ukf_cfg, {'use_sim_time': True, 'delay_ms': ukf_delay_ms}],
        remappings=[('/joint_states', '/platform/joint_states'), ('/delayed_joint_states', '/arm/joint_states_gated')],
        output='screen',
    )

    ukf_logger = Node(
        package='ukf_dt_sync',
        executable='data_logger',
        name='data_logger',
        parameters=[ukf_cfg, {'use_sim_time': True, 'delay_ms': ukf_delay_ms,
                              'profile': prof, 'scenario': scenario_tag, 'seed': int(seed),
                              },
                              ],
        remappings=[('/joint_states', '/platform/joint_states'), ('/delayed_joint_states', '/arm/joint_states_gated')],
        output='screen',
    )

    logger = Node(
        package='husky_ur5_estimation',
        executable='base_logger',
        name='base_logger',
        output='screen',
        on_exit=Shutdown(),
        parameters=[
            cfg,
            {
                'run_name': run_id,
                'meta': json.dumps(meta),
                'initial_pose': init_pose,
            },
        ],
    )


    # --- Auto-Drive Command ---
    warehouse_driver = Node(
        package='husky_ur5_estimation',
        executable='warehouse_driver',
        name='warehouse_driver',
        parameters=[{'use_sim_time': True}],
        remappings=[('/platform/cmd_vel', '/platform/cmd_vel_raw')],
        output='screen',
    )

    arm_executor = Node(
        package='husky_ur5_estimation',
        executable='arm_station_executor',
        name='arm_station_executor',
        parameters=[{'use_sim_time': True}],
        output='screen',
    )


    ee_uncertainty_node = Node(
        package='husky_ur5_uncertainty',
        executable='ee_uncertainty_node',
        name='ee_uncertainty_node',
        parameters=[{
            'use_sim_time': True,
            'base_z': 0.0,
            'out_file': ee_out_file,
        }],
        output='screen',
    )


    # Update so both estimators and loggers run simultaneously:
    sync_gate_node = Node(
        package='husky_ur5_uncertainty',
        executable='sync_gate_node',
        name='sync_gate_node',
        parameters=[{
            'use_sim_time': True,
            'profile': prof,
            'delay_mean': float(dm),
            'delay_std': float(sim.get('delay_std', 0.1)),
            'burst_period': float(sim.get('burst_period', 20.0)),
            'burst_duration': float(sim.get('burst_duration', 3.0)),
            'seed': int(seed),
            'fix_sigma': float(sim.get('fix_sigma', 0.10)),
            'degraded_zone': [float(v) for v in zone],
            'zone_sigma_gain': float(z_gain),
        }],
        output='screen',
    )

    supervisor_node = Node(
        package='husky_ur5_uncertainty',
        executable='supervisor_node',
        name='supervisor_node',
        parameters=[{
            'use_sim_time': True,
            'policy': policy,
            'periodic_sync_s': periodic_sync_s,
            'sod_delta_m': sod_delta_m,
            'out_dir': os.path.join(out_dir, run_id),
        }],
        output='screen',
    )

    teach = LaunchConfiguration('teach').perform(ctx) == 'true'
    after_arm = [pose_bridge] if teach else [
        pose_bridge,
        sensor_sim,
        sync_gate_node,
        estimator,
        logger,
        ukf_predictor,
        ukf_logger,
        ee_uncertainty_node,
        supervisor_node,
        TimerAction(period=1.0, actions=[warehouse_driver, arm_executor]),
    ]


    start_arm_after_platform = RegisterEventHandler(
        OnProcessExit(target_action=platform_velocity_controller, on_exit=[arm_controller]))
    start_rest_after_arm = RegisterEventHandler(
        OnProcessExit(target_action=arm_controller, on_exit=after_arm))

    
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
        start_arm_after_platform,
        start_rest_after_arm,
        cleanup_gazebo,
    ]



def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=''),
        DeclareLaunchArgument('teach', default_value='false'),
        DeclareLaunchArgument('policy', default_value='uncertainty_aware'),
        DeclareLaunchArgument('periodic_sync_s', default_value='2.5'),
        DeclareLaunchArgument('sod_delta_m', default_value='0.35'),
        OpaqueFunction(function=setup),
    ])

    