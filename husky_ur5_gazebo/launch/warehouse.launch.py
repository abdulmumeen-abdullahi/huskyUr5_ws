import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node



def generate_launch_description():
    # Define package paths
    desc_pkg = get_package_share_directory('husky_ur5_description')
    gazebo_pkg = get_package_share_directory('ros_gz_sim')
    my_gazebo_pkg = get_package_share_directory('husky_ur5_gazebo')

    # File paths (Fixed: changed warehouse.world to warehouse.sdf)
    # xacro_file = os.path.join(desc_pkg, 'urdf', 'huskyur5.urdf.xacro')
    xacro_file = os.path.join(desc_pkg, 'urdf', 'husky', 'husky_a200.urdf.xacro')
    world_file = os.path.join(my_gazebo_pkg, 'worlds', 'clearpath_warehouse.sdf')

    # Add the workspace install share directory to GZ_SIM_RESOURCE_PATH so gazebo can find meshes
    set_env_var = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH',
        os.path.join(desc_pkg, '..')
    )

    # Launch Gazebo
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_pkg, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r -v 4 {world_file}'}.items()
        # launch_arguments={'gz_args': '-r -v 2 empty.sdf'}.items()
    )

    # Robot State Publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': Command(['xacro ', xacro_file]),
            'use_sim_time': True
        }]
    )

    # gazebo_spawn_entity = Node(
    #     package='ros_gz_sim',
    #     executable='create',
    #     output='screen',
    #     arguments=[
    #         '-topic', 'robot_description',
    #         '-name', 'husky_ur5',
    #         '-x', '-4.0',
    #         '-y', '1.0',
    #         '-z', '0.15',
    #     ]
    # )

    gazebo_spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'husky_ur5',
            '-x', '-1.3271',
            '-y', '0.6422',
            '-z', '0.15',
            '-Y', '-0.0145',
        ]
    )


    # Bridge for /clock from Gazebo to ROS 2
    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        output='screen'
    )

    # Spawn the Joint State Broadcaster
    joint_state_broadcaster = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager", "--switch-timeout", "20.0"],
    )

    # Spawn the Platform Velocity Controller (Matches your YAML file)
    platform_velocity_controller = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["platform_velocity_controller", "--controller-manager", "/controller_manager", "--switch-timeout", "20.0",],
    )

    return LaunchDescription([
        set_env_var,
        gazebo_launch,
        robot_state_publisher,
        gazebo_spawn_entity,
        clock_bridge,
        joint_state_broadcaster,
        platform_velocity_controller
    ])