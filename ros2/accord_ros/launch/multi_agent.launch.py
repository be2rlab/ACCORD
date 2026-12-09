"""Launch two namespaced ACCORD agent nodes alongside the centralized multi-agent coordinator."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    accord_root = LaunchConfiguration('accord_root')
    session_id = LaunchConfiguration('session_id')
    rig_config = LaunchConfiguration('rig_config')
    model = LaunchConfiguration('model')

    return LaunchDescription([
        DeclareLaunchArgument('accord_root', default_value='/workspace'),
        DeclareLaunchArgument('session_id', default_value='live_session'),
        DeclareLaunchArgument('rig_config', default_value='config/euroc/estimator_config.yaml'),
        DeclareLaunchArgument('model', default_value='thirdparty/da3_weights/base'),
        Node(
            package='accord_ros',
            executable='accord_node',
            name='accord_robot_01',
            namespace='robot_01',
            parameters=[{
                'accord_root': accord_root,
                'session_id': session_id,
                'agent_id': 'robot_01',
                'rig_config': rig_config,
                'model': model,
                'namespace_frames': True,
                'publish_submap_summary': True,
                'image_topic': '/robot_01/cam0/image_raw',
                'imu_topic': '/robot_01/imu0',
                'odometry_topic': '/robot_01/accord/odometry',
                'pointcloud_topic': '/robot_01/accord/points',
            }],
        ),
        Node(
            package='accord_ros',
            executable='accord_node',
            name='accord_robot_02',
            namespace='robot_02',
            parameters=[{
                'accord_root': accord_root,
                'session_id': session_id,
                'agent_id': 'robot_02',
                'rig_config': rig_config,
                'model': model,
                'namespace_frames': True,
                'publish_submap_summary': True,
                'image_topic': '/robot_02/cam0/image_raw',
                'imu_topic': '/robot_02/imu0',
                'odometry_topic': '/robot_02/accord/odometry',
                'pointcloud_topic': '/robot_02/accord/points',
            }],
        ),
        Node(
            package='accord_ros',
            executable='accord_coordinator',
            name='accord_coordinator',
            parameters=[{
                'accord_root': accord_root,
                'session_id': session_id,
                'reference_agent_id': 'robot_01',
            }],
        ),
    ])
