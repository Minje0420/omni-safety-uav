from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    project_root = LaunchConfiguration("project_root")
    remote_endpoint = LaunchConfiguration("remote_endpoint")
    remote_key_file = LaunchConfiguration("remote_key_file")
    enable_remote = LaunchConfiguration("enable_remote_perception")
    remote_ca_file = LaunchConfiguration("remote_ca_file")
    experiment_id = LaunchConfiguration("experiment_id")
    simulation = LaunchConfiguration("simulation")
    enable_navigation_adapter = LaunchConfiguration("enable_navigation_adapter")
    enable_temporal_fisheye_mapper = LaunchConfiguration(
        "enable_temporal_fisheye_mapper"
    )
    fisheye_calibration_id = LaunchConfiguration("fisheye_calibration_id")
    fisheye_camera_id = LaunchConfiguration("fisheye_camera_id")
    fisheye_image_topic = LaunchConfiguration("fisheye_image_topic")
    forward_navigation_pointcloud = LaunchConfiguration(
        "forward_navigation_pointcloud"
    )
    navigation_odometry_topic = LaunchConfiguration("navigation_odometry_topic")
    navigation_pointcloud_topic = LaunchConfiguration("navigation_pointcloud_topic")
    return LaunchDescription(
        [
            DeclareLaunchArgument("project_root"),
            DeclareLaunchArgument("enable_remote_perception", default_value="false"),
            DeclareLaunchArgument("remote_endpoint", default_value=""),
            DeclareLaunchArgument(
                "remote_key_file",
                default_value="config/secrets/remote_perception.key",
            ),
            DeclareLaunchArgument("remote_ca_file", default_value=""),
            DeclareLaunchArgument("experiment_id", default_value=""),
            DeclareLaunchArgument("simulation", default_value="false"),
            DeclareLaunchArgument("enable_navigation_adapter", default_value="false"),
            DeclareLaunchArgument(
                "enable_temporal_fisheye_mapper", default_value="false"
            ),
            DeclareLaunchArgument("fisheye_calibration_id", default_value=""),
            DeclareLaunchArgument("fisheye_camera_id", default_value="fisheye_down"),
            DeclareLaunchArgument(
                "fisheye_image_topic", default_value="/omni/camera/fisheye/image_raw"
            ),
            DeclareLaunchArgument("forward_navigation_pointcloud", default_value="true"),
            DeclareLaunchArgument(
                "navigation_odometry_topic", default_value="/d2vins/odometry"
            ),
            DeclareLaunchArgument(
                "navigation_pointcloud_topic",
                default_value="/depth_estimation/pointcloud",
            ),
            Node(
                package="omni_safety_ros",
                executable="temporal_fisheye_mapper",
                name="omni_temporal_fisheye_mapper",
                output="screen",
                condition=IfCondition(enable_temporal_fisheye_mapper),
                parameters=[
                    {
                        "project_root": project_root,
                        "calibration_id": fisheye_calibration_id,
                        "camera_id": fisheye_camera_id,
                        "image_topic": fisheye_image_topic,
                        "odometry_topic": "/omni/navigation/odometry",
                    }
                ],
            ),
            Node(
                package="omni_safety_ros",
                executable="navigation_adapter",
                name="omni_navigation_adapter",
                output="screen",
                condition=IfCondition(enable_navigation_adapter),
                parameters=[
                    {
                        "input_odometry_topic": navigation_odometry_topic,
                        "input_pointcloud_topic": navigation_pointcloud_topic,
                        "forward_pointcloud": ParameterValue(
                            forward_navigation_pointcloud, value_type=bool
                        ),
                    }
                ],
            ),
            Node(
                package="omni_safety_ros",
                executable="remote_perception_client",
                name="omni_remote_perception_client",
                output="screen",
                condition=IfCondition(enable_remote),
                parameters=[
                    {
                        "project_root": project_root,
                        "endpoint": remote_endpoint,
                        "key_file": remote_key_file,
                        "ca_file": remote_ca_file,
                    }
                ],
            ),
            Node(
                package="omni_safety_ros",
                executable="safety_planner",
                name="omni_safety_planner",
                output="screen",
                parameters=[{"project_root": project_root}],
            ),
            Node(
                package="omni_safety_ros",
                executable="safety_supervisor",
                name="omni_safety_supervisor",
                output="screen",
                parameters=[
                    {
                        "project_root": project_root,
                        "simulation": simulation,
                        "experiment_id": experiment_id,
                    }
                ],
            ),
            Node(
                package="omni_safety_ros",
                executable="px4_command_guard",
                name="omni_px4_command_guard",
                output="screen",
                parameters=[{"project_root": project_root}],
            ),
        ]
    )
