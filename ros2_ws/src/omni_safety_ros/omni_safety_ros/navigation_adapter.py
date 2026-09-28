from __future__ import annotations

import time
from math import isfinite, sqrt

import rclpy
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener
from tf2_sensor_msgs.tf2_sensor_msgs import do_transform_cloud
from rclpy.time import Time


class NavigationAdapter(Node):
    """Normalize bridged D2SLAM standard messages into the onboard contract.

    The configured D2SLAM ``world`` frame is deliberately selected as this
    mission's ``map`` origin.  Body-frame point clouds are transformed through
    bridged TF before the semantic frame alias is applied.  No coordinate data
    is silently relabeled from an unexpected frame.
    """

    def __init__(self) -> None:
        super().__init__("omni_navigation_adapter")
        self.declare_parameter("input_odometry_topic", "/d2vins/odometry")
        self.declare_parameter("input_pointcloud_topic", "/depth_estimation/pointcloud")
        self.declare_parameter("source_world_frame", "world")
        self.declare_parameter("source_body_frame", "imu")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("tf_timeout_ms", 30.0)
        self.declare_parameter("forward_pointcloud", True)
        self._source_world = str(self.get_parameter("source_world_frame").value)
        self._source_body = str(self.get_parameter("source_body_frame").value)
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)
        timeout_ms = float(self.get_parameter("tf_timeout_ms").value)
        if not all(
            value and not value.startswith("/")
            for value in (
                self._source_world,
                self._source_body,
                self._map_frame,
                self._base_frame,
            )
        ):
            raise ValueError("frame names must be non-empty and have no leading slash")
        if timeout_ms <= 0.0:
            raise ValueError("tf_timeout_ms must be positive")
        self._tf_timeout = Duration(nanoseconds=int(timeout_ms * 1_000_000))
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._last_tf_warning_ns = 0

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._odometry_publisher = self.create_publisher(
            Odometry, "/omni/navigation/odometry", qos
        )
        self._map_publisher = None
        self.create_subscription(
            Odometry,
            str(self.get_parameter("input_odometry_topic").value),
            self._on_odometry,
            qos,
        )
        if bool(self.get_parameter("forward_pointcloud").value):
            self._map_publisher = self.create_publisher(
                PointCloud2, "/omni/navigation/map", qos
            )
            self.create_subscription(
                PointCloud2,
                str(self.get_parameter("input_pointcloud_topic").value),
                self._on_pointcloud,
                qos,
            )

    def _on_odometry(self, message: Odometry) -> None:
        if message.header.frame_id != self._source_world:
            self.get_logger().warning(
                f"rejected odometry frame {message.header.frame_id!r}; "
                f"expected {self._source_world!r}"
            )
            return
        if message.child_frame_id and message.child_frame_id != self._source_body:
            self.get_logger().warning(
                f"rejected odometry child frame {message.child_frame_id!r}; "
                f"expected {self._source_body!r}"
            )
            return
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        linear = message.twist.twist.linear
        angular = message.twist.twist.angular
        values = (
            position.x,
            position.y,
            position.z,
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
            linear.x,
            linear.y,
            linear.z,
            angular.x,
            angular.y,
            angular.z,
        )
        if not all(isfinite(value) for value in values):
            self.get_logger().warning("rejected non-finite bridged odometry")
            return
        quaternion_norm = sqrt(
            orientation.x**2
            + orientation.y**2
            + orientation.z**2
            + orientation.w**2
        )
        if abs(quaternion_norm - 1.0) > 0.02:
            self.get_logger().warning("rejected non-unit bridged orientation")
            return
        output = Odometry()
        output.header = message.header
        output.header.frame_id = self._map_frame
        output.child_frame_id = self._base_frame
        output.pose = message.pose
        output.twist = message.twist
        self._odometry_publisher.publish(output)

    def _on_pointcloud(self, message: PointCloud2) -> None:
        if self._map_publisher is None:
            return
        if not message.header.frame_id:
            self.get_logger().warning("rejected point cloud without a frame")
            return
        if message.header.frame_id in (self._source_world, self._map_frame):
            output = message
        else:
            try:
                transform = self._tf_buffer.lookup_transform(
                    self._source_world,
                    message.header.frame_id,
                    Time.from_msg(message.header.stamp),
                    timeout=self._tf_timeout,
                )
                output = do_transform_cloud(message, transform)
            except TransformException as error:
                now_ns = time.monotonic_ns()
                if now_ns - self._last_tf_warning_ns >= 1_000_000_000:
                    self.get_logger().warning(f"point cloud TF unavailable: {error}")
                    self._last_tf_warning_ns = now_ns
                return
        output.header.frame_id = self._map_frame
        self._map_publisher.publish(output)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = NavigationAdapter()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
