from __future__ import annotations

from collections import deque
from math import isfinite
from pathlib import Path
from typing import Any

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs import point_cloud2
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header

from omni_safety.calibration import load_rig_calibration
from omni_safety.capture_protocol import UavPose
from omni_safety.config import load_system_config
from omni_safety.perception import Point2D, Point3D
from omni_safety.temporal_mapping import (
    RollingOccupancyMap,
    TimedPose,
    camera_ray_in_map,
    interpolate_pose,
    triangulate_temporal_rays,
)


def _stamp_ns(message: Any) -> int:
    return int(message.header.stamp.sec) * 1_000_000_000 + int(
        message.header.stamp.nanosec
    )


class _PoseBuffer:
    def __init__(self, maximum_size: int = 512) -> None:
        self._poses: deque[TimedPose] = deque(maxlen=maximum_size)

    @property
    def earliest_ns(self) -> int | None:
        return self._poses[0].timestamp_ns if self._poses else None

    @property
    def latest_ns(self) -> int | None:
        return self._poses[-1].timestamp_ns if self._poses else None

    def add(self, sample: TimedPose) -> bool:
        if self._poses and sample.timestamp_ns <= self._poses[-1].timestamp_ns:
            return False
        self._poses.append(sample)
        return True

    def at(self, timestamp_ns: int, maximum_bracket_ns: int) -> UavPose:
        for sample in self._poses:
            if sample.timestamp_ns == timestamp_ns:
                return sample.pose
        for first, second in zip(self._poses, tuple(self._poses)[1:]):
            if first.timestamp_ns < timestamp_ns < second.timestamp_ns:
                return interpolate_pose(
                    first,
                    second,
                    timestamp_ns,
                    maximum_bracket_ns=maximum_bracket_ns,
                )
        raise ValueError("image timestamp is not bracketed by odometry")


class TemporalFisheyeMapper(Node):
    """Single-fisheye temporal stereo front-end and rolling occupancy mapper."""

    def __init__(self) -> None:
        super().__init__("omni_temporal_fisheye_mapper")
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError("temporal mapper requires python3-opencv and numpy") from error
        self._cv2 = cv2
        self._np = np

        self.declare_parameter("project_root", str(Path.cwd()))
        self.declare_parameter("calibration_id", "")
        self.declare_parameter("camera_id", "fisheye_down")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("image_topic", "/omni/camera/fisheye/image_raw")
        self.declare_parameter("odometry_topic", "/omni/navigation/odometry")
        root = Path(self.get_parameter("project_root").value).resolve()
        calibration_id = str(self.get_parameter("calibration_id").value)
        if not calibration_id:
            raise RuntimeError("calibration_id is required for temporal mapping")
        camera_id = str(self.get_parameter("camera_id").value)
        calibration = load_rig_calibration(root / "config/calibration", calibration_id)
        if camera_id not in calibration.cameras:
            raise RuntimeError(f"camera {camera_id!r} is absent from calibration")
        self._camera = calibration.cameras[camera_id]
        self._config = load_system_config(root / "config/system.json")
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._maximum_pose_bracket_ns = int(
            self._config.mapping.monocular_maximum_pose_bracket_ms * 1_000_000
        )
        self._maximum_keyframe_age_ns = int(
            self._config.mapping.monocular_maximum_keyframe_age_ms * 1_000_000
        )
        self._pose_buffer = _PoseBuffer()
        self._map = RollingOccupancyMap(
            voxel_size_m=self._config.planning.voxel_size_m,
            radius_m=self._config.mapping.rolling_map_radius_m,
            free_timeout_ms=self._config.mapping.free_space_timeout_ms,
            occupied_timeout_ms=self._config.mapping.occupied_space_timeout_ms,
            maximum_voxels=self._config.planning.maximum_map_points,
        )
        self._pending_image: Image | None = None
        self._anchor_pose: UavPose | None = None
        self._anchor_stamp_ns: int | None = None
        self._anchor_pixels = None
        self._last_gray = None
        self._last_pixels = None

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odometry_topic").value),
            self._on_odometry,
            sensor_qos,
        )
        self.create_subscription(
            Image,
            str(self.get_parameter("image_topic").value),
            self._on_image,
            sensor_qos,
        )
        self._publisher = self.create_publisher(
            PointCloud2, "/omni/navigation/map", sensor_qos
        )

    def _on_odometry(self, message: Odometry) -> None:
        if message.header.frame_id != self._map_frame:
            return
        stamp_ns = _stamp_ns(message)
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        values = (
            float(position.x),
            float(position.y),
            float(position.z),
            float(orientation.x),
            float(orientation.y),
            float(orientation.z),
            float(orientation.w),
        )
        if stamp_ns <= 0 or not all(isfinite(value) for value in values):
            return
        try:
            pose = UavPose(values[:3], values[3:])
        except ValueError:
            return
        if self._pose_buffer.add(TimedPose(stamp_ns, pose)):
            self._try_process_pending()

    def _on_image(self, message: Image) -> None:
        if _stamp_ns(message) <= 0:
            return
        self._pending_image = message
        self._try_process_pending()

    def _try_process_pending(self) -> None:
        message = self._pending_image
        if message is None:
            return
        stamp_ns = _stamp_ns(message)
        earliest = self._pose_buffer.earliest_ns
        latest = self._pose_buffer.latest_ns
        if earliest is None or latest is None or stamp_ns > latest:
            return
        if stamp_ns < earliest:
            self._pending_image = None
            self.get_logger().warning("dropped image older than odometry buffer")
            return
        try:
            pose = self._pose_buffer.at(stamp_ns, self._maximum_pose_bracket_ns)
            gray = self._decode_gray(message)
        except (ValueError, RuntimeError) as error:
            self._pending_image = None
            self.get_logger().warning(f"dropped fisheye frame: {error}")
            return
        self._pending_image = None
        self._process_frame(gray, pose, stamp_ns, message.header.stamp)

    def _decode_gray(self, message: Image):
        channels_by_encoding = {
            "mono8": 1,
            "bgr8": 3,
            "rgb8": 3,
            "bgra8": 4,
            "rgba8": 4,
        }
        channels = channels_by_encoding.get(message.encoding.lower())
        if channels is None or message.height <= 0 or message.width <= 0:
            raise ValueError(f"unsupported image encoding: {message.encoding}")
        row_bytes = message.width * channels
        if message.step < row_bytes or len(message.data) < message.step * message.height:
            raise ValueError("image buffer dimensions are invalid")
        raw = self._np.frombuffer(message.data, dtype=self._np.uint8).reshape(
            message.height, message.step
        )
        packed = raw[:, :row_bytes]
        if channels == 1:
            return packed[:, : message.width].copy()
        image = packed.reshape(message.height, message.width, channels)
        if message.encoding.lower() == "bgr8":
            code = self._cv2.COLOR_BGR2GRAY
        elif message.encoding.lower() == "rgb8":
            code = self._cv2.COLOR_RGB2GRAY
        elif message.encoding.lower() == "bgra8":
            code = self._cv2.COLOR_BGRA2GRAY
        else:
            code = self._cv2.COLOR_RGBA2GRAY
        return self._cv2.cvtColor(image, code)

    def _detect_features(self, gray):
        return self._cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self._config.mapping.monocular_feature_count,
            qualityLevel=0.01,
            minDistance=7.0,
            blockSize=7,
            useHarrisDetector=False,
        )

    def _reset_keyframe(self, gray, pose: UavPose, stamp_ns: int) -> None:
        pixels = self._detect_features(gray)
        self._anchor_pose = pose
        self._anchor_stamp_ns = stamp_ns
        self._anchor_pixels = pixels
        self._last_gray = gray
        self._last_pixels = pixels

    def _process_frame(self, gray, pose: UavPose, stamp_ns: int, ros_stamp) -> None:
        if (
            self._last_gray is None
            or self._last_pixels is None
            or self._anchor_pixels is None
            or self._anchor_pose is None
            or self._anchor_stamp_ns is None
        ):
            self._reset_keyframe(gray, pose, stamp_ns)
            return
        if stamp_ns <= self._anchor_stamp_ns:
            self._reset_keyframe(gray, pose, stamp_ns)
            return

        current_pixels, forward_status, forward_error = self._cv2.calcOpticalFlowPyrLK(
            self._last_gray,
            gray,
            self._last_pixels,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                self._cv2.TERM_CRITERIA_EPS | self._cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if current_pixels is None or forward_status is None:
            self._reset_keyframe(gray, pose, stamp_ns)
            return
        backward_pixels, backward_status, _ = self._cv2.calcOpticalFlowPyrLK(
            gray,
            self._last_gray,
            current_pixels,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                self._cv2.TERM_CRITERIA_EPS | self._cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if backward_pixels is None or backward_status is None:
            self._reset_keyframe(gray, pose, stamp_ns)
            return
        forward_error = (
            forward_error.reshape(-1)
            if forward_error is not None
            else self._np.zeros(len(current_pixels))
        )
        forward_back_error = self._np.linalg.norm(
            backward_pixels.reshape(-1, 2) - self._last_pixels.reshape(-1, 2), axis=1
        )
        flat_current = current_pixels.reshape(-1, 2)
        valid = (
            (forward_status.reshape(-1) == 1)
            & (backward_status.reshape(-1) == 1)
            & (forward_error <= 20.0)
            & (forward_back_error <= 1.5)
            & (flat_current[:, 0] >= 0.0)
            & (flat_current[:, 0] < gray.shape[1])
            & (flat_current[:, 1] >= 0.0)
            & (flat_current[:, 1] < gray.shape[0])
        )
        anchor_pixels = self._anchor_pixels.reshape(-1, 2)[valid]
        current_pixels = flat_current[valid]
        minimum_tracks = self._config.mapping.monocular_minimum_tracked_features
        if len(current_pixels) < minimum_tracks:
            self._reset_keyframe(gray, pose, stamp_ns)
            return

        anchor_origin = camera_ray_in_map(
            Point2D(self._camera.model.cx, self._camera.model.cy),
            self._camera,
            self._anchor_pose,
        ).origin_map
        current_origin = camera_ray_in_map(
            Point2D(self._camera.model.cx, self._camera.model.cy), self._camera, pose
        ).origin_map
        baseline = (current_origin - anchor_origin).norm
        keyframe_age_ns = stamp_ns - self._anchor_stamp_ns
        if baseline < self._config.mapping.monocular_minimum_baseline_m:
            if keyframe_age_ns >= self._maximum_keyframe_age_ns:
                self._reset_keyframe(gray, pose, stamp_ns)
            else:
                self._anchor_pixels = anchor_pixels.reshape(-1, 1, 2)
                self._last_gray = gray
                self._last_pixels = current_pixels.reshape(-1, 1, 2)
            return

        observations = []
        for anchor_pixel, current_pixel in zip(anchor_pixels, current_pixels):
            try:
                first_ray = camera_ray_in_map(
                    Point2D(float(anchor_pixel[0]), float(anchor_pixel[1])),
                    self._camera,
                    self._anchor_pose,
                )
                second_ray = camera_ray_in_map(
                    Point2D(float(current_pixel[0]), float(current_pixel[1])),
                    self._camera,
                    pose,
                )
                observation = triangulate_temporal_rays(
                    first_ray,
                    second_ray,
                    minimum_baseline_m=self._config.mapping.monocular_minimum_baseline_m,
                    minimum_parallax_deg=self._config.mapping.monocular_minimum_parallax_deg,
                    maximum_ray_gap_m=self._config.mapping.monocular_maximum_ray_gap_m,
                    minimum_range_m=self._config.mapping.monocular_minimum_range_m,
                    maximum_range_m=self._config.mapping.monocular_maximum_range_m,
                )
                if observation is not None:
                    observations.append(observation)
            except ValueError:
                continue

        required_observations = max(12, minimum_tracks // 4)
        if len(observations) >= required_observations:
            center = Point3D(*pose.position_enu)
            self._map.integrate(observations, now_ns=stamp_ns, map_center=center)
            snapshot = self._map.snapshot(now_ns=stamp_ns)
            if snapshot and any(sample.occupancy == 0.0 for sample in snapshot):
                self._publish(snapshot, ros_stamp)
        self._reset_keyframe(gray, pose, stamp_ns)

    def _publish(self, samples, ros_stamp) -> None:
        header = Header()
        header.stamp = ros_stamp
        header.frame_id = self._map_frame
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(
                name="occupancy", offset=12, datatype=PointField.FLOAT32, count=1
            ),
        ]
        points = (
            (
                sample.center_map.x,
                sample.center_map.y,
                sample.center_map.z,
                sample.occupancy,
            )
            for sample in samples
        )
        self._publisher.publish(point_cloud2.create_cloud(header, fields, points))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TemporalFisheyeMapper()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
