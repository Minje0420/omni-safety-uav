from __future__ import annotations

import time
from pathlib import Path
from threading import Lock

import rclpy
from omni_safety.buffering import LatestFrameBuffer
from omni_safety.capture_protocol import (
    CaptureEnvelope,
    CompressedCameraFrame,
    CompressedDepthFrame,
    UavPose,
)
from omni_safety.config import load_system_config
from omni_safety.paths import ProjectPaths
from omni_safety.protocol import DecodedPerceptionResult
from omni_safety.remote_transport import RemoteInferenceWorker, RemotePerceptionClient
from omni_safety_interfaces.msg import CaptureEnvelope as CaptureEnvelopeMsg
from omni_safety_interfaces.msg import ThreatObservation as ThreatObservationMsg
from omni_safety_interfaces.msg import ThreatObservationArray
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy


class RemotePerceptionClientNode(Node):
    """Onboard network adapter; it has no flight-command publisher."""

    def __init__(self) -> None:
        super().__init__("omni_remote_perception_client")
        self.declare_parameter("project_root", str(Path.cwd()))
        self.declare_parameter("endpoint", "")
        self.declare_parameter("key_file", "config/secrets/remote_perception.key")
        self.declare_parameter("ca_file", "")
        root = Path(self.get_parameter("project_root").value).resolve()
        ProjectPaths(root).create_all()
        endpoint = str(self.get_parameter("endpoint").value)
        if not endpoint:
            raise ValueError("remote perception endpoint is required")
        key_path = (root / str(self.get_parameter("key_file").value)).resolve()
        if not key_path.is_relative_to(root):
            raise ValueError("remote key must be stored inside the project")
        key = key_path.read_bytes().strip()
        ca_value = str(self.get_parameter("ca_file").value)
        ca_path = None
        if ca_value:
            resolved_ca = (root / ca_value).resolve()
            if not resolved_ca.is_relative_to(root):
                raise ValueError("remote CA file must be stored inside the project")
            ca_path = str(resolved_ca)
        config = load_system_config(root / "config/system.json")
        client = RemotePerceptionClient(
            endpoint,
            key,
            timeout_s=config.remote_perception.reject_after_ms / 1000.0,
            ca_file=ca_path,
        )
        self._results: LatestFrameBuffer[DecodedPerceptionResult] = LatestFrameBuffer()
        self._error_lock = Lock()
        self._last_error: str | None = None
        self._worker = RemoteInferenceWorker(
            client,
            config.remote_perception,
            lambda result: self._results.put(result.stamp.sequence, result),
            self._on_remote_error,
        )
        self._worker.start()

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(
            CaptureEnvelopeMsg, "/omni/capture/envelope", self._on_capture, qos
        )
        self._publisher = self.create_publisher(
            ThreatObservationArray, "/omni/perception/threats", qos
        )
        self._timer = self.create_timer(
            1.0 / config.loops.risk_evaluation_hz, self._publish_latest
        )

    def _on_remote_error(self, error: Exception) -> None:
        # Called by the one-in-flight worker. Logging is deferred to the ROS timer.
        with self._error_lock:
            self._last_error = f"{type(error).__name__}: {error}"

    def _on_capture(self, message: CaptureEnvelopeMsg) -> None:
        if message.schema_version != message.SCHEMA_VERSION:
            self.get_logger().error("rejected capture with unknown schema")
            return
        images = []
        depths = []
        try:
            for stream in message.streams:
                if stream.is_depth:
                    depths.append(
                        CompressedDepthFrame(
                            camera_id=stream.camera_id,
                            width=int(stream.width),
                            height=int(stream.height),
                            encoding=stream.encoding,
                            capture_offset_ns=int(stream.capture_offset_ns),
                            meters_per_unit=float(stream.meters_per_unit),
                            data=bytes(stream.data),
                        )
                    )
                else:
                    images.append(
                        CompressedCameraFrame(
                            camera_id=stream.camera_id,
                            width=int(stream.width),
                            height=int(stream.height),
                            encoding=stream.encoding,
                            capture_offset_ns=int(stream.capture_offset_ns),
                            data=bytes(stream.data),
                        )
                    )
            pose = message.pose_enu
            capture = CaptureEnvelope(
                capture_id=message.capture_id,
                sequence=int(message.sequence),
                capture_monotonic_ns=int(message.capture_monotonic_ns),
                calibration_id=message.calibration_id,
                pose=UavPose(
                    (pose.position.x, pose.position.y, pose.position.z),
                    (
                        pose.orientation.x,
                        pose.orientation.y,
                        pose.orientation.z,
                        pose.orientation.w,
                    ),
                ),
                odometry_quality=int(message.odometry_quality),
                images=tuple(images),
                depths=tuple(depths),
            )
        except (TypeError, ValueError) as error:
            self.get_logger().warning(f"rejected invalid capture: {error}")
            return
        if not self._worker.submit(capture):
            self.get_logger().warning("rejected reordered capture before network dispatch")

    def _publish_latest(self) -> None:
        with self._error_lock:
            last_error = self._last_error
            self._last_error = None
        if last_error is not None:
            self.get_logger().warning(f"remote perception failed: {last_error}")
        item = self._results.take()
        if item is None:
            return
        _, result = item
        output = ThreatObservationArray()
        output.header.stamp = self.get_clock().now().to_msg()
        output.schema_version = output.SCHEMA_VERSION
        output.capture_id = result.stamp.capture_id
        output.sequence = result.stamp.sequence
        output.capture_monotonic_ns = result.stamp.capture_monotonic_ns
        output.remote_started_ns = result.remote_started_ns or 0
        output.remote_finished_ns = result.remote_finished_ns or 0
        for observation in result.observations:
            item = ThreatObservationMsg()
            item.track_id = observation.track_id
            item.neutral = observation.actions.neutral
            item.carrying = observation.actions.carrying
            item.pointing_like = observation.actions.pointing_like
            item.aiming_like = observation.actions.aiming_like
            item.unknown = observation.actions.unknown
            item.uav_alignment_probability = observation.uav_alignment_probability
            item.object_association_probability = observation.object_association_probability
            item.distance_m = observation.distance_m
            item.track_confidence = observation.track_confidence
            item.pose_confidence = observation.pose_confidence
            item.uncertainty = observation.uncertainty
            item.threat_azimuth_rad = observation.threat_azimuth_rad
            item.threat_elevation_rad = observation.threat_elevation_rad
            if observation.threat_position_enu is not None:
                item.threat_position_enu.x = observation.threat_position_enu[0]
                item.threat_position_enu.y = observation.threat_position_enu[1]
                item.threat_position_enu.z = observation.threat_position_enu[2]
                item.threat_position_valid = True
            item.attribute_keys = list(observation.attributes.keys())
            item.attribute_values = list(observation.attributes.values())
            output.threats.append(item)
        self._publisher.publish(output)

    def destroy_node(self) -> None:
        self._worker.close()
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = RemotePerceptionClientNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
