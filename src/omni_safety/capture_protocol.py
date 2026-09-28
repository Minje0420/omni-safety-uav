from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from math import isfinite


MAGIC = b"OMNICAP1"
SCHEMA_VERSION = 1
MAX_HEADER_BYTES = 64 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 48 * 1024 * 1024
MAX_CAMERAS = 8
SUPPORTED_ENCODINGS = frozenset({"jpeg", "png", "webp"})
SUPPORTED_DEPTH_ENCODINGS = frozenset({"png16"})


@dataclass(frozen=True)
class UavPose:
    position_enu: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        values = self.position_enu + self.orientation_xyzw
        if not all(isfinite(value) for value in values):
            raise ValueError("UAV pose must contain finite values")
        norm_squared = sum(value * value for value in self.orientation_xyzw)
        if not 0.90 <= norm_squared <= 1.10:
            raise ValueError("UAV pose quaternion must be approximately normalized")


@dataclass(frozen=True)
class CompressedCameraFrame:
    camera_id: str
    width: int
    height: int
    encoding: str
    capture_offset_ns: int
    data: bytes

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("camera_id is required")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image dimensions must be positive")
        if self.encoding not in SUPPORTED_ENCODINGS:
            raise ValueError(f"unsupported image encoding: {self.encoding}")
        if not self.data or len(self.data) > MAX_IMAGE_BYTES:
            raise ValueError("compressed image size is invalid")


@dataclass(frozen=True)
class CompressedDepthFrame:
    """Lossless uint16 depth whose non-zero values are scaled to radial metres."""

    camera_id: str
    width: int
    height: int
    encoding: str
    capture_offset_ns: int
    meters_per_unit: float
    data: bytes

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("depth camera_id is required")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("depth dimensions must be positive")
        if self.encoding not in SUPPORTED_DEPTH_ENCODINGS:
            raise ValueError(f"unsupported depth encoding: {self.encoding}")
        if not isfinite(self.meters_per_unit) or self.meters_per_unit <= 0.0:
            raise ValueError("depth meters_per_unit must be positive and finite")
        if not self.data or len(self.data) > MAX_IMAGE_BYTES:
            raise ValueError("compressed depth size is invalid")


@dataclass(frozen=True)
class CaptureEnvelope:
    capture_id: str
    sequence: int
    capture_monotonic_ns: int
    calibration_id: str
    pose: UavPose
    odometry_quality: int
    images: tuple[CompressedCameraFrame, ...]
    depths: tuple[CompressedDepthFrame, ...] = ()

    def __post_init__(self) -> None:
        if not self.capture_id or not self.calibration_id:
            raise ValueError("capture_id and calibration_id are required")
        if self.sequence < 0 or self.capture_monotonic_ns < 0:
            raise ValueError("sequence and capture timestamp must be non-negative")
        if not 1 <= len(self.images) <= MAX_CAMERAS:
            raise ValueError(f"capture must contain 1..{MAX_CAMERAS} images")
        camera_ids = [image.camera_id for image in self.images]
        if len(set(camera_ids)) != len(camera_ids):
            raise ValueError("camera IDs must be unique within a capture")
        offsets = [image.capture_offset_ns for image in self.images]
        if max(offsets) - min(offsets) > 5_000_000:
            raise ValueError("multi-camera capture skew exceeds 5 ms")
        if sum(len(image.data) for image in self.images) > MAX_TOTAL_BYTES:
            raise ValueError("capture payload exceeds maximum size")
        if len(self.depths) > MAX_CAMERAS:
            raise ValueError(f"capture can contain at most {MAX_CAMERAS} depth frames")
        depth_ids = [depth.camera_id for depth in self.depths]
        if len(set(depth_ids)) != len(depth_ids):
            raise ValueError("depth camera IDs must be unique within a capture")
        rgb_by_id = {image.camera_id: image for image in self.images}
        for depth in self.depths:
            rgb = rgb_by_id.get(depth.camera_id)
            if rgb is None:
                raise ValueError("every depth frame must have a matching RGB camera")
            if (depth.width, depth.height) != (rgb.width, rgb.height):
                raise ValueError("depth and RGB dimensions must match")
            if abs(depth.capture_offset_ns - rgb.capture_offset_ns) > 5_000_000:
                raise ValueError("depth and RGB capture skew exceeds 5 ms")
        total_size = sum(len(image.data) for image in self.images) + sum(
            len(depth.data) for depth in self.depths
        )
        if total_size > MAX_TOTAL_BYTES:
            raise ValueError("capture payload exceeds maximum size")


def encode_capture(envelope: CaptureEnvelope) -> bytes:
    images = []
    payload = bytearray()
    for frame in envelope.images:
        images.append(
            {
                "camera_id": frame.camera_id,
                "width": frame.width,
                "height": frame.height,
                "encoding": frame.encoding,
                "capture_offset_ns": frame.capture_offset_ns,
                "length": len(frame.data),
                "crc32": zlib.crc32(frame.data),
            }
        )
        payload.extend(frame.data)
    depths = []
    for frame in envelope.depths:
        depths.append(
            {
                "camera_id": frame.camera_id,
                "width": frame.width,
                "height": frame.height,
                "encoding": frame.encoding,
                "capture_offset_ns": frame.capture_offset_ns,
                "meters_per_unit": frame.meters_per_unit,
                "length": len(frame.data),
                "crc32": zlib.crc32(frame.data),
            }
        )
        payload.extend(frame.data)
    header = json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "capture_id": envelope.capture_id,
            "sequence": envelope.sequence,
            "capture_monotonic_ns": envelope.capture_monotonic_ns,
            "calibration_id": envelope.calibration_id,
            "pose": {
                "position_enu": envelope.pose.position_enu,
                "orientation_xyzw": envelope.pose.orientation_xyzw,
            },
            "odometry_quality": envelope.odometry_quality,
            "images": images,
            "depths": depths,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if len(header) > MAX_HEADER_BYTES:
        raise ValueError("capture header exceeds maximum size")
    return MAGIC + struct.pack("!I", len(header)) + header + payload


def decode_capture(encoded: bytes) -> CaptureEnvelope:
    prefix_bytes = len(MAGIC) + 4
    if len(encoded) < prefix_bytes or encoded[: len(MAGIC)] != MAGIC:
        raise ValueError("invalid capture magic")
    header_length = struct.unpack("!I", encoded[len(MAGIC) : prefix_bytes])[0]
    if header_length <= 0 or header_length > MAX_HEADER_BYTES:
        raise ValueError("invalid capture header size")
    header_end = prefix_bytes + header_length
    if header_end > len(encoded):
        raise ValueError("truncated capture header")
    raw = json.loads(encoded[prefix_bytes:header_end])
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported capture schema")
    image_entries = raw.get("images", [])
    if not 1 <= len(image_entries) <= MAX_CAMERAS:
        raise ValueError("invalid image count")
    cursor = header_end
    images: list[CompressedCameraFrame] = []
    for entry in image_entries:
        length = int(entry["length"])
        if length <= 0 or length > MAX_IMAGE_BYTES:
            raise ValueError("invalid compressed image length")
        end = cursor + length
        if end > len(encoded):
            raise ValueError("truncated compressed image")
        data = bytes(encoded[cursor:end])
        if zlib.crc32(data) != int(entry["crc32"]):
            raise ValueError("compressed image checksum mismatch")
        images.append(
            CompressedCameraFrame(
                camera_id=str(entry["camera_id"]),
                width=int(entry["width"]),
                height=int(entry["height"]),
                encoding=str(entry["encoding"]),
                capture_offset_ns=int(entry["capture_offset_ns"]),
                data=data,
            )
        )
        cursor = end
    depth_entries = raw.get("depths", [])
    if len(depth_entries) > MAX_CAMERAS:
        raise ValueError("invalid depth image count")
    depths: list[CompressedDepthFrame] = []
    for entry in depth_entries:
        length = int(entry["length"])
        if length <= 0 or length > MAX_IMAGE_BYTES:
            raise ValueError("invalid compressed depth length")
        end = cursor + length
        if end > len(encoded):
            raise ValueError("truncated compressed depth")
        data = bytes(encoded[cursor:end])
        if zlib.crc32(data) != int(entry["crc32"]):
            raise ValueError("compressed depth checksum mismatch")
        depths.append(
            CompressedDepthFrame(
                camera_id=str(entry["camera_id"]),
                width=int(entry["width"]),
                height=int(entry["height"]),
                encoding=str(entry["encoding"]),
                capture_offset_ns=int(entry["capture_offset_ns"]),
                meters_per_unit=float(entry["meters_per_unit"]),
                data=data,
            )
        )
        cursor = end
    if cursor != len(encoded):
        raise ValueError("capture has trailing bytes")
    pose = raw["pose"]
    return CaptureEnvelope(
        capture_id=str(raw["capture_id"]),
        sequence=int(raw["sequence"]),
        capture_monotonic_ns=int(raw["capture_monotonic_ns"]),
        calibration_id=str(raw["calibration_id"]),
        pose=UavPose(
            tuple(float(value) for value in pose["position_enu"]),
            tuple(float(value) for value in pose["orientation_xyzw"]),
        ),
        odometry_quality=int(raw["odometry_quality"]),
        images=tuple(images),
        depths=tuple(depths),
    )
