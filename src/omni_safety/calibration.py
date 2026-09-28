from __future__ import annotations

import json
import re
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
from statistics import median
from typing import Mapping, Sequence

from .capture_protocol import UavPose
from .perception import Keypoint3D, MeiCamera, Point2D, Point3D


CALIBRATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    model: MeiCamera
    rotation_camera_to_base: tuple[float, ...]
    translation_camera_in_base_m: Point3D

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("camera_id is required")
        if len(self.rotation_camera_to_base) != 9:
            raise ValueError("camera rotation must contain nine values")
        if not all(isfinite(value) for value in self.rotation_camera_to_base):
            raise ValueError("camera rotation must be finite")
        _validate_rotation(self.rotation_camera_to_base)
        translation = self.translation_camera_in_base_m
        if not all(isfinite(value) for value in (translation.x, translation.y, translation.z)):
            raise ValueError("camera translation must be finite")


@dataclass(frozen=True)
class RigCalibration:
    calibration_id: str
    cameras: Mapping[str, CameraCalibration]

    def __post_init__(self) -> None:
        if not CALIBRATION_ID.fullmatch(self.calibration_id):
            raise ValueError("invalid calibration_id")
        if not self.cameras:
            raise ValueError("rig calibration requires at least one camera")
        if any(key != camera.camera_id for key, camera in self.cameras.items()):
            raise ValueError("camera mapping key does not match camera_id")


def _validate_rotation(values: Sequence[float], tolerance: float = 0.02) -> None:
    rows = (values[0:3], values[3:6], values[6:9])
    for row in rows:
        norm = sqrt(sum(value * value for value in row))
        if abs(norm - 1.0) > tolerance:
            raise ValueError("camera rotation is not orthonormal")
    for first, second in ((rows[0], rows[1]), (rows[0], rows[2]), (rows[1], rows[2])):
        if abs(sum(a * b for a, b in zip(first, second))) > tolerance:
            raise ValueError("camera rotation is not orthonormal")
    determinant = (
        values[0] * (values[4] * values[8] - values[5] * values[7])
        - values[1] * (values[3] * values[8] - values[5] * values[6])
        + values[2] * (values[3] * values[7] - values[4] * values[6])
    )
    if abs(determinant - 1.0) > 2.0 * tolerance:
        raise ValueError("camera rotation determinant must be +1")


def _point(raw: Sequence[float], name: str) -> Point3D:
    if len(raw) != 3:
        raise ValueError(f"{name} must contain three coordinates")
    return Point3D(*(float(value) for value in raw))


def load_rig_calibration(
    calibration_directory: str | Path,
    calibration_id: str,
) -> RigCalibration:
    directory = Path(calibration_directory).resolve()
    if not CALIBRATION_ID.fullmatch(calibration_id):
        raise ValueError("invalid calibration_id")
    path = (directory / f"{calibration_id}.json").resolve()
    if not path.is_relative_to(directory):
        raise ValueError("calibration path escapes registry")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1 or raw.get("calibration_id") != calibration_id:
        raise ValueError("calibration schema or identity mismatch")
    cameras: dict[str, CameraCalibration] = {}
    for camera_id, item in raw.get("cameras", {}).items():
        if not CALIBRATION_ID.fullmatch(camera_id):
            raise ValueError("invalid camera_id in calibration")
        if item.get("model") != "mei":
            raise ValueError("only the Mei unified camera model is supported")
        intrinsics = item["intrinsics"]
        distortion = item.get("distortion", {})
        cameras[camera_id] = CameraCalibration(
            camera_id=camera_id,
            model=MeiCamera(
                xi=float(intrinsics["xi"]),
                fx=float(intrinsics["fx"]),
                fy=float(intrinsics["fy"]),
                cx=float(intrinsics["cx"]),
                cy=float(intrinsics["cy"]),
                k1=float(distortion.get("k1", 0.0)),
                k2=float(distortion.get("k2", 0.0)),
                p1=float(distortion.get("p1", 0.0)),
                p2=float(distortion.get("p2", 0.0)),
            ),
            rotation_camera_to_base=tuple(
                float(value) for value in item["rotation_camera_to_base"]
            ),
            translation_camera_in_base_m=_point(
                item["translation_camera_in_base_m"],
                "translation_camera_in_base_m",
            ),
        )
    return RigCalibration(calibration_id, cameras)


def sample_radial_depth_m(
    values: Sequence[int],
    *,
    width: int,
    height: int,
    pixel: Point2D,
    meters_per_unit: float,
    radius: int = 2,
) -> float:
    if width <= 0 or height <= 0 or len(values) != width * height:
        raise ValueError("depth raster dimensions do not match values")
    if not isfinite(meters_per_unit) or meters_per_unit <= 0.0:
        raise ValueError("meters_per_unit must be positive and finite")
    if radius < 0:
        raise ValueError("depth sampling radius cannot be negative")
    center_x, center_y = int(round(pixel.x)), int(round(pixel.y))
    samples = []
    for y in range(max(0, center_y - radius), min(height, center_y + radius + 1)):
        for x in range(max(0, center_x - radius), min(width, center_x + radius + 1)):
            value = int(values[y * width + x])
            if value > 0:
                samples.append(value * meters_per_unit)
    if not samples:
        raise ValueError("no valid metric depth near pixel")
    return float(median(samples))


def _rotate_matrix(point: Point3D, rotation: Sequence[float]) -> Point3D:
    return Point3D(
        rotation[0] * point.x + rotation[1] * point.y + rotation[2] * point.z,
        rotation[3] * point.x + rotation[4] * point.y + rotation[5] * point.z,
        rotation[6] * point.x + rotation[7] * point.y + rotation[8] * point.z,
    )


def _rotate_quaternion(point: Point3D, xyzw: Sequence[float]) -> Point3D:
    x, y, z, w = xyzw
    # q * p * q^-1, expanded to avoid framework dependencies.
    tx = 2.0 * (y * point.z - z * point.y)
    ty = 2.0 * (z * point.x - x * point.z)
    tz = 2.0 * (x * point.y - y * point.x)
    return Point3D(
        point.x + w * tx + (y * tz - z * ty),
        point.y + w * ty + (z * tx - x * tz),
        point.z + w * tz + (x * ty - y * tx),
    )


def pixel_depth_to_map(
    pixel: Point2D,
    radial_depth_m: float,
    camera: CameraCalibration,
    pose: UavPose,
) -> Point3D:
    if not isfinite(radial_depth_m) or radial_depth_m <= 0.0:
        raise ValueError("radial depth must be positive and finite")
    point_camera = camera.model.unproject(pixel).scaled(radial_depth_m)
    rotated = _rotate_matrix(point_camera, camera.rotation_camera_to_base)
    point_base = rotated + camera.translation_camera_in_base_m
    point_map_delta = _rotate_quaternion(point_base, pose.orientation_xyzw)
    position = Point3D(*pose.position_enu)
    return position + point_map_delta


def keypoints_to_map(
    keypoints: Mapping[str, tuple[Point2D, float]],
    depth_values: Sequence[int],
    *,
    width: int,
    height: int,
    meters_per_unit: float,
    camera: CameraCalibration,
    pose: UavPose,
    minimum_confidence: float,
) -> dict[str, Keypoint3D]:
    result: dict[str, Keypoint3D] = {}
    for name, (pixel, confidence) in keypoints.items():
        if confidence < minimum_confidence:
            continue
        try:
            radial_depth = sample_radial_depth_m(
                depth_values,
                width=width,
                height=height,
                pixel=pixel,
                meters_per_unit=meters_per_unit,
            )
            result[name] = Keypoint3D(
                pixel_depth_to_map(pixel, radial_depth, camera, pose),
                confidence,
            )
        except ValueError:
            continue
    return result
