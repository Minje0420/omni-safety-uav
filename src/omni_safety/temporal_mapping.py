from __future__ import annotations

from dataclasses import dataclass
from math import acos, floor, isfinite, sin, sqrt
from typing import Iterable, Sequence

from .calibration import CameraCalibration
from .capture_protocol import UavPose
from .perception import Point2D, Point3D, rotate_ray


def _dot(first: Point3D, second: Point3D) -> float:
    return first.x * second.x + first.y * second.y + first.z * second.z


def _distance(first: Point3D, second: Point3D) -> float:
    return (first - second).norm


def _finite_point(point: Point3D) -> bool:
    return all(isfinite(value) for value in (point.x, point.y, point.z))


def _rotate_quaternion(point: Point3D, xyzw: Sequence[float]) -> Point3D:
    x, y, z, w = xyzw
    tx = 2.0 * (y * point.z - z * point.y)
    ty = 2.0 * (z * point.x - x * point.z)
    tz = 2.0 * (x * point.y - y * point.x)
    return Point3D(
        point.x + w * tx + (y * tz - z * ty),
        point.y + w * ty + (z * tx - x * tz),
        point.z + w * tz + (x * ty - y * tx),
    )


@dataclass(frozen=True)
class CameraRay:
    origin_map: Point3D
    direction_map: Point3D

    def __post_init__(self) -> None:
        if not _finite_point(self.origin_map) or not _finite_point(self.direction_map):
            raise ValueError("camera ray must be finite")
        if abs(self.direction_map.norm - 1.0) > 1e-5:
            raise ValueError("camera ray direction must be normalized")


@dataclass(frozen=True)
class TemporalRangeObservation:
    sensor_origin_map: Point3D
    surface_point_map: Point3D
    range_m: float
    parallax_deg: float
    ray_gap_m: float


@dataclass(frozen=True)
class TimedPose:
    timestamp_ns: int
    pose: UavPose

    def __post_init__(self) -> None:
        if self.timestamp_ns < 0:
            raise ValueError("pose timestamp cannot be negative")


@dataclass(frozen=True)
class VoxelSample:
    center_map: Point3D
    occupancy: float
    observed_ns: int


@dataclass
class _VoxelEvidence:
    log_odds: float
    observed_ns: int


def camera_ray_in_map(
    pixel: Point2D,
    camera: CameraCalibration,
    pose: UavPose,
) -> CameraRay:
    """Convert one raw fisheye pixel into a map-frame ray.

    The raw Mei model is used directly.  No perspective panorama is rendered,
    which avoids both resampling loss at the fisheye boundary and an extra
    image-wide preprocessing pass.
    """

    ray_camera = camera.model.unproject(pixel)
    ray_base = rotate_ray(ray_camera, camera.rotation_camera_to_base)
    ray_map = _rotate_quaternion(ray_base, pose.orientation_xyzw).normalized()
    translation_map = _rotate_quaternion(
        camera.translation_camera_in_base_m, pose.orientation_xyzw
    )
    camera_origin = Point3D(*pose.position_enu) + translation_map
    return CameraRay(camera_origin, ray_map)


def triangulate_temporal_rays(
    first: CameraRay,
    second: CameraRay,
    *,
    minimum_baseline_m: float,
    minimum_parallax_deg: float,
    maximum_ray_gap_m: float,
    minimum_range_m: float,
    maximum_range_m: float,
) -> TemporalRangeObservation | None:
    """Triangulate a static scene point from two metric camera poses.

    Returns ``None`` for weak geometry instead of inventing a depth.  The
    closest points of the two bearing rays are used and their separation is a
    direct geometric consistency check.
    """

    limits = (
        minimum_baseline_m,
        minimum_parallax_deg,
        maximum_ray_gap_m,
        minimum_range_m,
        maximum_range_m,
    )
    if not all(isfinite(value) and value > 0.0 for value in limits):
        raise ValueError("temporal triangulation limits must be positive")
    if minimum_range_m >= maximum_range_m:
        raise ValueError("temporal triangulation range is not ordered")
    baseline = _distance(first.origin_map, second.origin_map)
    if baseline < minimum_baseline_m:
        return None

    first_direction = first.direction_map
    second_direction = second.direction_map
    cosine = max(-1.0, min(1.0, _dot(first_direction, second_direction)))
    parallax_deg = acos(cosine) * 180.0 / 3.141592653589793
    if parallax_deg < minimum_parallax_deg:
        return None

    offset = first.origin_map - second.origin_map
    cross_term = _dot(first_direction, second_direction)
    first_offset = _dot(first_direction, offset)
    second_offset = _dot(second_direction, offset)
    denominator = 1.0 - cross_term * cross_term
    if denominator <= 1e-9:
        return None
    first_distance = (cross_term * second_offset - first_offset) / denominator
    second_distance = (second_offset - cross_term * first_offset) / denominator
    if first_distance <= 0.0 or second_distance <= 0.0:
        return None

    first_point = first.origin_map + first_direction.scaled(first_distance)
    second_point = second.origin_map + second_direction.scaled(second_distance)
    ray_gap = _distance(first_point, second_point)
    if ray_gap > maximum_ray_gap_m:
        return None
    surface = (first_point + second_point).scaled(0.5)
    current_range = _distance(second.origin_map, surface)
    if not minimum_range_m <= current_range <= maximum_range_m:
        return None
    return TemporalRangeObservation(
        sensor_origin_map=second.origin_map,
        surface_point_map=surface,
        range_m=current_range,
        parallax_deg=parallax_deg,
        ray_gap_m=ray_gap,
    )


def interpolate_pose(
    first: TimedPose,
    second: TimedPose,
    timestamp_ns: int,
    *,
    maximum_bracket_ns: int,
) -> UavPose:
    """Interpolate position and quaternion at the camera capture timestamp."""

    if maximum_bracket_ns <= 0:
        raise ValueError("maximum pose bracket must be positive")
    if not first.timestamp_ns <= timestamp_ns <= second.timestamp_ns:
        raise ValueError("capture timestamp is not bracketed by odometry")
    span_ns = second.timestamp_ns - first.timestamp_ns
    if span_ns <= 0 or span_ns > maximum_bracket_ns:
        raise ValueError("odometry bracket is invalid or too wide")
    fraction = (timestamp_ns - first.timestamp_ns) / span_ns
    position = tuple(
        start + fraction * (end - start)
        for start, end in zip(first.pose.position_enu, second.pose.position_enu)
    )

    first_q = first.pose.orientation_xyzw
    second_q = second.pose.orientation_xyzw
    dot = sum(a * b for a, b in zip(first_q, second_q))
    if dot < 0.0:
        second_q = tuple(-value for value in second_q)
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        quaternion = tuple(
            start + fraction * (end - start)
            for start, end in zip(first_q, second_q)
        )
    else:
        angle = acos(dot)
        denominator = sin(angle)
        first_weight = sin((1.0 - fraction) * angle) / denominator
        second_weight = sin(fraction * angle) / denominator
        quaternion = tuple(
            first_weight * start + second_weight * end
            for start, end in zip(first_q, second_q)
        )
    magnitude = sqrt(sum(value * value for value in quaternion))
    if magnitude <= 1e-9:
        raise ValueError("interpolated quaternion is degenerate")
    normalized = tuple(value / magnitude for value in quaternion)
    return UavPose(tuple(position), normalized)  # type: ignore[arg-type]


class RollingOccupancyMap:
    """Small occupied/free/unknown voxel map for low-latency avoidance.

    Free evidence expires quickly because a moving monocular camera cannot
    keep unseen space certified.  Occupied evidence is retained longer, and
    every snapshot explicitly labels both known-free and occupied voxels so a
    consumer can treat all omitted voxels as unknown/occupied.
    """

    def __init__(
        self,
        *,
        voxel_size_m: float,
        radius_m: float,
        free_timeout_ms: float,
        occupied_timeout_ms: float,
        maximum_voxels: int,
        hit_log_odds: float = 0.85,
        miss_log_odds: float = 0.40,
        occupied_threshold: float = 0.70,
        free_threshold: float = -0.35,
    ) -> None:
        numeric = (
            voxel_size_m,
            radius_m,
            free_timeout_ms,
            occupied_timeout_ms,
            hit_log_odds,
            miss_log_odds,
            occupied_threshold,
            -free_threshold,
        )
        if not all(isfinite(value) and value > 0.0 for value in numeric):
            raise ValueError("rolling occupancy parameters must be positive")
        if free_timeout_ms > occupied_timeout_ms or maximum_voxels <= 0:
            raise ValueError("rolling occupancy bounds are invalid")
        self.voxel_size_m = voxel_size_m
        self._radius_m = radius_m
        self._free_timeout_ns = int(free_timeout_ms * 1_000_000)
        self._occupied_timeout_ns = int(occupied_timeout_ms * 1_000_000)
        self._maximum_voxels = maximum_voxels
        self._hit = hit_log_odds
        self._miss = miss_log_odds
        self._occupied_threshold = occupied_threshold
        self._free_threshold = free_threshold
        self._voxels: dict[tuple[int, int, int], _VoxelEvidence] = {}
        self._last_update_ns: int | None = None

    def _key(self, point: Point3D) -> tuple[int, int, int]:
        scale = self.voxel_size_m
        return (
            int(floor(point.x / scale)),
            int(floor(point.y / scale)),
            int(floor(point.z / scale)),
        )

    def _center(self, key: tuple[int, int, int]) -> Point3D:
        half = self.voxel_size_m / 2.0
        return Point3D(
            key[0] * self.voxel_size_m + half,
            key[1] * self.voxel_size_m + half,
            key[2] * self.voxel_size_m + half,
        )

    def _update(self, key: tuple[int, int, int], delta: float, now_ns: int) -> None:
        previous = self._voxels.get(key)
        value = delta if previous is None else previous.log_odds + delta
        self._voxels[key] = _VoxelEvidence(max(-4.0, min(4.0, value)), now_ns)

    def integrate(
        self,
        observations: Iterable[TemporalRangeObservation],
        *,
        now_ns: int,
        map_center: Point3D,
    ) -> int:
        if now_ns < 0 or not _finite_point(map_center):
            raise ValueError("map update state is invalid")
        if self._last_update_ns is not None and now_ns < self._last_update_ns:
            raise ValueError("out-of-order map update")
        integrated = 0
        step_m = self.voxel_size_m * 0.5
        for observation in observations:
            if (
                not _finite_point(observation.sensor_origin_map)
                or not _finite_point(observation.surface_point_map)
                or not isfinite(observation.range_m)
                or observation.range_m <= 0.0
            ):
                continue
            delta = observation.surface_point_map - observation.sensor_origin_map
            distance = delta.norm
            if distance <= self.voxel_size_m:
                continue
            direction = delta.scaled(1.0 / distance)
            free_limit = max(0.0, distance - 0.75 * self.voxel_size_m)
            free_keys = {
                self._key(
                    observation.sensor_origin_map
                    + direction.scaled(min(free_limit, index * step_m))
                )
                for index in range(int(free_limit / step_m) + 1)
            }
            occupied_key = self._key(observation.surface_point_map)
            free_keys.discard(occupied_key)
            for key in free_keys:
                self._update(key, -self._miss, now_ns)
            self._update(occupied_key, self._hit, now_ns)
            integrated += 1
        self._last_update_ns = now_ns
        self._prune(now_ns, map_center)
        return integrated

    def _prune(self, now_ns: int, map_center: Point3D) -> None:
        maximum_age = self._occupied_timeout_ns
        remove = [
            key
            for key, evidence in self._voxels.items()
            if now_ns - evidence.observed_ns > maximum_age
            or _distance(self._center(key), map_center) > self._radius_m
        ]
        for key in remove:
            self._voxels.pop(key, None)
        if len(self._voxels) > self._maximum_voxels:
            excess = len(self._voxels) - self._maximum_voxels
            oldest = sorted(
                self._voxels,
                key=lambda key: self._voxels[key].observed_ns,
            )[:excess]
            for key in oldest:
                self._voxels.pop(key, None)

    def snapshot(self, *, now_ns: int) -> tuple[VoxelSample, ...]:
        if now_ns < 0:
            raise ValueError("snapshot timestamp cannot be negative")
        samples = []
        for key, evidence in self._voxels.items():
            age_ns = now_ns - evidence.observed_ns
            if age_ns < 0:
                continue
            if (
                evidence.log_odds >= self._occupied_threshold
                and age_ns <= self._occupied_timeout_ns
            ):
                samples.append(VoxelSample(self._center(key), 1.0, evidence.observed_ns))
            elif (
                evidence.log_odds <= self._free_threshold
                and age_ns <= self._free_timeout_ns
            ):
                samples.append(VoxelSample(self._center(key), 0.0, evidence.observed_ns))
        return tuple(samples)

