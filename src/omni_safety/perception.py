from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import acos, atan2, exp, hypot, isfinite, pi, sqrt
from typing import Mapping, Sequence

from .models import ActionScores


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float


@dataclass(frozen=True)
class Point3D:
    x: float
    y: float
    z: float

    def __sub__(self, other: "Point3D") -> "Point3D":
        return Point3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def __add__(self, other: "Point3D") -> "Point3D":
        return Point3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def scaled(self, factor: float) -> "Point3D":
        return Point3D(self.x * factor, self.y * factor, self.z * factor)

    @property
    def norm(self) -> float:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self) -> "Point3D":
        norm = self.norm
        if norm <= 1e-9:
            raise ValueError("cannot normalize a zero vector")
        return self.scaled(1.0 / norm)


@dataclass(frozen=True)
class Keypoint3D:
    point: Point3D
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("keypoint confidence must be in [0, 1]")


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("bounding box values must be finite")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("bounding box must have positive area")

    @property
    def center(self) -> Point2D:
        return Point2D((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def diagonal(self) -> float:
        return hypot(self.x2 - self.x1, self.y2 - self.y1)

    def contains(self, point: Point2D, expansion: float = 0.0) -> bool:
        pad_x = (self.x2 - self.x1) * expansion
        pad_y = (self.y2 - self.y1) * expansion
        return (
            self.x1 - pad_x <= point.x <= self.x2 + pad_x
            and self.y1 - pad_y <= point.y <= self.y2 + pad_y
        )


@dataclass(frozen=True)
class PersonDetection:
    track_id: str
    bbox: BoundingBox
    confidence: float
    left_wrist: Point2D | None = None
    right_wrist: Point2D | None = None
    camera_id: str = ""


@dataclass(frozen=True)
class ObjectDetection:
    object_id: str
    bbox: BoundingBox
    confidence: float
    label: str
    camera_id: str = ""


@dataclass(frozen=True)
class HumanObjectAssociation:
    track_id: str
    object_id: str
    label: str
    score: float


def associate_human_objects(
    people: Sequence[PersonDetection],
    objects: Sequence[ObjectDetection],
    *,
    minimum_score: float = 0.35,
) -> tuple[HumanObjectAssociation, ...]:
    """Greedy one-to-one adapter over detector and pose outputs.

    The score combines wrist proximity, expanded person containment and object
    confidence. It is a transparent baseline to compare with a learned
    human-object pair model, not a replacement for that model.
    """

    candidates: list[HumanObjectAssociation] = []
    for person in people:
        wrists = tuple(point for point in (person.left_wrist, person.right_wrist) if point)
        scale = max(person.bbox.diagonal, 1.0)
        for item in objects:
            if person.camera_id and item.camera_id and person.camera_id != item.camera_id:
                continue
            center = item.bbox.center
            if wrists:
                nearest = min(hypot(center.x - wrist.x, center.y - wrist.y) for wrist in wrists)
                hand_proximity = _clamp(1.0 - nearest / (0.35 * scale))
            else:
                hand_proximity = 0.0
            containment = 1.0 if person.bbox.contains(center, expansion=0.15) else 0.0
            score = (
                0.55 * hand_proximity
                + 0.25 * containment
                + 0.20 * _clamp(item.confidence)
            )
            if score >= minimum_score:
                candidates.append(
                    HumanObjectAssociation(person.track_id, item.object_id, item.label, score)
                )

    selected: list[HumanObjectAssociation] = []
    used_people: set[str] = set()
    used_objects: set[str] = set()
    for candidate in sorted(candidates, key=lambda value: value.score, reverse=True):
        if candidate.track_id in used_people or candidate.object_id in used_objects:
            continue
        selected.append(candidate)
        used_people.add(candidate.track_id)
        used_objects.add(candidate.object_id)
    return tuple(selected)


class TemporalActionAccumulator:
    """Per-track exponentially weighted action fusion with gap reset."""

    def __init__(self, window_ms: float = 1_200.0, reset_gap_ms: float = 500.0):
        if window_ms <= 0 or reset_gap_ms <= 0:
            raise ValueError("temporal windows must be positive")
        self._window_ns = int(window_ms * 1_000_000)
        self._reset_gap_ns = int(reset_gap_ms * 1_000_000)
        self._history: dict[str, deque[tuple[int, ActionScores]]] = defaultdict(deque)

    def update(self, track_id: str, timestamp_ns: int, scores: ActionScores) -> ActionScores:
        history = self._history[track_id]
        if history and timestamp_ns <= history[-1][0]:
            raise ValueError("action timestamps must increase per track")
        if history and timestamp_ns - history[-1][0] > self._reset_gap_ns:
            history.clear()
        history.append((timestamp_ns, scores))
        while history and timestamp_ns - history[0][0] > self._window_ns:
            history.popleft()

        tau_ns = max(self._window_ns / 3.0, 1.0)
        totals = [0.0] * 5
        total_weight = 0.0
        for sample_ns, sample in history:
            weight = exp(-(timestamp_ns - sample_ns) / tau_ns)
            total_weight += weight
            for index, value in enumerate(
                (
                    sample.neutral,
                    sample.carrying,
                    sample.pointing_like,
                    sample.aiming_like,
                    sample.unknown,
                )
            ):
                totals[index] += weight * value
        normalized = [value / total_weight for value in totals]
        return ActionScores(*normalized)

    def drop(self, track_id: str) -> None:
        self._history.pop(track_id, None)


def estimate_aim_direction(keypoints: Mapping[str, Keypoint3D]) -> tuple[Point3D, float]:
    """Estimate an arm/object pointing direction in a shared 3D frame."""

    vectors: list[tuple[Point3D, float]] = []
    for side in ("left", "right"):
        elbow = keypoints.get(f"{side}_elbow")
        wrist = keypoints.get(f"{side}_wrist")
        if elbow and wrist and min(elbow.confidence, wrist.confidence) >= 0.2:
            vector = wrist.point - elbow.point
            if vector.norm > 1e-6:
                vectors.append((vector.normalized(), min(elbow.confidence, wrist.confidence)))

    left_shoulder = keypoints.get("left_shoulder")
    right_shoulder = keypoints.get("right_shoulder")
    left_wrist = keypoints.get("left_wrist")
    right_wrist = keypoints.get("right_wrist")
    if left_shoulder and right_shoulder and left_wrist and right_wrist:
        confidence = min(
            left_shoulder.confidence,
            right_shoulder.confidence,
            left_wrist.confidence,
            right_wrist.confidence,
        )
        if confidence >= 0.2:
            shoulder_mid = (left_shoulder.point + right_shoulder.point).scaled(0.5)
            wrist_mid = (left_wrist.point + right_wrist.point).scaled(0.5)
            vector = wrist_mid - shoulder_mid
            if vector.norm > 1e-6:
                vectors.append((vector.normalized(), confidence))
    if not vectors:
        raise ValueError("insufficient confident arm keypoints")

    total_weight = sum(weight for _, weight in vectors)
    combined = Point3D(0.0, 0.0, 0.0)
    for vector, weight in vectors:
        combined = combined + vector.scaled(weight)
    coherence = _clamp(combined.norm / total_weight)
    return combined.normalized(), coherence


def alignment_probability(
    aim_direction: Point3D,
    person_to_uav: Point3D,
    *,
    full_score_angle_deg: float = 10.0,
    zero_score_angle_deg: float = 35.0,
) -> float:
    if not 0.0 <= full_score_angle_deg < zero_score_angle_deg <= 180.0:
        raise ValueError("invalid alignment angle thresholds")
    aim = aim_direction.normalized()
    target = person_to_uav.normalized()
    cosine = _clamp(aim.x * target.x + aim.y * target.y + aim.z * target.z, -1.0, 1.0)
    angle_deg = acos(cosine) * 180.0 / pi
    return _clamp((zero_score_angle_deg - angle_deg) / (zero_score_angle_deg - full_score_angle_deg))


def bearing_from_uav(uav_position: Point3D, person_position: Point3D) -> tuple[float, float]:
    delta = person_position - uav_position
    horizontal = hypot(delta.x, delta.y)
    return atan2(delta.y, delta.x), atan2(delta.z, horizontal)


@dataclass(frozen=True)
class MeiCamera:
    """Unified omnidirectional camera parameters used by OmniNxt/D2SLAM."""

    xi: float
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    def unproject(self, pixel: Point2D) -> Point3D:
        mx_distorted = (pixel.x - self.cx) / self.fx
        my_distorted = (pixel.y - self.cy) / self.fy
        mx, my = mx_distorted, my_distorted
        for _ in range(8):
            radius2 = mx * mx + my * my
            radial = self.k1 * radius2 + self.k2 * radius2 * radius2
            dx = mx * radial + self.p2 * (radius2 + 2.0 * mx * mx) + 2.0 * self.p1 * mx * my
            dy = my * radial + self.p1 * (radius2 + 2.0 * my * my) + 2.0 * self.p2 * mx * my
            mx = mx_distorted - dx
            my = my_distorted - dy
        radius2 = mx * mx + my * my
        root_term = 1.0 + (1.0 - self.xi * self.xi) * radius2
        if root_term < 0.0:
            raise ValueError("pixel is outside the valid unified-camera projection domain")
        denominator = self.xi + sqrt(root_term)
        if abs(denominator) <= 1e-12:
            raise ValueError("invalid unified-camera projection denominator")
        ray = Point3D(
            mx,
            my,
            1.0 - self.xi * (radius2 + 1.0) / denominator,
        )
        return ray.normalized()


def rotate_ray(ray: Point3D, rotation_row_major: Sequence[float]) -> Point3D:
    if len(rotation_row_major) != 9:
        raise ValueError("rotation matrix must contain 9 values")
    r = rotation_row_major
    return Point3D(
        r[0] * ray.x + r[1] * ray.y + r[2] * ray.z,
        r[3] * ray.x + r[4] * ray.y + r[5] * ray.z,
        r[6] * ray.x + r[7] * ray.y + r[8] * ray.z,
    ).normalized()
