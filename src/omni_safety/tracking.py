from __future__ import annotations

from dataclasses import dataclass
from math import acos, pi, sqrt
from typing import Sequence

from .perception import Point3D


def _cosine(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != len(second) or not first:
        raise ValueError("appearance embeddings must have equal non-zero dimensions")
    norm_first = sqrt(sum(value * value for value in first))
    norm_second = sqrt(sum(value * value for value in second))
    if norm_first <= 1e-12 or norm_second <= 1e-12:
        return 0.0
    return sum(a * b for a, b in zip(first, second)) / (norm_first * norm_second)


@dataclass(frozen=True)
class CameraTracklet:
    camera_id: str
    local_track_id: str
    timestamp_ns: int
    bearing_base: Point3D
    appearance: tuple[float, ...]
    confidence: float


@dataclass(frozen=True)
class GlobalAssignment:
    camera_id: str
    local_track_id: str
    global_track_id: str
    match_score: float


@dataclass
class _GlobalTrack:
    track_id: str
    last_timestamp_ns: int
    bearing_base: Point3D
    appearance: tuple[float, ...]
    last_camera_id: str


class CrossCameraTrackManager:
    """Fuse per-camera tracker IDs using spherical bearing and appearance."""

    def __init__(
        self,
        *,
        maximum_gap_ms: float = 500.0,
        maximum_bearing_angle_deg: float = 15.0,
        minimum_appearance_similarity: float = 0.50,
    ) -> None:
        self._maximum_gap_ns = int(maximum_gap_ms * 1_000_000)
        self._maximum_angle_deg = maximum_bearing_angle_deg
        self._minimum_appearance = minimum_appearance_similarity
        self._tracks: dict[str, _GlobalTrack] = {}
        self._local_to_global: dict[tuple[str, str], str] = {}
        self._next_id = 1

    def update(self, tracklets: Sequence[CameraTracklet]) -> tuple[GlobalAssignment, ...]:
        assignments = []
        # A global ID may legitimately be observed by multiple overlapping
        # cameras in the same synchronized capture. It may not be assigned to
        # two local tracks from the same camera in that capture.
        claimed_cameras: dict[str, set[str]] = {}
        for item in sorted(tracklets, key=lambda value: value.confidence, reverse=True):
            local_key = (item.camera_id, item.local_track_id)
            known = self._local_to_global.get(local_key)
            if known and known in self._tracks:
                global_id, score = known, 1.0
            else:
                global_id, score = self._best_match(item, claimed_cameras)
                if global_id is None:
                    global_id = f"global-{self._next_id:06d}"
                    self._next_id += 1
                    score = 0.0
                self._local_to_global[local_key] = global_id
            claimed_cameras.setdefault(global_id, set()).add(item.camera_id)
            self._tracks[global_id] = _GlobalTrack(
                global_id,
                item.timestamp_ns,
                item.bearing_base.normalized(),
                item.appearance,
                item.camera_id,
            )
            assignments.append(
                GlobalAssignment(item.camera_id, item.local_track_id, global_id, score)
            )
        self._expire(max((item.timestamp_ns for item in tracklets), default=0))
        return tuple(assignments)

    def _best_match(
        self, item: CameraTracklet, claimed_cameras: dict[str, set[str]]
    ) -> tuple[str | None, float]:
        best_id, best_score = None, -1.0
        ray = item.bearing_base.normalized()
        for track_id, track in self._tracks.items():
            if (
                item.camera_id in claimed_cameras.get(track_id, set())
                or track.last_camera_id == item.camera_id
            ):
                continue
            gap = item.timestamp_ns - track.last_timestamp_ns
            if gap < 0 or gap > self._maximum_gap_ns:
                continue
            dot = max(-1.0, min(1.0, ray.x * track.bearing_base.x + ray.y * track.bearing_base.y + ray.z * track.bearing_base.z))
            angle_deg = acos(dot) * 180.0 / pi
            if angle_deg > self._maximum_angle_deg:
                continue
            appearance = _cosine(item.appearance, track.appearance)
            if appearance < self._minimum_appearance:
                continue
            angular_score = 1.0 - angle_deg / self._maximum_angle_deg
            score = 0.55 * angular_score + 0.45 * appearance
            if score > best_score:
                best_id, best_score = track_id, score
        return best_id, best_score

    def _expire(self, now_ns: int) -> None:
        expired = {
            track_id
            for track_id, track in self._tracks.items()
            if now_ns - track.last_timestamp_ns > self._maximum_gap_ns
        }
        for track_id in expired:
            del self._tracks[track_id]
        self._local_to_global = {
            key: value for key, value in self._local_to_global.items() if value not in expired
        }
