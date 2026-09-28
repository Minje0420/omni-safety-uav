from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable

from .models import ActionScores, FrameStamp, ThreatObservation


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class DecodedPerceptionResult:
    stamp: FrameStamp
    observations: tuple[ThreatObservation, ...]
    remote_started_ns: int | None
    remote_finished_ns: int | None


def encode_perception_result(
    stamp: FrameStamp,
    observations: Iterable[ThreatObservation],
    *,
    remote_started_ns: int | None = None,
    remote_finished_ns: int | None = None,
) -> bytes:
    threats = tuple(observations)
    for observation in threats:
        if observation.frame_stamp != stamp:
            raise ValueError("all observations must belong to the supplied frame")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "capture_id": stamp.capture_id,
        "sequence": stamp.sequence,
        "capture_monotonic_ns": stamp.capture_monotonic_ns,
        "remote_started_ns": remote_started_ns,
        "remote_finished_ns": remote_finished_ns,
        "threats": [
            {
                "track_id": item.track_id,
                "actions": {
                    "neutral": item.actions.neutral,
                    "carrying": item.actions.carrying,
                    "pointing_like": item.actions.pointing_like,
                    "aiming_like": item.actions.aiming_like,
                    "unknown": item.actions.unknown,
                },
                "uav_alignment_probability": item.uav_alignment_probability,
                "object_association_probability": item.object_association_probability,
                "distance_m": item.distance_m,
                "track_confidence": item.track_confidence,
                "pose_confidence": item.pose_confidence,
                "uncertainty": item.uncertainty,
                "threat_azimuth_rad": item.threat_azimuth_rad,
                "threat_elevation_rad": item.threat_elevation_rad,
                "threat_position_enu": item.threat_position_enu,
                "attributes": dict(item.attributes),
            }
            for item in threats
        ],
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def decode_perception_result(
    encoded: bytes | str,
    *,
    received_monotonic_ns: int,
) -> DecodedPerceptionResult:
    raw: dict[str, Any] = json.loads(encoded)
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported perception result schema")
    stamp = FrameStamp(
        capture_id=str(raw["capture_id"]),
        sequence=int(raw["sequence"]),
        capture_monotonic_ns=int(raw["capture_monotonic_ns"]),
        received_monotonic_ns=received_monotonic_ns,
    )
    observations = []
    seen_track_ids: set[str] = set()
    for item in raw["threats"]:
        track_id = str(item["track_id"])
        if track_id in seen_track_ids:
            raise ValueError(f"duplicate track_id in perception frame: {track_id}")
        seen_track_ids.add(track_id)
        actions = ActionScores(**item["actions"])
        observations.append(
            ThreatObservation(
                capture_id=stamp.capture_id,
                sequence=stamp.sequence,
                track_id=track_id,
                capture_monotonic_ns=stamp.capture_monotonic_ns,
                received_monotonic_ns=stamp.received_monotonic_ns,
                actions=actions,
                uav_alignment_probability=float(item["uav_alignment_probability"]),
                object_association_probability=float(item["object_association_probability"]),
                distance_m=float(item["distance_m"]),
                track_confidence=float(item["track_confidence"]),
                pose_confidence=float(item["pose_confidence"]),
                uncertainty=float(item["uncertainty"]),
                threat_azimuth_rad=float(item.get("threat_azimuth_rad", 0.0)),
                threat_elevation_rad=float(item.get("threat_elevation_rad", 0.0)),
                attributes={str(k): str(v) for k, v in item.get("attributes", {}).items()},
                threat_position_enu=(
                    tuple(float(value) for value in item["threat_position_enu"])
                    if item.get("threat_position_enu") is not None
                    else None
                ),
            )
        )
    return DecodedPerceptionResult(
        stamp=stamp,
        observations=tuple(observations),
        remote_started_ns=_optional_int(raw.get("remote_started_ns")),
        remote_finished_ns=_optional_int(raw.get("remote_finished_ns")),
    )


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)
