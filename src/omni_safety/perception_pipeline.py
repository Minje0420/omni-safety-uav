from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Mapping, Sequence

from .models import ActionScores, ThreatObservation
from .perception import (
    Keypoint3D,
    ObjectDetection,
    PersonDetection,
    Point3D,
    TemporalActionAccumulator,
    alignment_probability,
    associate_human_objects,
    bearing_from_uav,
    estimate_aim_direction,
)


@dataclass(frozen=True)
class TrackModelOutput:
    """Canonical adapter output from MMDetection/MMPose/MMAction2/ByteTrack."""

    person: PersonDetection
    keypoints_3d: Mapping[str, Keypoint3D]
    person_position_map: Point3D
    instantaneous_actions: ActionScores
    backend_uncertainty: float


class PerceptionAssembler:
    """Build safety observations without depending on a specific ML framework."""

    def __init__(self, temporal: TemporalActionAccumulator | None = None) -> None:
        self._temporal = temporal or TemporalActionAccumulator()

    def assemble(
        self,
        *,
        capture_id: str,
        sequence: int,
        capture_monotonic_ns: int,
        received_monotonic_ns: int,
        tracks: Sequence[TrackModelOutput],
        objects: Sequence[ObjectDetection],
        uav_position_map: Point3D,
    ) -> tuple[ThreatObservation, ...]:
        associations = {
            item.track_id: item
            for item in associate_human_objects(
                [track.person for track in tracks], objects
            )
        }
        observations = []
        for track in tracks:
            person = track.person
            temporal_actions = self._temporal.update(
                person.track_id, capture_monotonic_ns, track.instantaneous_actions
            )
            association = associations.get(person.track_id)
            association_score = association.score if association else 0.0
            geometry_uncertainty = 1.0
            pose_confidence = 0.0
            alignment = 0.0
            try:
                aim_direction, coherence = estimate_aim_direction(track.keypoints_3d)
                alignment = alignment_probability(
                    aim_direction, uav_position_map - track.person_position_map
                )
                keypoint_confidences = [
                    point.confidence for point in track.keypoints_3d.values()
                ]
                pose_confidence = (
                    sum(keypoint_confidences) / len(keypoint_confidences)
                    if keypoint_confidences
                    else 0.0
                )
                geometry_uncertainty = 1.0 - coherence * pose_confidence
            except ValueError:
                pass
            distance = (uav_position_map - track.person_position_map).norm
            azimuth, elevation = bearing_from_uav(
                uav_position_map, track.person_position_map
            )
            uncertainty = max(
                0.0,
                min(1.0, max(track.backend_uncertainty, geometry_uncertainty)),
            )
            attributes = {
                "association_label": association.label if association else "none",
                "pipeline": "openmmlab-adapter-v1",
            }
            observations.append(
                ThreatObservation(
                    capture_id=capture_id,
                    sequence=sequence,
                    track_id=person.track_id,
                    capture_monotonic_ns=capture_monotonic_ns,
                    received_monotonic_ns=received_monotonic_ns,
                    actions=temporal_actions,
                    uav_alignment_probability=alignment,
                    object_association_probability=association_score,
                    distance_m=distance,
                    track_confidence=person.confidence,
                    pose_confidence=pose_confidence,
                    uncertainty=uncertainty,
                    threat_azimuth_rad=azimuth,
                    threat_elevation_rad=elevation,
                    attributes=attributes,
                    threat_position_enu=(
                        track.person_position_map.x,
                        track.person_position_map.y,
                        track.person_position_map.z,
                    ),
                )
            )
        return tuple(observations)
