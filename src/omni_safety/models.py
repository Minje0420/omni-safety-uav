from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Mapping


class SafetyState(str, Enum):
    NORMAL = "NORMAL"
    CAUTION = "CAUTION"
    ABORT = "ABORT"
    RECOVERY = "RECOVERY"


class PerceptionFreshness(str, Enum):
    FRESH = "FRESH"
    DEGRADED = "DEGRADED"
    EXPIRED = "EXPIRED"
    MISSING = "MISSING"


@dataclass(frozen=True)
class FrameStamp:
    capture_id: str
    sequence: int
    capture_monotonic_ns: int
    received_monotonic_ns: int

    def __post_init__(self) -> None:
        if not self.capture_id:
            raise ValueError("capture_id is required")
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")
        if self.capture_monotonic_ns < 0 or self.received_monotonic_ns < 0:
            raise ValueError("timestamps must be non-negative")
        if self.received_monotonic_ns < self.capture_monotonic_ns:
            raise ValueError("received time precedes onboard capture time")

    @property
    def age_ms(self) -> float:
        return (self.received_monotonic_ns - self.capture_monotonic_ns) / 1_000_000.0


@dataclass(frozen=True)
class ActionScores:
    neutral: float
    carrying: float
    pointing_like: float
    aiming_like: float
    unknown: float

    def __post_init__(self) -> None:
        values = (
            self.neutral,
            self.carrying,
            self.pointing_like,
            self.aiming_like,
            self.unknown,
        )
        if any(not isfinite(value) or value < 0.0 or value > 1.0 for value in values):
            raise ValueError("action scores must be finite probabilities in [0, 1]")
        if sum(values) > 1.001:
            raise ValueError("action scores must sum to at most 1")

    @property
    def threat_probability(self) -> float:
        """Aiming is stronger evidence than generic pointing."""

        return min(1.0, self.aiming_like + 0.60 * self.pointing_like)


@dataclass(frozen=True)
class ThreatObservation:
    """One remote-perception result expressed in the onboard time domain.

    ``capture_monotonic_ns`` must be copied from the frame envelope created on
    the onboard computer. Remote wall-clock timestamps are diagnostic only and
    must not be used to decide freshness.
    """

    capture_id: str
    sequence: int
    track_id: str
    capture_monotonic_ns: int
    received_monotonic_ns: int
    actions: ActionScores
    uav_alignment_probability: float
    object_association_probability: float
    distance_m: float
    track_confidence: float
    pose_confidence: float
    uncertainty: float
    threat_azimuth_rad: float = 0.0
    threat_elevation_rad: float = 0.0
    attributes: Mapping[str, str] = field(default_factory=dict)
    threat_position_enu: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        unit_values = (
            self.uav_alignment_probability,
            self.object_association_probability,
            self.track_confidence,
            self.pose_confidence,
            self.uncertainty,
        )
        if any(not isfinite(value) or value < 0.0 or value > 1.0 for value in unit_values):
            raise ValueError("confidence and uncertainty values must be in [0, 1]")
        if not self.capture_id or not self.track_id:
            raise ValueError("capture_id and track_id are required")
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")
        if self.capture_monotonic_ns < 0 or self.received_monotonic_ns < 0:
            raise ValueError("timestamps must be non-negative")
        if self.received_monotonic_ns < self.capture_monotonic_ns:
            raise ValueError("received time precedes onboard capture time")
        if not isfinite(self.distance_m) or self.distance_m < 0.0:
            raise ValueError("distance_m must be finite and non-negative")
        if not isfinite(self.threat_azimuth_rad) or not isfinite(
            self.threat_elevation_rad
        ):
            raise ValueError("threat angles must be finite")
        if self.threat_position_enu is not None and (
            len(self.threat_position_enu) != 3
            or not all(isfinite(value) for value in self.threat_position_enu)
        ):
            raise ValueError("threat_position_enu must contain three finite coordinates")

    @property
    def age_ms(self) -> float:
        return (self.received_monotonic_ns - self.capture_monotonic_ns) / 1_000_000.0

    @property
    def frame_stamp(self) -> FrameStamp:
        return FrameStamp(
            self.capture_id,
            self.sequence,
            self.capture_monotonic_ns,
            self.received_monotonic_ns,
        )


@dataclass(frozen=True)
class RiskAssessment:
    track_id: str
    danger_score: float
    caution_score: float
    action_evidence: float
    alignment_evidence: float
    association_evidence: float
    freshness: PerceptionFreshness
    observation_age_ms: float
    threat_azimuth_rad: float
    threat_elevation_rad: float
    components: Mapping[str, float]
    distance_m: float = float("inf")
    threat_position_enu: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class TransitionEvent:
    previous: SafetyState
    current: SafetyState
    monotonic_ns: int
    reason: str
    danger_score: float
    caution_score: float
