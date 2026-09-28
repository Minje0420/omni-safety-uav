from __future__ import annotations

from dataclasses import dataclass

from .config import RemotePerceptionConfig
from .models import FrameStamp, PerceptionFreshness, ThreatObservation


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    freshness: PerceptionFreshness
    age_ms: float
    reason: str


class PerceptionGate:
    """Reject stale or reordered remote inference results on the vehicle side."""

    def __init__(self, config: RemotePerceptionConfig):
        self._config = config
        self._last_sequence = -1
        self._last_capture_id: str | None = None
        self._tracks_in_last_capture: set[str] = set()
        self._last_receive_ns: int | None = None

    @property
    def last_sequence(self) -> int:
        return self._last_sequence

    def inspect(self, observation: ThreatObservation) -> GateDecision:
        age_ms = observation.age_ms
        minimum_allowed = self._last_sequence - self._config.max_reorder_window
        same_frame = (
            observation.sequence == self._last_sequence
            and observation.capture_id == self._last_capture_id
        )
        duplicate_track = same_frame and observation.track_id in self._tracks_in_last_capture
        if observation.sequence < minimum_allowed or duplicate_track:
            return GateDecision(False, PerceptionFreshness.EXPIRED, age_ms, "reordered_sequence")
        if observation.sequence == self._last_sequence and not same_frame:
            return GateDecision(False, PerceptionFreshness.EXPIRED, age_ms, "sequence_collision")
        if age_ms > self._config.reject_after_ms:
            return GateDecision(False, PerceptionFreshness.EXPIRED, age_ms, "result_expired")

        freshness = (
            PerceptionFreshness.FRESH
            if age_ms <= self._config.degraded_after_ms
            else PerceptionFreshness.DEGRADED
        )
        if observation.sequence > self._last_sequence:
            self._last_sequence = observation.sequence
            self._last_capture_id = observation.capture_id
            self._tracks_in_last_capture = set()
        self._tracks_in_last_capture.add(observation.track_id)
        self._last_receive_ns = observation.received_monotonic_ns
        return GateDecision(True, freshness, age_ms, "accepted")

    def inspect_empty_frame(self, stamp: FrameStamp) -> GateDecision:
        """Accept an empty perception result as a heartbeat exactly once."""

        age_ms = stamp.age_ms
        minimum_allowed = self._last_sequence - self._config.max_reorder_window
        if stamp.sequence <= minimum_allowed:
            return GateDecision(False, PerceptionFreshness.EXPIRED, age_ms, "reordered_sequence")
        if age_ms > self._config.reject_after_ms:
            return GateDecision(False, PerceptionFreshness.EXPIRED, age_ms, "result_expired")
        freshness = (
            PerceptionFreshness.FRESH
            if age_ms <= self._config.degraded_after_ms
            else PerceptionFreshness.DEGRADED
        )
        self._last_sequence = stamp.sequence
        self._last_capture_id = stamp.capture_id
        self._tracks_in_last_capture = set()
        self._last_receive_ns = stamp.received_monotonic_ns
        return GateDecision(True, freshness, age_ms, "accepted_empty_frame")

    def link_freshness(self, now_ns: int) -> PerceptionFreshness:
        if self._last_receive_ns is None:
            return PerceptionFreshness.MISSING
        heartbeat_age_ms = (now_ns - self._last_receive_ns) / 1_000_000.0
        if heartbeat_age_ms > self._config.heartbeat_lost_after_ms:
            return PerceptionFreshness.EXPIRED
        if heartbeat_age_ms > self._config.heartbeat_warn_after_ms:
            return PerceptionFreshness.DEGRADED
        return PerceptionFreshness.FRESH
