from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .config import LoopConfig
from .models import SafetyState


class DetectionMode(str, Enum):
    NORMAL = "NORMAL"
    CANDIDATE = "CANDIDATE"
    THREAT = "THREAT"


@dataclass(frozen=True)
class DueTasks:
    base_control: bool
    detection_dispatch: bool
    risk_evaluation: bool
    avoidance_planning: bool
    detection_mode: DetectionMode
    detection_rate_hz: float


class MultiRateScheduler:
    """Deterministic scheduler for independent control and perception loops."""

    def __init__(self, config: LoopConfig, start_ns: int = 0):
        frequencies = {
            "base_control": config.base_control_hz,
            "risk_evaluation": config.risk_evaluation_hz,
            "avoidance_planning": config.avoidance_hz,
        }
        self._periods = {name: int(1_000_000_000 / hz) for name, hz in frequencies.items()}
        self._next = {name: start_ns for name in frequencies}
        self._detection_rates = {
            DetectionMode.NORMAL: config.detection_normal_hz,
            DetectionMode.CANDIDATE: config.detection_candidate_hz,
            DetectionMode.THREAT: config.detection_threat_hz,
        }
        self._detection_mode = DetectionMode.NORMAL
        self._next["detection_dispatch"] = start_ns
        self._last_detection_ns: int | None = None

    def _due(self, name: str, now_ns: int) -> bool:
        if now_ns < self._next[name]:
            return False
        period = self._periods[name]
        skipped = max(1, (now_ns - self._next[name]) // period + 1)
        self._next[name] += skipped * period
        return True

    @staticmethod
    def _mode_for(state: SafetyState, threat_candidate: bool) -> DetectionMode:
        if state in (SafetyState.CAUTION, SafetyState.ABORT):
            return DetectionMode.THREAT
        if state is SafetyState.RECOVERY or threat_candidate:
            return DetectionMode.CANDIDATE
        return DetectionMode.NORMAL

    def _set_detection_mode(self, mode: DetectionMode, now_ns: int) -> None:
        if mode is self._detection_mode:
            return
        previous_rate = self._detection_rates[self._detection_mode]
        next_rate = self._detection_rates[mode]
        self._detection_mode = mode
        if next_rate > previous_rate:
            # Escalation must not wait for the remainder of a slow NORMAL period.
            self._next["detection_dispatch"] = min(
                self._next["detection_dispatch"], now_ns
            )
        elif self._last_detection_ns is not None:
            next_period = int(1_000_000_000 / next_rate)
            self._next["detection_dispatch"] = max(
                self._next["detection_dispatch"],
                self._last_detection_ns + next_period,
            )

    def poll(
        self,
        now_ns: int,
        state: SafetyState,
        *,
        threat_candidate: bool = False,
    ) -> DueTasks:
        base = self._due("base_control", now_ns)
        mode = self._mode_for(state, threat_candidate)
        self._set_detection_mode(mode, now_ns)
        self._periods["detection_dispatch"] = int(
            1_000_000_000 / self._detection_rates[mode]
        )
        detection = self._due("detection_dispatch", now_ns)
        if detection:
            self._last_detection_ns = now_ns
        risk = self._due("risk_evaluation", now_ns)
        avoidance_clock = self._due("avoidance_planning", now_ns)
        avoidance_active = state in (SafetyState.ABORT, SafetyState.RECOVERY)
        return DueTasks(
            base,
            detection,
            risk,
            avoidance_clock and avoidance_active,
            mode,
            self._detection_rates[mode],
        )
