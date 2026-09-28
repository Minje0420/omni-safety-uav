from __future__ import annotations

from dataclasses import dataclass

from .config import SystemConfig
from .models import FrameStamp, PerceptionFreshness, RiskAssessment, ThreatObservation
from .remote import GateDecision, PerceptionGate
from .risk import RiskFusion
from .scheduler import DueTasks, MultiRateScheduler
from .state_machine import SafetyInputs, SafetyStateMachine, StateDecision


@dataclass(frozen=True)
class IngestResult:
    gate: GateDecision
    assessment: RiskAssessment | None


@dataclass(frozen=True)
class RuntimeDecision:
    state: StateDecision
    tasks: DueTasks
    primary_risk: RiskAssessment | None


class SafetyRuntime:
    """Wires the remote gate, risk fusion, state machine and loop scheduler."""

    def __init__(self, config: SystemConfig, start_ns: int = 0):
        self._config = config
        self._gate = PerceptionGate(config.remote_perception)
        self._fusion = RiskFusion(
            config.risk,
            config.remote_perception.degraded_after_ms,
            config.remote_perception.reject_after_ms,
        )
        self._state = SafetyStateMachine(config.risk, config.flight)
        self._scheduler = MultiRateScheduler(config.loops, start_ns)
        self._assessments: dict[str, tuple[int, RiskAssessment]] = {}

    def ingest(self, observation: ThreatObservation) -> IngestResult:
        gate = self._gate.inspect(observation)
        if not gate.accepted:
            return IngestResult(gate, None)
        assessment = self._fusion.assess(observation, gate.freshness)
        self._assessments[observation.track_id] = (
            observation.capture_monotonic_ns,
            assessment,
        )
        return IngestResult(gate, assessment)

    def ingest_empty_frame(self, stamp: FrameStamp) -> GateDecision:
        """Record a valid remote response when no person was detected."""

        return self._gate.inspect_empty_frame(stamp)

    def _primary_risk(self, now_ns: int) -> RiskAssessment | None:
        reject_ns = int(self._config.remote_perception.reject_after_ms * 1_000_000)
        expired = [
            track_id
            for track_id, (capture_ns, _) in self._assessments.items()
            if now_ns - capture_ns > reject_ns
        ]
        for track_id in expired:
            del self._assessments[track_id]
        if not self._assessments:
            return None
        return max(
            (entry[1] for entry in self._assessments.values()),
            key=lambda value: (value.danger_score, value.caution_score),
        )

    def step(self, now_ns: int, inputs: SafetyInputs | None = None) -> RuntimeDecision:
        primary = self._primary_risk(now_ns)
        link_freshness = self._gate.link_freshness(now_ns)
        if inputs is None:
            inputs = SafetyInputs(primary, link_freshness)
        else:
            # Runtime-owned perception values cannot be overridden by a caller.
            inputs = SafetyInputs(
                risk=primary,
                perception_freshness=link_freshness,
                odometry_healthy=inputs.odometry_healthy,
                map_healthy=inputs.map_healthy,
                planner_ready=inputs.planner_ready,
                operator_recovery_authorized=inputs.operator_recovery_authorized,
                simulation=inputs.simulation,
                abort_safe_distance_achieved=inputs.abort_safe_distance_achieved,
                recovery_position_error_m=inputs.recovery_position_error_m,
                vehicle_settled=inputs.vehicle_settled,
            )
        state = self._state.update(now_ns, inputs)
        tasks = self._scheduler.poll(
            now_ns,
            state.state,
            threat_candidate=primary is not None,
        )
        return RuntimeDecision(state, tasks, primary)
