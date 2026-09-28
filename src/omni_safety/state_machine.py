from __future__ import annotations

from dataclasses import dataclass

from .config import FlightConfig, RiskConfig
from .models import (
    PerceptionFreshness,
    RiskAssessment,
    SafetyState,
    TransitionEvent,
)


@dataclass(frozen=True)
class SafetyInputs:
    risk: RiskAssessment | None
    perception_freshness: PerceptionFreshness
    odometry_healthy: bool = True
    map_healthy: bool = True
    planner_ready: bool = True
    operator_recovery_authorized: bool = False
    simulation: bool = True
    abort_safe_distance_achieved: bool = False
    recovery_position_error_m: float | None = None
    vehicle_settled: bool = False


@dataclass(frozen=True)
class StateDecision:
    state: SafetyState
    behavior: str
    event: TransitionEvent | None
    reason: str


class SafetyStateMachine:
    """Hysteretic safety supervisor.

    Perception uncertainty and link loss may enter CAUTION, but only fresh,
    sustained geometric/action evidence may enter ABORT.
    """

    def __init__(self, risk_config: RiskConfig, flight_config: FlightConfig):
        self._risk = risk_config
        self._flight = flight_config
        self.state = SafetyState.NORMAL
        self._condition_starts: dict[str, int] = {}

    @staticmethod
    def _scores(inputs: SafetyInputs) -> tuple[float, float]:
        if inputs.risk is None:
            return 0.0, 0.0
        return inputs.risk.danger_score, inputs.risk.caution_score

    def _held(self, name: str, active: bool, now_ns: int, duration_ms: float) -> bool:
        if not active:
            self._condition_starts.pop(name, None)
            return False
        started = self._condition_starts.setdefault(name, now_ns)
        return now_ns - started >= int(duration_ms * 1_000_000)

    def _transition(
        self,
        state: SafetyState,
        now_ns: int,
        reason: str,
        danger: float,
        caution: float,
    ) -> TransitionEvent:
        event = TransitionEvent(self.state, state, now_ns, reason, danger, caution)
        self.state = state
        self._condition_starts.clear()
        return event

    def update(self, now_ns: int, inputs: SafetyInputs) -> StateDecision:
        danger, caution = self._scores(inputs)
        fresh = inputs.perception_freshness is PerceptionFreshness.FRESH
        navigation_healthy = inputs.odometry_healthy and inputs.map_healthy
        risk = inputs.risk
        abort_evidence = bool(
            risk
            and fresh
            and risk.danger_score >= self._risk.abort_enter
            and risk.action_evidence >= self._risk.abort_action_floor
            and risk.alignment_evidence >= self._risk.abort_alignment_floor
            and risk.association_evidence >= self._risk.abort_association_floor
        )
        caution_evidence = (
            caution >= self._risk.caution_enter
            or not fresh
            or not navigation_healthy
        )
        clear = fresh and navigation_healthy and caution < self._risk.caution_exit
        event: TransitionEvent | None = None
        reason = "state_maintained"

        if self.state is SafetyState.NORMAL:
            if not navigation_healthy:
                event = self._transition(
                    SafetyState.CAUTION,
                    now_ns,
                    "navigation_quality_degraded",
                    danger,
                    caution,
                )
            elif self._held(
                "caution", caution_evidence, now_ns, self._risk.caution_hold_ms
            ):
                event = self._transition(
                    SafetyState.CAUTION,
                    now_ns,
                    "sustained_caution_or_stale_perception",
                    danger,
                    caution,
                )

        elif self.state is SafetyState.CAUTION:
            if self._held("abort", abort_evidence, now_ns, self._risk.abort_hold_ms):
                event = self._transition(
                    SafetyState.ABORT,
                    now_ns,
                    "fresh_sustained_uav_directed_threat",
                    danger,
                    caution,
                )
            elif self._held("normal_clear", clear, now_ns, self._risk.normal_clear_hold_ms):
                event = self._transition(
                    SafetyState.NORMAL,
                    now_ns,
                    "risk_cleared",
                    danger,
                    caution,
                )

        elif self.state is SafetyState.ABORT:
            recovery_authorized = (
                inputs.simulation
                or not self._flight.real_flight_requires_operator_recovery
                or inputs.operator_recovery_authorized
            )
            may_recover = (
                clear
                and navigation_healthy
                and inputs.planner_ready
                and recovery_authorized
                and inputs.abort_safe_distance_achieved
            )
            if self._held(
                "recovery_clear", may_recover, now_ns, self._risk.recovery_clear_hold_ms
            ):
                event = self._transition(
                    SafetyState.RECOVERY,
                    now_ns,
                    "risk_cleared_and_recovery_authorized",
                    danger,
                    caution,
                )

        elif self.state is SafetyState.RECOVERY:
            if abort_evidence:
                event = self._transition(
                    SafetyState.ABORT,
                    now_ns,
                    "threat_reappeared_during_recovery",
                    danger,
                    caution,
                )
            else:
                at_reference = (
                    inputs.recovery_position_error_m is not None
                    and inputs.recovery_position_error_m
                    <= self._flight.recovery_position_tolerance_m
                    and inputs.vehicle_settled
                )
                if self._held(
                    "recovery_settled", at_reference, now_ns, self._flight.recovery_settle_ms
                ):
                    event = self._transition(
                        SafetyState.NORMAL,
                        now_ns,
                        "reference_recovered_and_settled",
                        danger,
                        caution,
                    )

        if event is not None:
            reason = event.reason
        behavior = self._behavior(inputs)
        return StateDecision(self.state, behavior, event, reason)

    def _behavior(self, inputs: SafetyInputs) -> str:
        if self.state is SafetyState.NORMAL:
            return "NORMAL_MISSION"
        if self.state is SafetyState.CAUTION:
            return "HOLD_AND_ALERT"
        motion_ready = inputs.odometry_healthy and inputs.map_healthy and inputs.planner_ready
        if self.state is SafetyState.RECOVERY:
            return "RETURN_REFERENCE" if motion_ready else "FAILSAFE_HOLD"
        _, caution = self._scores(inputs)
        clear_at_safe_distance = (
            inputs.abort_safe_distance_achieved
            and inputs.perception_freshness is PerceptionFreshness.FRESH
            and caution < self._risk.caution_exit
        )
        if clear_at_safe_distance:
            # Once the requested separation has been reached, do not keep
            # walking the escape chunks while the clear-hold timer runs.  A
            # bounded hold prevents leaving the mapped volume before RECOVERY.
            return "HOLD_AND_ALERT" if motion_ready else "FAILSAFE_HOLD"
        return "SAFE_DISTANCE" if motion_ready else "FAILSAFE_HOLD"
