from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Position3D:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class TrajectoryCandidate:
    candidate_id: str
    points: Sequence[Position3D]
    minimum_obstacle_distance_m: float
    minimum_person_distance_m: float
    dynamic_collision_probability: float
    reaches_goal: bool
    moves_toward_threat: bool = False


class PlannerPort(Protocol):
    def safe_distance_candidates(self, threat_azimuth_rad: float) -> Sequence[TrajectoryCandidate]: ...

    def recovery_candidates(self, reference: Position3D) -> Sequence[TrajectoryCandidate]: ...


class FlightControllerPort(Protocol):
    def offboard_enabled(self) -> bool: ...

    def publish_hold(self) -> None: ...

    def publish_trajectory(self, candidate: TrajectoryCandidate) -> None: ...


class OperatorAlertPort(Protocol):
    def publish_alert(self, state: str, reason: str, track_id: str | None) -> None: ...


def select_safe_candidate(
    candidates: Sequence[TrajectoryCandidate],
    minimum_obstacle_distance_m: float,
    minimum_person_distance_m: float,
    max_dynamic_collision_probability: float = 0.05,
) -> TrajectoryCandidate | None:
    valid = [
        candidate
        for candidate in candidates
        if candidate.minimum_obstacle_distance_m >= minimum_obstacle_distance_m
        and candidate.minimum_person_distance_m >= minimum_person_distance_m
        and candidate.dynamic_collision_probability <= max_dynamic_collision_probability
        and not candidate.moves_toward_threat
    ]
    if not valid:
        return None

    def path_length(candidate: TrajectoryCandidate) -> float:
        return sum(
            (
                (second.x - first.x) ** 2
                + (second.y - first.y) ** 2
                + (second.z - first.z) ** 2
            )
            ** 0.5
            for first, second in zip(candidate.points, candidate.points[1:])
        )

    return max(
        valid,
        key=lambda value: (
            value.reaches_goal,
            -path_length(value),
            value.minimum_person_distance_m,
            value.minimum_obstacle_distance_m,
            -value.dynamic_collision_probability,
        ),
    )


@dataclass(frozen=True)
class ArbiterDecision:
    command: str
    reason: str
    candidate_id: str | None = None


class CommandArbiter:
    """Final onboard authority between a planner and the flight-controller port."""

    def __init__(
        self,
        controller: FlightControllerPort,
        *,
        minimum_obstacle_distance_m: float,
        minimum_person_distance_m: float,
    ) -> None:
        self._controller = controller
        self._minimum_obstacle_distance_m = minimum_obstacle_distance_m
        self._minimum_person_distance_m = minimum_person_distance_m

    def apply(self, behavior: str, candidates: Sequence[TrajectoryCandidate] = ()) -> ArbiterDecision:
        if not self._controller.offboard_enabled():
            return ArbiterDecision("NO_PUBLISH", "px4_not_in_offboard")
        if behavior in ("HOLD_AND_ALERT", "FAILSAFE_HOLD"):
            self._controller.publish_hold()
            return ArbiterDecision("HOLD", behavior.lower())
        if behavior not in ("NORMAL_MISSION", "SAFE_DISTANCE", "RETURN_REFERENCE"):
            self._controller.publish_hold()
            return ArbiterDecision("HOLD", "unknown_behavior_rejected")

        candidate = select_safe_candidate(
            candidates,
            self._minimum_obstacle_distance_m,
            self._minimum_person_distance_m,
        )
        if candidate is None:
            self._controller.publish_hold()
            return ArbiterDecision("HOLD", "no_safe_candidate")
        self._controller.publish_trajectory(candidate)
        return ArbiterDecision("TRAJECTORY", behavior.lower(), candidate.candidate_id)
