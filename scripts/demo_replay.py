#!/usr/bin/env python3
"""CPU-only deterministic replay of the complete safety-state core."""

from __future__ import annotations

import json
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.models import ActionScores, ThreatObservation
from omni_safety.runtime import SafetyRuntime
from omni_safety.state_machine import SafetyInputs


ROOT = Path(__file__).resolve().parents[1]
MS = 1_000_000


def make_observation(sequence: int, capture_ms: int, dangerous: bool) -> ThreatObservation:
    if dangerous:
        actions = ActionScores(0.01, 0.01, 0.02, 0.95, 0.01)
        alignment, association, distance, uncertainty = 0.95, 0.95, 5.0, 0.05
    else:
        actions = ActionScores(0.94, 0.03, 0.01, 0.01, 0.01)
        alignment, association, distance, uncertainty = 0.05, 0.05, 20.0, 0.05
    capture_ns = capture_ms * MS
    return ThreatObservation(
        capture_id=f"frame-{sequence}",
        sequence=sequence,
        track_id="person-1",
        capture_monotonic_ns=capture_ns,
        received_monotonic_ns=capture_ns + 100 * MS,
        actions=actions,
        uav_alignment_probability=alignment,
        object_association_probability=association,
        distance_m=distance,
        track_confidence=0.95,
        pose_confidence=0.95,
        uncertainty=uncertainty,
        threat_azimuth_rad=1.2,
    )


def main() -> None:
    config = load_system_config(ROOT / "config" / "system.json")
    runtime = SafetyRuntime(config)
    sequence = 0
    events: list[dict[str, object]] = []
    for capture_ms in range(0, 7_000, 100):
        dangerous = 500 <= capture_ms < 2_000
        observation = make_observation(sequence, capture_ms, dangerous)
        sequence += 1
        runtime.ingest(observation)
        settled = capture_ms >= 5_300
        context = SafetyInputs(
            risk=None,
            perception_freshness=observation_freshness_placeholder(),
            simulation=True,
            recovery_position_error_m=0.1 if settled else 2.0,
            vehicle_settled=settled,
        )
        decision = runtime.step(observation.received_monotonic_ns, context)
        if decision.state.event:
            event = decision.state.event
            events.append(
                {
                    "time_ms": event.monotonic_ns / MS,
                    "from": event.previous.value,
                    "to": event.current.value,
                    "reason": event.reason,
                }
            )
    print(json.dumps(events, indent=2, ensure_ascii=False))


def observation_freshness_placeholder():
    # SafetyRuntime owns and replaces this value; the explicit placeholder makes
    # that trust boundary visible in the demo call.
    from omni_safety.models import PerceptionFreshness

    return PerceptionFreshness.MISSING


if __name__ == "__main__":
    main()

