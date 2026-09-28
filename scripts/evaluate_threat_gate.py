#!/usr/bin/env python3
"""Evaluate the deterministic safety gate on positive and hard-negative cases."""

from __future__ import annotations

import json
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.models import ActionScores, PerceptionFreshness, SafetyState, ThreatObservation
from omni_safety.risk import RiskFusion
from omni_safety.state_machine import SafetyInputs, SafetyStateMachine


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "logs/evaluation/threat_gate_matrix.json"
MS = 1_000_000


def observation(
    actions: ActionScores, *, association: float, alignment: float
) -> ThreatObservation:
    return ThreatObservation(
        capture_id="gate-evaluation",
        sequence=1,
        track_id="person-1",
        capture_monotonic_ns=1_000_000_000,
        received_monotonic_ns=1_100_000_000,
        actions=actions,
        uav_alignment_probability=alignment,
        object_association_probability=association,
        distance_m=5.0,
        track_confidence=0.95,
        pose_confidence=0.95,
        uncertainty=0.05,
    )


def main() -> None:
    config = load_system_config(PROJECT_ROOT / "config/system.json")
    fusion = RiskFusion(
        config.risk,
        config.remote_perception.degraded_after_ms,
        config.remote_perception.reject_after_ms,
    )
    scenarios = {
        "ordinary_person": observation(
            ActionScores(0.98, 0.01, 0.0, 0.0, 0.01),
            association=0.0,
            alignment=0.0,
        ),
        "phone_pointing_at_uav": observation(
            ActionScores(0.01, 0.01, 0.95, 0.0, 0.03),
            association=0.0,
            alignment=0.95,
        ),
        "firearm_carrying": observation(
            ActionScores(0.01, 0.96, 0.0, 0.0, 0.03),
            association=0.95,
            alignment=0.30,
        ),
        "firearm_aiming_away": observation(
            ActionScores(0.01, 0.01, 0.01, 0.96, 0.01),
            association=0.95,
            alignment=0.0,
        ),
        "firearm_aiming_at_uav": observation(
            ActionScores(0.01, 0.01, 0.01, 0.96, 0.01),
            association=0.95,
            alignment=0.95,
        ),
    }
    rows = {}
    for name, item in scenarios.items():
        risk = fusion.assess(item, PerceptionFreshness.FRESH)
        machine = SafetyStateMachine(config.risk, config.flight)
        inputs = SafetyInputs(risk, PerceptionFreshness.FRESH)
        timeline = []
        for timestamp_ms in (0, 200, 201, 801):
            decision = machine.update(timestamp_ms * MS, inputs)
            timeline.append(
                {
                    "timestamp_ms": timestamp_ms,
                    "state": decision.state.value,
                    "behavior": decision.behavior,
                }
            )
        rows[name] = {
            "danger_score": risk.danger_score,
            "caution_score": risk.caution_score,
            "action_evidence": risk.action_evidence,
            "alignment_evidence": risk.alignment_evidence,
            "association_evidence": risk.association_evidence,
            "final_state": machine.state.value,
            "timeline": timeline,
        }

    aborting = sorted(
        name for name, row in rows.items() if row["final_state"] == SafetyState.ABORT.value
    )
    expected = ["firearm_aiming_at_uav"]
    report = {
        "schema_version": 1,
        "status": "passed" if aborting == expected else "failed",
        "expected_abort_scenarios": expected,
        "actual_abort_scenarios": aborting,
        "scenarios": rows,
        "scope": "deterministic fusion/state gate; not a learned-model accuracy estimate",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
