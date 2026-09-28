import unittest
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.models import ActionScores, FrameStamp, PerceptionFreshness, ThreatObservation
from omni_safety.remote import PerceptionGate
from omni_safety.risk import RiskFusion


ROOT = Path(__file__).resolve().parents[1]


def observation(
    *,
    sequence: int = 1,
    track_id: str = "person-1",
    capture_id: str = "capture-1",
    age_ms: float = 100.0,
    aiming: float = 0.95,
    pointing: float = 0.02,
    alignment: float = 0.95,
    association: float = 0.95,
    uncertainty: float = 0.05,
) -> ThreatObservation:
    capture_ns = 1_000_000_000
    return ThreatObservation(
        capture_id=capture_id,
        sequence=sequence,
        track_id=track_id,
        capture_monotonic_ns=capture_ns,
        received_monotonic_ns=capture_ns + int(age_ms * 1_000_000),
        actions=ActionScores(0.02, 0.01, pointing, aiming, 0.0),
        uav_alignment_probability=alignment,
        object_association_probability=association,
        distance_m=5.0,
        track_confidence=0.95,
        pose_confidence=0.95,
        uncertainty=uncertainty,
    )


class RemoteAndRiskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_system_config(ROOT / "config" / "system.json")

    def test_accepts_multiple_tracks_from_same_capture(self) -> None:
        gate = PerceptionGate(self.config.remote_perception)
        first = gate.inspect(observation(track_id="person-1"))
        second = gate.inspect(observation(track_id="person-2"))
        duplicate = gate.inspect(observation(track_id="person-2"))
        self.assertTrue(first.accepted)
        self.assertTrue(second.accepted)
        self.assertFalse(duplicate.accepted)

    def test_rejects_old_remote_result(self) -> None:
        gate = PerceptionGate(self.config.remote_perception)
        decision = gate.inspect(observation(age_ms=501.0))
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.reason, "result_expired")

    def test_rejects_reordered_result(self) -> None:
        gate = PerceptionGate(self.config.remote_perception)
        self.assertTrue(
            gate.inspect(observation(sequence=4, capture_id="capture-4")).accepted
        )
        decision = gate.inspect(observation(sequence=3, capture_id="capture-3"))
        self.assertFalse(decision.accepted)

    def test_empty_frame_keeps_remote_link_fresh(self) -> None:
        gate = PerceptionGate(self.config.remote_perception)
        stamp = FrameStamp("empty-1", 1, 1_000_000_000, 1_100_000_000)
        self.assertTrue(gate.inspect_empty_frame(stamp).accepted)
        self.assertEqual(gate.link_freshness(1_200_000_000), PerceptionFreshness.FRESH)

    def test_high_quality_directed_action_produces_abort_level_evidence(self) -> None:
        fusion = RiskFusion(
            self.config.risk,
            self.config.remote_perception.degraded_after_ms,
            self.config.remote_perception.reject_after_ms,
        )
        risk = fusion.assess(observation(), PerceptionFreshness.FRESH)
        self.assertGreaterEqual(risk.danger_score, self.config.risk.abort_enter)
        self.assertGreaterEqual(risk.action_evidence, self.config.risk.abort_action_floor)
        self.assertGreaterEqual(risk.alignment_evidence, self.config.risk.abort_alignment_floor)
        self.assertGreaterEqual(
            risk.association_evidence, self.config.risk.abort_association_floor
        )

    def test_required_threat_evidence_is_conjunctive(self) -> None:
        fusion = RiskFusion(
            self.config.risk,
            self.config.remote_perception.degraded_after_ms,
            self.config.remote_perception.reject_after_ms,
        )
        cases = {
            "carrying_not_aiming": observation(aiming=0.0, pointing=0.0),
            "aiming_away_from_uav": observation(alignment=0.0),
            "pointing_without_firearm": observation(association=0.0),
        }
        for name, item in cases.items():
            with self.subTest(name=name):
                risk = fusion.assess(item, PerceptionFreshness.FRESH)
                self.assertEqual(risk.danger_score, 0.0)
            self.assertLess(risk.danger_score, self.config.risk.abort_enter)

    def test_generic_pointing_alone_cannot_pass_calibrated_action_floor(self) -> None:
        generic_pointing = ActionScores(0.0, 0.0, 1.0, 0.0, 0.0)
        self.assertEqual(generic_pointing.threat_probability, 0.60)
        self.assertLess(
            generic_pointing.threat_probability,
            self.config.risk.abort_action_floor,
        )

    def test_uncertainty_can_raise_caution_but_not_danger(self) -> None:
        fusion = RiskFusion(
            self.config.risk,
            self.config.remote_perception.degraded_after_ms,
            self.config.remote_perception.reject_after_ms,
        )
        certain = fusion.assess(
            observation(aiming=0.0, alignment=0.0, uncertainty=0.0),
            PerceptionFreshness.FRESH,
        )
        uncertain = fusion.assess(
            observation(aiming=0.0, alignment=0.0, uncertainty=1.0),
            PerceptionFreshness.FRESH,
        )
        self.assertGreater(uncertain.caution_score, certain.caution_score)
        self.assertLessEqual(uncertain.danger_score, certain.danger_score)


if __name__ == "__main__":
    unittest.main()
