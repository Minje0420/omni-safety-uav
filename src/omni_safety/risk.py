from __future__ import annotations

from .config import RiskConfig
from .models import PerceptionFreshness, RiskAssessment, ThreatObservation


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


class RiskFusion:
    """Explainable fusion of action, geometry, distance and observation quality."""

    def __init__(self, config: RiskConfig, degraded_after_ms: float, reject_after_ms: float):
        self._config = config
        self._degraded_after_ms = degraded_after_ms
        self._reject_after_ms = reject_after_ms

    def assess(
        self,
        observation: ThreatObservation,
        freshness: PerceptionFreshness,
    ) -> RiskAssessment:
        action = observation.actions.threat_probability
        alignment = observation.uav_alignment_probability
        association = observation.object_association_probability
        quality = 0.5 * (observation.track_confidence + observation.pose_confidence)
        distance_span = self._config.influence_distance_m - self._config.min_distance_m
        proximity = _clamp(
            (self._config.influence_distance_m - observation.distance_m) / distance_span
        )

        weights = self._config.weights
        weighted_evidence = (
            weights.action * action
            + weights.alignment * alignment
            + weights.object_association * association
            + weights.proximity * proximity
            + weights.observation_quality * quality
        )

        # A UAV-directed firearm threat is a conjunction, not an additive
        # vote.  Generic pointing, an unassociated firearm, or aiming away
        # from the aircraft must not receive a high danger score merely from
        # distance and image quality.  The geometric mean stays smooth for
        # threshold calibration while becoming zero when any required signal
        # is absent.
        directed_threat_gate = (action * alignment * association) ** (1.0 / 3.0)

        if freshness is PerceptionFreshness.FRESH:
            freshness_factor = 1.0
        elif freshness is PerceptionFreshness.DEGRADED:
            span = self._reject_after_ms - self._degraded_after_ms
            freshness_factor = _clamp(
                1.0 - 0.5 * (observation.age_ms - self._degraded_after_ms) / span,
                0.5,
                1.0,
            )
        else:
            freshness_factor = 0.0

        confidence_factor = 1.0 - 0.5 * observation.uncertainty
        danger = _clamp(
            weighted_evidence
            * directed_threat_gate
            * freshness_factor
            * confidence_factor
        )

        # Uncertainty may raise CAUTION but can never create ABORT evidence.
        uncertainty_caution = 0.45 * observation.uncertainty
        freshness_caution = 0.45 if freshness is PerceptionFreshness.DEGRADED else 0.0
        caution = max(danger, uncertainty_caution, freshness_caution)
        components = {
            "action": action,
            "alignment": alignment,
            "object_association": association,
            "proximity": proximity,
            "observation_quality": quality,
            "weighted_evidence": weighted_evidence,
            "directed_threat_gate": directed_threat_gate,
            "freshness_factor": freshness_factor,
            "confidence_factor": confidence_factor,
        }
        return RiskAssessment(
            track_id=observation.track_id,
            danger_score=danger,
            caution_score=_clamp(caution),
            action_evidence=action,
            alignment_evidence=alignment,
            association_evidence=association,
            freshness=freshness,
            observation_age_ms=observation.age_ms,
            threat_azimuth_rad=observation.threat_azimuth_rad,
            threat_elevation_rad=observation.threat_elevation_rad,
            components=components,
            distance_m=observation.distance_m,
            threat_position_enu=observation.threat_position_enu,
        )
