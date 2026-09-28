import unittest

from omni_safety.models import ActionScores, FrameStamp, ThreatObservation
from omni_safety.protocol import decode_perception_result, encode_perception_result


class ProtocolTests(unittest.TestCase):
    def test_round_trip_uses_local_receive_time(self) -> None:
        stamp = FrameStamp("frame-1", 1, 1_000_000_000, 1_100_000_000)
        observation = ThreatObservation(
            capture_id="frame-1",
            sequence=1,
            track_id="person-1",
            capture_monotonic_ns=1_000_000_000,
            received_monotonic_ns=1_100_000_000,
            actions=ActionScores(0.1, 0.1, 0.1, 0.6, 0.1),
            uav_alignment_probability=0.8,
            object_association_probability=0.8,
            distance_m=8.0,
            track_confidence=0.9,
            pose_confidence=0.8,
            uncertainty=0.1,
            threat_position_enu=(2.0, 3.0, 4.0),
        )
        encoded = encode_perception_result(stamp, [observation], remote_finished_ns=999)
        decoded = decode_perception_result(encoded, received_monotonic_ns=1_200_000_000)
        self.assertEqual(decoded.observations[0].received_monotonic_ns, 1_200_000_000)
        self.assertEqual(decoded.observations[0].age_ms, 200.0)
        self.assertEqual(decoded.observations[0].threat_position_enu, (2.0, 3.0, 4.0))

    def test_empty_result_is_valid(self) -> None:
        stamp = FrameStamp("frame-2", 2, 2_000_000_000, 2_100_000_000)
        decoded = decode_perception_result(
            encode_perception_result(stamp, []),
            received_monotonic_ns=2_100_000_000,
        )
        self.assertEqual(decoded.observations, ())


if __name__ == "__main__":
    unittest.main()
