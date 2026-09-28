import threading
import time
import unittest

from omni_safety.capture_protocol import (
    CaptureEnvelope,
    CompressedCameraFrame,
    CompressedDepthFrame,
    UavPose,
    decode_capture,
    encode_capture,
)
from omni_safety.config import load_system_config
from omni_safety.protocol import DecodedPerceptionResult
from omni_safety.remote_transport import (
    RemoteInferenceWorker,
    RemotePerceptionClient,
    RemotePerceptionServer,
)
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class EmptyTestBackend:
    def infer(self, _capture: CaptureEnvelope):
        return ()


class BlockingTestClient:
    def __init__(self) -> None:
        self.sequences = []
        self.first_started = threading.Event()
        self.release_first = threading.Event()

    def infer(self, request: CaptureEnvelope):
        self.sequences.append(request.sequence)
        if len(self.sequences) == 1:
            self.first_started.set()
            self.release_first.wait(1)
        return DecodedPerceptionResult(
            stamp=None,  # callback only records completion in this isolated worker test
            observations=(),
            remote_started_ns=None,
            remote_finished_ns=None,
        )

    def close(self) -> None:
        return


def capture(sequence: int = 7) -> CaptureEnvelope:
    now_ns = time.monotonic_ns()
    return CaptureEnvelope(
        capture_id=f"capture-{sequence}",
        sequence=sequence,
        capture_monotonic_ns=now_ns,
        calibration_id="rig-v1",
        pose=UavPose((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)),
        odometry_quality=90,
        images=(
            CompressedCameraFrame("cam0", 640, 480, "jpeg", 0, b"jpeg-0"),
            CompressedCameraFrame("cam1", 640, 480, "jpeg", 1_000_000, b"jpeg-1"),
        ),
    )


def capture_with_depth(sequence: int = 8) -> CaptureEnvelope:
    original = capture(sequence)
    return CaptureEnvelope(
        capture_id=original.capture_id,
        sequence=original.sequence,
        capture_monotonic_ns=original.capture_monotonic_ns,
        calibration_id=original.calibration_id,
        pose=original.pose,
        odometry_quality=original.odometry_quality,
        images=original.images,
        depths=(
            CompressedDepthFrame(
                "cam0", 640, 480, "png16", 0, 0.001, b"png-depth-0"
            ),
        ),
    )


class CaptureTransportTests(unittest.TestCase):
    def test_binary_capture_round_trip(self) -> None:
        original = capture()
        decoded = decode_capture(encode_capture(original))
        self.assertEqual(decoded, original)

    def test_capture_with_metric_depth_round_trip(self) -> None:
        original = capture_with_depth()
        self.assertEqual(decode_capture(encode_capture(original)), original)

    def test_depth_without_matching_rgb_is_rejected(self) -> None:
        original = capture()
        with self.assertRaisesRegex(ValueError, "matching RGB"):
            CaptureEnvelope(
                capture_id=original.capture_id,
                sequence=original.sequence,
                capture_monotonic_ns=original.capture_monotonic_ns,
                calibration_id=original.calibration_id,
                pose=original.pose,
                odometry_quality=original.odometry_quality,
                images=original.images,
                depths=(
                    CompressedDepthFrame(
                        "cam9", 640, 480, "png16", 0, 0.001, b"depth"
                    ),
                ),
            )

    def test_corrupt_image_is_rejected(self) -> None:
        encoded = bytearray(encode_capture(capture()))
        encoded[-1] ^= 1
        with self.assertRaisesRegex(ValueError, "checksum"):
            decode_capture(bytes(encoded))

    def test_camera_skew_is_bounded(self) -> None:
        with self.assertRaisesRegex(ValueError, "skew"):
            CaptureEnvelope(
                capture_id="bad",
                sequence=1,
                capture_monotonic_ns=1,
                calibration_id="rig-v1",
                pose=UavPose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                odometry_quality=1,
                images=(
                    CompressedCameraFrame("a", 1, 1, "jpeg", 0, b"a"),
                    CompressedCameraFrame("b", 1, 1, "jpeg", 6_000_000, b"b"),
                ),
            )

    def test_authenticated_http_round_trip_preserves_onboard_stamp(self) -> None:
        key = b"k" * 32
        server = RemotePerceptionServer(("127.0.0.1", 0), EmptyTestBackend(), key)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = RemotePerceptionClient(
            f"http://127.0.0.1:{server.server_port}/v1/perception", key
        )
        request = capture(9)
        try:
            result = client.infer(request)
        finally:
            client.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertEqual(result.stamp.capture_id, request.capture_id)
        self.assertEqual(result.stamp.sequence, request.sequence)
        self.assertEqual(result.observations, ())

    def test_plain_http_to_non_loopback_host_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "loopback"):
            RemotePerceptionClient("http://192.0.2.10:8765/v1/perception", b"k" * 32)

    def test_worker_replaces_backlog_with_latest_capture(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        client = BlockingTestClient()
        completed = []
        worker = RemoteInferenceWorker(client, config.remote_perception, completed.append)
        worker.start()
        worker.submit(capture(1))
        self.assertTrue(client.first_started.wait(1))
        worker.submit(capture(2))
        worker.submit(capture(3))
        client.release_first.set()
        deadline = time.monotonic() + 1
        while len(completed) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        worker.close()
        self.assertEqual(client.sequences, [1, 3])
        self.assertEqual(worker.mailbox_stats.dropped_replaced, 1)

    def test_worker_drops_capture_that_waited_too_long(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        client = BlockingTestClient()
        now_ns = time.monotonic_ns()
        worker = RemoteInferenceWorker(
            client,
            config.remote_perception,
            lambda _result: None,
            clock_ns=lambda: now_ns + 1_000_000_000,
        )
        worker.start()
        worker.submit(capture(1))
        deadline = time.monotonic() + 1
        while worker.stats.stale_before_dispatch == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        worker.close()
        self.assertEqual(client.sequences, [])
        self.assertEqual(worker.stats.stale_before_dispatch, 1)


if __name__ == "__main__":
    unittest.main()
