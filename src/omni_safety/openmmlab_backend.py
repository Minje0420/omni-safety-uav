from __future__ import annotations

import os
import sys
import hashlib
import json
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Protocol, Sequence

from .calibration import (
    RigCalibration,
    keypoints_to_map,
    load_rig_calibration,
    pixel_depth_to_map,
    sample_radial_depth_m,
)
from .capture_protocol import CaptureEnvelope
from .firearm_verifier import FirearmProposalVerifier, verified_object_confidence
from .models import ActionScores, ThreatObservation
from .perception import BoundingBox, ObjectDetection, PersonDetection, Point2D, Point3D
from .perception_pipeline import PerceptionAssembler, TrackModelOutput
from .perception_runtime_config import (
    PerceptionRuntimeConfig,
    check_perception_readiness,
    load_perception_runtime_config,
)
from .tracking import CameraTracklet, CrossCameraTrackManager


COCO_KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def _checkpoint_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_checkpoint_sidecar(checkpoint: Path) -> None:
    """Verify a checkpoint before allowing legacy pickle deserialization."""
    metadata_path = checkpoint.with_suffix(checkpoint.suffix + ".json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_size = int(metadata["size_bytes"])
        expected_digest = str(metadata["sha256"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"checkpoint integrity metadata is invalid: {metadata_path}"
        ) from error
    size = checkpoint.stat().st_size
    digest = _checkpoint_digest(checkpoint)
    if size != expected_size or digest != expected_digest:
        raise RuntimeError(f"checkpoint integrity verification failed: {checkpoint}")


@contextmanager
def _trusted_mmengine_checkpoint_loading(checkpoints: Sequence[Path]):
    """Temporarily support trusted MMEngine checkpoints on PyTorch 2.6+.

    MMEngine 0.10 checkpoints contain Python metadata that is incompatible
    with PyTorch's newer weights-only default. Every file is pinned by a
    project-local sidecar before the compatibility override is enabled, and
    the process environment is restored immediately after model creation.
    """
    for checkpoint in checkpoints:
        _verify_checkpoint_sidecar(checkpoint)
    if os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD") == "1":
        raise RuntimeError(
            "TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 conflicts with trusted MMEngine "
            "checkpoint loading"
        )
    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(variable)
    os.environ[variable] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous


@dataclass(frozen=True)
class VisionTrack2D:
    camera_id: str
    local_track_id: str
    bbox: BoundingBox
    confidence: float
    keypoints: Mapping[str, tuple[Point2D, float]]
    actions: ActionScores
    backend_uncertainty: float
    appearance: tuple[float, ...]


@dataclass(frozen=True)
class CameraVisionResult:
    camera_id: str
    width: int
    height: int
    depth_values: Sequence[int] | None
    meters_per_depth_unit: float | None
    tracks: tuple[VisionTrack2D, ...]
    objects: tuple[ObjectDetection, ...]


class VisionAdapter(Protocol):
    def infer_2d(self, capture: CaptureEnvelope) -> tuple[CameraVisionResult, ...]: ...


class OpenMMLabBackend:
    """Compose framework inference with trusted metric geometry.

    A missing calibration or metric depth raises instead of being serialized as
    an empty scene. The onboard link gate therefore degrades to CAUTION rather
    than treating missing spatial evidence as proof of safety.
    """

    def __init__(self, config: PerceptionRuntimeConfig, vision: VisionAdapter):
        self._config = config
        self._vision = vision
        self._assembler = PerceptionAssembler()
        self._cross_camera = CrossCameraTrackManager()
        self._rig_cache: dict[str, RigCalibration] = {}

    def infer(self, capture: CaptureEnvelope) -> tuple[ThreatObservation, ...]:
        rig = self._rig_cache.get(capture.calibration_id)
        if rig is None:
            rig = load_rig_calibration(
                self._config.calibration_directory, capture.calibration_id
            )
            self._rig_cache[capture.calibration_id] = rig
        results = self._vision.infer_2d(capture)
        camera_ids = [result.camera_id for result in results]
        if len(camera_ids) != len(set(camera_ids)):
            raise RuntimeError("vision adapter returned duplicate camera results")
        expected_frames = {frame.camera_id: frame for frame in capture.images}
        if set(camera_ids) != set(expected_frames):
            raise RuntimeError("vision adapter did not return every captured camera")
        prepared = []
        for result in results:
            frame = expected_frames[result.camera_id]
            if (result.width, result.height) != (frame.width, frame.height):
                raise RuntimeError("vision result dimensions differ from captured frame")
            if result.depth_values is not None and len(result.depth_values) != result.width * result.height:
                raise RuntimeError("vision depth raster has an invalid element count")
            if result.meters_per_depth_unit is not None and (
                not isfinite(result.meters_per_depth_unit)
                or result.meters_per_depth_unit <= 0.0
            ):
                raise RuntimeError("vision depth scale must be finite and positive")
            camera = rig.cameras.get(result.camera_id)
            if camera is None:
                raise RuntimeError(
                    f"camera {result.camera_id!r} is absent from calibration {rig.calibration_id!r}"
                )
            if self._config.require_metric_depth_for_alignment and (
                result.depth_values is None or result.meters_per_depth_unit is None
            ):
                raise RuntimeError(
                    f"metric depth is required for camera {result.camera_id!r}"
                )
            if result.depth_values is None or result.meters_per_depth_unit is None:
                continue
            if any(item.camera_id != result.camera_id for item in result.objects):
                raise RuntimeError("object camera does not match containing result")
            for item in result.tracks:
                if item.camera_id != result.camera_id:
                    raise RuntimeError("track camera does not match containing result")
                if not item.appearance or not all(
                    isfinite(value) for value in item.appearance
                ):
                    raise RuntimeError("track appearance must be non-empty and finite")
                center = _person_anchor(item)
                radial_depth = sample_radial_depth_m(
                    result.depth_values,
                    width=result.width,
                    height=result.height,
                    pixel=center,
                    meters_per_unit=result.meters_per_depth_unit,
                )
                person_position = pixel_depth_to_map(
                    center, radial_depth, camera, capture.pose
                )
                keypoints_3d = keypoints_to_map(
                    item.keypoints,
                    result.depth_values,
                    width=result.width,
                    height=result.height,
                    meters_per_unit=result.meters_per_depth_unit,
                    camera=camera,
                    pose=capture.pose,
                    minimum_confidence=self._config.thresholds.pose_keypoint,
                )
                bearing = person_position - Point3D(*capture.pose.position_enu)
                prepared.append(
                    (
                        result,
                        item,
                        person_position,
                        keypoints_3d,
                        CameraTracklet(
                            result.camera_id,
                            item.local_track_id,
                            capture.capture_monotonic_ns,
                            bearing.normalized(),
                            item.appearance,
                            item.confidence,
                        ),
                    )
                )
        assignments = self._cross_camera.update([entry[4] for entry in prepared])
        global_by_local = {
            (item.camera_id, item.local_track_id): item.global_track_id
            for item in assignments
        }
        # Keep the best synchronized camera view for each global person. This
        # avoids double-counting one person and double-updating temporal state.
        best_by_global = {}
        for entry in prepared:
            result, item, _position, _keypoints, _tracklet = entry
            global_id = global_by_local[(result.camera_id, item.local_track_id)]
            previous = best_by_global.get(global_id)
            score = item.confidence * (1.0 - item.backend_uncertainty)
            if previous is None or score > previous[0]:
                best_by_global[global_id] = (score, entry)

        observations: list[ThreatObservation] = []
        for global_id, (_score, entry) in best_by_global.items():
            result, item, person_position, keypoints_3d, _tracklet = entry
            track = TrackModelOutput(
                person=PersonDetection(
                    track_id=global_id,
                    bbox=item.bbox,
                    confidence=item.confidence,
                    left_wrist=_keypoint(item.keypoints, "left_wrist"),
                    right_wrist=_keypoint(item.keypoints, "right_wrist"),
                    camera_id=result.camera_id,
                ),
                keypoints_3d=keypoints_3d,
                person_position_map=person_position,
                instantaneous_actions=item.actions,
                backend_uncertainty=item.backend_uncertainty,
            )
            observations.extend(
                self._assembler.assemble(
                    capture_id=capture.capture_id,
                    sequence=capture.sequence,
                    capture_monotonic_ns=capture.capture_monotonic_ns,
                    received_monotonic_ns=capture.capture_monotonic_ns,
                    tracks=[track],
                    objects=result.objects,
                    uav_position_map=Point3D(*capture.pose.position_enu),
                )
            )
        return tuple(observations)


def _keypoint(
    keypoints: Mapping[str, tuple[Point2D, float]], name: str
) -> Point2D | None:
    item = keypoints.get(name)
    return item[0] if item is not None else None


def _person_anchor(track: VisionTrack2D) -> Point2D:
    hips = [
        item[0]
        for name in ("left_hip", "right_hip")
        if (item := track.keypoints.get(name)) is not None and item[1] >= 0.3
    ]
    if hips:
        return Point2D(
            sum(point.x for point in hips) / len(hips),
            sum(point.y for point in hips) / len(hips),
        )
    return track.bbox.center


class OpenMMLabVisionAdapter:
    """Deferred-import adapter over the vendored OpenMMLab and ByteTrack APIs."""

    def __init__(self, config: PerceptionRuntimeConfig):
        import cv2
        import numpy as np
        from mmaction.apis import inference_recognizer, init_recognizer
        from mmengine.registry import DefaultScope
        from mmdet.apis import inference_detector, init_detector
        from mmpose.apis import inference_topdown, init_model

        byte_track_root = config.project_root / "external/vendor/ByteTrack"
        if str(byte_track_root) not in sys.path:
            sys.path.insert(0, str(byte_track_root))
        # ByteTrack's pinned commit predates NumPy 1.24 aliases. Keep the
        # compatibility shim local instead of modifying the locked source.
        if not hasattr(np, "float"):
            np.float = float
        from yolox.tracker.byte_tracker import BYTETracker

        self._cv2 = cv2
        self._np = np
        self._inference_detector = inference_detector
        self._inference_topdown = inference_topdown
        self._inference_recognizer = inference_recognizer
        self._default_scope = DefaultScope
        checkpoints = (
            config.detector.checkpoint,
            config.pose.checkpoint,
            config.action.checkpoint,
        )
        with _trusted_mmengine_checkpoint_loading(checkpoints):
            with DefaultScope.overwrite_default_scope("mmdet"):
                self._detector = init_detector(
                    config.detector.config,
                    str(config.detector.checkpoint),
                    device=config.device,
                )
            with DefaultScope.overwrite_default_scope("mmpose"):
                self._pose = init_model(
                    config.pose.config,
                    str(config.pose.checkpoint),
                    device=config.device,
                )
            with DefaultScope.overwrite_default_scope("mmaction"):
                self._action = init_recognizer(
                    config.action.config,
                    str(config.action.checkpoint),
                    device=config.device,
                )
        detector_classes = tuple(self._detector.dataset_meta.get("classes", ()))
        if detector_classes != config.detector.classes:
            raise RuntimeError(
                "detector runtime class order does not match perception configuration"
            )
        self._tracker_type = BYTETracker
        self._trackers = {}
        self._history = defaultdict(
            lambda: deque(maxlen=config.thresholds.action_history_frames)
        )
        self._last_action: dict[tuple[str, str], tuple[int, ActionScores]] = {}
        self._last_seen_sequence: dict[tuple[str, str], int] = {}
        self._thresholds = config.thresholds
        self._firearm_verifier = FirearmProposalVerifier(
            config.firearm_verifier.checkpoint, config.device
        )

    def infer_2d(self, capture: CaptureEnvelope) -> tuple[CameraVisionResult, ...]:
        depth_by_camera = {item.camera_id: item for item in capture.depths}
        results = []
        seen_keys: set[tuple[str, str]] = set()
        for frame in capture.images:
            image = self._decode_color(frame.data, frame.width, frame.height)
            # All three OpenMMLab projects share a process-global registry.
            # Restore the owning scope around every pipeline construction so
            # the last initialized framework cannot capture another one's
            # transforms.
            with self._default_scope.overwrite_default_scope("mmdet"):
                detector_output = self._inference_detector(self._detector, image)
            instances = detector_output.pred_instances.cpu().numpy()
            persons = []
            gun_proposals = []
            for index, (bbox, score, label) in enumerate(
                zip(instances.bboxes, instances.scores, instances.labels)
            ):
                score = float(score)
                label = int(label)
                box = BoundingBox(*(float(value) for value in bbox))
                if label == 0 and score >= self._thresholds.person_detection:
                    persons.append((box, score))
                elif label == 1 and score >= self._thresholds.object_detection:
                    gun_proposals.append((index, box, score))
            verifier_crops = [
                self._object_crop(image, box) for _index, box, _score in gun_proposals
            ]
            verifier_probabilities = self._firearm_verifier.probabilities(verifier_crops)
            objects = []
            for (index, box, score), verifier_probability in zip(
                gun_proposals, verifier_probabilities, strict=True
            ):
                confidence = verified_object_confidence(
                    score,
                    verifier_probability,
                    self._firearm_verifier.threshold,
                )
                if confidence is None:
                    continue
                objects.append(
                    ObjectDetection(
                        f"{frame.camera_id}:object:{capture.sequence}:{index}",
                        box,
                        confidence,
                        "gun",
                        frame.camera_id,
                    )
                )
            persons.sort(key=lambda item: item[1], reverse=True)
            persons = persons[: self._thresholds.maximum_people_per_camera]
            online_tracks = self._track(frame.camera_id, persons, image.shape[:2])
            boxes = self._np.asarray(
                [track[1] for track in online_tracks], dtype=self._np.float32
            ).reshape((-1, 4))
            if len(boxes):
                with self._default_scope.overwrite_default_scope("mmpose"):
                    pose_outputs = self._inference_topdown(
                        self._pose, image, boxes, bbox_format="xyxy"
                    )
            else:
                pose_outputs = []
            tracks = []
            for (track_id, coordinates, confidence), pose_output in zip(
                online_tracks, pose_outputs
            ):
                keypoints, pose_confidence = self._pose_keypoints(pose_output)
                crop = self._person_crop(image, coordinates)
                history_key = (frame.camera_id, track_id)
                seen_keys.add(history_key)
                self._last_seen_sequence[history_key] = capture.sequence
                history = self._history[history_key]
                history.append(crop)
                actions = self._action_scores(history, history_key, capture.sequence)
                entropy = _normalized_entropy(actions)
                uncertainty = min(
                    1.0,
                    max(
                        1.0 - confidence,
                        1.0 - pose_confidence,
                        actions.unknown,
                        entropy,
                    ),
                )
                tracks.append(
                    VisionTrack2D(
                        frame.camera_id,
                        str(track_id),
                        BoundingBox(*(float(value) for value in coordinates)),
                        confidence,
                        keypoints,
                        actions,
                        uncertainty,
                        self._appearance(crop),
                    )
                )
            depth_frame = depth_by_camera.get(frame.camera_id)
            depth_values = None
            depth_scale = None
            if depth_frame is not None:
                depth = self._decode_depth(
                    depth_frame.data, depth_frame.width, depth_frame.height
                )
                depth_values = depth.reshape(-1)
                depth_scale = depth_frame.meters_per_unit
            results.append(
                CameraVisionResult(
                    frame.camera_id,
                    frame.width,
                    frame.height,
                    depth_values,
                    depth_scale,
                    tuple(tracks),
                    tuple(objects),
                )
            )
        self._expire_track_state(capture.sequence, seen_keys)
        return tuple(results)

    def _expire_track_state(
        self, sequence: int, seen_keys: set[tuple[str, str]]
    ) -> None:
        expired = [
            key
            for key, last_seen in self._last_seen_sequence.items()
            if key not in seen_keys
            and sequence - last_seen > self._thresholds.track_history_expiry_frames
        ]
        for key in expired:
            self._last_seen_sequence.pop(key, None)
            self._history.pop(key, None)
            self._last_action.pop(key, None)

    def _appearance(self, rgb_crop) -> tuple[float, ...]:
        histogram = self._cv2.calcHist(
            [rgb_crop], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]
        ).reshape(-1)
        norm = float(self._np.linalg.norm(histogram))
        if norm <= 1e-12:
            return (1.0,) + (0.0,) * (len(histogram) - 1)
        return tuple(float(value) for value in histogram / norm)

    def _decode_color(self, data: bytes, width: int, height: int):
        encoded = self._np.frombuffer(data, dtype=self._np.uint8)
        image = self._cv2.imdecode(encoded, self._cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (height, width):
            raise RuntimeError("decoded RGB dimensions do not match capture header")
        return image

    def _decode_depth(self, data: bytes, width: int, height: int):
        encoded = self._np.frombuffer(data, dtype=self._np.uint8)
        depth = self._cv2.imdecode(encoded, self._cv2.IMREAD_UNCHANGED)
        if (
            depth is None
            or depth.shape != (height, width)
            or depth.dtype != self._np.uint16
        ):
            raise RuntimeError("depth must decode as a matching uint16 raster")
        return depth

    def _tracker(self, camera_id: str):
        tracker = self._trackers.get(camera_id)
        if tracker is None:
            arguments = SimpleNamespace(
                track_thresh=self._thresholds.person_detection,
                track_buffer=30,
                match_thresh=0.8,
                mot20=False,
            )
            tracker = self._tracker_type(arguments, frame_rate=10)
            self._trackers[camera_id] = tracker
        return tracker

    def _track(self, camera_id: str, persons, image_shape):
        detections = self._np.asarray(
            [(*box_values(box), confidence) for box, confidence in persons],
            dtype=self._np.float32,
        ).reshape((-1, 5))
        online = self._tracker(camera_id).update(
            detections, image_shape, image_shape
        )
        return tuple(
            (str(item.track_id), tuple(float(value) for value in item.tlbr), float(item.score))
            for item in online
            if item.is_activated
        )

    def _pose_keypoints(self, output):
        instances = output.pred_instances.cpu().numpy()
        points = instances.keypoints[0]
        scores = instances.keypoint_scores[0]
        mapping = {
            name: (Point2D(float(point[0]), float(point[1])), float(score))
            for name, point, score in zip(COCO_KEYPOINTS, points, scores)
        }
        return mapping, float(sum(scores) / len(scores)) if len(scores) else 0.0

    def _person_crop(self, image, coordinates):
        height, width = image.shape[:2]
        x1, y1, x2, y2 = coordinates
        pad_x = 0.10 * (x2 - x1)
        pad_y = 0.10 * (y2 - y1)
        left = max(0, int(x1 - pad_x))
        top = max(0, int(y1 - pad_y))
        right = min(width, int(x2 + pad_x))
        bottom = min(height, int(y2 + pad_y))
        if right <= left or bottom <= top:
            raise RuntimeError("tracker produced an empty person crop")
        crop = image[top:bottom, left:right]
        crop = self._cv2.cvtColor(crop, self._cv2.COLOR_BGR2RGB)
        return self._cv2.resize(crop, (256, 256), interpolation=self._cv2.INTER_LINEAR)

    def _object_crop(self, image, box: BoundingBox):
        height, width = image.shape[:2]
        pad_x = 0.25 * (box.x2 - box.x1)
        pad_y = 0.25 * (box.y2 - box.y1)
        left = max(0, int(box.x1 - pad_x))
        top = max(0, int(box.y1 - pad_y))
        right = min(width, int(box.x2 + pad_x + 0.999))
        bottom = min(height, int(box.y2 + pad_y + 0.999))
        if right <= left or bottom <= top:
            raise RuntimeError("detector produced an empty object crop")
        return self._cv2.cvtColor(
            image[top:bottom, left:right], self._cv2.COLOR_BGR2RGB
        )

    def _action_scores(self, history, key, sequence: int) -> ActionScores:
        if len(history) < self._thresholds.action_minimum_track_frames:
            return ActionScores(0.0, 0.0, 0.0, 0.0, 1.0)
        cached = self._last_action.get(key)
        if (
            cached is not None
            and sequence - cached[0] < self._thresholds.action_inference_stride_frames
        ):
            return cached[1]
        array = self._np.stack(tuple(history), axis=0)
        with self._default_scope.overwrite_default_scope("mmaction"):
            result = self._inference_recognizer(
                self._action,
                {
                    "total_frames": len(array),
                    "label": -1,
                    "start_index": 0,
                    "modality": "RGB",
                    "array": array,
                },
            )
        values = [max(0.0, float(value)) for value in result.pred_score.tolist()]
        if len(values) != 5 or sum(values) <= 0.0:
            raise RuntimeError("action model returned invalid class scores")
        total = sum(values)
        scores = ActionScores(*(value / total for value in values))
        self._last_action[key] = (sequence, scores)
        return scores


def box_values(box: BoundingBox) -> tuple[float, float, float, float]:
    return box.x1, box.y1, box.x2, box.y2


def _normalized_entropy(scores: ActionScores) -> float:
    values = (
        scores.neutral,
        scores.carrying,
        scores.pointing_like,
        scores.aiming_like,
        scores.unknown,
    )
    entropy = -sum(value * log(value) for value in values if value > 0.0)
    return min(1.0, entropy / log(len(values)))


def create_backend() -> OpenMMLabBackend:
    project_root = Path(__file__).resolve().parents[2]
    config_path = os.environ.get("OMNI_PERCEPTION_CONFIG", "config/perception.json")
    config = load_perception_runtime_config(config_path, project_root=project_root)
    readiness = check_perception_readiness(config)
    if not readiness.ready:
        raise RuntimeError(readiness.explain())
    return OpenMMLabBackend(config, OpenMMLabVisionAdapter(config))
