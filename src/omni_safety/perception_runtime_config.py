from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ACTION_CLASSES = (
    "neutral",
    "carrying",
    "pointing_like",
    "aiming_like",
    "unknown",
)
REMOTE_MODULES = (
    "cv2",
    "numpy",
    "torch",
    "torchvision",
    "PIL",
    "mmengine",
    "mmcv",
    "mmdet",
    "mmpose",
    "mmaction",
    "scipy",
    "lap",
    "cython_bbox",
    "loguru",
    "thop",
)


@dataclass(frozen=True)
class ModelSpec:
    config: Path
    checkpoint: Path
    classes: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerifierSpec:
    checkpoint: Path
    classes: tuple[str, ...]


@dataclass(frozen=True)
class PerceptionThresholds:
    person_detection: float
    object_detection: float
    pose_keypoint: float
    maximum_people_per_camera: int
    action_minimum_track_frames: int
    action_history_frames: int
    action_inference_stride_frames: int
    track_history_expiry_frames: int


@dataclass(frozen=True)
class PerceptionRuntimeConfig:
    project_root: Path
    device: str
    detector: ModelSpec
    pose: ModelSpec
    action: ModelSpec
    firearm_verifier: VerifierSpec
    calibration_directory: Path
    thresholds: PerceptionThresholds
    require_metric_depth_for_alignment: bool


@dataclass(frozen=True)
class PerceptionReadiness:
    ready: bool
    missing_files: tuple[str, ...]
    missing_modules: tuple[str, ...]
    missing_calibrations: tuple[str, ...] = ()

    def explain(self) -> str:
        if self.ready:
            return "remote perception runtime is ready"
        parts = []
        if self.missing_files:
            parts.append("missing files: " + ", ".join(self.missing_files))
        if self.missing_modules:
            parts.append("missing Python modules: " + ", ".join(self.missing_modules))
        if self.missing_calibrations:
            parts.append(
                "missing rig calibrations: " + ", ".join(self.missing_calibrations)
            )
        return "; ".join(parts)


def _inside(root: Path, value: str, name: str) -> Path:
    candidate = (root / value).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"{name} escapes project root: {value}")
    return candidate


def _model(root: Path, raw: dict[str, Any], name: str) -> ModelSpec:
    classes = tuple(str(value) for value in raw.get("classes", ()))
    if len(set(classes)) != len(classes):
        raise ValueError(f"{name}.classes contains duplicates")
    return ModelSpec(
        config=_inside(root, str(raw["config"]), f"{name}.config"),
        checkpoint=_inside(root, str(raw["checkpoint"]), f"{name}.checkpoint"),
        classes=classes,
    )


def load_perception_runtime_config(
    path: str | Path,
    *,
    project_root: str | Path,
) -> PerceptionRuntimeConfig:
    root = Path(project_root).resolve()
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = root / config_path
    config_path = config_path.resolve()
    if not config_path.is_relative_to(root):
        raise ValueError("perception configuration must be inside project root")
    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported perception configuration schema")
    expected = {
        "schema_version",
        "device",
        "detector",
        "pose",
        "action",
        "firearm_verifier",
        "calibration_directory",
        "thresholds",
        "require_metric_depth_for_alignment",
    }
    extra = set(raw) - expected
    if extra:
        raise ValueError(f"unknown perception configuration keys: {sorted(extra)}")

    detector = _model(root, raw["detector"], "detector")
    pose = _model(root, raw["pose"], "pose")
    action = _model(root, raw["action"], "action")
    verifier_raw = raw["firearm_verifier"]
    verifier = VerifierSpec(
        checkpoint=_inside(
            root,
            str(verifier_raw["checkpoint"]),
            "firearm_verifier.checkpoint",
        ),
        classes=tuple(str(value) for value in verifier_raw.get("classes", ())),
    )
    if detector.classes != ("person", "gun"):
        raise ValueError("detector classes must be exactly ('person', 'gun')")
    if action.classes != ACTION_CLASSES:
        raise ValueError(f"action classes must be exactly {ACTION_CLASSES}")
    if verifier.classes != ("lookalike", "firearm"):
        raise ValueError(
            "firearm verifier classes must be exactly ('lookalike', 'firearm')"
        )

    thresholds = PerceptionThresholds(**raw["thresholds"])
    for name in ("person_detection", "object_detection", "pose_keypoint"):
        value = getattr(thresholds, name)
        if not 0.0 < value < 1.0:
            raise ValueError(f"thresholds.{name} must be in (0, 1)")
    if thresholds.maximum_people_per_camera <= 0:
        raise ValueError("thresholds.maximum_people_per_camera must be positive")
    if thresholds.action_minimum_track_frames < 2:
        raise ValueError("thresholds.action_minimum_track_frames must be at least 2")
    if thresholds.action_history_frames < thresholds.action_minimum_track_frames:
        raise ValueError("action history must cover the minimum track frames")
    if thresholds.action_inference_stride_frames <= 0:
        raise ValueError("action inference stride must be positive")
    if thresholds.track_history_expiry_frames < thresholds.action_history_frames:
        raise ValueError("track history expiry must cover the action history")
    device = str(raw["device"])
    if device != "cpu" and not device.startswith("cuda:"):
        raise ValueError("device must be 'cpu' or a numbered 'cuda:' device")

    return PerceptionRuntimeConfig(
        project_root=root,
        device=device,
        detector=detector,
        pose=pose,
        action=action,
        firearm_verifier=verifier,
        calibration_directory=_inside(
            root, str(raw["calibration_directory"]), "calibration_directory"
        ),
        thresholds=thresholds,
        require_metric_depth_for_alignment=bool(
            raw["require_metric_depth_for_alignment"]
        ),
    )


def check_perception_readiness(
    config: PerceptionRuntimeConfig,
    *,
    check_modules: bool = True,
    require_calibration: bool = True,
) -> PerceptionReadiness:
    required_files = (
        config.detector.config,
        config.detector.checkpoint,
        config.pose.config,
        config.pose.checkpoint,
        config.action.config,
        config.action.checkpoint,
        config.firearm_verifier.checkpoint,
        config.calibration_directory,
    )
    missing_files = tuple(
        str(path.relative_to(config.project_root))
        for path in required_files
        if not path.exists()
    )
    missing_modules = (
        tuple(name for name in REMOTE_MODULES if importlib.util.find_spec(name) is None)
        if check_modules
        else ()
    )
    calibration_files = (
        tuple(config.calibration_directory.glob("*.json"))
        if config.calibration_directory.is_dir()
        else ()
    )
    missing_calibrations = (
        ()
        if not require_calibration or calibration_files
        else (str(config.calibration_directory.relative_to(config.project_root) / "*.json"),)
    )
    return PerceptionReadiness(
        ready=not missing_files and not missing_modules and not missing_calibrations,
        missing_files=missing_files,
        missing_modules=missing_modules,
        missing_calibrations=missing_calibrations,
    )
