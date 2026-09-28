from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path


@dataclass(frozen=True)
class SimulationCameraMount:
    camera_id: str
    translation_in_base_m: tuple[float, float, float]
    boresight_in_base_unit: tuple[float, float, float]
    nominal_fov_deg: float


@dataclass(frozen=True)
class SimulationCameraRig:
    rig_id: str
    mount_type: str
    base_frame: str
    optical_frame_convention: str
    cameras: tuple[SimulationCameraMount, ...]


def _vector(raw: object, name: str) -> tuple[float, float, float]:
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"{name} must contain three values")
    values = tuple(float(value) for value in raw)
    if not all(isfinite(value) for value in values):
        raise ValueError(f"{name} must be finite")
    return values


def load_simulation_camera_rig(path: str | Path) -> SimulationCameraRig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported simulation camera rig schema")
    if raw.get("mount_type") != "underside":
        raise ValueError("simulation fisheye rig must be mounted on the underside")
    camera_items = raw.get("cameras")
    if not isinstance(camera_items, list) or len(camera_items) != 1:
        raise ValueError("simulation camera rig requires exactly one underbody camera")
    cameras = []
    camera_ids = set()
    for item in camera_items:
        camera_id = str(item["camera_id"])
        if not camera_id or camera_id in camera_ids:
            raise ValueError("simulation camera IDs must be non-empty and unique")
        camera_ids.add(camera_id)
        translation = _vector(item["translation_in_base_m"], "camera translation")
        boresight = _vector(item["boresight_in_base_unit"], "camera boresight")
        norm = sqrt(sum(value * value for value in boresight))
        if abs(norm - 1.0) > 1e-6:
            raise ValueError("camera boresight must be a unit vector")
        if translation[2] >= 0.0 or boresight[2] >= 0.0:
            raise ValueError("underside cameras must sit below and point below base_link")
        fov = float(item["nominal_fov_deg"])
        if not 180.0 <= fov <= 220.0:
            raise ValueError("simulation fisheye FOV must be in [180, 220] degrees")
        cameras.append(
            SimulationCameraMount(camera_id, translation, boresight, fov)
        )
    return SimulationCameraRig(
        rig_id=str(raw["rig_id"]),
        mount_type=str(raw["mount_type"]),
        base_frame=str(raw["base_frame"]),
        optical_frame_convention=str(raw["optical_frame_convention"]),
        cameras=tuple(cameras),
    )
