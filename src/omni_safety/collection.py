from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Mapping

from .calibration import load_rig_calibration


SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ACTION_LABELS = frozenset(
    {"neutral", "carrying", "pointing_like", "aiming_like", "unknown"}
)
REQUIRED_CONDITIONS = frozenset(
    {
        "distance_band",
        "azimuth_deg",
        "elevation_deg",
        "fisheye_radius_band",
        "lighting",
        "occlusion",
    }
)


def create_collection_session(
    project_root: str | Path,
    *,
    session_id: str,
    recorded_utc: str,
    calibration_id: str,
    cameras: tuple[str, ...],
    participants: Mapping[str, str],
    safety_officer: str,
    manual_override_operator: str,
    capture_mode: str = "ground_static",
) -> Path:
    """Create a non-overwriting, project-contained collection session skeleton."""

    root = Path(project_root).resolve()
    _require_safe_id(session_id, "session_id")
    _require_safe_id(calibration_id, "calibration_id")
    _parse_utc(recorded_utc)
    if not cameras or len(cameras) != len(set(cameras)):
        raise ValueError("at least one unique camera ID is required")
    for camera in cameras:
        _require_safe_id(camera, "camera_id")
    if not participants:
        raise ValueError("at least one consented participant is required")
    for participant_id, consent_id in participants.items():
        _require_safe_id(participant_id, "participant_id")
        _require_safe_id(consent_id, "consent_id")
    if not safety_officer.strip() or not manual_override_operator.strip():
        raise ValueError("safety officer and manual override operator are required")
    if capture_mode not in {"ground_static", "flight"}:
        raise ValueError("capture_mode must be ground_static or flight")

    session = (root / "data/raw/own_fisheye" / session_id).resolve()
    if not session.is_relative_to(root / "data"):
        raise ValueError("session escapes project data directory")
    session.mkdir(parents=True, exist_ok=False)
    (session / "media").mkdir()
    (session / "annotations").mkdir()
    payload = {
        "schema_version": 1,
        "session_id": session_id,
        "recorded_utc": recorded_utc,
        "calibration_id": calibration_id,
        "capture_mode": capture_mode,
        "cameras": list(cameras),
        "consent_records": [
            {
                "participant_id": participant_id,
                "consent_id": consent_id,
                "valid": True,
            }
            for participant_id, consent_id in sorted(participants.items())
        ],
        "safety": {
            "nonfunctional_props_only": True,
            "actual_weapons_present": False,
            "geofence_verified": False,
            "manual_override_verified": False,
            "safety_officer": safety_officer,
            "manual_override_operator": manual_override_operator,
        },
        "clips": [],
    }
    destination = session / "session.json"
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return destination


def validate_collection_session(
    session_path: str | Path,
    project_root: str | Path,
    *,
    verify_hashes: bool = False,
    require_files: bool = True,
    require_flight_safety: bool = True,
) -> tuple[str, ...]:
    root = Path(project_root).resolve()
    data_root = (root / "data").resolve()
    path = Path(session_path).resolve()
    if not path.is_relative_to(data_root):
        raise ValueError("collection session must be inside project data directory")
    raw = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if raw.get("schema_version") != 1:
        errors.append("unsupported collection session schema")
    capture_mode = raw.get("capture_mode")
    if capture_mode not in {"ground_static", "flight"}:
        errors.append("capture_mode must be ground_static or flight")
    for field in ("session_id", "calibration_id"):
        try:
            _require_safe_id(str(raw.get(field, "")), field)
        except ValueError as error:
            errors.append(str(error))
    try:
        _parse_utc(str(raw.get("recorded_utc", "")))
    except ValueError as error:
        errors.append(str(error))

    cameras = tuple(str(item) for item in raw.get("cameras", []))
    if not cameras or len(cameras) != len(set(cameras)):
        errors.append("cameras must contain unique IDs")
    try:
        rig = load_rig_calibration(
            root / "config/calibration", str(raw.get("calibration_id", ""))
        )
        missing_cameras = set(cameras) - set(rig.cameras)
        if missing_cameras:
            errors.append(
                f"cameras absent from referenced calibration: {sorted(missing_cameras)}"
            )
    except (OSError, TypeError, ValueError) as error:
        errors.append(f"invalid or missing referenced calibration: {error}")
    consented = {
        str(item.get("participant_id"))
        for item in raw.get("consent_records", [])
        if item.get("valid") is True and item.get("consent_id")
    }
    safety = raw.get("safety", {})
    if safety.get("nonfunctional_props_only") is not True:
        errors.append("only nonfunctional props are permitted")
    if safety.get("actual_weapons_present") is not False:
        errors.append("actual weapons must be absent")
    if require_flight_safety or capture_mode == "flight":
        if safety.get("geofence_verified") is not True:
            errors.append("geofence must be verified before flight collection")
        if safety.get("manual_override_verified") is not True:
            errors.append("manual override must be verified before flight collection")
    if not str(safety.get("safety_officer", "")).strip():
        errors.append("safety officer is required")
    if not str(safety.get("manual_override_operator", "")).strip():
        errors.append("manual override operator is required")

    subject_splits: dict[str, set[str]] = {}
    scene_splits: dict[str, set[str]] = {}
    clip_ids: set[str] = set()
    for clip in raw.get("clips", []):
        clip_id = str(clip.get("clip_id", ""))
        if clip_id in clip_ids:
            errors.append(f"duplicate clip_id: {clip_id}")
        clip_ids.add(clip_id)
        try:
            _require_safe_id(clip_id, "clip_id")
        except ValueError as error:
            errors.append(str(error))
        split = str(clip.get("split", ""))
        if split not in {"train", "validation", "test"}:
            errors.append(f"invalid split for {clip_id}: {split}")
        scene_id = str(clip.get("scene_id", ""))
        if not scene_id:
            errors.append(f"scene_id is required for {clip_id}")
        else:
            scene_splits.setdefault(scene_id, set()).add(split)
        subjects = tuple(str(item) for item in clip.get("subject_ids", []))
        if not subjects:
            errors.append(f"subject_ids are required for {clip_id}")
        for subject in subjects:
            subject_splits.setdefault(subject, set()).add(split)
            if subject not in consented:
                errors.append(f"missing valid consent for subject {subject}")
        conditions = clip.get("conditions", {})
        missing_conditions = REQUIRED_CONDITIONS - set(conditions)
        if missing_conditions:
            errors.append(
                f"missing conditions for {clip_id}: {sorted(missing_conditions)}"
            )
        for field in ("media_path", "annotation_path"):
            relative = clip.get(field)
            if not relative:
                errors.append(f"{field} is required for {clip_id}")
                continue
            candidate = (path.parent / str(relative)).resolve()
            if not candidate.is_relative_to(path.parent):
                errors.append(f"{field} escapes session for {clip_id}")
                continue
            if require_files and not candidate.is_file():
                errors.append(f"missing {field} for {clip_id}: {relative}")
            if field == "annotation_path" and candidate.is_file():
                errors.extend(_validate_annotation(candidate, clip_id))
        media_path = (path.parent / str(clip.get("media_path", ""))).resolve()
        if require_files and media_path.is_file():
            expected_size = clip.get("size_bytes")
            if expected_size is not None and media_path.stat().st_size != expected_size:
                errors.append(f"size mismatch for {clip_id}")
            if verify_hashes:
                expected_hash = str(clip.get("sha256", "")).lower()
                if not expected_hash:
                    errors.append(f"missing sha256 for {clip_id}")
                elif _sha256(media_path) != expected_hash:
                    errors.append(f"sha256 mismatch for {clip_id}")
    for subject, splits in subject_splits.items():
        if len(splits) > 1:
            errors.append(f"subject leakage: {subject} -> {sorted(splits)}")
    for scene, splits in scene_splits.items():
        if len(splits) > 1:
            errors.append(f"scene leakage: {scene} -> {sorted(splits)}")
    return tuple(errors)


def _validate_annotation(path: Path, expected_clip_id: str) -> tuple[str, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    if raw.get("schema_version") != 1:
        errors.append(f"unsupported annotation schema: {path.name}")
    if raw.get("clip_id") != expected_clip_id:
        errors.append(f"annotation clip mismatch: {path.name}")
    duration_ms = raw.get("duration_ms")
    if not isinstance(duration_ms, int) or duration_ms <= 0:
        errors.append(f"positive annotation duration_ms required: {path.name}")
        return tuple(errors)
    for segment in raw.get("action_segments", []):
        label = str(segment.get("label", ""))
        start = segment.get("start_ms")
        end = segment.get("end_ms")
        if label not in ACTION_LABELS:
            errors.append(f"invalid action label {label!r}: {path.name}")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= duration_ms:
            errors.append(f"invalid action interval: {path.name}")
        if segment.get("uav_directed") not in (True, False, None):
            errors.append(f"invalid uav_directed flag: {path.name}")
    return tuple(errors)


def _require_safe_id(value: str, name: str) -> None:
    if not SAFE_ID.fullmatch(value):
        raise ValueError(f"{name} must be a safe 1-64 character identifier")


def _parse_utc(value: str) -> datetime:
    if not value.endswith("Z"):
        raise ValueError("recorded_utc must use an explicit UTC Z suffix")
    try:
        return datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError("recorded_utc must be an ISO-8601 UTC timestamp") from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
