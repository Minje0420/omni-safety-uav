#!/usr/bin/env python3
"""Convert reviewed single-underbody-fisheye UAV sessions into camera-aim events.

No label is inferred from video or an existing action model. Ambiguous aiming
segments are excluded. The resulting clips.json is input to the frame builder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omni_safety.calibration import load_rig_calibration
from omni_safety.collection import validate_collection_session
from security_rgb.model import write_json
from validate_camera_aim_manifest import TARGETS, digest, valid_object_type


def segment_label(segment: dict) -> str | None:
    action = segment["label"]
    directed = segment.get("uav_directed")
    if action in {"neutral", "pointing_like"}:
        return "ordinary"
    if action == "carrying":
        return "firearm_carrying"
    if action == "aiming_like" and directed is True:
        return "aim_at_camera"
    if action == "aiming_like" and directed is False:
        return "aim_elsewhere"
    return None


def export_sessions(session_paths: list[Path], output: Path) -> dict:
    if not session_paths:
        raise ValueError("at least one reviewed UAV collection session is required")
    output = output.resolve()
    if not output.is_relative_to(ROOT / "data/annotations/uav_self_aim"):
        raise ValueError("UAV annotation output must stay under data/annotations/uav_self_aim")
    if output.exists():
        raise FileExistsError("reviewed annotation output already exists")
    events = []
    seen_sessions = set()
    for supplied in session_paths:
        session_path = supplied.resolve()
        if not session_path.is_relative_to(ROOT / "data/raw/own_fisheye") or session_path.name != "session.json":
            raise ValueError("UAV sessions must be data/raw/own_fisheye/<id>/session.json")
        if session_path in seen_sessions:
            raise ValueError("duplicate UAV collection session")
        seen_sessions.add(session_path)
        errors = validate_collection_session(session_path, ROOT, verify_hashes=True,
                                             require_files=True, require_flight_safety=False)
        if errors:
            raise ValueError(f"invalid UAV collection session {session_path}: {errors[:5]}")
        raw = json.loads(session_path.read_text(encoding="utf-8"))
        if len(raw["cameras"]) != 1:
            raise ValueError("this objective requires exactly one underbody fisheye camera")
        camera_id = raw["cameras"][0]
        calibration_id = raw["calibration_id"]
        rig = load_rig_calibration(ROOT / "config/calibration", calibration_id)
        camera = rig.cameras[camera_id]
        if camera.translation_camera_in_base_m.z >= 0 or camera.rotation_camera_to_base[8] >= -0.5:
            raise ValueError("referenced camera calibration is not an underside/downward optical rig")
        calibration_path = ROOT / "config/calibration" / f"{calibration_id}.json"
        calibration_sha = digest(calibration_path)
        session_sha = digest(session_path)
        for clip in raw["clips"]:
            if len(clip["subject_ids"]) != 1:
                raise ValueError(f"one visible annotated subject required: {clip['clip_id']}")
            annotation_path = (session_path.parent / clip["annotation_path"]).resolve()
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            reviewer_id = annotation.get("reviewer_id")
            if not isinstance(reviewer_id, str) or not reviewer_id.strip():
                raise ValueError(f"independent reviewer_id required: {clip['clip_id']}")
            video = (session_path.parent / clip["media_path"]).resolve()
            for index, segment in enumerate(annotation["action_segments"]):
                label = segment_label(segment)
                if label is None:
                    continue
                object_type = segment.get("object_type")
                if label != "ordinary" and not valid_object_type(object_type):
                    raise ValueError(f"reviewed object_type required: {clip['clip_id']}")
                if object_type is not None and not valid_object_type(object_type):
                    raise ValueError(f"invalid object_type: {clip['clip_id']}")
                if label == "aim_at_camera" and not segment.get("target_marker_id"):
                    raise ValueError(f"camera-directed segment needs capture target_marker_id: {clip['clip_id']}")
                event_id = f"{raw['session_id']}_{clip['clip_id']}_s{index:03d}"
                events.append({
                    "video_path": str(video.relative_to(ROOT)), "video_sha256": clip["sha256"],
                    "clip_id": event_id, "subject_id": clip["subject_ids"][0],
                    "session_id": raw["session_id"], "scene_id": clip["scene_id"],
                    "camera_setup_id": calibration_id,
                    "camera_id": camera_id, "reviewer_id": reviewer_id,
                    "split": clip["split"], "label": label, "observed_target": TARGETS[label],
                    "start_s": segment["start_ms"] / 1000.0, "end_s": segment["end_ms"] / 1000.0,
                    "viewpoint_type": "underbody_fisheye", "capture_mode": raw["capture_mode"],
                    "calibration_id": calibration_id, "calibration_sha256": calibration_sha,
                    "collection_session_path": str(session_path.relative_to(ROOT)),
                    "collection_session_sha256": session_sha,
                    "target_marker_id": segment.get("target_marker_id"),
                    "object_type": object_type,
                })
    if not events:
        raise ValueError("no independently reviewed UAV camera-target events")
    write_json(output, {"schema_version": 1, "task": "camera_target_clip_annotations",
                        "viewpoint_type": "underbody_fisheye", "clips": events})
    return {"output": str(output), "events": len(events),
            "sessions": len(seen_sessions), "scope": "reviewed capture labels only, not model accuracy"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/annotations/uav_self_aim/clips.json")
    args = parser.parse_args()
    print(json.dumps(export_sessions(args.session, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
