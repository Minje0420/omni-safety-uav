#!/usr/bin/env python3
"""Register an existing single-underbody-fisheye video for later independent review."""

from __future__ import annotations

import argparse
from pathlib import Path

from omni_safety.collection import register_collection_clip


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="data/raw/own_fisheye/<id>/session.json")
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--media", required=True, help="video filename already in session/media/")
    parser.add_argument("--split", required=True, choices=("train", "validation", "test"))
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--distance-band", required=True, choices=("near", "mid", "far"))
    parser.add_argument("--azimuth-deg", required=True, type=float)
    parser.add_argument("--elevation-deg", required=True, type=float)
    parser.add_argument("--fisheye-radius-band", required=True, choices=("center", "middle", "edge"))
    parser.add_argument("--lighting", required=True)
    parser.add_argument("--occlusion", required=True)
    args = parser.parse_args()
    annotation = register_collection_clip(
        ROOT, args.session, clip_id=args.clip_id, media_name=args.media,
        split=args.split, scene_id=args.scene_id, subject_id=args.subject_id,
        distance_band=args.distance_band, azimuth_deg=args.azimuth_deg,
        elevation_deg=args.elevation_deg, fisheye_radius_band=args.fisheye_radius_band,
        lighting=args.lighting, occlusion=args.occlusion,
    )
    print(annotation.relative_to(ROOT))
    print("Review the unknown action segment independently before export or training.")


if __name__ == "__main__":
    main()
