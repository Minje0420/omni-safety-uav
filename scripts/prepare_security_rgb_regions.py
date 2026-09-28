#!/usr/bin/env python3
"""Apply the same label-blind person crop to all security RGB dataset splits."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from prepare_security_rgb import sha256, validate_records
from security_rgb.model import checkpoint_digest, write_json
from security_rgb.regions import PersonRegion

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/security_rgb_v1/manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/security_rgb_regions_v1")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "data/processed"):
        parser.error("output must stay inside data/processed")
    if (output / "manifest.json").exists():
        raise FileExistsError("region manifest already exists")
    torch.set_num_threads(8)
    payload = json.loads(args.manifest.read_text())
    specification = {
        "kind": "largest_detected_person",
        "config": "models/configs/mmdetection/rtmdet_tiny_youtube_gdd.py",
        "checkpoint": "models/trained/rtmdet_tiny_youtube_gdd/best.pth",
        "minimum_confidence": 0.35, "horizontal_margin": 0.25, "vertical_margin": 0.10,
        "selection": "maximum_person_area_times_confidence; whole-image fallback",
    }
    specification["checkpoint_sha256"] = checkpoint_digest(ROOT / specification["checkpoint"])["sha256"]
    cropper = PersonRegion(ROOT, specification, args.device)
    started = time.monotonic()
    rows, coverage = [], Counter()
    for index, original in enumerate(payload["items"], 1):
        with Image.open(ROOT / original["path"]) as image:
            rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
        crop, detection = cropper(rgb)
        destination = output / "images" / f"{index:06d}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(crop)
        image.thumbnail((640, 640), Image.Resampling.BILINEAR)
        image.save(destination, quality=93)
        rows.append({**original, "uncropped_path": original["path"], "path": str(destination.relative_to(ROOT)), "sha256": sha256(destination), "person_region": detection})
        coverage[(original["source"], detection["person_found"])] += 1
        if index == 50 or index % 500 == 0:
            elapsed = time.monotonic() - started
            print(json.dumps({"processed": index, "total": len(payload["items"]), "elapsed_seconds": elapsed, "eta_seconds": elapsed / index * (len(payload["items"]) - index)}), flush=True)
    audit = validate_records(rows)
    prepared = {
        **payload, **audit, "items": rows, "preprocessing": specification,
        "parent_manifest_sha256": sha256(args.manifest),
        "person_region_coverage": {f"{source}:found={found}": count for (source, found), count in coverage.items()},
    }
    write_json(output / "manifest.json", prepared)
    print(json.dumps({"status": "completed", "elapsed_seconds": time.monotonic() - started, "coverage": prepared["person_region_coverage"], "manifest": str(output / "manifest.json")}), flush=True)


if __name__ == "__main__":
    main()
