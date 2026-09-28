#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "external" / "sources.lock.json"


def main() -> None:
    manifest = json.loads(LOCK.read_text(encoding="utf-8"))
    failures = []
    for source in manifest["sources"]:
        destination = (ROOT / source["destination"]).resolve()
        if not destination.is_relative_to((ROOT / "external" / "vendor").resolve()):
            failures.append(f"unsafe destination: {source['name']}")
            continue
        if not (destination / ".git").is_dir():
            failures.append(f"not fetched: {source['name']}")
            continue
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=destination, text=True
        ).strip()
        if actual != source["commit"]:
            failures.append(f"commit mismatch: {source['name']} ({actual})")
            continue
        print(f"verified: {source['name']} @ {actual[:12]}")
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

