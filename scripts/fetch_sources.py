#!/usr/bin/env python3
"""Fetch pinned third-party source trees without building or running them."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_FILE = PROJECT_ROOT / "external" / "sources.lock.json"


def run(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def checked_destination(value: str) -> Path:
    destination = (PROJECT_ROOT / value).resolve()
    vendor_root = (PROJECT_ROOT / "external" / "vendor").resolve()
    if not destination.is_relative_to(vendor_root):
        raise ValueError(f"external destination escapes vendor root: {value}")
    return destination


def fetch(source: dict[str, str]) -> None:
    destination = checked_destination(source["destination"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not (destination / ".git").is_dir():
        raise RuntimeError(f"refusing to overwrite non-git path: {destination}")
    if not destination.exists():
        run(
            "git",
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            source["url"],
            str(destination),
        )
    current_url = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=destination, text=True
    ).strip()
    if current_url != source["url"]:
        raise RuntimeError(f"origin mismatch for {destination}: {current_url}")
    run("git", "fetch", "--depth=1", "origin", source["commit"], cwd=destination)
    run("git", "checkout", "--detach", source["commit"], cwd=destination)
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=destination, text=True
    ).strip()
    if actual != source["commit"]:
        raise RuntimeError(f"commit verification failed for {source['name']}")
    print(f"ready: {source['name']} @ {actual[:12]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        action="append",
        choices=("core", "hardware", "perception", "simulation", "all"),
        help="group to fetch; repeat for more than one (default: core)",
    )
    args = parser.parse_args()
    selected = set(args.group or ["core"])
    manifest = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported source lock schema")
    for source in manifest["sources"]:
        if "all" in selected or source["group"] in selected:
            fetch(source)


if __name__ == "__main__":
    main()

