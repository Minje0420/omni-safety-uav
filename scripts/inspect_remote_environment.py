#!/usr/bin/env python3
"""Record remote GPU/software readiness without training or model inference."""

from __future__ import annotations

import importlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "cv2",
    "numpy",
    "torch",
    "mmengine",
    "mmcv",
    "mmdet",
    "mmpose",
    "mmaction",
    "decord",
    "scipy",
    "lap",
    "cython_bbox",
    "loguru",
    "thop",
)


def _major_minor(version: object) -> tuple[int, int] | None:
    """Return the first numeric major/minor pair from a version value."""
    try:
        parts = str(version).split(".")
        return int(parts[0]), int(parts[1])
    except (IndexError, TypeError, ValueError):
        return None


def main() -> None:
    packages = {}
    imported = {}
    for name in MODULES:
        try:
            module = importlib.import_module(name)
            packages[name] = str(getattr(module, "__version__", "installed"))
            imported[name] = module
        except Exception as error:
            packages[name] = f"unavailable: {type(error).__name__}: {error}"
    torch = imported.get("torch")
    cuda_available = bool(torch is not None and torch.cuda.is_available())
    capabilities = (
        [list(torch.cuda.get_device_capability(index)) for index in range(torch.cuda.device_count())]
        if cuda_available
        else []
    )
    compiled_arches = list(torch.cuda.get_arch_list()) if torch is not None else []
    architecture_compatible = bool(
        cuda_available
        and all(f"sm_{major}{minor}" in compiled_arches for major, minor in capabilities)
    )
    cuda = {
        "available": cuda_available,
        "torch_cuda_version": (
            str(torch.version.cuda) if torch is not None else None
        ),
        "device_count": int(torch.cuda.device_count()) if cuda_available else 0,
        "devices": (
            [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            if cuda_available
            else []
        ),
        "compute_capabilities": capabilities,
        "torch_compiled_arches": compiled_arches,
        "architecture_compatible": architecture_compatible,
    }
    mmcv_ops = {
        "available": False,
        "compiled_cuda_version": None,
        "matches_torch_cuda": False,
    }
    try:
        from mmcv.ops import get_compiling_cuda_version

        mmcv_cuda = str(get_compiling_cuda_version())
        mmcv_ops = {
            "available": True,
            "compiled_cuda_version": mmcv_cuda,
            "matches_torch_cuda": (
                _major_minor(mmcv_cuda)
                == _major_minor(torch.version.cuda if torch is not None else None)
            ),
        }
    except Exception as error:
        mmcv_ops["error"] = f"{type(error).__name__}: {error}"
    checkpoints = {
        "detector": (PROJECT_ROOT / "models/trained/rtmdet_tiny_youtube_gdd/best.pth").is_file(),
        "fisheye_detector": (
            PROJECT_ROOT / "models/trained/rtmdet_tiny_youtube_gdd_fisheye_360/best.pth"
        ).is_file(),
        "action": (PROJECT_ROOT / "models/trained/tsm_r50_firearm_actions/best.pth").is_file(),
    }
    required_training_modules = {
        "cv2", "numpy", "torch", "mmengine", "mmcv", "mmdet", "mmpose", "mmaction", "decord",
        "loguru", "thop"
    }
    missing_training_modules = sorted(required_training_modules - set(imported))
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "cuda": cuda,
        "mmcv_ops": mmcv_ops,
        "checkpoints": checkpoints,
        "calibration_files": sorted(
            path.name for path in (PROJECT_ROOT / "config/calibration").glob("*.json")
        ),
        "missing_training_modules": missing_training_modules,
        "ready_for_gpu_training": (
            sys.version_info[:2] == (3, 10)
            and cuda_available
            and architecture_compatible
            and mmcv_ops["available"]
            and mmcv_ops["matches_torch_cuda"]
            and not missing_training_modules
        ),
        "note": "This command performs no training and no model inference.",
    }
    output = PROJECT_ROOT / "logs/environment/remote_environment.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {output.relative_to(PROJECT_ROOT)}")
    if not report["ready_for_gpu_training"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
