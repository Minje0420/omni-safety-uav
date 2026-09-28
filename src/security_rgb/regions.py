"""Generic person-region preprocessing for the standalone RGB classifier."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from .model import checkpoint_digest


class PersonRegion:
    def __init__(self, root: Path, specification: dict, device: str):
        from mmengine.config import Config
        from mmdet.apis import init_detector, inference_detector
        from mmdet.utils import register_all_modules

        self.specification = specification
        self.infer = inference_detector
        register_all_modules(init_default_scope=True)
        checkpoint = (root / specification["checkpoint"]).resolve()
        sidecar = json.loads(Path(str(checkpoint) + ".json").read_text())
        actual = checkpoint_digest(checkpoint)
        if actual != {key: sidecar[key] for key in actual}:
            raise ValueError("person-detector checkpoint checksum mismatch")
        if specification.get("checkpoint_sha256") and actual["sha256"] != specification["checkpoint_sha256"]:
            raise ValueError("person-detector version changed")
        configuration = Config.fromfile(str(root / specification["config"]))
        configuration.model.backbone.init_cfg = None
        # MMEngine's legacy loader omits weights_only. Only the checksum-verified
        # local detector is allowed through this temporary compatibility switch.
        previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
        try:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            self.model = init_detector(configuration, str(checkpoint), device=device)
        finally:
            if previous is None:
                os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
            else:
                os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous
        if tuple(self.model.dataset_meta["classes"]) != ("person", "gun"):
            raise ValueError("unexpected detector label order")

    def __call__(self, rgb: np.ndarray):
        result = self.infer(self.model, np.ascontiguousarray(rgb[:, :, ::-1]))
        instances = result.pred_instances.cpu().numpy()
        height, width = rgb.shape[:2]
        candidates = []
        for bbox, confidence, category in zip(instances.bboxes, instances.scores, instances.labels):
            if category != 0 or confidence < self.specification["minimum_confidence"]:
                continue
            x1, y1, x2, y2 = map(float, bbox)
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area > 0:
                candidates.append((area * float(confidence), (x1, y1, x2, y2), float(confidence)))
        if not candidates:
            return rgb, {"person_found": False, "crop_xyxy": [0, 0, width, height], "person_count": 0}
        _, (x1, y1, x2, y2), confidence = max(candidates)
        pad_x = (x2 - x1) * self.specification["horizontal_margin"]
        pad_y = (y2 - y1) * self.specification["vertical_margin"]
        left, top = max(0, math.floor(x1 - pad_x)), max(0, math.floor(y1 - pad_y))
        right, bottom = min(width, math.ceil(x2 + pad_x)), min(height, math.ceil(y2 + pad_y))
        if right <= left or bottom <= top:
            raise ValueError("invalid person crop")
        return rgb[top:bottom, left:right], {"person_found": True, "crop_xyxy": [left, top, right, bottom], "person_confidence": confidence, "person_count": len(candidates)}
