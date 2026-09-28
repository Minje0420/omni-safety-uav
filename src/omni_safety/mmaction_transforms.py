"""Project-owned MMAction2 transforms for temporal fisheye ablations."""

from __future__ import annotations

from math import isfinite

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from mmaction.registry import TRANSFORMS


def _range(value: float | tuple[float, float], name: str) -> tuple[float, float]:
    if isinstance(value, (int, float)):
        lower = upper = float(value)
    elif isinstance(value, tuple) and len(value) == 2:
        lower, upper = (float(item) for item in value)
    else:
        raise TypeError(f"{name} must be a number or two-value tuple")
    if not isfinite(lower) or not isfinite(upper) or lower > upper:
        raise ValueError(f"invalid {name} range")
    return lower, upper


@TRANSFORMS.register_module()
class SyntheticEquidistantFisheye(BaseTransform):
    """Apply one temporally consistent equidistant warp and azimuth rotation.

    Every frame in a clip receives the same camera parameters. This preserves
    motion cues and prevents augmentation jitter from masquerading as action.
    The input and output dimensions are unchanged; callers should square-resize
    person-centric frames first to approximate the runtime crop geometry.
    """

    def __init__(
        self,
        half_fov_degrees: float | tuple[float, float] = (68.0, 84.0),
        azimuth_degrees: float | tuple[float, float] = (0.0, 360.0),
        probability: float = 1.0,
    ) -> None:
        self.half_fov_range = _range(half_fov_degrees, "half_fov_degrees")
        self.azimuth_range = _range(azimuth_degrees, "azimuth_degrees")
        if not 45.0 <= self.half_fov_range[0] <= self.half_fov_range[1] <= 88.0:
            raise ValueError("half_fov_degrees must stay inside [45, 88]")
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        self.probability = float(probability)

    @staticmethod
    def _sample(bounds: tuple[float, float]) -> float:
        lower, upper = bounds
        return lower if lower == upper else float(np.random.uniform(lower, upper))

    @staticmethod
    def _remap(height: int, width: int, half_fov_degrees: float):
        destination_y, destination_x = np.indices((height, width), dtype=np.float32)
        center_x = (width - 1) / 2.0
        center_y = (height - 1) / 2.0
        scale = min(width, height) / 2.0
        normalized_x = (destination_x - center_x) / scale
        normalized_y = (destination_y - center_y) / scale
        radius = np.sqrt(normalized_x**2 + normalized_y**2)
        theta_max = np.deg2rad(half_fov_degrees)
        valid = radius * theta_max < (np.pi / 2.0 - 1e-5)
        source_radius = np.tan(
            np.minimum(radius * theta_max, np.pi / 2.0 - 1e-5)
        ) / np.tan(theta_max)
        factor = np.divide(
            source_radius,
            radius,
            out=np.ones_like(source_radius),
            where=radius > 1e-8,
        )
        map_x = center_x + normalized_x * factor * scale
        map_y = center_y + normalized_y * factor * scale
        map_x[~valid] = -1.0
        map_y[~valid] = -1.0
        return map_x.astype(np.float32), map_y.astype(np.float32)

    def transform(self, results: dict) -> dict:
        images = results.get("imgs")
        if not images:
            raise ValueError("SyntheticEquidistantFisheye requires decoded imgs")
        if self.probability < 1.0 and float(np.random.random()) >= self.probability:
            results["fisheye_applied"] = False
            return results
        height, width = images[0].shape[:2]
        if any(image.shape[:2] != (height, width) for image in images):
            raise ValueError("all clip frames must have identical dimensions")
        half_fov = self._sample(self.half_fov_range)
        azimuth = self._sample(self.azimuth_range) % 360.0
        map_x, map_y = self._remap(height, width, half_fov)
        center = ((width - 1) / 2.0, (height - 1) / 2.0)
        rotation = cv2.getRotationMatrix2D(center, azimuth, 1.0)
        output = []
        for image in images:
            warped = cv2.remap(
                image,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            if azimuth:
                warped = cv2.warpAffine(
                    warped,
                    rotation,
                    (width, height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )
            output.append(np.ascontiguousarray(warped))
        results["imgs"] = output
        results["img_shape"] = (height, width)
        results["fisheye_applied"] = True
        results["fisheye_half_fov_degrees"] = half_fov
        results["azimuth_rotation_degrees"] = azimuth
        results["azimuth_band_45deg"] = int(azimuth // 45.0) % 8
        return results

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(half_fov_degrees={self.half_fov_range}, "
            f"azimuth_degrees={self.azimuth_range}, probability={self.probability})"
        )
