from __future__ import annotations

from math import atan, cos, hypot, isfinite, pi, sin, tan
from typing import Iterable


def perspective_to_equidistant_point(
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    half_fov_degrees: float,
) -> tuple[float, float]:
    """Map a perspective pixel to a same-size equidistant fisheye image."""

    _validate_geometry(width, height, half_fov_degrees)
    if not isfinite(x) or not isfinite(y):
        raise ValueError("pixel coordinates must be finite")
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    scale = min(width, height) / 2.0
    normalized_x = (x - center_x) / scale
    normalized_y = (y - center_y) / scale
    radius = hypot(normalized_x, normalized_y)
    if radius <= 1e-12:
        return center_x, center_y
    theta_max = half_fov_degrees * pi / 180.0
    destination_radius = atan(radius * tan(theta_max)) / theta_max
    factor = destination_radius / radius
    return (
        center_x + normalized_x * factor * scale,
        center_y + normalized_y * factor * scale,
    )


def equidistant_to_perspective_point(
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    half_fov_degrees: float,
) -> tuple[float, float]:
    """Inverse map used to build an OpenCV remap grid."""

    _validate_geometry(width, height, half_fov_degrees)
    if not isfinite(x) or not isfinite(y):
        raise ValueError("pixel coordinates must be finite")
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    scale = min(width, height) / 2.0
    normalized_x = (x - center_x) / scale
    normalized_y = (y - center_y) / scale
    radius = hypot(normalized_x, normalized_y)
    if radius <= 1e-12:
        return center_x, center_y
    theta_max = half_fov_degrees * pi / 180.0
    if radius * theta_max >= pi / 2.0:
        raise ValueError("fisheye pixel lies outside the source perspective domain")
    source_radius = tan(radius * theta_max) / tan(theta_max)
    factor = source_radius / radius
    return (
        center_x + normalized_x * factor * scale,
        center_y + normalized_y * factor * scale,
    )


def transform_bbox_xywh(
    bbox: Iterable[float],
    *,
    width: int,
    height: int,
    half_fov_degrees: float,
    edge_samples: int = 9,
) -> tuple[float, float, float, float] | None:
    """Conservatively enclose a warped box by sampling all four edges."""

    values = tuple(float(value) for value in bbox)
    if len(values) != 4 or not all(isfinite(value) for value in values):
        raise ValueError("bbox must contain four finite xywh values")
    if edge_samples < 2:
        raise ValueError("edge_samples must be at least two")
    x, y, box_width, box_height = values
    if box_width <= 0.0 or box_height <= 0.0:
        raise ValueError("bbox dimensions must be positive")
    x2, y2 = x + box_width, y + box_height
    source_points = []
    for index in range(edge_samples):
        fraction = index / (edge_samples - 1)
        source_points.extend(
            (
                (x + box_width * fraction, y),
                (x + box_width * fraction, y2),
                (x, y + box_height * fraction),
                (x2, y + box_height * fraction),
            )
        )
    transformed = [
        perspective_to_equidistant_point(
            px,
            py,
            width=width,
            height=height,
            half_fov_degrees=half_fov_degrees,
        )
        for px, py in source_points
    ]
    left = max(0.0, min(point[0] for point in transformed))
    top = max(0.0, min(point[1] for point in transformed))
    right = min(float(width), max(point[0] for point in transformed))
    bottom = min(float(height), max(point[1] for point in transformed))
    if right - left < 1.0 or bottom - top < 1.0:
        return None
    return left, top, right - left, bottom - top


def rotate_point_about_image_center(
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    angle_degrees: float,
) -> tuple[float, float]:
    """Apply OpenCV's positive image rotation around the optical center."""

    if width <= 1 or height <= 1:
        raise ValueError("image dimensions must exceed one pixel")
    if not all(isfinite(value) for value in (x, y, angle_degrees)):
        raise ValueError("rotation inputs must be finite")
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    angle = angle_degrees * pi / 180.0
    delta_x = x - center_x
    delta_y = y - center_y
    return (
        center_x + cos(angle) * delta_x + sin(angle) * delta_y,
        center_y - sin(angle) * delta_x + cos(angle) * delta_y,
    )


def rotate_bbox_xywh(
    bbox: Iterable[float],
    *,
    width: int,
    height: int,
    angle_degrees: float,
) -> tuple[float, float, float, float] | None:
    """Conservatively enclose an image-center-rotated bounding box."""

    values = tuple(float(value) for value in bbox)
    if len(values) != 4 or not all(isfinite(value) for value in values):
        raise ValueError("bbox must contain four finite xywh values")
    x, y, box_width, box_height = values
    if box_width <= 0.0 or box_height <= 0.0:
        raise ValueError("bbox dimensions must be positive")
    points = (
        (x, y),
        (x + box_width, y),
        (x, y + box_height),
        (x + box_width, y + box_height),
    )
    rotated = [
        rotate_point_about_image_center(
            px,
            py,
            width=width,
            height=height,
            angle_degrees=angle_degrees,
        )
        for px, py in points
    ]
    left = max(0.0, min(point[0] for point in rotated))
    top = max(0.0, min(point[1] for point in rotated))
    right = min(float(width), max(point[0] for point in rotated))
    bottom = min(float(height), max(point[1] for point in rotated))
    if right - left < 1.0 or bottom - top < 1.0:
        return None
    return left, top, right - left, bottom - top


def _validate_geometry(width: int, height: int, half_fov_degrees: float) -> None:
    if width <= 1 or height <= 1:
        raise ValueError("image dimensions must exceed one pixel")
    if not isfinite(half_fov_degrees) or not 45.0 <= half_fov_degrees <= 88.0:
        raise ValueError("half field-of-view must be in [45, 88] degrees")
