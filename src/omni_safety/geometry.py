from __future__ import annotations

from math import cos, sin

from .ports import Position3D


def enu_to_ned(vector: Position3D) -> Position3D:
    """Convert ROS ENU coordinates to PX4 NED coordinates."""

    return Position3D(vector.y, vector.x, -vector.z)


def ned_to_enu(vector: Position3D) -> Position3D:
    return Position3D(vector.y, vector.x, -vector.z)


def flu_to_frd(vector: Position3D) -> Position3D:
    """Convert ROS body FLU coordinates to PX4 body FRD coordinates."""

    return Position3D(vector.x, -vector.y, -vector.z)


def away_goal(
    current: Position3D,
    threat_azimuth_rad: float,
    safe_distance_m: float,
) -> Position3D:
    """Return a level ENU goal directly away from a threat bearing.

    This only proposes a goal. A planner and CommandArbiter must still validate
    the complete path against static and dynamic clearances.
    """

    return Position3D(
        current.x - safe_distance_m * cos(threat_azimuth_rad),
        current.y - safe_distance_m * sin(threat_azimuth_rad),
        current.z,
    )

