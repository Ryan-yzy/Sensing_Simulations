"""One authoritative geometry calculation for both monostatic legs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class MonostaticGeometry:
    """Geometry and motion values shared by PL, delay, Doppler, and angles."""

    bs_position_m: tuple[float, float, float]
    uav_position_m: tuple[float, float, float]
    bs_velocity_mps: tuple[float, float, float]
    uav_velocity_mps: tuple[float, float, float]
    distance_2d_m: float
    distance_3d_m: float
    forward_direction: tuple[float, float, float]
    return_direction: tuple[float, float, float]
    closing_speed_mps: float
    aod_rad: tuple[float, float]
    aoa_rad: tuple[float, float]


def _vector3(name: str, value: Sequence[float]) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain three finite values")
    return array


def compute_monostatic_geometry(
    *,
    bs_position_m: Sequence[float],
    uav_position_m: Sequence[float],
    bs_velocity_mps: Sequence[float] = (0.0, 0.0, 0.0),
    uav_velocity_mps: Sequence[float] = (0.0, 0.0, 0.0),
) -> MonostaticGeometry:
    """Compute coupled forward/return geometry and the approaching-positive speed."""

    bs_position = _vector3("bs_position_m", bs_position_m)
    uav_position = _vector3("uav_position_m", uav_position_m)
    bs_velocity = _vector3("bs_velocity_mps", bs_velocity_mps)
    uav_velocity = _vector3("uav_velocity_mps", uav_velocity_mps)
    delta = uav_position - bs_position
    distance_2d = float(np.hypot(delta[0], delta[1]))
    distance_3d = float(np.linalg.norm(delta))
    if distance_3d <= 0.0:
        raise ValueError("BS and UAV positions must be distinct")
    forward = delta / distance_3d
    reverse = -forward
    relative_velocity = uav_velocity - bs_velocity
    closing_speed = -float(np.dot(relative_velocity, forward))
    aod = (
        math.atan2(float(forward[1]), float(forward[0])),
        math.asin(float(forward[2])),
    )
    aoa = (
        math.atan2(float(reverse[1]), float(reverse[0])),
        math.asin(float(reverse[2])),
    )
    return MonostaticGeometry(
        bs_position_m=tuple(float(value) for value in bs_position),
        uav_position_m=tuple(float(value) for value in uav_position),
        bs_velocity_mps=tuple(float(value) for value in bs_velocity),
        uav_velocity_mps=tuple(float(value) for value in uav_velocity),
        distance_2d_m=distance_2d,
        distance_3d_m=distance_3d,
        forward_direction=tuple(float(value) for value in forward),
        return_direction=tuple(float(value) for value in reverse),
        closing_speed_mps=closing_speed,
        aod_rad=aod,
        aoa_rad=aoa,
    )
