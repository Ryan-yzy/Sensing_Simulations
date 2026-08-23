"""Minimal high-altitude LOS rules referenced by TR 38.901 Clause 7.9.3."""

from __future__ import annotations

import math


MIN_TARGET_DISTANCE_M = 10.0
MAX_UMA_AV_DISTANCE_M = 5000.0
MIN_FORCED_LOS_UAV_HEIGHT_M = 100.0
MAX_UMA_AV_UAV_HEIGHT_M = 300.0


def validate_high_altitude_los_domain(distance_3d_m: float, uav_height_m: float) -> None:
    """Validate the deliberately narrow first-version UMa-AV LOS domain."""

    if not math.isfinite(distance_3d_m) or not (
        MIN_TARGET_DISTANCE_M <= distance_3d_m <= MAX_UMA_AV_DISTANCE_M
    ):
        raise ValueError(
            f"3D target distance must be within [{MIN_TARGET_DISTANCE_M}, "
            f"{MAX_UMA_AV_DISTANCE_M}] m"
        )
    if not math.isfinite(uav_height_m) or not (
        MIN_FORCED_LOS_UAV_HEIGHT_M < uav_height_m <= MAX_UMA_AV_UAV_HEIGHT_M
    ):
        raise ValueError(
            "UAV height must be above 100 m and at most 300 m for the "
            "minimal forced-LOS UMa-AV channel"
        )


def uma_av_los_pathloss_db(
    distance_3d_m: float, fc_hz: float, uav_height_m: float
) -> float:
    """Return `28 + 22 log10(d3D) + 20 log10(fc/GHz)` in dB."""

    validate_high_altitude_los_domain(distance_3d_m, uav_height_m)
    if not math.isfinite(fc_hz) or fc_hz <= 0.0:
        raise ValueError("fc_hz must be finite and positive")
    return (
        28.0
        + 22.0 * math.log10(distance_3d_m)
        + 20.0 * math.log10(fc_hz / 1e9)
    )


def uma_av_los_shadow_fading_std_db(uav_height_m: float) -> float:
    """Return the high-altitude LOS shadow-fading standard deviation in dB."""

    if not math.isfinite(uav_height_m) or uav_height_m <= 0.0:
        raise ValueError("uav_height_m must be finite and positive")
    return 4.64 * math.exp(-0.0066 * uav_height_m)
