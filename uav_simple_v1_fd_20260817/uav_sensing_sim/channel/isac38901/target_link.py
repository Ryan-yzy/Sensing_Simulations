"""M0 free-space and M1 minimal UMa-AV monostatic target paths."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .config import ChannelProfile
from .geometry import MonostaticGeometry, compute_monostatic_geometry
from .rcs import dbsm_to_square_metres
from .types import ChannelRealization, Path
from .uma_av import uma_av_los_pathloss_db, uma_av_los_shadow_fading_std_db


SPEED_OF_LIGHT_MPS = 299_792_458.0


def _path_from_gain(
    profile: ChannelProfile,
    geometry: MonostaticGeometry,
    power_gain: float,
    metadata: dict[str, object],
    *,
    initial_phase_rad: float,
    target_id: int,
    spst_id: int,
) -> ChannelRealization:
    if not math.isfinite(initial_phase_rad):
        raise ValueError("initial_phase_rad must be finite")
    if not math.isfinite(power_gain) or power_gain <= 0.0:
        raise ValueError("power_gain must be finite and positive")
    wavelength_m = SPEED_OF_LIGHT_MPS / profile.fc_hz
    path = Path(
        delay_s=2.0 * geometry.distance_3d_m / SPEED_OF_LIGHT_MPS,
        doppler_hz=2.0 * geometry.closing_speed_mps / wavelength_m,
        complex_gain=math.sqrt(power_gain)
        * complex(math.cos(initial_phase_rad), math.sin(initial_phase_rad)),
        aod_rad=geometry.aod_rad,
        aoa_rad=geometry.aoa_rad,
        kind="target",
        target_id=target_id,
        spst_id=spst_id,
        metadata={
            **metadata,
            "profile_name": profile.name,
            "standard_version": profile.standard.standard_version,
            "scenario": profile.standard.scenario,
            "sensing_mode": profile.standard.sensing_mode,
            "target_type": profile.standard.target_type,
            "distance_2d_m": geometry.distance_2d_m,
            "distance_3d_m": geometry.distance_3d_m,
            "closing_speed_mps": geometry.closing_speed_mps,
            "complex_gain_includes_carrier_phase": False,
        },
    )
    return ChannelRealization(
        paths=(path,),
        profile_name=profile.name,
        metadata={
            "profile_name": profile.name,
            "standard_version": profile.standard.standard_version,
            "path_count": 1,
            "background_enabled": profile.background_enabled,
            "fast_fading_enabled": profile.fast_fading_enabled,
        },
    )


def build_free_space_channel(
    profile: ChannelProfile,
    *,
    bs_position_m: Sequence[float],
    uav_position_m: Sequence[float],
    bs_velocity_mps: Sequence[float] = (0.0, 0.0, 0.0),
    uav_velocity_mps: Sequence[float] = (0.0, 0.0, 0.0),
    rcs_dbsm: float | None = None,
    initial_phase_rad: float = 0.0,
    target_id: int = 0,
    spst_id: int = 0,
) -> ChannelRealization:
    """Build the previous free-space monostatic radar-equation channel."""

    geometry = compute_monostatic_geometry(
        bs_position_m=bs_position_m,
        uav_position_m=uav_position_m,
        bs_velocity_mps=bs_velocity_mps,
        uav_velocity_mps=uav_velocity_mps,
    )
    selected_rcs_dbsm = profile.rcs_dbsm if rcs_dbsm is None else rcs_dbsm
    rcs_square_metres = dbsm_to_square_metres(selected_rcs_dbsm)
    wavelength_m = SPEED_OF_LIGHT_MPS / profile.fc_hz
    power_gain = (
        rcs_square_metres
        * wavelength_m**2
        / ((4.0 * math.pi) ** 3 * geometry.distance_3d_m**4)
    )
    one_way_fspl_db = 20.0 * math.log10(
        4.0 * math.pi * geometry.distance_3d_m / wavelength_m
    )
    return _path_from_gain(
        profile,
        geometry,
        power_gain,
        {
            "channel_version": "legacy_free_space",
            "propagation_model": "free_space_radar_equation",
            "one_way_pathloss_db": one_way_fspl_db,
            "shadow_fading_db": 0.0,
            "shadow_tx_db": 0.0,
            "shadow_rx_db": 0.0,
            "rcs_dbsm": selected_rcs_dbsm,
            "rcs_square_metres": rcs_square_metres,
            "target_coupling_loss_db": -10.0 * math.log10(power_gain),
        },
        initial_phase_rad=initial_phase_rad,
        target_id=target_id,
        spst_id=spst_id,
    )

def build_minimal_uma_av_channel(
    profile: ChannelProfile,
    *,
    bs_position_m: Sequence[float],
    uav_position_m: Sequence[float],
    bs_velocity_mps: Sequence[float] = (0.0, 0.0, 0.0),
    uav_velocity_mps: Sequence[float] = (0.0, 0.0, 0.0),
    shadow_fading_db: float | None = None,
    shadow_rng: np.random.Generator | None = None,
    rcs_dbsm: float | None = None,
    initial_phase_rad: float = 0.0,
    target_id: int = 0,
    spst_id: int = 0,
) -> ChannelRealization:
    """Build one LOS-LOS SPST path with fixed Model-1 UAV RCS."""

    if profile.propagation_model != "uma_av_los":
        raise ValueError("minimal UMa-AV channel requires propagation_model='uma_av_los'")
    if shadow_fading_db is not None and shadow_rng is not None:
        raise ValueError("pass either shadow_fading_db or shadow_rng, not both")
    geometry = compute_monostatic_geometry(
        bs_position_m=bs_position_m,
        uav_position_m=uav_position_m,
        bs_velocity_mps=bs_velocity_mps,
        uav_velocity_mps=uav_velocity_mps,
    )
    uav_height_m = float(geometry.uav_position_m[2])
    pathloss_db = uma_av_los_pathloss_db(
        geometry.distance_3d_m, profile.fc_hz, uav_height_m
    )
    shadow_std_db = uma_av_los_shadow_fading_std_db(uav_height_m)
    if shadow_fading_db is not None:
        shared_shadow_db = float(shadow_fading_db)
    elif profile.shadow_fading_enabled and shadow_rng is not None:
        shared_shadow_db = float(shadow_rng.normal(0.0, shadow_std_db))
    else:
        shared_shadow_db = 0.0
    if not math.isfinite(shared_shadow_db):
        raise ValueError("shadow_fading_db must be finite")
    selected_rcs_dbsm = profile.rcs_dbsm if rcs_dbsm is None else rcs_dbsm
    rcs_square_metres = dbsm_to_square_metres(selected_rcs_dbsm)
    wavelength_m = SPEED_OF_LIGHT_MPS / profile.fc_hz
    wavelength_term_db = 10.0 * math.log10(wavelength_m**2 / (4.0 * math.pi))
    target_coupling_loss_db = (
        2.0 * pathloss_db
        + wavelength_term_db
        - selected_rcs_dbsm
        + 2.0 * shared_shadow_db
    )
    power_gain = 10.0 ** (-target_coupling_loss_db / 10.0)
    return _path_from_gain(
        profile,
        geometry,
        power_gain,
        {
            "channel_version": "tr38901_uma_av_fixed_rcs",
            "propagation_model": "TR 36.777 UMa-AV high-altitude LOS",
            "los": True,
            "one_way_pathloss_db": pathloss_db,
            "shadow_fading_std_db": shadow_std_db,
            "shadow_fading_db": shared_shadow_db,
            "shadow_tx_db": shared_shadow_db,
            "shadow_rx_db": shared_shadow_db,
            "share_monostatic_lsp": True,
            "rcs_model": "Model 1 deterministic",
            "rcs_dbsm": selected_rcs_dbsm,
            "rcs_square_metres": rcs_square_metres,
            "rcs_angle_component_linear": 1.0,
            "target_coupling_loss_db": target_coupling_loss_db,
        },
        initial_phase_rad=initial_phase_rad,
        target_id=target_id,
        spst_id=spst_id,
    )
