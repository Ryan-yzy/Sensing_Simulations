"""R4 reference propagation and tracking-stage spatial response models."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .config import (
    AntennaConfig,
    SimulationConfig,
    TrackingArrayConfig,
    TrackingSimulationConfig,
)


SPEED_OF_LIGHT_MPS = 299792458.0


@dataclass(frozen=True)
class TrackedPointTarget:
    range_m: float
    radial_velocity_mps: float
    azimuth_deg: float
    elevation_deg: float
    complex_amplitude: complex = 1.0 + 0.0j


def _as_float_array(value):
    return np.asarray(value, dtype=float)


def wrap_angle_deg(angle):
    """Wrap angles to [-180, 180)."""

    angle = _as_float_array(angle)
    return (angle + 180.0) % 360.0 - 180.0


def uma_av_los_probability(d2d_m, height_m):
    """TR 36.777 Table B-1 UMa-AV LOS probability.

    The project baseline only drops targets from 25 m to 300 m. A standard
    low-height UMa expression is retained for completeness below 22.5 m.
    """

    d2d = np.maximum(_as_float_array(d2d_m), 1e-9)
    height = _as_float_array(height_m)
    d2d, height = np.broadcast_arrays(d2d, height)
    probability = np.empty_like(d2d)

    low = height <= 22.5
    probability[low] = (
        np.minimum(18.0 / d2d[low], 1.0)
        * (1.0 - np.exp(-d2d[low] / 63.0))
        + np.exp(-d2d[low] / 63.0)
    )

    middle = (height > 22.5) & (height <= 100.0)
    if np.any(middle):
        p1 = 4300.0 * np.log10(height[middle]) - 3800.0
        d1 = np.maximum(460.0 * np.log10(height[middle]) - 700.0, 18.0)
        distance = d2d[middle]
        probability[middle] = np.where(
            distance <= d1,
            1.0,
            d1 / distance
            + np.exp(-distance / p1) * (1.0 - d1 / distance),
        )

    probability[height > 100.0] = 1.0
    return np.clip(probability, 0.0, 1.0)


def uma_av_pathloss_db(d3d_m, height_m, carrier_ghz: float, is_los):
    """TR 36.777 Table B-2 UMa-AV pathloss for aerial targets."""

    distance = np.maximum(_as_float_array(d3d_m), 1.0)
    height = _as_float_array(height_m)
    los = np.asarray(is_los, dtype=bool)
    distance, height, los = np.broadcast_arrays(distance, height, los)
    if carrier_ghz <= 0:
        raise ValueError("carrier_ghz must be positive")

    pl_los = 28.0 + 22.0 * np.log10(distance) + 20.0 * np.log10(carrier_ghz)
    nlos_candidate = (
        -17.5
        + (46.0 - 7.0 * np.log10(height)) * np.log10(distance)
        + 20.0 * np.log10(40.0 * np.pi * carrier_ghz / 3.0)
    )
    pl_nlos = np.maximum(pl_los, nlos_candidate)
    # TR 36.777 Table B-2 only defines UMa-AV NLOS up to hUT=100 m;
    # Table B-1 fixes LOS probability to 100% above that height.
    effective_los = los | (height > 100.0)
    return np.where(effective_los, pl_los, pl_nlos)


def uma_av_shadow_std_db(height_m, is_los):
    """TR 36.777 Table B-3 shadow-fading standard deviation."""

    height = _as_float_array(height_m)
    los = np.asarray(is_los, dtype=bool)
    height, los = np.broadcast_arrays(height, los)
    los_std = np.where(height <= 22.5, 4.0, 4.64 * np.exp(-0.0066 * height))
    return np.where(los, los_std, 6.0)


def thermal_noise_dbm(bandwidth_hz: float, noise_figure_db: float) -> float:
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be positive")
    return -174.0 + 10.0 * np.log10(bandwidth_hz) + noise_figure_db


def target_channel_loss_db(
    pathloss_tx_db,
    pathloss_rx_db,
    carrier_hz: float,
    rcs_dbsm,
    shadow_tx_db=0.0,
    shadow_rx_db=0.0,
):
    """Return the target-channel propagation loss before antenna gains.

    This is the power-scaling equation reproduced in R4-2601848: two
    pathloss legs, the radar wavelength term, RCS, and the two shadowing
    terms.  Antenna gains are deliberately kept outside this function so
    that the workbook's staged antenna calibration remains auditable.
    """

    if carrier_hz <= 0:
        raise ValueError("carrier_hz must be positive")
    wavelength_term_db = 10.0 * np.log10(
        SPEED_OF_LIGHT_MPS ** 2 / (4.0 * np.pi * carrier_hz ** 2)
    )
    return (
        _as_float_array(pathloss_tx_db)
        + _as_float_array(pathloss_rx_db)
        + wavelength_term_db
        - _as_float_array(rcs_dbsm)
        + _as_float_array(shadow_tx_db)
        + _as_float_array(shadow_rx_db)
    )


def coupling_loss_db(
    pathloss_tx_db,
    pathloss_rx_db,
    carrier_hz: float,
    rcs_dbsm,
    tx_gain_dbi=0.0,
    rx_gain_dbi=0.0,
    shadow_tx_db=0.0,
    shadow_rx_db=0.0,
):
    """Apply antenna gains to the target-channel propagation loss."""

    channel_loss = target_channel_loss_db(
        pathloss_tx_db,
        pathloss_rx_db,
        carrier_hz,
        rcs_dbsm,
        shadow_tx_db,
        shadow_rx_db,
    )
    return (
        channel_loss
        - _as_float_array(tx_gain_dbi)
        - _as_float_array(rx_gain_dbi)
    )


def _array_factor_gain_db(count: int, spacing_lambda: float, delta_direction):
    """Coherent array-factor gain normalized so its peak is 10log10(count)."""

    if count <= 0 or spacing_lambda <= 0:
        raise ValueError("array size and spacing must be positive")
    delta = _as_float_array(delta_direction)
    indices = np.arange(count, dtype=float)
    field = np.sum(
        np.exp(1j * 2.0 * np.pi * spacing_lambda * delta[..., None] * indices),
        axis=-1,
    )
    power_gain = np.maximum(np.abs(field) ** 2 / float(count), 1e-12)
    return 10.0 * np.log10(power_gain)


def antenna_gain_components(
    target_azimuth_deg,
    target_elevation_deg,
    sector_azimuth_deg,
    antenna: AntennaConfig,
    steering_mode: str,
    steering_azimuth_deg=None,
    steering_elevation_deg=None,
) -> Dict[str, np.ndarray]:
    """Return element, subarray, array and total gain toward a target."""

    az = _as_float_array(target_azimuth_deg)
    el = _as_float_array(target_elevation_deg)
    sector = _as_float_array(sector_azimuth_deg)
    az, el, sector = np.broadcast_arrays(az, el, sector)
    relative_az = np.deg2rad(wrap_angle_deg(az - sector))
    elevation_rad = np.deg2rad(el)
    # The element pattern is fixed to the physical panel.  Electronic beam
    # steering changes array weights, not the individual element boresight.
    horizontal_offset = wrap_angle_deg(np.rad2deg(relative_az))
    vertical_offset = el + antenna.mechanical_downtilt_deg

    if steering_mode == "ideal_target":
        steering_az = relative_az
        steering_el = elevation_rad
        subarray_steering_el = elevation_rad
    elif steering_mode == "boresight":
        steering_az = np.zeros_like(relative_az)
        steering_el = np.deg2rad(-antenna.mechanical_downtilt_deg) * np.ones_like(el)
        subarray_steering_el = np.deg2rad(
            -antenna.mechanical_downtilt_deg - antenna.subarray_downtilt_deg
        ) * np.ones_like(el)
    elif steering_mode == "fixed_tracking":
        if steering_azimuth_deg is None or steering_elevation_deg is None:
            raise ValueError("fixed tracking steering angles are required")
        steering_azimuth = _as_float_array(steering_azimuth_deg)
        steering_elevation = _as_float_array(steering_elevation_deg)
        steering_azimuth, steering_elevation = np.broadcast_arrays(
            steering_azimuth, steering_elevation
        )
        steering_azimuth = np.broadcast_to(steering_azimuth, az.shape)
        steering_elevation = np.broadcast_to(steering_elevation, el.shape)
        steering_az = np.deg2rad(wrap_angle_deg(steering_azimuth - sector))
        steering_el = np.deg2rad(steering_elevation)
        subarray_steering_el = steering_el
    else:
        raise ValueError(
            "steering_mode must be 'boresight', 'ideal_target', or 'fixed_tracking'"
        )

    horizontal_attenuation = np.minimum(
        12.0 * (horizontal_offset / antenna.horizontal_hpbw_deg) ** 2,
        antenna.front_back_cap_db,
    )
    vertical_attenuation = np.minimum(
        12.0 * (vertical_offset / antenna.vertical_hpbw_deg) ** 2,
        antenna.vertical_cap_db,
    )
    element_gain = antenna.element_max_gain_dbi - np.minimum(
        horizontal_attenuation + vertical_attenuation,
        antenna.front_back_cap_db,
    )

    target_u = np.cos(elevation_rad) * np.sin(relative_az)
    steering_u = np.cos(steering_el) * np.sin(steering_az)
    target_v = np.sin(elevation_rad)
    steering_v = np.sin(steering_el)

    subarray_gain = _array_factor_gain_db(
        antenna.subarray_elements_vertical,
        antenna.subarray_spacing_vertical_lambda,
        target_v - np.sin(subarray_steering_el),
    )
    horizontal_gain = _array_factor_gain_db(
        antenna.array_cols,
        antenna.spacing_horizontal_lambda,
        target_u - steering_u,
    )
    vertical_gain = _array_factor_gain_db(
        antenna.array_rows,
        antenna.spacing_vertical_lambda,
        target_v - steering_v,
    )
    array_gain = horizontal_gain + vertical_gain
    return {
        "element_dbi": element_gain,
        "subarray_db": subarray_gain,
        "array_db": array_gain,
        "total_dbi": element_gain + subarray_gain + array_gain,
    }


def array_steering_vector(
    azimuth_deg: float,
    elevation_deg: float,
    array: TrackingArrayConfig,
) -> np.ndarray:
    """Return the unnormalised row-major tracking-array response."""

    if not np.isfinite(azimuth_deg) or not np.isfinite(elevation_deg):
        raise ValueError("array steering angles must be finite")
    if min(
        array.rows,
        array.cols,
        array.spacing_horizontal_lambda,
        array.spacing_vertical_lambda,
    ) <= 0:
        raise ValueError("array dimensions and spacings must be positive")
    if array.rows * array.cols != array.rx_ports:
        raise ValueError("array dimensions do not match receive ports")
    azimuth_rad = np.deg2rad(azimuth_deg)
    elevation_rad = np.deg2rad(elevation_deg)
    direction_u = np.cos(elevation_rad) * np.sin(azimuth_rad)
    direction_v = np.sin(elevation_rad)
    row = np.arange(array.rows, dtype=float)[:, None]
    column = np.arange(array.cols, dtype=float)[None, :]
    phase = 2.0 * np.pi * (
        column * array.spacing_horizontal_lambda * direction_u
        + row * array.spacing_vertical_lambda * direction_v
    )
    return np.exp(1j * phase).reshape(-1)


def tracking_beam_weights(
    azimuth_deg: float,
    elevation_deg: float,
    array: TrackingArrayConfig,
) -> np.ndarray:
    """Return unit-norm fixed receive/transmit tracking weights."""

    response = array_steering_vector(azimuth_deg, elevation_deg, array)
    norm = np.linalg.norm(response)
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("tracking array response has invalid norm")
    return response / norm


def array_relative_gain(
    target_azimuth_deg: float,
    target_elevation_deg: float,
    steering_azimuth_deg: float,
    steering_elevation_deg: float,
    array: TrackingArrayConfig,
) -> float:
    """Return array power gain relative to the fixed beam centre."""

    weights = tracking_beam_weights(
        steering_azimuth_deg, steering_elevation_deg, array
    )
    target_response = array_steering_vector(
        target_azimuth_deg, target_elevation_deg, array
    )
    gain = abs(np.vdot(weights, target_response)) ** 2 / float(array.rx_ports)
    return float(np.clip(gain, 0.0, 1.0))


def sample_tracked_target_direction(
    config: TrackingSimulationConfig,
    rng: np.random.RandomState,
) -> Dict[str, float]:
    """Sample a target direction inside the local tracking-beam main lobe."""

    beam = config.tracking_beam
    if beam.target_direction_mode == "beam_center":
        azimuth_deg = beam.azimuth_deg
        elevation_deg = beam.elevation_deg
    elif beam.target_direction_mode == "fixed_offset":
        azimuth_deg = beam.azimuth_deg + beam.fixed_offset_azimuth_deg
        elevation_deg = beam.elevation_deg + beam.fixed_offset_elevation_deg
    elif beam.target_direction_mode == "uniform_in_beam":
        # The bounded local search excludes remote grating lobes caused by the
        # 2.1-lambda vertical port spacing. Those lobes are outside the current
        # tracker prior and remain a diagnostic, not an acquisition search.
        for _ in range(20000):
            azimuth_deg = beam.azimuth_deg + rng.uniform(-15.0, 15.0)
            elevation_deg = beam.elevation_deg + rng.uniform(-15.0, 15.0)
            gain = array_relative_gain(
                azimuth_deg,
                elevation_deg,
                beam.azimuth_deg,
                beam.elevation_deg,
                config.array,
            )
            gain_db = 10.0 * np.log10(max(gain, 1e-15))
            if gain_db >= beam.minimum_tx_relative_gain_db:
                break
        else:
            raise RuntimeError("unable to sample a target inside the tracking beam")
    else:
        raise ValueError("unsupported target direction mode")

    gain = array_relative_gain(
        azimuth_deg,
        elevation_deg,
        beam.azimuth_deg,
        beam.elevation_deg,
        config.array,
    )
    gain_db = 10.0 * np.log10(max(gain, 1e-15))
    if gain_db < beam.minimum_tx_relative_gain_db - 1e-12:
        raise ValueError("target direction is outside the configured tracking beam")
    return {
        "azimuth_deg": float(azimuth_deg),
        "elevation_deg": float(elevation_deg),
        "azimuth_offset_deg": float(azimuth_deg - beam.azimuth_deg),
        "elevation_offset_deg": float(elevation_deg - beam.elevation_deg),
        "tx_relative_gain": float(gain),
        "tx_relative_gain_db": float(gain_db),
    }


def drop_uma_target_scenarios(
    config: SimulationConfig,
    n_drops: int,
    rng: np.random.RandomState,
) -> Dict[str, np.ndarray]:
    """Drop complete center-site scenarios using the RAN1 constraints.

    Each Monte Carlo drop contains exactly ``targets_per_sector`` targets
    in every center-site sector.  Both minimum-distance constraints are
    evaluated in 3D, as stated in the RAN1 Agreement reproduced by
    R4-2601848.
    """

    if n_drops <= 0:
        raise ValueError("n_drops must be positive")
    sectors = config.scenario.sectors_per_site
    per_sector = config.scenario.targets_per_sector
    targets_per_drop = sectors * per_sector
    outer_radius = config.scenario.isd_m / np.sqrt(3.0)
    sector_template = np.repeat(np.arange(sectors, dtype=int), per_sector)
    sector_index = np.broadcast_to(
        sector_template[None, :], (n_drops, targets_per_drop)
    ).copy()
    x_m = np.empty((n_drops, targets_per_drop), dtype=float)
    y_m = np.empty_like(x_m)
    z_m = np.empty_like(x_m)
    min_bs = config.scenario.min_bs_target_distance_m
    min_target = config.scenario.min_target_target_distance_m

    for drop_index in range(n_drops):
        accepted = []
        for target_index, current_sector in enumerate(sector_template):
            for _ in range(10000):
                sector_azimuth = 30.0 + 120.0 * current_sector
                bearing = sector_azimuth + rng.uniform(-60.0, 60.0)
                radius = outer_radius * np.sqrt(rng.uniform())
                altitude = rng.uniform(
                    config.target.altitude_min_m,
                    config.target.altitude_max_m,
                )
                bearing_rad = np.deg2rad(bearing)
                candidate = np.array(
                    [
                        radius * np.cos(bearing_rad),
                        radius * np.sin(bearing_rad),
                        altitude,
                    ]
                )
                bs_distance = np.linalg.norm(
                    candidate - np.array([0.0, 0.0, config.scenario.bs_height_m])
                )
                if bs_distance < min_bs:
                    continue
                if accepted and np.any(
                    np.linalg.norm(np.asarray(accepted) - candidate, axis=1)
                    < min_target
                ):
                    continue
                accepted.append(candidate)
                x_m[drop_index, target_index] = candidate[0]
                y_m[drop_index, target_index] = candidate[1]
                z_m[drop_index, target_index] = candidate[2]
                break
            else:
                raise RuntimeError("unable to satisfy target separation constraints")

    target_azimuth = wrap_angle_deg(np.rad2deg(np.arctan2(y_m, x_m)))
    sector_azimuth = 30.0 + 120.0 * sector_index
    return {
        "x_m": x_m,
        "y_m": y_m,
        "z_m": z_m,
        "d2d_m": np.hypot(x_m, y_m),
        "sector_index": sector_index,
        "sector_azimuth_deg": sector_azimuth,
        "target_azimuth_deg": target_azimuth,
        "speed_mps": rng.uniform(
            config.target.horizontal_speed_min_mps,
            config.target.horizontal_speed_max_mps,
            size=x_m.shape,
        ),
        "heading_deg": rng.uniform(-180.0, 180.0, size=x_m.shape),
    }


def drop_uma_targets(
    config: SimulationConfig,
    count: int,
    rng: np.random.RandomState,
) -> Dict[str, np.ndarray]:
    """Return flattened targets drawn from complete constrained scenarios."""

    if count <= 0:
        raise ValueError("count must be positive")
    targets_per_drop = (
        config.scenario.sectors_per_site * config.scenario.targets_per_sector
    )
    n_drops = int(np.ceil(float(count) / targets_per_drop))
    scenarios = drop_uma_target_scenarios(config, n_drops, rng)
    total = n_drops * targets_per_drop
    selection = rng.permutation(total)[:count]
    flattened = {}
    for name, values in scenarios.items():
        flattened[name] = np.asarray(values).reshape(total)[selection]
    flattened["drop_index"] = (selection // targets_per_drop).astype(int)
    return flattened


def simulate_sls(
    config: SimulationConfig,
    count: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Generate proposal-aligned monostatic large-scale calibration samples."""

    sample_count = count or config.monte_carlo.sls_drops
    random_seed = config.monte_carlo.seed if seed is None else seed
    rng = np.random.RandomState(random_seed)
    targets = drop_uma_targets(config, sample_count, rng)
    vertical = targets["z_m"] - config.scenario.bs_height_m
    d3d = np.sqrt(targets["d2d_m"] ** 2 + vertical ** 2)
    elevation = np.rad2deg(np.arctan2(vertical, targets["d2d_m"]))
    los_probability = uma_av_los_probability(targets["d2d_m"], targets["z_m"])
    is_los = rng.uniform(size=sample_count) <= los_probability
    mean_pathloss = uma_av_pathloss_db(
        d3d,
        targets["z_m"],
        config.scenario.carrier_hz / 1e9,
        is_los,
    )
    shadow_std = uma_av_shadow_std_db(targets["z_m"], is_los)
    shadow_1 = rng.normal(0.0, shadow_std)
    rho = config.propagation.monostatic_shadow_correlation
    shadow_2 = rho * shadow_1 + np.sqrt(max(0.0, 1.0 - rho ** 2)) * rng.normal(
        0.0, shadow_std
    )
    rcs_dbsm = rng.normal(
        config.target.rcs_mean_dbsm,
        config.target.rcs_std_db,
        size=sample_count,
    )
    boresight = antenna_gain_components(
        targets["target_azimuth_deg"],
        elevation,
        targets["sector_azimuth_deg"],
        config.antenna,
        "boresight",
    )
    ideal = antenna_gain_components(
        targets["target_azimuth_deg"],
        elevation,
        targets["sector_azimuth_deg"],
        config.antenna,
        "ideal_target",
    )
    channel_loss = target_channel_loss_db(
        mean_pathloss,
        mean_pathloss,
        config.scenario.carrier_hz,
        rcs_dbsm,
        shadow_1,
        shadow_2,
    )
    # The R4-2611910 calibration compares transmit beam steering while the
    # received quantity is per reference receive port.  Applying the full
    # array gain again at Rx would double-count coherent combining that is
    # performed later by the spatial detector.
    boresight_loss = channel_loss - boresight["total_dbi"]
    ideal_loss = channel_loss - ideal["total_dbi"]
    one_way_pathloss = mean_pathloss + shadow_1
    noise_dbm = thermal_noise_dbm(
        config.scenario.bandwidth_hz, config.scenario.noise_figure_db
    )
    radial_velocity = targets["speed_mps"] * np.cos(
        np.deg2rad(targets["heading_deg"] - targets["target_azimuth_deg"])
    )
    return {
        **targets,
        "d3d_m": d3d,
        "elevation_deg": elevation,
        "is_los": is_los,
        "los_probability": los_probability,
        "one_way_pathloss_db": one_way_pathloss,
        "rcs_dbsm": rcs_dbsm,
        "target_channel_loss_db": channel_loss,
        "boresight_tx_gain_dbi": boresight["total_dbi"],
        "ideal_tx_gain_dbi": ideal["total_dbi"],
        # Backward-compatible aliases; these are transmit-side gains.
        "boresight_gain_dbi": boresight["total_dbi"],
        "ideal_gain_dbi": ideal["total_dbi"],
        "boresight_coupling_loss_db": boresight_loss,
        "ideal_coupling_loss_db": ideal_loss,
        "ideal_received_power_dbm": config.scenario.tx_power_dbm - ideal_loss,
        "ideal_snr_db": config.scenario.tx_power_dbm - ideal_loss - noise_dbm,
        "radial_velocity_mps": radial_velocity,
    }
