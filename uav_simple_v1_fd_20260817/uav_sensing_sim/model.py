"""Reference symbols, physical link budget, receive UPA, and echo generation.

The default amplitude path uses the monostatic radar equation. The configured
37 dBm is total power across all occupied sensing subcarriers, so received
target power is divided by ``n_sc`` exactly once before it becomes a frequency-
domain RE voltage. Thermal noise is ``k*T*F*Delta_f`` per receive element and
occupied RE. A controlled-SNR mode remains available only for sensitivity
sweeps and algebraic tests.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Sequence

import numpy as np

from .config import Beam, SimConfig, Target, derived_axes, ideal_beam_voltage_gain, slow_times_for_beam
from .channel.isac38901 import (
    ChannelRealization,
    build_free_space_channel,
    build_minimal_uma_av_channel,
    calibration_6ghz_minimal,
    engineering_4ghz_ofdm,
    engineering_4ghz_ofdm_standard_rcs,
)


def make_qpsk_reference(rng: np.random.Generator, cfg: SimConfig) -> np.ndarray:
    """Generate unit-energy QPSK values X[k,m] with shape (subcarrier, slow time)."""

    symbols = rng.integers(0, 4, size=(cfg.n_sc, cfg.n_slow), dtype=np.int8)
    table = np.asarray([1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j])
    return table[symbols].astype(np.complex64)


def rx_ula_steering(az_deg: float, el_deg: float, cfg: SimConfig) -> np.ndarray:
    """Return horizontal ULA voltage response a[p] for a far-field direction.

    The dimensionless spatial frequency is
    ``d_h/lambda * cos(elevation) * sin(azimuth)`` cycles per element. A
    positive azimuth therefore produces a positive spatial-FFT peak.
    """

    az_rad = np.deg2rad(az_deg)
    el_rad = np.deg2rad(el_deg)
    spatial_frequency = cfg.d_h_lambda * np.cos(el_rad) * np.sin(az_rad)
    indices = np.arange(cfg.n_rx_h, dtype=np.float32)
    return np.exp(1j * 2.0 * np.pi * indices * spatial_frequency).astype(np.complex64)


def rx_upa_steering(az_deg: float, el_deg: float, cfg: SimConfig) -> np.ndarray:
    """Return the flattened vertical-by-horizontal UPA voltage response.

    Element order is ``vertical_row * n_rx_h + horizontal_column``. Horizontal
    direction frequency is ``d_h*cos(el)*sin(az)`` and vertical direction
    frequency is ``d_v*sin(el)`` cycles per element.
    """

    az_rad = np.deg2rad(az_deg)
    el_rad = np.deg2rad(el_deg)
    horizontal_frequency = cfg.d_h_lambda * np.cos(el_rad) * np.sin(az_rad)
    vertical_frequency = cfg.d_v_lambda * np.sin(el_rad)
    rows = np.arange(cfg.n_rx_v, dtype=np.float32)[:, None]
    columns = np.arange(cfg.n_rx_h, dtype=np.float32)[None, :]
    phase_cycles = rows * vertical_frequency + columns * horizontal_frequency
    return np.exp(1j * 2.0 * np.pi * phase_cycles).reshape(-1).astype(np.complex64)


def db_to_linear(value_db: float) -> float:
    """Convert a finite power ratio in dB to a linear ratio."""

    return 10.0 ** (value_db / 10.0)


def dbm_to_w(value_dbm: float) -> float:
    """Convert power in dBm to watts."""

    return 1e-3 * db_to_linear(value_dbm)


def thermal_noise_power_per_re_w(cfg: SimConfig) -> float:
    """Return ``k*T*F*Delta_f`` for one receive element and occupied RE."""

    return (
        cfg.boltzmann_j_per_k
        * cfg.reference_temperature_k
        * db_to_linear(cfg.noise_figure_db)
        * cfg.scs_hz
    )


def _target_cartesian_state(
    cfg: SimConfig, target: Target
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Map the existing range/angle/radial truth to one Cartesian geometry."""

    if target.range_m <= 0.0:
        raise ValueError("target range must be positive")
    azimuth_rad = math.radians(target.azimuth_deg)
    elevation_rad = math.radians(target.elevation_deg)
    direction = (
        math.cos(elevation_rad) * math.cos(azimuth_rad),
        math.cos(elevation_rad) * math.sin(azimuth_rad),
        math.sin(elevation_rad),
    )
    bs_position = (0.0, 0.0, cfg.bs_height_m)
    uav_position = tuple(
        bs_position[index] + target.range_m * direction[index]
        for index in range(3)
    )
    bs_velocity = (0.0, 0.0, 0.0)
    uav_velocity = tuple(-target.radial_velocity_mps * value for value in direction)
    return bs_position, uav_position, bs_velocity, uav_velocity


def build_target_channel_realization(
    cfg: SimConfig, target: Target, *, initial_phase_rad: float = 0.0
) -> ChannelRealization:
    """Build the selected one-path UAV channel without adding carrier phase."""

    bs_position, uav_position, bs_velocity, uav_velocity = _target_cartesian_state(
        cfg, target
    )
    actual_uav_height_m = uav_position[2]
    if cfg.channel_model == "legacy_free_space":
        base_legacy_profile = engineering_4ghz_ofdm()
        profile = replace(
            base_legacy_profile,
            name="legacy_free_space",
            fc_hz=cfg.fc_hz,
            bs_height_m=cfg.bs_height_m,
            uav_height_m=actual_uav_height_m,
            rcs_dbsm=target.rcs_dbsm,
            tx_power_dbm=cfg.tx_power_dbm,
            noise_figure_db=cfg.noise_figure_db,
            standard=replace(
                base_legacy_profile.standard,
                standard_version=cfg.standard_version,
                target_channel_clause="legacy free-space monostatic radar equation",
            ),
        )
        return build_free_space_channel(
            profile,
            bs_position_m=bs_position,
            uav_position_m=uav_position,
            bs_velocity_mps=bs_velocity,
            uav_velocity_mps=uav_velocity,
            rcs_dbsm=target.rcs_dbsm,
            initial_phase_rad=initial_phase_rad,
        )

    if math.isclose(cfg.fc_hz, 6e9, rel_tol=0.0, abs_tol=1e-6):
        base_profile = calibration_6ghz_minimal()
    elif math.isclose(cfg.fc_hz, 4e9, rel_tol=0.0, abs_tol=1e-6):
        base_profile = engineering_4ghz_ofdm_standard_rcs()
    else:
        base_profile = replace(
            calibration_6ghz_minimal(),
            name=f"tr38901_uma_av_fixed_rcs_{cfg.fc_hz / 1e9:g}ghz",
            fc_hz=cfg.fc_hz,
        )
    profile = replace(
        base_profile,
        bs_height_m=cfg.bs_height_m,
        uav_height_m=actual_uav_height_m,
        rcs_dbsm=cfg.channel_rcs_dbsm,
        shadow_fading_enabled=cfg.shadow_fading_enabled,
        tx_power_dbm=cfg.tx_power_dbm,
        noise_figure_db=cfg.noise_figure_db,
        standard=replace(
            base_profile.standard,
            standard_version=cfg.standard_version,
        ),
    )
    return build_minimal_uma_av_channel(
        profile,
        bs_position_m=bs_position,
        uav_position_m=uav_position,
        bs_velocity_mps=bs_velocity,
        uav_velocity_mps=uav_velocity,
        shadow_fading_db=cfg.shadow_fading_db,
        rcs_dbsm=cfg.channel_rcs_dbsm,
        initial_phase_rad=initial_phase_rad,
    )


def reference_received_power_w(cfg: SimConfig, target: Target) -> float:
    """Return total peak-beam echo power at one receive element in watts.

    This is the free-space monostatic radar equation before relative transmit-
    beam attenuation. ``tx_peak_gain_dbi`` and ``rx_element_gain_dbi`` are each
    included once; receive-array processing gain is deliberately excluded.
    """

    path = build_target_channel_realization(cfg, target).paths[0]
    transmit_and_antenna_power_w = (
        dbm_to_w(cfg.tx_power_dbm)
        * db_to_linear(cfg.tx_peak_gain_dbi)
        * db_to_linear(cfg.rx_element_gain_dbi)
    )
    return (
        transmit_and_antenna_power_w
        * path.power_gain
        / db_to_linear(cfg.system_loss_db)
    )


def noise_power_per_re(cfg: SimConfig) -> float:
    """Return complex noise power in the active amplitude mode."""

    if cfg.amplitude_mode == "radar_equation":
        return thermal_noise_power_per_re_w(cfg)
    return cfg.noise_var


def reference_re_snr_db(
    cfg: SimConfig, target: Target, snr_in_db: float | None = None
) -> float:
    """Return reference per-element, per-RE input SNR for one target."""

    if cfg.amplitude_mode == "snr_controlled":
        return float(
            cfg.snr_in_db
            if snr_in_db is None and target.snr_in_db is None
            else target.snr_in_db
            if snr_in_db is None
            else snr_in_db
        )
    signal_power_per_re_w = reference_received_power_w(cfg, target) / cfg.n_sc
    return 10.0 * math.log10(signal_power_per_re_w / noise_power_per_re(cfg))


def target_voltage_magnitude(cfg: SimConfig, snr_in_db: float) -> float:
    """Map reference per-RE SNR in dB to target voltage magnitude |alpha|."""

    return math.sqrt(cfg.noise_var * 10.0 ** (snr_in_db / 10.0))


def target_reference_voltage_magnitude(
    cfg: SimConfig, target: Target, snr_in_db: float | None = None
) -> float:
    """Return reference target voltage for the selected amplitude mode."""

    if cfg.amplitude_mode == "radar_equation":
        return math.sqrt(reference_received_power_w(cfg, target) / cfg.n_sc)
    controlled_snr_db = reference_re_snr_db(cfg, target, snr_in_db)
    return target_voltage_magnitude(cfg, controlled_snr_db)


def actual_re_snr_db(reference_snr_db: float, beam_voltage_gain: float) -> float:
    """Return actual per-element, per-RE SNR after transmit-beam attenuation."""

    if beam_voltage_gain < 0.0:
        raise ValueError("beam voltage gain cannot be negative")
    if beam_voltage_gain == 0.0:
        return float("-inf")
    return reference_snr_db + 20.0 * math.log10(beam_voltage_gain)


def snr_definition(cfg: SimConfig) -> dict[str, object]:
    """Return a machine-readable statement of the simulation's SNR contract."""

    definition = {
        "signal_engine": cfg.signal_engine,
        "amplitude_mode": cfg.amplitude_mode,
        "channel_model": cfg.channel_model,
        "standard_version": cfg.standard_version,
        "fixed_channel_rcs_dbsm": (
            cfg.channel_rcs_dbsm
            if cfg.channel_model == "tr38901_uma_av_fixed_rcs"
            else None
        ),
        "name": "per_receive_element_per_occupied_RE_reference_input_SNR",
        "linear_formula": "SNR_RE_ref_i = (P_r_ref_i/N_sc) / P_noise_RE",
        "noise_power_formula": "P_noise_RE = k*T0*F*Delta_f",
        "beam_formula_db": "SNR_RE_beam_i_dB = SNR_RE_ref_i_dB + 20*log10(|g_b_i|)",
        "reference_beam_voltage_gain": 1.0,
        "tx_power_dbm_total": cfg.tx_power_dbm,
        "tx_peak_gain_dbi": cfg.tx_peak_gain_dbi,
        "rx_element_gain_dbi": cfg.rx_element_gain_dbi,
        "noise_figure_db": cfg.noise_figure_db,
        "system_loss_db": cfg.system_loss_db,
        "complex_noise_power_per_re": noise_power_per_re(cfg),
        "excluded_gains": [
            "receive_array_gain",
            "range_processing_gain",
            "doppler_processing_gain",
            "window_coherent_gain_or_loss",
            "FFT_zero_padding",
        ],
    }
    if cfg.amplitude_mode == "snr_controlled":
        definition.update(
            {
                "noise_power_formula": "E{|W[p,k,m]|^2} = noise_var",
                "default_reference_snr_db": cfg.snr_in_db,
                "complex_noise_variance": cfg.noise_var,
            }
        )
    return definition


def target_amplitude(
    cfg: SimConfig, rng: np.random.Generator, snr_in_db: float | None = None
) -> complex:
    """Backward-compatible random-phase alpha for one controlled-SNR target."""

    reference_snr_db = cfg.snr_in_db if snr_in_db is None else snr_in_db
    phase_rad = rng.uniform(0.0, 2.0 * np.pi)
    return complex(target_voltage_magnitude(cfg, reference_snr_db) * np.exp(1j * phase_rad))


def simulate_target_component(
    cfg: SimConfig,
    beam: Beam,
    target: Target,
    X: np.ndarray,
    *,
    phase_rad: float,
    snr_in_db: float | None = None,
) -> np.ndarray:
    """Generate one noiseless target voltage cube Y_i[p,k,m].

    ``range_m`` creates the two-way delay phase ``exp(-j*2*pi*f_k*tau)``.
    Positive ``radial_velocity_mps`` creates positive Doppler phase
    ``exp(+j*2*pi*f_D*t_m)``. The output shape is
    ``(n_rx_h, n_sc, n_slow)`` and the dtype is complex64.
    """

    if X.shape != (cfg.n_sc, cfg.n_slow):
        raise ValueError(f"X has shape {X.shape}, expected {(cfg.n_sc, cfg.n_slow)}")
    axes = derived_axes(cfg)
    path = build_target_channel_realization(cfg, target)
    delay_s = path.paths[0].delay_s
    doppler_hz = path.paths[0].doppler_hz
    absolute_times_s = slow_times_for_beam(beam, cfg)
    relative_times_s = absolute_times_s - absolute_times_s[0]
    delay_phase = np.exp(
        -1j * 2.0 * np.pi * axes["f_sc_hz"][:, None] * delay_s
    ).astype(np.complex64)
    doppler_phase = np.exp(
        1j * 2.0 * np.pi * doppler_hz * relative_times_s[None, :]
    ).astype(np.complex64)
    steering = rx_upa_steering(target.azimuth_deg, target.elevation_deg, cfg)[:, None, None]
    beam_voltage_gain = ideal_beam_voltage_gain(beam, target, cfg.beam_pattern)
    alpha = target_reference_voltage_magnitude(cfg, target, snr_in_db) * np.exp(
        1j * phase_rad
    )
    return (
        np.complex64(alpha * beam_voltage_gain)
        * steering
        * X[None, :, :]
        * delay_phase[None, :, :]
        * doppler_phase[None, :, :]
    ).astype(np.complex64, copy=False)


def simulate_fd_echo_multi(
    cfg: SimConfig,
    beam: Beam,
    targets: Sequence[Target],
    X: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_enabled: bool = True,
    phases_rad: Sequence[float] | None = None,
    snr_overrides_db: Sequence[float | None] | None = None,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Superpose any number of point-target voltages, then add one shared AWGN cube.

    Target voltages, rather than powers, are added because all echoes occupy the
    same receiver samples. Each target has an independent initial phase. AWGN is
    added once after the sum. Its complex power is ``k*T*F*Delta_f`` in
    physical mode or ``cfg.noise_var`` in controlled mode, per element,
    occupied subcarrier, and slow-time sample.
    """

    target_list = tuple(targets)
    if phases_rad is None:
        phases = tuple(float(value) for value in rng.uniform(0.0, 2.0 * np.pi, len(target_list)))
    else:
        phases = tuple(float(value) for value in phases_rad)
    if len(phases) != len(target_list):
        raise ValueError("phases_rad must have one value per target")
    if snr_overrides_db is None:
        overrides: tuple[float | None, ...] = (None,) * len(target_list)
    else:
        overrides = tuple(snr_overrides_db)
    if len(overrides) != len(target_list):
        raise ValueError("snr_overrides_db must have one value per target")

    components = tuple(
        simulate_target_component(
            cfg, beam, target, X, phase_rad=phase_rad, snr_in_db=override_db
        )
        for target, phase_rad, override_db in zip(target_list, phases, overrides)
    )
    signal = np.zeros((cfg.n_rx, cfg.n_sc, cfg.n_slow), dtype=np.complex64)
    for component in components:
        signal += component
    if not noise_enabled:
        received = signal
    else:
        noise_sigma = np.float32(math.sqrt(noise_power_per_re(cfg) / 2.0))
        noise_real = rng.standard_normal(signal.shape, dtype=np.float32)
        noise_imag = rng.standard_normal(signal.shape, dtype=np.float32)
        noise = noise_sigma * (noise_real + np.complex64(1j) * noise_imag)
        received = (signal + noise).astype(np.complex64, copy=False)
    return (received, components) if return_components else received


def simulate_fd_echo(
    cfg: SimConfig,
    beam: Beam,
    target: Target,
    X: np.ndarray,
    rng: np.random.Generator,
    *,
    snr_in_db: float | None = None,
    noise_enabled: bool = True,
) -> np.ndarray:
    """Backward-compatible one-target wrapper around :func:`simulate_fd_echo_multi`."""

    return simulate_fd_echo_multi(
        cfg,
        beam,
        [target],
        X,
        rng,
        noise_enabled=noise_enabled,
        snr_overrides_db=[snr_in_db],
    )
