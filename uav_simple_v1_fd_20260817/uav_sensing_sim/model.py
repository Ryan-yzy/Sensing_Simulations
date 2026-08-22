"""Reference symbols, physical link budget, receive UPA, and echo generation.

The default amplitude path uses the monostatic radar equation. The configured
37 dBm is total power across all occupied sensing subcarriers, so received
target power is divided by ``n_sc`` exactly once before it becomes a frequency-
domain RE voltage. Thermal noise is ``k*T*F*Delta_f`` per receive element and
occupied RE. A controlled-SNR mode remains available only for sensitivity
sweeps and algebraic tests.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .config import Beam, SimConfig, Target, derived_axes, ideal_beam_voltage_gain, slow_times_for_beam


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


def reference_received_power_w(cfg: SimConfig, target: Target) -> float:
    """Return total peak-beam echo power at one receive element in watts.

    This is the free-space monostatic radar equation before relative transmit-
    beam attenuation. ``tx_peak_gain_dbi`` and ``rx_element_gain_dbi`` are each
    included once; receive-array processing gain is deliberately excluded.
    """

    if target.range_m <= 0.0:
        raise ValueError("target range must be positive")
    wavelength_m = cfg.c_mps / cfg.fc_hz
    numerator = (
        dbm_to_w(cfg.tx_power_dbm)
        * db_to_linear(cfg.tx_peak_gain_dbi)
        * db_to_linear(cfg.rx_element_gain_dbi)
        * wavelength_m**2
        * db_to_linear(target.rcs_dbsm)
    )
    denominator = (
        (4.0 * math.pi) ** 3
        * target.range_m**4
        * db_to_linear(cfg.system_loss_db)
    )
    return numerator / denominator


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
        "amplitude_mode": cfg.amplitude_mode,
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
    wavelength_m = float(axes["wavelength_m"])
    delay_s = 2.0 * target.range_m / cfg.c_mps  # Monostatic two-way propagation delay.
    doppler_hz = 2.0 * target.radial_velocity_mps / wavelength_m  # Two-way Doppler.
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
) -> np.ndarray:
    """Superpose any number of point-target voltages, then add one shared AWGN cube.

    Target voltages, rather than powers, are added because all echoes occupy the
    same receiver samples. Each target has an independent initial phase. AWGN is
    added once after the sum. Its complex power is ``k*T*F*Delta_f`` in
    physical mode or ``cfg.noise_var`` in controlled mode, per element,
    occupied subcarrier, and slow-time sample.
    """

    target_list = tuple(targets)
    if not target_list:
        raise ValueError("at least one target is required; use an out-of-beam target for noise-only runs")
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

    signal = np.zeros((cfg.n_rx, cfg.n_sc, cfg.n_slow), dtype=np.complex64)
    for target, phase_rad, override_db in zip(target_list, phases, overrides):
        signal += simulate_target_component(
            cfg, beam, target, X, phase_rad=phase_rad, snr_in_db=override_db
        )
    if not noise_enabled:
        return signal
    noise_sigma = np.float32(math.sqrt(noise_power_per_re(cfg) / 2.0))
    noise_real = rng.standard_normal(signal.shape, dtype=np.float32)
    noise_imag = rng.standard_normal(signal.shape, dtype=np.float32)
    noise = noise_sigma * (noise_real + np.complex64(1j) * noise_imag)
    return (signal + noise).astype(np.complex64, copy=False)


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
