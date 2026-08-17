"""Known OFDM sensing grid and deterministic target echo generation."""

from typing import Dict, Optional
import warnings

import numpy as np

from .config import WaveformConfig
from .propagation import SPEED_OF_LIGHT_MPS


def occupied_subcarrier_indices(waveform: WaveformConfig) -> np.ndarray:
    """Return contiguous baseband indices ordered from negative to positive."""

    count = waveform.occupied_subcarriers
    if count <= 0 or count % 2:
        raise ValueError("occupied subcarrier count must be positive and even")
    return np.arange(-count // 2, count // 2, dtype=int)


def make_known_grid(waveform: WaveformConfig, seed: int) -> np.ndarray:
    """Create fixed, unit-power QPSK symbols on every occupied resource."""

    rng = np.random.RandomState(seed)
    shape = (waveform.sensing_symbols, waveform.occupied_subcarriers)
    real = 2.0 * rng.randint(0, 2, size=shape) - 1.0
    imag = 2.0 * rng.randint(0, 2, size=shape) - 1.0
    return ((real + 1j * imag) / np.sqrt(2.0)).astype(np.complex64)


def noise_variances(
    snr_db_per_port_at_beam_center: float,
    extra_noise_degradation_db: float = 0.0,
) -> Dict[str, float]:
    """Return complex noise variances for a unit-power echo.

    The degradation is a neutral Gaussian stress parameter. It does not
    imply that an adjacent-channel waveform or RF impairment was generated.
    """

    if np.isnan(snr_db_per_port_at_beam_center) or np.isnan(
        extra_noise_degradation_db
    ):
        raise ValueError("SNR and extra noise degradation cannot be NaN")
    if np.isneginf(snr_db_per_port_at_beam_center):
        raise ValueError("SNR cannot be negative infinity")
    if not np.isfinite(extra_noise_degradation_db):
        raise ValueError("extra noise degradation must be finite")
    if extra_noise_degradation_db < 0.0:
        raise ValueError("extra noise degradation cannot be negative")
    base = (
        0.0
        if np.isposinf(snr_db_per_port_at_beam_center)
        else float(10.0 ** (-snr_db_per_port_at_beam_center / 10.0))
    )
    degradation = float(10.0 ** (extra_noise_degradation_db / 10.0))
    total = base * degradation
    return {
        "base": base,
        "extra": max(0.0, total - base),
        "total": total,
    }


def waveform_timing_metadata(
    waveform: WaveformConfig,
    carrier_hz: float,
    radial_velocity_mps: float,
    doppler_hz: Optional[float] = None,
) -> Dict[str, object]:
    """Return slow-time, Doppler, and validity metadata for one target."""

    if carrier_hz <= 0.0 or not np.isfinite(radial_velocity_mps):
        raise ValueError("carrier and radial velocity must be valid")
    if doppler_hz is None:
        doppler_hz = -2.0 * radial_velocity_mps * carrier_hz / SPEED_OF_LIGHT_MPS
    if not np.isfinite(doppler_hz):
        raise ValueError("Doppler must be finite")
    symbol_times_s = np.arange(waveform.sensing_symbols) * waveform.symbol_period_s
    coherent_processing_time_s = waveform.sensing_symbols * waveform.symbol_period_s
    doppler_bin_hz = 1.0 / coherent_processing_time_s
    unambiguous_doppler_hz = 0.5 / waveform.symbol_period_s
    unambiguous_velocity_mps = (
        unambiguous_doppler_hz * SPEED_OF_LIGHT_MPS / (2.0 * carrier_hz)
    )
    normalized_doppler = abs(float(doppler_hz)) / waveform.scs_hz
    metadata_warnings = []
    if normalized_doppler > 0.1:
        metadata_warnings.append("intra_symbol_doppler_not_modelled")
    return {
        "symbol_times_s": symbol_times_s,
        "slow_time_sampling_interval_s": float(waveform.symbol_period_s),
        "coherent_processing_time_s": float(coherent_processing_time_s),
        "doppler_bin_hz": float(doppler_bin_hz),
        "unambiguous_doppler_hz": float(unambiguous_doppler_hz),
        "unambiguous_velocity_mps": float(unambiguous_velocity_mps),
        "normalized_doppler": float(normalized_doppler),
        "warnings": metadata_warnings,
    }


def _complex_noise(
    rng: np.random.RandomState, shape, variance: float
) -> np.ndarray:
    if variance == 0.0:
        return np.zeros(shape, dtype=np.complex64)
    scale = np.sqrt(variance / 2.0)
    return (
        scale * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    ).astype(np.complex64)


def simulate_noise_grid(
    waveform: WaveformConfig,
    rx_ports: int,
    seed: int,
    variance: float = 1.0,
) -> np.ndarray:
    """Generate a target-free complex Gaussian received resource grid."""

    if rx_ports <= 0:
        raise ValueError("receive port count must be positive")
    if not np.isfinite(variance) or variance < 0.0:
        raise ValueError("noise variance must be finite and non-negative")
    shape = (
        waveform.sensing_symbols,
        waveform.occupied_subcarriers,
        rx_ports,
    )
    return _complex_noise(np.random.RandomState(seed), shape, variance)


def simulate_echo(
    known_grid: np.ndarray,
    waveform: WaveformConfig,
    carrier_hz: float,
    range_m: float,
    radial_velocity_mps: float,
    array_rows: int,
    array_cols: int,
    spacing_horizontal_lambda: float,
    spacing_vertical_lambda: float,
    azimuth_deg: float,
    elevation_deg: float,
    snr_db_per_port_at_beam_center: float,
    seed: int,
    extra_noise_degradation_db: float = 0.0,
    tx_relative_gain: float = 1.0,
    complex_amplitude: complex = 1.0 + 0.0j,
    bistatic_total_path_m: Optional[float] = None,
    sync_error_s: float = 0.0,
    doppler_hz: Optional[float] = None,
) -> np.ndarray:
    """Generate the post-FFT received grid for one point target.

    This is a fast frequency-domain approximation valid for a delay shorter
    than the CP, negligible intra-symbol Doppler/ICI, one path, and a
    narrowband array. Positive radial velocity is receding and therefore has
    negative monostatic Doppler.
    """

    grid = np.asarray(known_grid)
    expected_shape = (
        waveform.sensing_symbols,
        waveform.occupied_subcarriers,
    )
    if grid.shape != expected_shape:
        raise ValueError("known grid shape does not match waveform")
    if carrier_hz <= 0.0 or range_m < 0.0:
        raise ValueError("carrier must be positive and range non-negative")
    if array_rows <= 0 or array_cols <= 0:
        raise ValueError("array dimensions must be positive")
    if spacing_horizontal_lambda <= 0.0 or spacing_vertical_lambda <= 0.0:
        raise ValueError("array spacings must be positive")
    if not np.isfinite(sync_error_s):
        raise ValueError("synchronization error must be finite")
    if not np.isfinite(tx_relative_gain) or tx_relative_gain < 0.0:
        raise ValueError("transmit relative gain must be finite and non-negative")
    if not np.isfinite(complex_amplitude):
        raise ValueError("target complex amplitude must be finite")

    if bistatic_total_path_m is None:
        delay_s = 2.0 * range_m / SPEED_OF_LIGHT_MPS + sync_error_s
    else:
        if bistatic_total_path_m < 0.0:
            raise ValueError("bistatic total path must be non-negative")
        delay_s = bistatic_total_path_m / SPEED_OF_LIGHT_MPS + sync_error_s
    if delay_s < 0.0:
        raise ValueError("effective delay cannot be negative")
    if delay_s >= waveform.cp_duration_s:
        raise ValueError(
            "target delay exceeds the CP; the fast post-FFT model is invalid"
        )

    frequencies_hz = occupied_subcarrier_indices(waveform) * waveform.scs_hz
    delay_phase = np.exp(
        -1j * 2.0 * np.pi * frequencies_hz * delay_s
    ).astype(np.complex64)
    if doppler_hz is None:
        doppler_hz = -2.0 * radial_velocity_mps * carrier_hz / SPEED_OF_LIGHT_MPS
    timing = waveform_timing_metadata(
        waveform,
        carrier_hz,
        radial_velocity_mps,
        doppler_hz=doppler_hz,
    )
    if timing["warnings"]:
        warnings.warn(timing["warnings"][0], RuntimeWarning)
    symbol_times_s = timing["symbol_times_s"]
    doppler_phase = np.exp(
        1j * 2.0 * np.pi * doppler_hz * symbol_times_s
    ).astype(np.complex64)

    azimuth_rad = np.deg2rad(azimuth_deg)
    elevation_rad = np.deg2rad(elevation_deg)
    direction_u = np.cos(elevation_rad) * np.sin(azimuth_rad)
    direction_v = np.sin(elevation_rad)
    row = np.arange(array_rows, dtype=float)[:, None]
    column = np.arange(array_cols, dtype=float)[None, :]
    spatial_phase = np.exp(
        1j
        * 2.0
        * np.pi
        * (
            column * spacing_horizontal_lambda * direction_u
            + row * spacing_vertical_lambda * direction_v
        )
    ).astype(np.complex64).reshape(-1)

    scalar_echo = grid.astype(np.complex64, copy=True)
    scalar_echo *= doppler_phase[:, None]
    scalar_echo *= delay_phase[None, :]
    scalar_echo *= np.complex64(complex_amplitude * np.sqrt(tx_relative_gain))
    received = (
        scalar_echo[:, :, None] * spatial_phase[None, None, :]
    ).astype(np.complex64)
    variances = noise_variances(
        snr_db_per_port_at_beam_center, extra_noise_degradation_db
    )
    rng = np.random.RandomState(seed)
    received += _complex_noise(rng, received.shape, variances["total"])
    return received
