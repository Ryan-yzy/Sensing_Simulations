"""Known OFDM sensing grid and deterministic target echo generation."""

from typing import Dict, Optional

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
    snr_db: float, aci_degradation_db: float = 0.0
) -> Dict[str, float]:
    """Return complex noise variances for a unit-power echo.

    ``aci_degradation_db`` is the increase in total noise-plus-interference
    power relative to thermal noise.  The ACI component is generated
    independently in :func:`simulate_echo`.
    """

    if np.isnan(snr_db) or np.isnan(aci_degradation_db):
        raise ValueError("SNR and ACI degradation cannot be NaN")
    if np.isneginf(snr_db):
        raise ValueError("SNR cannot be negative infinity")
    if aci_degradation_db < 0.0:
        raise ValueError("ACI degradation cannot be negative")
    thermal = 0.0 if np.isposinf(snr_db) else float(10.0 ** (-snr_db / 10.0))
    degradation = float(10.0 ** (aci_degradation_db / 10.0))
    total = thermal * degradation
    return {
        "thermal": thermal,
        "aci": max(0.0, total - thermal),
        "total": total,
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
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("noise variance must be finite and positive")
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
    snr_db: float,
    seed: int,
    aci_degradation_db: float = 0.0,
    bistatic_total_path_m: Optional[float] = None,
    sync_error_s: float = 0.0,
    doppler_hz: Optional[float] = None,
) -> np.ndarray:
    """Generate the post-FFT received grid for one point target.

    The result is mathematically equivalent to CP removal and FFT of the
    proposal's time-domain echo for a delay shorter than the CP.  Keeping
    only occupied subcarriers avoids allocating a multi-gigabyte baseline
    time-domain cube.  Positive radial velocity is defined as receding, so
    its monostatic Doppler shift is negative.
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

    if bistatic_total_path_m is None:
        delay_s = 2.0 * range_m / SPEED_OF_LIGHT_MPS + sync_error_s
    else:
        if bistatic_total_path_m < 0.0:
            raise ValueError("bistatic total path must be non-negative")
        delay_s = bistatic_total_path_m / SPEED_OF_LIGHT_MPS + sync_error_s
    if delay_s < 0.0:
        raise ValueError("effective delay cannot be negative")

    frequencies_hz = occupied_subcarrier_indices(waveform) * waveform.scs_hz
    delay_phase = np.exp(
        -1j * 2.0 * np.pi * frequencies_hz * delay_s
    ).astype(np.complex64)
    if doppler_hz is None:
        doppler_hz = -2.0 * radial_velocity_mps * carrier_hz / SPEED_OF_LIGHT_MPS
    symbol_times_s = np.arange(waveform.sensing_symbols) * waveform.symbol_period_s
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
    received = (
        scalar_echo[:, :, None] * spatial_phase[None, None, :]
    ).astype(np.complex64)
    variances = noise_variances(snr_db, aci_degradation_db)
    rng = np.random.RandomState(seed)
    received += _complex_noise(rng, received.shape, variances["thermal"])
    received += _complex_noise(rng, received.shape, variances["aci"])
    return received
