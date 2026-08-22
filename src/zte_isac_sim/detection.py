"""Coherent tracking-beam range-Doppler processing and 2D CA-CFAR."""

from typing import Dict, Optional

import numpy as np
from scipy.signal.windows import blackmanharris
from scipy.ndimage import label

from .config import WaveformConfig
from .propagation import SPEED_OF_LIGHT_MPS


def training_cell_count(
    training_range: int,
    training_doppler: int,
    guard_range: int,
    guard_doppler: int,
) -> int:
    values = (training_range, training_doppler, guard_range, guard_doppler)
    if min(values) < 0:
        raise ValueError("CFAR half-widths cannot be negative")
    full_rows = 2 * (training_doppler + guard_doppler) + 1
    full_columns = 2 * (training_range + guard_range) + 1
    guard_rows = 2 * guard_doppler + 1
    guard_columns = 2 * guard_range + 1
    count = full_rows * full_columns - guard_rows * guard_columns
    if count <= 0:
        raise ValueError("CFAR requires at least one training cell")
    return count


def cfar_alpha(pfa: float, training_cells: int) -> float:
    """Return the standard exponential single-look CA-CFAR scale."""

    if not 0.0 < pfa < 1.0:
        raise ValueError("Pfa must be between zero and one")
    if training_cells <= 0:
        raise ValueError("training cell count must be positive")
    return float(training_cells * (pfa ** (-1.0 / training_cells) - 1.0))


def cfar_available_cell_count(
    shape,
    training_range: int,
    training_doppler: int,
    guard_range: int,
    guard_doppler: int,
) -> int:
    if len(shape) != 2:
        raise ValueError("CFAR map shape must have two dimensions")
    full_range = training_range + guard_range
    full_doppler = training_doppler + guard_doppler
    rows = int(shape[0]) - 2 * full_doppler
    columns = int(shape[1]) - 2 * full_range
    if rows <= 0 or columns <= 0:
        raise ValueError("CFAR window does not fit map shape")
    return rows * columns


def _processing_window(name: str, length: int) -> np.ndarray:
    if name == "rectangular":
        return np.ones(length, dtype=float)
    if name == "hann":
        return np.hanning(length)
    if name == "blackmanharris":
        return blackmanharris(length, sym=False)
    raise ValueError("unsupported processing window: %s" % name)


def _rectangle_sums(integral: np.ndarray, half_rows: int, half_columns: int):
    height = 2 * half_rows + 1
    width = 2 * half_columns + 1
    return (
        integral[height:, width:]
        - integral[:-height, width:]
        - integral[height:, :-width]
        + integral[:-height, :-width]
    )


def ca_cfar_2d(
    power_map,
    pfa: float,
    training_range: int,
    training_doppler: int,
    guard_range: int,
    guard_doppler: int,
) -> Dict[str, np.ndarray]:
    """Apply non-wrapping cell-averaging CFAR to a Doppler-by-range map."""

    power = np.asarray(power_map, dtype=float)
    if power.ndim != 2 or not np.all(np.isfinite(power)) or np.any(power < 0.0):
        raise ValueError("power map must be a finite non-negative 2D array")
    full_range = training_range + guard_range
    full_doppler = training_doppler + guard_doppler
    if power.shape[0] < 2 * full_doppler + 1:
        raise ValueError("CFAR window does not fit Doppler dimension")
    if power.shape[1] < 2 * full_range + 1:
        raise ValueError("CFAR window does not fit range dimension")
    count = training_cell_count(
        training_range, training_doppler, guard_range, guard_doppler
    )
    integral = np.pad(
        np.cumsum(np.cumsum(power, axis=0), axis=1),
        ((1, 0), (1, 0)),
        mode="constant",
    )
    full_sum = _rectangle_sums(integral, full_doppler, full_range)
    guard_sum_all = _rectangle_sums(integral, guard_doppler, guard_range)
    guard_sum = guard_sum_all[
        training_doppler : training_doppler + full_sum.shape[0],
        training_range : training_range + full_sum.shape[1],
    ]
    local_noise = (full_sum - guard_sum) / float(count)
    alpha = cfar_alpha(pfa, count)
    local_threshold = alpha * local_noise

    threshold = np.full(power.shape, np.inf, dtype=float)
    noise = np.full(power.shape, np.nan, dtype=float)
    available = np.zeros(power.shape, dtype=bool)
    doppler_slice = slice(full_doppler, power.shape[0] - full_doppler)
    range_slice = slice(full_range, power.shape[1] - full_range)
    threshold[doppler_slice, range_slice] = local_threshold
    noise[doppler_slice, range_slice] = local_noise
    available[doppler_slice, range_slice] = True
    detections = available & (power > threshold)
    return {
        "threshold": threshold,
        "noise": noise,
        "available": available,
        "detections": detections,
        "training_cells": count,
        "looks": 1,
        "alpha": alpha,
    }


def cluster_detection_peaks(detections, power_map):
    """Merge 8-connected CFAR cells and retain each component maximum."""

    mask = np.asarray(detections, dtype=bool)
    power = np.asarray(power_map, dtype=float)
    if mask.ndim != 2 or mask.shape != power.shape:
        raise ValueError("detection and power maps must be matching 2D arrays")
    component_map, component_count = label(
        mask, structure=np.ones((3, 3), dtype=int)
    )
    peaks = []
    for component_index in range(1, component_count + 1):
        component = component_map == component_index
        flat_index = np.argmax(np.where(component, power, -np.inf))
        doppler_index, range_index = np.unravel_index(flat_index, power.shape)
        peaks.append(
            {
                "doppler_index": int(doppler_index),
                "range_index": int(range_index),
                "power": float(power[doppler_index, range_index]),
                "cell_count": int(np.sum(component)),
            }
        )
    return sorted(peaks, key=lambda peak: (-peak["power"], peak["doppler_index"], peak["range_index"]))


def estimate_channel_grid(received_grid, known_grid) -> np.ndarray:
    """Perform per-port LS estimation using the known occupied RE grid."""

    received = np.asarray(received_grid)
    known = np.asarray(known_grid)
    if received.ndim != 3 or known.ndim != 2 or received.shape[:2] != known.shape:
        raise ValueError("received and known grids must have matching RE dimensions")
    if np.any(np.abs(known) == 0.0):
        raise ValueError("known symbols must be nonzero")
    return received / known[:, :, None]


def beamform_channel_grid(channel_grid, weights) -> np.ndarray:
    """Coherently combine an LS channel cube with unit-norm tracking weights."""

    channel = np.asarray(channel_grid)
    weight = np.asarray(weights).reshape(-1)
    if channel.ndim != 3 or channel.shape[2] != weight.size:
        raise ValueError("channel port dimension does not match tracking weights")
    if weight.size == 0 or not np.all(np.isfinite(weight)):
        raise ValueError("tracking weights must be non-empty and finite")
    norm_squared = float(np.vdot(weight, weight).real)
    if not np.isclose(norm_squared, 1.0, rtol=1e-7, atol=1e-9):
        raise ValueError("tracking weights must have unit norm")
    return np.einsum("mkp,p->mk", channel, np.conj(weight), optimize=True)


def _transform_channel(channel_grid, waveform: WaveformConfig) -> np.ndarray:
    channel = np.asarray(channel_grid)
    expected = (waveform.sensing_symbols, waveform.occupied_subcarriers)
    if channel.shape != expected:
        raise ValueError("beamformed channel shape does not match waveform")
    if not np.all(np.isfinite(channel)):
        raise ValueError("beamformed channel must be finite")
    range_window = _processing_window(
        waveform.range_window, waveform.occupied_subcarriers
    )
    doppler_window = _processing_window(
        waveform.doppler_window, waveform.sensing_symbols
    )
    windowed = channel * range_window[None, :]
    delay_profile = np.fft.ifft(np.fft.ifftshift(windowed, axes=1), axis=1)
    transformed = np.fft.fftshift(
        np.fft.fft(delay_profile * doppler_window[:, None], axis=0), axes=0
    )
    return transformed.astype(np.complex64)


def _range_doppler_axes(waveform: WaveformConfig, carrier_hz: float):
    if carrier_hz <= 0.0:
        raise ValueError("carrier must be positive")
    range_bin_m = SPEED_OF_LIGHT_MPS / (
        2.0 * waveform.occupied_subcarriers * waveform.scs_hz
    )
    range_axis_m = np.arange(waveform.occupied_subcarriers) * range_bin_m
    doppler_axis_hz = np.fft.fftshift(
        np.fft.fftfreq(waveform.sensing_symbols, d=waveform.symbol_period_s)
    )
    velocity_axis_mps = (
        -doppler_axis_hz * SPEED_OF_LIGHT_MPS / (2.0 * carrier_hz)
    )
    velocity_bin_mps = abs(velocity_axis_mps[1] - velocity_axis_mps[0])
    return {
        "range_axis_m": range_axis_m,
        "doppler_axis_hz": doppler_axis_hz,
        "velocity_axis_mps": velocity_axis_mps,
        "range_bin_m": float(range_bin_m),
        "velocity_bin_mps": float(velocity_bin_mps),
    }


def construct_range_doppler(
    beamformed_channel_grid,
    waveform: WaveformConfig,
    carrier_hz: float,
) -> Dict[str, object]:
    """Build a single-channel Doppler-by-range map after spatial combining."""

    complex_map = _transform_channel(beamformed_channel_grid, waveform)
    axes = _range_doppler_axes(waveform, carrier_hz)
    return {
        "complex": complex_map,
        "power": np.abs(complex_map) ** 2,
        **axes,
        "range_window": waveform.range_window,
        "doppler_window": waveform.doppler_window,
    }


def construct_range_doppler_cube(
    channel_grid,
    waveform: WaveformConfig,
    carrier_hz: float,
) -> Dict[str, object]:
    """Build an optional per-port RD cube for spatial diagnostics only."""

    channel = np.asarray(channel_grid)
    expected = (waveform.sensing_symbols, waveform.occupied_subcarriers)
    if channel.ndim != 3 or channel.shape[:2] != expected:
        raise ValueError("channel cube shape does not match waveform")
    cube = np.empty(channel.shape, dtype=np.complex64)
    for port_index in range(channel.shape[2]):
        cube[:, :, port_index] = _transform_channel(
            channel[:, :, port_index], waveform
        )
    return {
        "cube": cube,
        **_range_doppler_axes(waveform, carrier_hz),
        "range_window": waveform.range_window,
        "doppler_window": waveform.doppler_window,
    }


def range_doppler_port_values(
    channel_grid,
    waveform: WaveformConfig,
    doppler_index: int,
    range_index: int,
) -> np.ndarray:
    """Evaluate one RD cell across ports without allocating the full cube."""

    channel = np.asarray(channel_grid)
    expected = (waveform.sensing_symbols, waveform.occupied_subcarriers)
    if channel.ndim != 3 or channel.shape[:2] != expected:
        raise ValueError("channel cube shape does not match waveform")
    if not 0 <= doppler_index < waveform.sensing_symbols:
        raise ValueError("Doppler index is outside the RD map")
    if not 0 <= range_index < waveform.occupied_subcarriers:
        raise ValueError("range index is outside the RD map")
    range_window = _processing_window(
        waveform.range_window, waveform.occupied_subcarriers
    )
    doppler_window = _processing_window(
        waveform.doppler_window, waveform.sensing_symbols
    )
    range_kernel = np.exp(
        1j
        * 2.0
        * np.pi
        * np.arange(waveform.occupied_subcarriers)
        * range_index
        / waveform.occupied_subcarriers
    ) / waveform.occupied_subcarriers
    unshifted_doppler_index = (
        doppler_index + waveform.sensing_symbols // 2
    ) % waveform.sensing_symbols
    doppler_kernel = np.exp(
        -1j
        * 2.0
        * np.pi
        * np.arange(waveform.sensing_symbols)
        * unshifted_doppler_index
        / waveform.sensing_symbols
    )
    values = np.empty(channel.shape[2], dtype=np.complex64)
    for port_index in range(channel.shape[2]):
        windowed = channel[:, :, port_index] * range_window[None, :]
        shifted = np.fft.ifftshift(windowed, axes=1)
        delay_cell = shifted @ range_kernel
        values[port_index] = np.sum(
            delay_cell * doppler_window * doppler_kernel
        )
    return values


def estimate_peak(
    range_doppler: Dict[str, object], detections: Optional[np.ndarray] = None
) -> Dict[str, object]:
    power = np.asarray(range_doppler["power"])
    if detections is None:
        eligible = np.ones(power.shape, dtype=bool)
    else:
        eligible = np.asarray(detections, dtype=bool)
        if eligible.shape != power.shape:
            raise ValueError("detection mask shape does not match power map")
    if not np.any(eligible):
        raise ValueError("no eligible peak")
    masked = np.where(eligible, power, -np.inf)
    doppler_index, range_index = np.unravel_index(np.argmax(masked), power.shape)
    return {
        "doppler_index": int(doppler_index),
        "range_index": int(range_index),
        "range_m": float(range_doppler["range_axis_m"][range_index]),
        "doppler_hz": float(range_doppler["doppler_axis_hz"][doppler_index]),
        "radial_velocity_mps": float(
            range_doppler["velocity_axis_mps"][doppler_index]
        ),
        "power": float(power[doppler_index, range_index]),
    }


def estimate_spatial_angle(
    port_values,
    array_rows: int,
    array_cols: int,
    spacing_horizontal_lambda: float,
    spacing_vertical_lambda: float,
    oversampling: int = 16,
) -> Dict[str, object]:
    """Estimate azimuth/elevation using a zero-padded two-dimensional FFT."""

    ports = np.asarray(port_values).reshape(-1)
    if ports.size != array_rows * array_cols:
        raise ValueError("port count does not match spatial array")
    if min(array_rows, array_cols, oversampling) <= 0:
        raise ValueError("array dimensions and oversampling must be positive")
    if spacing_horizontal_lambda <= 0.0 or spacing_vertical_lambda <= 0.0:
        raise ValueError("array spacings must be positive")
    spatial = ports.reshape(array_rows, array_cols)
    fft_rows = array_rows * oversampling
    fft_columns = array_cols * oversampling
    spectrum = np.abs(
        np.fft.fftshift(
            np.fft.fft2(spatial, s=(fft_rows, fft_columns)), axes=(0, 1)
        )
    ) ** 2
    v_axis = np.fft.fftshift(
        np.fft.fftfreq(fft_rows, d=spacing_vertical_lambda)
    )
    u_axis = np.fft.fftshift(
        np.fft.fftfreq(fft_columns, d=spacing_horizontal_lambda)
    )
    valid = v_axis[:, None] ** 2 + u_axis[None, :] ** 2 <= 1.0
    row_index, column_index = np.unravel_index(
        np.argmax(np.where(valid, spectrum, -np.inf)), spectrum.shape
    )
    direction_u = float(u_axis[column_index])
    direction_v = float(v_axis[row_index])
    elevation_rad = np.arcsin(np.clip(direction_v, -1.0, 1.0))
    cos_elevation = max(float(np.cos(elevation_rad)), 1e-12)
    azimuth_rad = np.arcsin(
        np.clip(direction_u / cos_elevation, -1.0, 1.0)
    )
    return {
        "u": direction_u,
        "v": direction_v,
        "azimuth_deg": float(np.rad2deg(azimuth_rad)),
        "elevation_deg": float(np.rad2deg(elevation_rad)),
        "peak_power": float(spectrum[row_index, column_index]),
        "horizontal_spatial_aliasing": bool(spacing_horizontal_lambda > 0.5),
        "vertical_spatial_aliasing": bool(spacing_vertical_lambda > 0.5),
    }
