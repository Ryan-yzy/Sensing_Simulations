"""Range-Doppler processing, 2D CA-CFAR, and spatial FFT estimation."""

from typing import Dict, Optional

import numpy as np
from scipy.special import betaincinv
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


def cfar_alpha(pfa: float, training_cells: int, looks: int = 1) -> float:
    """Return CA-CFAR scaling for one or more summed complex-power looks.

    For ``looks=1`` this reduces exactly to the exponential-noise equation
    shown in R4-2611910.  Summing independent port powers produces a Gamma
    variate; the beta-prime quantile keeps the requested cell Pfa calibrated.
    """

    if not 0.0 < pfa < 1.0:
        raise ValueError("Pfa must be between zero and one")
    if training_cells <= 0:
        raise ValueError("training cell count must be positive")
    if not isinstance(looks, (int, np.integer)) or looks <= 0:
        raise ValueError("looks must be a positive integer")
    if looks == 1:
        return float(training_cells * (pfa ** (-1.0 / training_cells) - 1.0))
    beta_quantile = float(
        betaincinv(looks, looks * training_cells, 1.0 - pfa)
    )
    return float(
        training_cells * beta_quantile / max(1.0 - beta_quantile, 1e-15)
    )


def cell_pfa_from_map_pfa(map_pfa: float, available_cells: int) -> float:
    """Convert strict target-free map P_F1 to an independent-cell Pfa."""

    if not 0.0 < map_pfa < 1.0:
        raise ValueError("map Pfa must be between zero and one")
    if available_cells <= 0:
        raise ValueError("available cell count must be positive")
    return float(-np.expm1(np.log1p(-map_pfa) / available_cells))


def map_pfa_from_cell_pfa(cell_pfa: float, available_cells: int) -> float:
    if not 0.0 < cell_pfa < 1.0:
        raise ValueError("cell Pfa must be between zero and one")
    if available_cells <= 0:
        raise ValueError("available cell count must be positive")
    return float(-np.expm1(available_cells * np.log1p(-cell_pfa)))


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
    looks: int = 1,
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
    alpha = cfar_alpha(pfa, count, looks=looks)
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
        "looks": int(looks),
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


def construct_range_doppler(
    received_grid,
    known_grid,
    waveform: WaveformConfig,
    carrier_hz: float,
) -> Dict[str, object]:
    """Estimate the channel and build a Doppler-by-range complex cube."""

    received = np.asarray(received_grid)
    known = np.asarray(known_grid)
    expected = (waveform.sensing_symbols, waveform.occupied_subcarriers)
    if known.shape != expected or received.shape[:2] != expected or received.ndim != 3:
        raise ValueError("received or known grid shape does not match waveform")
    if carrier_hz <= 0.0 or np.any(np.abs(known) == 0.0):
        raise ValueError("carrier must be positive and known symbols nonzero")
    # NumPy 1.x promotes FFT outputs to complex128.  Process one port at a
    # time and store complex64 results so the 273-RB/256-symbol/16-port
    # baseline does not require several simultaneous multi-hundred-MB cubes.
    cube = np.empty(received.shape, dtype=np.complex64)
    power = np.zeros(received.shape[:2], dtype=float)
    range_window = _processing_window(
        waveform.range_window, waveform.occupied_subcarriers
    )
    doppler_window = _processing_window(
        waveform.doppler_window, waveform.sensing_symbols
    )
    for port_index in range(received.shape[2]):
        channel = received[:, :, port_index] / known
        channel *= range_window[None, :]
        delay_profile = np.fft.ifft(
            np.fft.ifftshift(channel, axes=1), axis=1
        )
        port_cube = np.fft.fftshift(
            np.fft.fft(delay_profile * doppler_window[:, None], axis=0), axes=0
        )
        cube[:, :, port_index] = port_cube.astype(np.complex64)
        power += np.abs(port_cube) ** 2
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
        "cube": cube,
        "power": power,
        "range_axis_m": range_axis_m,
        "doppler_axis_hz": doppler_axis_hz,
        "velocity_axis_mps": velocity_axis_mps,
        "range_bin_m": float(range_bin_m),
        "velocity_bin_mps": float(velocity_bin_mps),
        "range_window": waveform.range_window,
        "doppler_window": waveform.doppler_window,
    }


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
    cube = np.asarray(range_doppler["cube"])
    return {
        "doppler_index": int(doppler_index),
        "range_index": int(range_index),
        "range_m": float(range_doppler["range_axis_m"][range_index]),
        "doppler_hz": float(range_doppler["doppler_axis_hz"][doppler_index]),
        "radial_velocity_mps": float(
            range_doppler["velocity_axis_mps"][doppler_index]
        ),
        "power": float(power[doppler_index, range_index]),
        "port_values": cube[doppler_index, range_index, :].copy(),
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
