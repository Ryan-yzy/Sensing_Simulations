"""Channel estimation, range-Doppler transforms, CA-CFAR, and angle estimation.

Dimension order is fixed throughout this module:

* ``X``: ``(subcarrier, slow_time)`` known unit-modulus reference voltage.
* ``Y/H``: ``(receive_element, subcarrier, slow_time)`` complex voltage.
* ``RD``: ``(receive_element, range_bin, doppler_bin)`` complex spectrum.
* ``P_RD``: ``(range_bin, doppler_bin)`` mean power across receive elements.

Receive elements are never coherently summed before spatial angle estimation.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import fft as sp_fft
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from .config import Beam, Detection, SimConfig


RX_AXIS = 0
SC_AXIS = 1
SLOW_AXIS = 2
RANGE_AXIS = 1
DOPPLER_AXIS = 2


def estimate_channel(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Apply elementwise least squares for an arbitrary nonzero reference grid."""

    if Y.ndim != 3 or X.shape != Y.shape[1:]:
        raise ValueError("Y and X dimensions do not follow (rx, subcarrier, slow)")
    denominator = np.maximum(np.abs(X) ** 2, np.finfo(np.float32).eps)
    return (Y * np.conj(X)[None, :, :] / denominator[None, :, :]).astype(
        np.complex64, copy=False
    )


def processing_window(name: str, size: int) -> np.ndarray:
    """Return a dimensionless voltage-domain window of the requested length."""

    if name == "rect":
        return np.ones(size, dtype=np.float32)
    if name == "hann":
        return np.hanning(size).astype(np.float32)
    raise ValueError(f"unsupported window: {name}")


def range_process(H: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Apply the subcarrier window and range IFFT.

    Occupied subcarriers are centred in a ``n_range_fft`` frequency grid and
    unshifted before IFFT. With channel phase ``exp(-j*2*pi*f*tau)``, positive
    two-way delay appears at a positive range index. Zero padding changes the
    display grid spacing but not physical range resolution.
    """

    if H.ndim != 3 or H.shape[SC_AXIS] != cfg.n_sc:
        raise ValueError("H must follow (rx, n_sc, slow_time)")
    windowed = H * processing_window(cfg.range_window, cfg.n_sc)[None, :, None]
    grid_shape = (H.shape[RX_AXIS], cfg.n_range_fft, H.shape[SLOW_AXIS])
    frequency_grid = np.zeros(grid_shape, dtype=np.complex64)
    start = (cfg.n_range_fft - cfg.n_sc) // 2
    frequency_grid[:, start : start + cfg.n_sc, :] = windowed
    natural_fft_order = np.fft.ifftshift(frequency_grid, axes=SC_AXIS)
    return sp_fft.ifft(natural_fft_order, axis=SC_AXIS).astype(np.complex64, copy=False)


def doppler_process(HR: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Apply the slow-time window and shifted Doppler FFT.

    A positive slow-time phase rotation ``exp(+j*2*pi*f_D*t)`` peaks on the
    positive side of the shifted Doppler axis, matching positive approaching
    radial velocity.
    """

    if HR.ndim != 3 or HR.shape[SLOW_AXIS] != cfg.n_slow:
        raise ValueError("HR must follow (rx, range, n_slow)")
    windowed = HR * processing_window(cfg.doppler_window, cfg.n_slow)[None, None, :]
    spectrum = sp_fft.fft(windowed, n=cfg.n_doppler_fft, axis=SLOW_AXIS)
    return np.fft.fftshift(spectrum, axes=DOPPLER_AXIS).astype(np.complex64, copy=False)


def range_doppler_cube(H: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Run range processing followed by Doppler processing for every element."""

    return doppler_process(range_process(H, cfg), cfg)


def make_rd_power(RD: np.ndarray) -> np.ndarray:
    """Form P_RD as mean |RD|^2 across elements without destroying angle phase."""

    if RD.ndim != 3:
        raise ValueError("RD must follow (rx, range, doppler)")
    return np.mean(np.abs(RD) ** 2, axis=RX_AXIS, dtype=np.float32).astype(np.float32, copy=False)


def cfar_training_cell_count(cfg: SimConfig) -> int:
    """Return the number of power samples used to estimate noise for each CUT."""

    outer_r = 2 * (cfg.train_r + cfg.guard_r) + 1
    outer_d = 2 * (cfg.train_d + cfg.guard_d) + 1
    protected_r = 2 * cfg.guard_r + 1
    protected_d = 2 * cfg.guard_d + 1
    return outer_r * outer_d - protected_r * protected_d


def _cfar_search_mask(
    shape: tuple[int, int], cfg: SimConfig, search_mask: np.ndarray | None
) -> np.ndarray:
    """Combine an optional physical ROI with stencil-valid map boundaries."""

    if search_mask is None:
        valid = np.ones(shape, dtype=bool)
    else:
        supplied = np.asarray(search_mask, dtype=bool)
        if supplied.shape == (shape[0],):
            valid = np.broadcast_to(supplied[:, None], shape).copy()
        elif supplied.shape == shape:
            valid = supplied.copy()
        else:
            raise ValueError("search_mask must have shape (range,) or P_RD.shape")
    r_margin = cfg.train_r + cfg.guard_r
    d_margin = cfg.train_d + cfg.guard_d
    valid[:r_margin, :] = False
    if r_margin:
        valid[-r_margin:, :] = False
    valid[:, :d_margin] = False
    if d_margin:
        valid[:, -d_margin:] = False
    return valid


def cfar_valid_cut_count(
    shape: tuple[int, int], cfg: SimConfig, search_mask: np.ndarray | None = None
) -> int:
    """Count cells where the complete CA-CFAR training stencil fits in the map."""

    if shape[0] <= 2 * (cfg.train_r + cfg.guard_r) or shape[1] <= 2 * (
        cfg.train_d + cfg.guard_d
    ):
        return 0
    return int(np.count_nonzero(_cfar_search_mask(shape, cfg, search_mask)))


def cfar_threshold_factor(cfg: SimConfig) -> float:
    """Return nominal exponential CA-CFAR alpha times an empirical override."""

    n_train = cfar_training_cell_count(cfg)
    nominal = n_train * (cfg.pfa_per_cut ** (-1.0 / n_train) - 1.0)
    return nominal * (1.0 if cfg.cfar_scale_override is None else cfg.cfar_scale_override)


def ca_cfar_2d(
    P_RD: np.ndarray,
    cfg: SimConfig,
    search_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply power-domain 2-D cell-averaging CFAR.

    The threshold factor is ``N_T*(P_FA**(-1/N_T)-1)`` for independent
    exponential power samples. Hann windows and range zero padding correlate
    real map cells, so empirical false-alarm testing remains necessary.
    """

    if P_RD.ndim != 2:
        raise ValueError("P_RD must be a two-dimensional power map")
    r_margin = cfg.train_r + cfg.guard_r
    d_margin = cfg.train_d + cfg.guard_d
    if P_RD.shape[0] <= 2 * r_margin or P_RD.shape[1] <= 2 * d_margin:
        raise ValueError("P_RD is too small for the configured CFAR stencil")
    kernel = np.ones((2 * r_margin + 1, 2 * d_margin + 1), dtype=np.float64)
    kernel[
        r_margin - cfg.guard_r : r_margin + cfg.guard_r + 1,
        d_margin - cfg.guard_d : d_margin + cfg.guard_d + 1,
    ] = 0.0
    n_train = cfar_training_cell_count(cfg)
    if int(kernel.sum()) != n_train:
        raise RuntimeError("CFAR training mask and analytical count disagree")
    training_sum = fftconvolve(P_RD.astype(np.float64, copy=False), kernel, mode="same")
    training_mean = np.maximum(training_sum, 0.0) / n_train
    threshold_factor = cfar_threshold_factor(cfg)
    threshold = (threshold_factor * training_mean).astype(np.float32)
    valid = _cfar_search_mask(P_RD.shape, cfg, search_mask)
    threshold[~valid] = np.inf
    return P_RD > threshold, threshold


def extract_local_peaks(mask: np.ndarray, P_RD: np.ndarray) -> list[tuple[int, int]]:
    """Keep only 3x3 local maxima among threshold-crossing range-Doppler cells."""

    if mask.shape != P_RD.shape:
        raise ValueError("mask and P_RD must have the same shape")
    local_max = maximum_filter(P_RD, size=(3, 3), mode="constant", cval=-np.inf)
    coordinates = np.argwhere(mask & (P_RD == local_max))
    return [(int(r_bin), int(d_bin)) for r_bin, d_bin in coordinates]


def select_strongest_peak(
    peaks: Iterable[tuple[int, int]], P_RD: np.ndarray
) -> tuple[int, int] | None:
    """Return the highest-power peak for backward-compatible single-target use."""

    peak_list = list(peaks)
    if not peak_list:
        return None
    return max(peak_list, key=lambda index: float(P_RD[index]))


def bins_to_measurement(
    r_bin: int, d_bin: int, axes: dict[str, np.ndarray]
) -> tuple[float, float]:
    """Look up range in metres and radial velocity in m/s from shared axes."""

    return float(axes["range_m"][r_bin]), float(axes["velocity_mps"][d_bin])


def extract_spatial_snapshot(RD: np.ndarray, r_bin: int, d_bin: int) -> np.ndarray:
    """Extract complex values from all elements at one range-Doppler cell."""

    return RD[:, r_bin, d_bin].astype(np.complex64, copy=True)


def estimate_azimuth_fft(
    snapshot: np.ndarray, el_prior_deg: float, cfg: SimConfig
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate azimuth from a zero-padded horizontal spatial FFT.

    Spatial frequency ``f_s`` maps through
    ``sin(phi)=f_s/(d_h_lambda*cos(elevation_prior))``. The elevation prior is
    the supplied elevation prior. This horizontal-only compatibility helper is
    retained for legacy tests; detections use :func:`estimate_angles_bartlett`.
    """

    if snapshot.shape != (cfg.n_rx_h,):
        raise ValueError(f"snapshot must have shape {(cfg.n_rx_h,)}")
    windowed = snapshot * processing_window(cfg.angle_window, cfg.n_rx_h)
    spectrum_complex = sp_fft.fft(windowed, n=cfg.n_angle_fft)
    spectrum = np.abs(np.fft.fftshift(spectrum_complex)) ** 2
    spatial_frequency = np.fft.fftshift(np.fft.fftfreq(cfg.n_angle_fft, d=1.0))
    denominator = cfg.d_h_lambda * np.cos(np.deg2rad(el_prior_deg))
    if denominator <= 0.0:
        raise ValueError("elevation prior must leave a positive horizontal aperture")
    sin_azimuth = np.clip(spatial_frequency / denominator, -1.0, 1.0)
    azimuth_axis_deg = np.degrees(np.arcsin(sin_azimuth))
    peak_index = int(np.argmax(spectrum))
    return (
        float(azimuth_axis_deg[peak_index]),
        spectrum.astype(np.float32),
        azimuth_axis_deg,
    )


def _inclusive_angle_axis(lower_deg: float, upper_deg: float, step_deg: float) -> np.ndarray:
    """Build a monotonically increasing scan axis that includes both limits."""

    count = int(np.floor((upper_deg - lower_deg) / step_deg + 0.5))
    axis = lower_deg + np.arange(count + 1, dtype=np.float64) * step_deg
    if axis[-1] < upper_deg - step_deg * 0.25:
        axis = np.append(axis, upper_deg)
    else:
        axis[-1] = upper_deg
    return axis


def estimate_angles_bartlett(
    snapshot: np.ndarray, beam: Beam, cfg: SimConfig
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate azimuth and elevation with a beam-constrained Bartlett scan.

    A single range-Doppler cell provides one spatial snapshot, so covariance-
    based MUSIC is not well conditioned. Bartlett matched filtering is stable
    for this single-target-per-cell model. Restricting elevation to the active
    transmit beam selects the physically relevant grating-lobe branch caused by
    the configured ``d_v_lambda=0.8`` vertical spacing.
    """

    snapshot = np.asarray(snapshot).reshape(-1)
    if snapshot.shape != (cfg.n_rx,):
        raise ValueError(f"snapshot must have shape {(cfg.n_rx,)}")
    snapshot_power = float(np.vdot(snapshot, snapshot).real)
    if snapshot_power <= 0.0:
        raise ValueError("snapshot must contain nonzero spatial energy")

    az_lower = max(-89.75, beam.az_center_deg - beam.az_hpbw_deg / 2.0)
    az_upper = min(+89.75, beam.az_center_deg + beam.az_hpbw_deg / 2.0)
    el_lower = max(0.0, beam.el_center_deg - beam.el_hpbw_deg / 2.0)
    el_upper = min(89.75, beam.el_center_deg + beam.el_hpbw_deg / 2.0)
    azimuth_axis_deg = _inclusive_angle_axis(
        az_lower, az_upper, cfg.angle_grid_step_deg
    )
    elevation_axis_deg = _inclusive_angle_axis(
        el_lower, el_upper, cfg.angle_grid_step_deg
    )

    azimuth_rad = np.deg2rad(azimuth_axis_deg)[None, :, None]
    elevation_rad = np.deg2rad(elevation_axis_deg)[:, None, None]
    horizontal_frequency = (
        cfg.d_h_lambda * np.cos(elevation_rad) * np.sin(azimuth_rad)
    )
    vertical_frequency = cfg.d_v_lambda * np.sin(elevation_rad)
    rows = np.repeat(np.arange(cfg.n_rx_v), cfg.n_rx_h).astype(np.float64)
    columns = np.tile(np.arange(cfg.n_rx_h), cfg.n_rx_v).astype(np.float64)
    phase_cycles = (
        vertical_frequency * rows[None, None, :]
        + horizontal_frequency * columns[None, None, :]
    )
    steering = np.exp(1j * 2.0 * np.pi * phase_cycles)
    response = np.einsum("eap,p->ea", np.conj(steering), snapshot, optimize=True)
    spectrum = (np.abs(response) ** 2 / (cfg.n_rx * snapshot_power)).astype(
        np.float32
    )
    elevation_index, azimuth_index = np.unravel_index(
        int(np.argmax(spectrum)), spectrum.shape
    )
    return (
        float(azimuth_axis_deg[azimuth_index]),
        float(elevation_axis_deg[elevation_index]),
        spectrum,
        azimuth_axis_deg,
        elevation_axis_deg,
    )


def detections_from_peaks(
    RD: np.ndarray,
    P_RD: np.ndarray,
    peaks: Iterable[tuple[int, int]],
    beam: Beam,
    axes: dict[str, np.ndarray],
    cfg: SimConfig,
) -> list[Detection]:
    """Convert every local peak to range, velocity, azimuth, and elevation.

    Detections are sorted by descending power. This function is the key v2
    change from the v1 strongest-peak-only estimator.
    """

    detections: list[Detection] = []
    for r_bin, d_bin in peaks:
        range_m, velocity_mps = bins_to_measurement(r_bin, d_bin, axes)
        snapshot = extract_spatial_snapshot(RD, r_bin, d_bin)
        azimuth_deg, elevation_deg, _, _, _ = estimate_angles_bartlett(
            snapshot, beam, cfg
        )
        detections.append(
            Detection(
                beam_id=beam.beam_id,
                range_bin=r_bin,
                doppler_bin=d_bin,
                range_m=range_m,
                radial_velocity_mps=velocity_mps,
                azimuth_deg=azimuth_deg,
                elevation_deg=elevation_deg,
                power=float(P_RD[r_bin, d_bin]),
            )
        )
    detections.sort(key=lambda detection: detection.power, reverse=True)
    return detections
