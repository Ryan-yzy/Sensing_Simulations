"""Receiver CFO, sampling-frequency-offset, and phase-noise models."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import (
    Beam,
    SimConfig,
    active_subcarrier_bins,
    effective_cp_safe_range_m,
    ofdm_sample_rate_hz,
    sfo_max_timing_drift_samples,
    slow_times_for_beam,
)


@dataclass(frozen=True)
class PhaseNoiseState:
    """Last point of one continuous Wiener oscillator trajectory."""

    last_time_s: float | None
    last_phase_rad: float


@dataclass(frozen=True)
class TDSymbolImpairmentTerms:
    """Sampling positions and common receiver-oscillator phase for one symbol."""

    sample_positions: np.ndarray
    receiver_phasor: np.ndarray
    cfo_phase_rad: np.ndarray
    phase_noise_rad: np.ndarray
    sfo_offset_samples: np.ndarray


@dataclass(frozen=True)
class FrequencyDomainImpairmentTerms:
    """Fast per-RE CPE and SFO phase-slope approximation."""

    phasor: np.ndarray
    cfo_phase_rad: np.ndarray
    phase_noise_rad: np.ndarray
    sfo_phase_rad: np.ndarray


def periodic_linear_resample(
    periodic_samples: np.ndarray,
    sample_positions: np.ndarray,
) -> np.ndarray:
    """Sample a periodic complex sequence at real-valued positions.

    Linear interpolation is intentionally local and bounded. It represents a
    residual ADC-clock error inside the already CP-protected OFDM symbol; it is
    not a model for crossing into a different data symbol.
    """

    samples = np.asarray(periodic_samples)
    positions = np.asarray(sample_positions, dtype=np.float64)
    if samples.ndim < 1 or samples.shape[-1] < 1:
        raise ValueError("periodic_samples must have a nonempty final axis")
    if positions.ndim != 1 or not np.all(np.isfinite(positions)):
        raise ValueError("sample_positions must be a finite one-dimensional array")

    n_samples = samples.shape[-1]
    wrapped = np.mod(positions, n_samples)
    left = np.floor(wrapped).astype(np.int64)
    fraction = wrapped - left
    right = (left + 1) % n_samples
    output = (
        samples[..., left] * (1.0 - fraction)
        + samples[..., right] * fraction
    )
    return output.astype(samples.dtype, copy=False)


def wiener_phase_noise(
    timestamps_s: np.ndarray,
    linewidth_hz: float,
    rng: np.random.Generator,
    *,
    state: PhaseNoiseState | None = None,
    initial_phase_rad: float = 0.0,
) -> tuple[np.ndarray, PhaseNoiseState]:
    """Generate a continuous Wiener phase trajectory at increasing timestamps.

    For Lorentzian linewidth ``beta``, each phase increment has variance
    ``2*pi*beta*delta_t``. A state returned from one sparse sensing symbol can
    be supplied to the next symbol so the oscillator never resets at a gap.
    """

    times = np.asarray(timestamps_s, dtype=np.float64)
    if times.ndim != 1 or times.size < 1 or not np.all(np.isfinite(times)):
        raise ValueError("timestamps_s must be a nonempty finite one-dimensional array")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("timestamps_s must be strictly increasing")
    if not math.isfinite(linewidth_hz) or linewidth_hz < 0.0:
        raise ValueError("linewidth_hz must be finite and nonnegative")
    if not math.isfinite(initial_phase_rad):
        raise ValueError("initial_phase_rad must be finite")
    if state is not None and state.last_time_s is not None:
        if times[0] <= state.last_time_s:
            raise ValueError("timestamps_s must follow the supplied phase-noise state")
        first_variance = 2.0 * np.pi * linewidth_hz * (
            times[0] - state.last_time_s
        )
        first_phase = state.last_phase_rad
        if first_variance > 0.0:
            first_phase += float(rng.normal(scale=math.sqrt(first_variance)))
    else:
        first_phase = float(initial_phase_rad)

    phases = np.empty(times.size, dtype=np.float64)
    phases[0] = first_phase
    if times.size > 1:
        variances = 2.0 * np.pi * linewidth_hz * np.diff(times)
        if linewidth_hz == 0.0:
            increments = np.zeros(times.size - 1, dtype=np.float64)
        else:
            increments = rng.standard_normal(times.size - 1) * np.sqrt(variances)
        phases[1:] = first_phase + np.cumsum(increments)

    return phases, PhaseNoiseState(float(times[-1]), float(phases[-1]))


def td_symbol_impairment_terms(
    cfg: SimConfig,
    symbol_time_s: float,
    cp_length: int,
    rng: np.random.Generator,
    state: PhaseNoiseState | None,
) -> tuple[TDSymbolImpairmentTerms, PhaseNoiseState | None]:
    """Build residual-SFO sampling points and receiver LO phase for one symbol."""

    if not math.isfinite(symbol_time_s):
        raise ValueError("symbol_time_s must be finite")
    if not isinstance(cp_length, (int, np.integer)) or not 0 <= cp_length < cfg.n_ofdm_fft:
        raise ValueError("cp_length must be an integer inside the OFDM symbol")

    sample_indices = np.arange(-int(cp_length), cfg.n_ofdm_fft, dtype=np.float64)
    if not cfg.hardware.enabled:
        zeros = np.zeros(sample_indices.size, dtype=np.float64)
        return (
            TDSymbolImpairmentTerms(
                sample_positions=sample_indices,
                receiver_phasor=np.ones(sample_indices.size, dtype=np.complex64),
                cfo_phase_rad=zeros,
                phase_noise_rad=zeros.copy(),
                sfo_offset_samples=zeros.copy(),
            ),
            state,
        )

    sample_rate_hz = ofdm_sample_rate_hz(cfg)
    epsilon = cfg.hardware.sfo_ppm * 1e-6
    sfo_offset_samples = epsilon * (
        symbol_time_s * sample_rate_hz + sample_indices
    )
    sample_positions = sample_indices + sfo_offset_samples
    actual_times_s = (
        symbol_time_s
        + sample_indices / sample_rate_hz
        + sfo_offset_samples / sample_rate_hz
    )
    phase_noise_rad, next_state = wiener_phase_noise(
        actual_times_s,
        cfg.hardware.phase_noise_linewidth_hz,
        rng,
        state=state,
        initial_phase_rad=cfg.hardware.phase_noise_initial_phase_rad,
    )
    cfo_phase_rad = (
        2.0 * np.pi * cfg.hardware.cfo_hz * actual_times_s
        + cfg.hardware.cfo_initial_phase_rad
    )
    receiver_phasor = np.exp(1j * (cfo_phase_rad + phase_noise_rad)).astype(
        np.complex64
    )
    return (
        TDSymbolImpairmentTerms(
            sample_positions=sample_positions,
            receiver_phasor=receiver_phasor,
            cfo_phase_rad=cfo_phase_rad,
            phase_noise_rad=phase_noise_rad,
            sfo_offset_samples=sfo_offset_samples,
        ),
        next_state,
    )


def apply_td_symbol_impairments(
    useful_periodic_samples: np.ndarray,
    terms: TDSymbolImpairmentTerms,
) -> np.ndarray:
    """Apply one symbol's residual SFO followed by the common receiver LO."""

    resampled = periodic_linear_resample(
        useful_periodic_samples,
        terms.sample_positions,
    )
    return (resampled * terms.receiver_phasor).astype(np.complex64, copy=False)


def frequency_domain_impairment_terms(
    cfg: SimConfig,
    beam: Beam,
    rng: np.random.Generator,
) -> FrequencyDomainImpairmentTerms:
    """Return the FD CPE/phase-slope approximation without generating ICI."""

    symbol_times_s = slow_times_for_beam(beam, cfg)
    symbol_times_s = symbol_times_s - symbol_times_s[0]
    center_offset_s = (cfg.n_ofdm_fft - 1) / (2.0 * ofdm_sample_rate_hz(cfg))
    nominal_times_s = symbol_times_s + center_offset_s
    if not cfg.hardware.enabled:
        return FrequencyDomainImpairmentTerms(
            phasor=np.ones((cfg.n_sc, cfg.n_slow), dtype=np.complex64),
            cfo_phase_rad=np.zeros(cfg.n_slow, dtype=np.float64),
            phase_noise_rad=np.zeros(cfg.n_slow, dtype=np.float64),
            sfo_phase_rad=np.zeros((cfg.n_sc, cfg.n_slow), dtype=np.float64),
        )

    epsilon = cfg.hardware.sfo_ppm * 1e-6
    actual_times_s = nominal_times_s * (1.0 + epsilon)
    phase_noise_rad, _ = wiener_phase_noise(
        actual_times_s,
        cfg.hardware.phase_noise_linewidth_hz,
        rng,
        initial_phase_rad=cfg.hardware.phase_noise_initial_phase_rad,
    )
    cfo_phase_rad = (
        2.0 * np.pi * cfg.hardware.cfo_hz * actual_times_s
        + cfg.hardware.cfo_initial_phase_rad
    )
    active_frequencies_hz = active_subcarrier_bins(cfg).astype(np.float64) * cfg.scs_hz
    sfo_phase_rad = (
        2.0
        * np.pi
        * active_frequencies_hz[:, None]
        * epsilon
        * nominal_times_s[None, :]
    )
    phasor = np.exp(
        1j
        * (
            cfo_phase_rad[None, :]
            + phase_noise_rad[None, :]
            + sfo_phase_rad
        )
    ).astype(np.complex64)
    return FrequencyDomainImpairmentTerms(
        phasor=phasor,
        cfo_phase_rad=cfo_phase_rad,
        phase_noise_rad=phase_noise_rad,
        sfo_phase_rad=sfo_phase_rad,
    )


def apply_frequency_domain_impairments(
    Y_active: np.ndarray,
    terms: FrequencyDomainImpairmentTerms,
) -> np.ndarray:
    """Multiply a ``[K,M]`` or ``[P,K,M]`` grid by one common FD phasor."""

    received = np.asarray(Y_active)
    if received.ndim not in {2, 3} or received.shape[-2:] != terms.phasor.shape:
        raise ValueError("Y_active must end with the configured (subcarrier, slow) axes")
    return (received * terms.phasor).astype(received.dtype, copy=False)


def hardware_impairment_metadata(cfg: SimConfig, engine_name: str) -> dict[str, object]:
    """Return JSON-safe parameters and fidelity limits for one selected engine."""

    hardware = cfg.hardware
    enabled = hardware.enabled
    if not enabled:
        model = "ideal"
        includes_ici = False
    elif engine_name == "td_ofdm":
        model = "time_domain_samplewise"
        includes_ici = True
    elif engine_name == "fd_reference":
        model = "frequency_domain_cpe_phase_slope"
        includes_ici = False
    else:
        raise ValueError(f"unsupported signal engine: {engine_name}")
    active = enabled and any(
        value != 0.0
        for value in (
            hardware.cfo_hz,
            hardware.cfo_initial_phase_rad,
            hardware.sfo_ppm,
            hardware.phase_noise_linewidth_hz,
            hardware.phase_noise_initial_phase_rad,
        )
    )
    cpi_duration_s = (cfg.n_slow - 1) * cfg.pri_s
    sfo_drift_samples = sfo_max_timing_drift_samples(cfg)
    phase_noise_rms_rad = math.sqrt(
        2.0
        * np.pi
        * hardware.phase_noise_linewidth_hz
        * cpi_duration_s
    )
    return {
        "enabled": enabled,
        "active": active,
        "model": model,
        "includes_ici": includes_ici,
        "cfo_hz": hardware.cfo_hz,
        "cfo_initial_phase_rad": hardware.cfo_initial_phase_rad,
        "sfo_ppm": hardware.sfo_ppm,
        "sfo_reference": "first_sensing_symbol_of_each_cpi",
        "sfo_interpolator": "periodic_linear" if engine_name == "td_ofdm" else None,
        "cfo_equivalent_velocity_bias_mps": (
            hardware.cfo_hz * (cfg.c_mps / cfg.fc_hz) / 2.0
        ),
        "sfo_max_timing_drift_samples": sfo_drift_samples,
        "sfo_max_timing_drift_s": sfo_drift_samples / ofdm_sample_rate_hz(cfg),
        "sfo_max_equivalent_range_drift_m": (
            sfo_drift_samples
            * cfg.c_mps
            / (2.0 * ofdm_sample_rate_hz(cfg))
        ),
        "effective_cp_safe_range_m": effective_cp_safe_range_m(cfg),
        "phase_noise_model": hardware.phase_noise_model,
        "phase_noise_linewidth_hz": hardware.phase_noise_linewidth_hz,
        "phase_noise_initial_phase_rad": hardware.phase_noise_initial_phase_rad,
        "phase_noise_seed": hardware.phase_noise_seed,
        "phase_noise_common_across_rx": True,
        "phase_noise_rms_over_cpi_rad": phase_noise_rms_rad,
        "fd_approximation": hardware.fd_approximation,
    }
