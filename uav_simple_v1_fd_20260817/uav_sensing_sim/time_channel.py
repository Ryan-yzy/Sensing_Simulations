"""CP-valid time-domain point-target channel with samplewise Doppler and AWGN."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .config import (
    Beam,
    SimConfig,
    Target,
    cp_samples_for_sensing_symbol,
    derived_axes,
    effective_cp_safe_range_m,
    ideal_beam_voltage_gain,
    ofdm_sample_rate_hz,
    slow_times_for_beam,
)
from .model import (
    build_target_channel_realization,
    noise_power_per_re,
    rx_upa_steering,
    target_reference_voltage_magnitude,
)
from .impairments import (
    PhaseNoiseState,
    apply_td_symbol_impairments,
    hardware_impairment_metadata,
    td_symbol_impairment_terms,
)
from .ofdm import add_cp, ofdm_modulate, remove_cp_and_demodulate


@dataclass(frozen=True)
class ReceivedGrid:
    """Frequency-domain receiver output plus actual engine signal components."""

    Y_active: np.ndarray
    component_Y_active: tuple[np.ndarray, ...] | None
    engine_name: str
    noise_power_per_re: float
    impairment_metadata: dict[str, Any] = field(default_factory=dict)
    impairment_intermediates: dict[str, np.ndarray] | None = None


def fractional_circular_delay(
    x_useful: np.ndarray, delay_samples: float
) -> np.ndarray:
    """Apply an exact periodic fractional delay along the final sample axis."""

    samples = np.asarray(x_useful)
    if samples.ndim < 1 or samples.shape[-1] < 1:
        raise ValueError("x_useful must have a nonempty final sample axis")
    if not math.isfinite(delay_samples) or delay_samples < 0.0:
        raise ValueError("delay_samples must be finite and nonnegative")
    n_samples = samples.shape[-1]
    frequency = np.fft.fftfreq(n_samples)
    phase = np.exp(-1j * 2.0 * np.pi * frequency * delay_samples)
    spectrum = np.fft.fft(samples, axis=-1, norm="ortho")
    return np.fft.ifft(
        spectrum * phase.reshape((1,) * (samples.ndim - 1) + (n_samples,)),
        axis=-1,
        norm="ortho",
    ).astype(np.complex64, copy=False)


def samplewise_doppler_phase(
    doppler_hz: float, symbol_times_s: np.ndarray, cfg: SimConfig
) -> np.ndarray:
    """Return continuous useful-sample Doppler phase for every sensing symbol."""

    times = np.asarray(symbol_times_s, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("symbol_times_s must be one-dimensional")
    within_symbol_s = np.arange(cfg.n_ofdm_fft, dtype=np.float64) / ofdm_sample_rate_hz(cfg)
    return np.exp(
        1j * 2.0 * np.pi * doppler_hz * (times[:, None] + within_symbol_s[None, :])
    ).astype(np.complex64)


def _normalize_target_controls(
    targets: Sequence[Target],
    rng: np.random.Generator,
    phases_rad: Sequence[float] | None,
    snr_overrides_db: Sequence[float | None] | None,
) -> tuple[tuple[Target, ...], tuple[float, ...], tuple[float | None, ...]]:
    """Validate per-target phase and controlled-SNR arrays, including empty scenes."""

    target_tuple = tuple(targets)
    if not all(isinstance(target, Target) for target in target_tuple):
        raise TypeError("every scene item must be a Target")
    phases = (
        tuple(float(value) for value in rng.uniform(0.0, 2.0 * np.pi, len(target_tuple)))
        if phases_rad is None
        else tuple(float(value) for value in phases_rad)
    )
    overrides = (
        (None,) * len(target_tuple)
        if snr_overrides_db is None
        else tuple(snr_overrides_db)
    )
    if len(phases) != len(target_tuple):
        raise ValueError("phases_rad must have one value per target")
    if len(overrides) != len(target_tuple):
        raise ValueError("snr_overrides_db must have one value per target")
    return target_tuple, phases, overrides


def simulate_td_echo_multi(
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
    impairment_rng: np.random.Generator | None = None,
    return_impairment_intermediates: bool = False,
) -> ReceivedGrid:
    """Modulate, propagate, add AWGN, and demodulate in bounded slow-time chunks."""

    if X.shape != (cfg.n_sc, cfg.n_slow):
        raise ValueError(f"X has shape {X.shape}, expected {(cfg.n_sc, cfg.n_slow)}")
    target_tuple, phases, overrides = _normalize_target_controls(
        targets, rng, phases_rad, snr_overrides_db
    )
    safe_range_m = effective_cp_safe_range_m(cfg)
    for target in target_tuple:
        if target.range_m > safe_range_m + 1e-9:
            raise ValueError(
                f"target range {target.range_m:.6g} m exceeds CP-safe range "
                f"{safe_range_m:.6g} m"
            )

    Y_active = np.zeros((cfg.n_rx, cfg.n_sc, cfg.n_slow), dtype=np.complex64)
    component_outputs = (
        tuple(
            np.zeros_like(Y_active)
            for _ in target_tuple
        )
        if return_components
        else None
    )
    sample_rate_hz = ofdm_sample_rate_hz(cfg)
    absolute_times_s = slow_times_for_beam(beam, cfg)
    symbol_times_s = absolute_times_s - absolute_times_s[0]
    noise_power = noise_power_per_re(cfg)
    noise_sigma = np.float32(math.sqrt(noise_power / 2.0))
    impairment_rng = (
        np.random.default_rng(cfg.hardware.phase_noise_seed)
        if impairment_rng is None
        else impairment_rng
    )
    phase_noise_state: PhaseNoiseState | None = None
    impairment_intermediates: dict[str, np.ndarray] | None = None
    if return_impairment_intermediates:
        impairment_intermediates = {
            "ideal_Y_active": np.zeros_like(Y_active),
            "receiver_phasor": np.empty(
                (cfg.n_ofdm_fft, cfg.n_slow), dtype=np.complex64
            ),
            "cfo_phase_rad": np.empty(
                (cfg.n_ofdm_fft, cfg.n_slow), dtype=np.float64
            ),
            "phase_noise_rad": np.empty(
                (cfg.n_ofdm_fft, cfg.n_slow), dtype=np.float64
            ),
            "sfo_offset_samples": np.empty(
                (cfg.n_ofdm_fft, cfg.n_slow), dtype=np.float64
            ),
        }

    target_controls = []
    for target, phase_rad, override_db in zip(target_tuple, phases, overrides):
        path = build_target_channel_realization(cfg, target).paths[0]
        target_controls.append(
            {
                "delay_samples": path.delay_s * sample_rate_hz,
                "doppler_hz": path.doppler_hz,
                "steering": rx_upa_steering(
                    target.azimuth_deg, target.elevation_deg, cfg
                ),
                "voltage": np.complex64(
                    target_reference_voltage_magnitude(cfg, target, override_db)
                    * ideal_beam_voltage_gain(beam, target, cfg.beam_pattern)
                    * np.exp(1j * phase_rad)
                ),
            }
        )

    for chunk_start in range(0, cfg.n_slow, cfg.td_symbol_chunk):
        chunk_stop = min(cfg.n_slow, chunk_start + cfg.td_symbol_chunk)
        global_indices = range(chunk_start, chunk_stop)
        cp_lengths = np.asarray(
            [
                cp_samples_for_sensing_symbol(beam, slow_index, cfg)
                for slow_index in global_indices
            ],
            dtype=np.int64,
        )
        tx_useful = ofdm_modulate(X[:, chunk_start:chunk_stop], cfg)
        # Building and removing the actual transmit CP keeps the waveform
        # contract explicit before the periodic CP-valid delay backend.
        tx_buffers = add_cp(tx_useful, cp_lengths)
        tx_useful = np.stack(
            [buffer[cp_length:] for buffer, cp_length in zip(tx_buffers, cp_lengths)]
        )

        rx_buffers = [
            np.zeros((cfg.n_rx, cfg.n_ofdm_fft + int(cp_length)), dtype=np.complex64)
            for cp_length in cp_lengths
        ]
        component_buffers: list[list[np.ndarray]] | None = (
            [
                [np.zeros_like(buffer) for buffer in rx_buffers]
                for _ in target_tuple
            ]
            if return_components
            else None
        )

        for target_index, control in enumerate(target_controls):
            delayed_useful = fractional_circular_delay(
                tx_useful, float(control["delay_samples"])
            )
            delayed_buffers = add_cp(delayed_useful, cp_lengths)
            for local_index, (buffer, cp_length) in enumerate(
                zip(delayed_buffers, cp_lengths)
            ):
                global_index = chunk_start + local_index
                sample_offsets = (
                    np.arange(-int(cp_length), cfg.n_ofdm_fft, dtype=np.float64)
                    / sample_rate_hz
                )
                doppler_phase = np.exp(
                    1j
                    * 2.0
                    * np.pi
                    * float(control["doppler_hz"])
                    * (symbol_times_s[global_index] + sample_offsets)
                ).astype(np.complex64)
                component = (
                    control["voltage"]
                    * control["steering"][:, None]
                    * buffer[None, :]
                    * doppler_phase[None, :]
                ).astype(np.complex64, copy=False)
                rx_buffers[local_index] += component
                if component_buffers is not None:
                    component_buffers[target_index][local_index] = component

        if impairment_intermediates is not None:
            impairment_intermediates["ideal_Y_active"][
                :, :, chunk_start:chunk_stop
            ] = remove_cp_and_demodulate(rx_buffers, cp_lengths, cfg)

        for local_index, cp_length in enumerate(cp_lengths):
            global_index = chunk_start + local_index
            terms, phase_noise_state = td_symbol_impairment_terms(
                cfg,
                float(symbol_times_s[global_index]),
                int(cp_length),
                impairment_rng,
                phase_noise_state,
            )
            if cfg.hardware.enabled:
                useful_signal = rx_buffers[local_index][
                    :, int(cp_length) : int(cp_length) + cfg.n_ofdm_fft
                ]
                rx_buffers[local_index] = apply_td_symbol_impairments(
                    useful_signal, terms
                )
                if component_buffers is not None:
                    for target_buffers in component_buffers:
                        useful_component = target_buffers[local_index][
                            :, int(cp_length) : int(cp_length) + cfg.n_ofdm_fft
                        ]
                        target_buffers[local_index] = apply_td_symbol_impairments(
                            useful_component, terms
                        )
            if impairment_intermediates is not None:
                useful_slice = slice(int(cp_length), None)
                impairment_intermediates["receiver_phasor"][:, global_index] = (
                    terms.receiver_phasor[useful_slice]
                )
                impairment_intermediates["cfo_phase_rad"][:, global_index] = (
                    terms.cfo_phase_rad[useful_slice]
                )
                impairment_intermediates["phase_noise_rad"][:, global_index] = (
                    terms.phase_noise_rad[useful_slice]
                )
                impairment_intermediates["sfo_offset_samples"][:, global_index] = (
                    terms.sfo_offset_samples[useful_slice]
                )

        if noise_enabled:
            for buffer in rx_buffers:
                real = rng.standard_normal(buffer.shape, dtype=np.float32)
                imag = rng.standard_normal(buffer.shape, dtype=np.float32)
                buffer += noise_sigma * (real + np.complex64(1j) * imag)

        Y_active[:, :, chunk_start:chunk_stop] = remove_cp_and_demodulate(
            rx_buffers, cp_lengths, cfg
        )
        if component_buffers is not None and component_outputs is not None:
            for target_index, buffers in enumerate(component_buffers):
                component_outputs[target_index][:, :, chunk_start:chunk_stop] = (
                    remove_cp_and_demodulate(buffers, cp_lengths, cfg)
                )

    return ReceivedGrid(
        Y_active=Y_active,
        component_Y_active=component_outputs,
        engine_name="td_ofdm",
        noise_power_per_re=float(noise_power),
        impairment_metadata=hardware_impairment_metadata(cfg, "td_ofdm"),
        impairment_intermediates=impairment_intermediates,
    )
