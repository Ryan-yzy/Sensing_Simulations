"""Unitary OFDM modulation, active-bin mapping, and cyclic-prefix handling."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .config import SimConfig, active_subcarrier_indices


def map_active_subcarriers(X_active: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Map ``X_active[K,M]`` to a natural-order full grid ``G[M,N]``."""

    X_active = np.asarray(X_active)
    if X_active.ndim != 2 or X_active.shape[0] != cfg.n_sc:
        raise ValueError("X_active must follow (n_sc, slow_time)")
    n_symbols = X_active.shape[1]
    grid = np.zeros((n_symbols, cfg.n_ofdm_fft), dtype=np.complex64)
    grid[:, active_subcarrier_indices(cfg)] = X_active.T
    return grid


def extract_active_subcarriers(G_full: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Extract active bins from ``[M,N]`` or ``[P,M,N]`` in ``[K,M]`` order."""

    G_full = np.asarray(G_full)
    if G_full.shape[-1] != cfg.n_ofdm_fft:
        raise ValueError("the last full-grid dimension must equal n_ofdm_fft")
    active = G_full[..., active_subcarrier_indices(cfg)]
    if active.ndim == 2:
        return active.T.astype(np.complex64, copy=False)
    if active.ndim == 3:
        return np.transpose(active, (0, 2, 1)).astype(np.complex64, copy=False)
    raise ValueError("G_full must have shape (slow,N) or (rx,slow,N)")


def ofdm_modulate(X_active: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Return useful time samples ``x[M,N]`` using the unitary IFFT contract."""

    grid = map_active_subcarriers(X_active, cfg)
    return np.fft.ifft(grid, axis=-1, norm=cfg.ofdm_fft_norm).astype(
        np.complex64, copy=False
    )


def add_cp(
    x_useful: np.ndarray, cp_lengths: Sequence[int] | np.ndarray
) -> list[np.ndarray]:
    """Prefix each ``[N]`` or ``[P,N]`` symbol with its copied tail."""

    x_useful = np.asarray(x_useful)
    cp = np.asarray(cp_lengths, dtype=np.int64)
    if x_useful.ndim == 2:
        n_symbols, n_samples = x_useful.shape
        symbol_axis = 0
    elif x_useful.ndim == 3:
        _, n_symbols, n_samples = x_useful.shape
        symbol_axis = 1
    else:
        raise ValueError("x_useful must follow (slow,N) or (rx,slow,N)")
    if cp.shape != (n_symbols,):
        raise ValueError("cp_lengths must contain one entry per symbol")
    if np.any(cp < 0) or np.any(cp >= n_samples):
        raise ValueError("every CP length must be in [0, useful_symbol_length)")

    buffers: list[np.ndarray] = []
    for index, cp_length in enumerate(cp):
        symbol = (
            x_useful[index]
            if symbol_axis == 0
            else x_useful[:, index, :]
        )
        prefix = symbol[..., -cp_length:] if cp_length else symbol[..., :0]
        buffers.append(
            np.concatenate((prefix, symbol), axis=-1).astype(
                np.complex64, copy=False
            )
        )
    return buffers


def remove_cp_and_demodulate(
    symbol_buffers: Sequence[np.ndarray],
    cp_lengths: Sequence[int] | np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    """Remove per-symbol CP, apply a unitary FFT, and extract active bins."""

    buffers = [np.asarray(buffer) for buffer in symbol_buffers]
    cp = np.asarray(cp_lengths, dtype=np.int64)
    n_symbols = len(buffers)
    if n_symbols == 0 or cp.shape != (n_symbols,):
        raise ValueError("buffers and cp_lengths must cover the same symbols")
    first_ndim = buffers[0].ndim
    if first_ndim not in {1, 2} or any(buffer.ndim != first_ndim for buffer in buffers):
        raise ValueError("all symbol buffers must consistently follow (L) or (rx,L)")
    useful = []
    for buffer, cp_length in zip(buffers, cp):
        samples = buffer[..., cp_length : cp_length + cfg.n_ofdm_fft]
        if samples.shape[-1] != cfg.n_ofdm_fft:
            raise ValueError("a symbol buffer is too short after CP removal")
        useful.append(samples)
    stacked = np.stack(useful, axis=0 if first_ndim == 1 else 1)
    grid = np.fft.fft(stacked, axis=-1, norm=cfg.ofdm_fft_norm)
    return extract_active_subcarriers(grid, cfg)
