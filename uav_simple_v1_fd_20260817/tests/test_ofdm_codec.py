from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import uav_sensing_sim as sim


def codec_config() -> sim.SimConfig:
    return replace(
        sim.default_config(),
        signal_engine="td_ofdm",
        n_prb=1,
        n_sc=12,
        n_ofdm_fft=16,
        n_range_fft=32,
        n_slots_cpi=2,
        n_slow=4,
        n_doppler_fft=8,
        n_cp_short=3,
        n_cp_long=4,
        train_r=1,
        train_d=1,
        guard_r=0,
        guard_d=0,
        td_symbol_chunk=2,
        range_search_max_m=250.0,
    )


def test_integer_active_bins_drive_axes_and_mapper():
    cfg = codec_config()
    bins = sim.active_subcarrier_bins(cfg)
    axes = sim.derived_axes(cfg)

    assert np.array_equal(bins, np.arange(-6, 6))
    assert np.array_equal(axes["f_sc_hz"], bins * cfg.scs_hz)
    assert np.unique(bins % cfg.n_ofdm_fft).size == cfg.n_sc
    sim.validate_config(cfg)


def test_unitary_ofdm_round_trip_parseval_and_inactive_bins():
    cfg = codec_config()
    X = sim.make_qpsk_reference(np.random.default_rng(12), cfg)
    grid = sim.map_active_subcarriers(X, cfg)
    useful = sim.ofdm_modulate(X, cfg)
    recovered = sim.extract_active_subcarriers(
        np.fft.fft(useful, axis=-1, norm="ortho"), cfg
    )
    inactive = np.ones(cfg.n_ofdm_fft, dtype=bool)
    inactive[sim.active_subcarrier_indices(cfg)] = False

    assert grid.shape == (cfg.n_slow, cfg.n_ofdm_fft)
    assert useful.shape == grid.shape
    assert np.count_nonzero(grid[:, inactive]) == 0
    assert np.sum(np.abs(grid) ** 2) == pytest.approx(
        np.sum(np.abs(useful) ** 2), rel=2e-6
    )
    assert np.allclose(recovered, X, rtol=2e-6, atol=2e-6)


def test_cp_copy_and_codec_with_mixed_cp_lengths():
    cfg = codec_config()
    X = sim.make_qpsk_reference(np.random.default_rng(13), cfg)
    useful = sim.ofdm_modulate(X, cfg)
    cp_lengths = np.asarray([3, 4, 3, 4])
    buffers = sim.add_cp(useful, cp_lengths)
    recovered = sim.remove_cp_and_demodulate(buffers, cp_lengths, cfg)

    assert [buffer.shape for buffer in buffers] == [(19,), (20,), (19,), (20,)]
    for buffer, symbol, cp_length in zip(buffers, useful, cp_lengths):
        assert np.array_equal(buffer[:cp_length], symbol[-cp_length:])
        assert np.array_equal(buffer[cp_length:], symbol)
    assert np.allclose(recovered, X, rtol=2e-6, atol=2e-6)


def test_cp_profile_sample_rate_and_safe_range_are_explicit():
    cfg = sim.default_config()
    beams = sim.build_beams(cfg)
    long_cp_beam = next(beam for beam in beams if beam.beam_id == "H0V0")
    short_cp_beam = next(beam for beam in beams if beam.beam_id == "H0V1")

    assert sim.ofdm_sample_rate_hz(cfg) == pytest.approx(122.88e6)
    assert sim.cp_samples_for_sensing_symbol(long_cp_beam, 0, cfg) == 352
    assert sim.cp_samples_for_sensing_symbol(long_cp_beam, 1, cfg) == 352
    assert sim.cp_samples_for_sensing_symbol(short_cp_beam, 0, cfg) == 288
    assert sim.cp_safe_range_m(cfg) == pytest.approx(351.319, abs=0.01)


def test_config_rejects_unsupported_td_contracts_and_unsafe_roi():
    with pytest.raises(ValueError, match="n_ofdm_fft"):
        sim.validate_config(replace(codec_config(), n_ofdm_fft=8))
    with pytest.raises(ValueError, match="range_search_max_m"):
        sim.validate_config(replace(codec_config(), range_search_max_m=1000.0))
    with pytest.raises(ValueError, match="fractional_delay_method"):
        sim.validate_config(
            replace(codec_config(), fractional_delay_method="windowed_sinc")
        )
