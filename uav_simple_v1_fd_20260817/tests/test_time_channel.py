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


def td_small_config(**changes) -> sim.SimConfig:
    cfg = replace(
        sim.default_config(),
        signal_engine="td_ofdm",
        amplitude_mode="snr_controlled",
        noise_var=1.0,
        n_prb=2,
        n_sc=24,
        n_ofdm_fft=64,
        n_range_fft=64,
        n_slots_cpi=2,
        n_slow=4,
        n_doppler_fft=8,
        n_cp_short=12,
        n_cp_long=16,
        train_r=1,
        train_d=1,
        guard_r=0,
        guard_d=0,
        td_symbol_chunk=2,
        range_search_max_m=250.0,
    )
    return replace(cfg, **changes)


@pytest.mark.parametrize("delay_samples", [2.0, 2.375])
def test_integer_and_fractional_circular_delay_match_frequency_domain_phase(
    delay_samples,
):
    cfg = td_small_config()
    rng = np.random.default_rng(2)
    X = sim.make_qpsk_reference(rng, cfg)
    useful = sim.ofdm_modulate(X, cfg)
    delayed = sim.fractional_circular_delay(useful, delay_samples)
    delayed_grid = np.fft.fft(delayed, axis=-1, norm="ortho")
    recovered = sim.extract_active_subcarriers(delayed_grid, cfg)
    expected = X * np.exp(
        -1j
        * 2.0
        * np.pi
        * sim.active_subcarrier_bins(cfg)[:, None]
        * delay_samples
        / cfg.n_ofdm_fft
    )

    assert np.allclose(recovered, expected, rtol=3e-5, atol=3e-5)


def test_zero_doppler_noiseless_td_grid_matches_fd_reference():
    cfg = td_small_config()
    beam = next(beam for beam in sim.build_beams(cfg) if beam.beam_id == "H0V1")
    target = sim.make_target(
        range_m=120.25,
        radial_velocity_mps=0.0,
        azimuth_deg=-8.0,
        elevation_deg=34.0,
        snr_in_db=10.0,
    )
    X = sim.make_qpsk_reference(np.random.default_rng(3), cfg)
    phase = 0.37
    td = sim.simulate_td_echo_multi(
        cfg,
        beam,
        (target,),
        X,
        np.random.default_rng(4),
        noise_enabled=False,
        phases_rad=(phase,),
        return_components=True,
    )
    fd = sim.simulate_target_component(
        cfg, beam, target, X, phase_rad=phase
    )

    assert td.engine_name == "td_ofdm"
    assert td.component_Y_active is not None
    assert np.allclose(td.Y_active, fd, rtol=4e-5, atol=4e-5)
    assert np.allclose(td.component_Y_active[0], fd, rtol=4e-5, atol=4e-5)


def test_td_channel_rejects_delay_beyond_short_cp():
    cfg = td_small_config(range_search_max_m=900.0)
    beam = next(beam for beam in sim.build_beams(cfg) if beam.beam_id == "H0V1")
    unsafe_target = sim.make_target(
        range_m=sim.cp_safe_range_m(cfg) + 1.0,
        radial_velocity_mps=0.0,
        azimuth_deg=-8.0,
        elevation_deg=34.0,
        snr_in_db=10.0,
    )
    X = sim.make_qpsk_reference(np.random.default_rng(5), cfg)

    with pytest.raises(ValueError, match="CP-safe range"):
        sim.simulate_td_echo_multi(
            cfg,
            beam,
            (unsafe_target,),
            X,
            np.random.default_rng(6),
            noise_enabled=False,
            phases_rad=(0.0,),
        )


def test_td_noise_only_fft_variance_matches_per_re_contract():
    cfg = td_small_config(
        n_slots_cpi=128,
        n_slow=256,
        n_doppler_fft=256,
        td_symbol_chunk=7,
    )
    beam = next(beam for beam in sim.build_beams(cfg) if beam.beam_id == "H0V1")
    X = sim.make_qpsk_reference(np.random.default_rng(7), cfg)
    received = sim.simulate_td_echo_multi(
        cfg,
        beam,
        (),
        X,
        np.random.default_rng(8),
        noise_enabled=True,
        phases_rad=(),
    )

    measured = float(np.mean(np.abs(received.Y_active) ** 2))
    assert received.noise_power_per_re == pytest.approx(cfg.noise_var)
    assert measured == pytest.approx(cfg.noise_var, rel=0.03)


@pytest.mark.parametrize("velocity_mps", [280.0, -280.0])
def test_samplewise_doppler_has_correct_sign_and_continuous_absolute_phase(
    velocity_mps,
):
    cfg = td_small_config()
    times = np.asarray([0.0, 0.25e-3, 0.5e-3])
    fd_hz = 2.0 * velocity_mps / (cfg.c_mps / cfg.fc_hz)
    phase = sim.samplewise_doppler_phase(fd_hz, times, cfg)

    assert phase.shape == (times.size, cfg.n_ofdm_fft)
    expected_start_ratio = np.exp(1j * 2.0 * np.pi * fd_hz * (times[1] - times[0]))
    expected_sample_ratio = np.exp(
        1j * 2.0 * np.pi * fd_hz / sim.ofdm_sample_rate_hz(cfg)
    )
    assert phase[1, 0] / phase[0, 0] == pytest.approx(expected_start_ratio)
    assert phase[0, 1] / phase[0, 0] == pytest.approx(expected_sample_ratio)


def test_td_samplewise_doppler_creates_ici_for_single_subcarrier():
    cfg = td_small_config(n_slots_cpi=1, n_slow=2, n_doppler_fft=4)
    beam = next(beam for beam in sim.build_beams(cfg) if beam.beam_id == "H0V1")
    X = np.zeros((cfg.n_sc, cfg.n_slow), dtype=np.complex64)
    center = cfg.n_sc // 2
    X[center, :] = 1.0
    target = sim.make_target(
        range_m=100.0,
        radial_velocity_mps=280.0,
        azimuth_deg=-8.0,
        elevation_deg=34.0,
        snr_in_db=20.0,
    )
    received = sim.simulate_td_echo_multi(
        cfg,
        beam,
        (target,),
        X,
        np.random.default_rng(9),
        noise_enabled=False,
        phases_rad=(0.0,),
    )
    spectrum = np.abs(received.Y_active[0, :, 0])

    assert spectrum[center] > 0.0
    assert max(spectrum[center - 1], spectrum[center + 1]) > spectrum[center] * 0.05


def test_td_chunk_size_does_not_change_received_grid_or_noise_sequence():
    cfg_one = td_small_config(td_symbol_chunk=1)
    cfg_three = replace(cfg_one, td_symbol_chunk=3)
    beam = next(beam for beam in sim.build_beams(cfg_one) if beam.beam_id == "H0V1")
    target = sim.make_target(
        range_m=120.25,
        radial_velocity_mps=15.0,
        azimuth_deg=-8.0,
        elevation_deg=34.0,
        snr_in_db=5.0,
    )
    X = sim.make_qpsk_reference(np.random.default_rng(30), cfg_one)

    first = sim.simulate_td_echo_multi(
        cfg_one,
        beam,
        (target,),
        X,
        np.random.default_rng(31),
        phases_rad=(0.0,),
        return_components=True,
    )
    second = sim.simulate_td_echo_multi(
        cfg_three,
        beam,
        (target,),
        X,
        np.random.default_rng(31),
        phases_rad=(0.0,),
        return_components=True,
    )

    assert np.array_equal(first.Y_active, second.Y_active)
    assert first.component_Y_active is not None
    assert second.component_Y_active is not None
    assert np.array_equal(
        first.component_Y_active[0], second.component_Y_active[0]
    )
