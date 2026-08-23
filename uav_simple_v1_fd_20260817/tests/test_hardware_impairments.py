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


def test_hardware_config_identity_and_validation():
    cfg = sim.default_config()

    assert cfg.hardware.enabled is False
    assert sim.effective_cp_safe_range_m(cfg) == pytest.approx(
        sim.cp_safe_range_m(cfg)
    )

    invalid = replace(
        cfg,
        hardware=replace(cfg.hardware, phase_noise_linewidth_hz=-1.0),
    )
    with pytest.raises(ValueError, match="linewidth"):
        sim.validate_config(invalid)


def test_td_sfo_consumes_cp_timing_budget_and_unsafe_roi_fails_fast():
    cfg = replace(
        sim.default_config(),
        hardware=sim.HardwareImpairmentConfig(enabled=True, sfo_ppm=10.0),
    )

    assert sim.sfo_max_timing_drift_samples(cfg) > 0.0
    assert sim.effective_cp_safe_range_m(cfg) < sim.cp_safe_range_m(cfg)
    sim.validate_config(cfg)

    unsafe = replace(cfg, range_search_max_m=260.0)
    with pytest.raises(ValueError, match="effective CP-safe range"):
        sim.validate_config(unsafe)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"cfo_hz": float("inf")}, "cfo_hz"),
        ({"sfo_ppm": float("nan")}, "sfo_ppm"),
        ({"phase_noise_model": "white"}, "phase_noise_model"),
        ({"phase_noise_seed": -1}, "phase_noise_seed"),
        ({"fd_approximation": "exact"}, "fd_approximation"),
    ],
)
def test_hardware_config_rejects_unsupported_or_nonfinite_values(changes, message):
    cfg = sim.default_config()
    invalid = replace(cfg, hardware=replace(cfg.hardware, **changes))

    with pytest.raises(ValueError, match=message):
        sim.validate_config(invalid)


def test_periodic_linear_resampler_has_exact_identity_and_integer_shift():
    samples = np.arange(8, dtype=np.float32).astype(np.complex64)
    nominal = np.arange(8, dtype=np.float64)

    identity = sim.periodic_linear_resample(samples, nominal)
    shifted = sim.periodic_linear_resample(samples, nominal + 1.0)

    assert np.array_equal(identity, samples)
    assert np.array_equal(shifted, np.roll(samples, -1))


def test_wiener_phase_noise_is_seed_replayable_and_continuous_across_calls():
    first_rng = np.random.default_rng(7)
    first_part, state = sim.wiener_phase_noise(
        np.asarray([0.0, 1e-3]),
        linewidth_hz=100.0,
        rng=first_rng,
        initial_phase_rad=0.25,
    )
    second_part, final_state = sim.wiener_phase_noise(
        np.asarray([2e-3, 3e-3]),
        linewidth_hz=100.0,
        rng=first_rng,
        state=state,
    )
    replay, replay_state = sim.wiener_phase_noise(
        np.asarray([0.0, 1e-3, 2e-3, 3e-3]),
        linewidth_hz=100.0,
        rng=np.random.default_rng(7),
        initial_phase_rad=0.25,
    )

    assert np.array_equal(np.concatenate((first_part, second_part)), replay)
    assert final_state == replay_state
    assert first_part[0] == pytest.approx(0.25)


def test_wiener_phase_increment_variance_matches_linewidth_contract():
    linewidth_hz = 25.0
    sample_interval_s = 2e-6
    times = np.arange(100_001, dtype=np.float64) * sample_interval_s
    phase, _ = sim.wiener_phase_noise(
        times,
        linewidth_hz=linewidth_hz,
        rng=np.random.default_rng(10),
    )
    expected_variance = 2.0 * np.pi * linewidth_hz * sample_interval_s

    assert np.var(np.diff(phase)) == pytest.approx(expected_variance, rel=0.02)


def test_td_terms_use_positive_cfo_and_cpi_relative_sfo_drift():
    hardware = sim.HardwareImpairmentConfig(
        enabled=True,
        cfo_hz=100.0,
        sfo_ppm=10.0,
        phase_noise_linewidth_hz=0.0,
    )
    cfg = replace(
        sim.default_config(),
        n_prb=2,
        n_sc=24,
        n_ofdm_fft=64,
        n_cp_short=12,
        n_cp_long=16,
        hardware=hardware,
    )
    terms, _ = sim.td_symbol_impairment_terms(
        cfg,
        symbol_time_s=1e-3,
        cp_length=0,
        rng=np.random.default_rng(11),
        state=None,
    )
    sample_rate_hz = sim.ofdm_sample_rate_hz(cfg)

    expected_cfo_step = (
        2.0
        * np.pi
        * hardware.cfo_hz
        / sample_rate_hz
        * (1.0 + hardware.sfo_ppm * 1e-6)
    )
    measured_cfo_step = np.angle(
        terms.receiver_phasor[1] / terms.receiver_phasor[0]
    )
    expected_start_offset = hardware.sfo_ppm * 1e-6 * sample_rate_hz * 1e-3

    assert np.diff(terms.cfo_phase_rad)[0] == pytest.approx(
        expected_cfo_step, rel=1e-10
    )
    assert measured_cfo_step > 0.0
    assert terms.sfo_offset_samples[0] == pytest.approx(expected_start_offset)
    assert terms.sample_positions[0] == pytest.approx(expected_start_offset)


def test_disabled_td_terms_are_an_exact_identity_without_rng_consumption():
    cfg = replace(
        sim.default_config(),
        n_prb=2,
        n_sc=24,
        n_ofdm_fft=64,
        n_cp_short=12,
        n_cp_long=16,
    )
    rng = np.random.default_rng(19)
    terms, state = sim.td_symbol_impairment_terms(
        cfg,
        symbol_time_s=0.0,
        cp_length=3,
        rng=rng,
        state=None,
    )

    assert np.array_equal(terms.sample_positions, np.arange(-3, 64))
    assert np.array_equal(terms.receiver_phasor, np.ones(67, dtype=np.complex64))
    assert state is None
    assert rng.integers(0, 1000) == np.random.default_rng(19).integers(0, 1000)


def td_small_config(
    hardware: sim.HardwareImpairmentConfig,
    *,
    td_symbol_chunk: int = 2,
) -> sim.SimConfig:
    return replace(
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
        td_symbol_chunk=td_symbol_chunk,
        range_search_max_m=250.0,
        hardware=hardware,
    )


def td_scene(cfg: sim.SimConfig):
    beam = next(beam for beam in sim.build_beams(cfg) if beam.beam_id == "H0V1")
    target = sim.make_target(
        range_m=120.25,
        radial_velocity_mps=0.0,
        azimuth_deg=-8.0,
        elevation_deg=34.0,
        snr_in_db=20.0,
    )
    return beam, target


def test_disabled_td_impairments_are_bitwise_identity_and_report_ideal_model():
    ideal_cfg = td_small_config(sim.HardwareImpairmentConfig())
    disabled_cfg = td_small_config(
        sim.HardwareImpairmentConfig(
            enabled=False,
            cfo_hz=500.0,
            sfo_ppm=20.0,
            phase_noise_linewidth_hz=100.0,
        )
    )
    beam, target = td_scene(ideal_cfg)
    X = sim.make_qpsk_reference(np.random.default_rng(20), ideal_cfg)

    ideal = sim.simulate_td_echo_multi(
        ideal_cfg,
        beam,
        (target,),
        X,
        np.random.default_rng(21),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(22),
    )
    disabled = sim.simulate_td_echo_multi(
        disabled_cfg,
        beam,
        (target,),
        X,
        np.random.default_rng(21),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(22),
    )

    assert np.array_equal(ideal.Y_active, disabled.Y_active)
    assert disabled.impairment_metadata["enabled"] is False
    assert disabled.impairment_metadata["model"] == "ideal"


def test_td_cfo_creates_ici_and_returns_opt_in_diagnostic_terms():
    hardware = sim.HardwareImpairmentConfig(enabled=True, cfo_hz=6000.0)
    cfg = td_small_config(hardware)
    beam, target = td_scene(cfg)
    X = np.zeros((cfg.n_sc, cfg.n_slow), dtype=np.complex64)
    center = cfg.n_sc // 2
    X[center, :] = 1.0

    received = sim.simulate_td_echo_multi(
        cfg,
        beam,
        (target,),
        X,
        np.random.default_rng(23),
        noise_enabled=False,
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(24),
        return_impairment_intermediates=True,
    )
    spectrum = np.abs(received.Y_active[0, :, 0])

    assert max(spectrum[center - 1], spectrum[center + 1]) > spectrum[center] * 0.05
    assert received.impairment_metadata["model"] == "time_domain_samplewise"
    assert received.impairment_metadata["includes_ici"] is True
    assert received.impairment_intermediates is not None
    assert received.impairment_intermediates["receiver_phasor"].shape == (
        cfg.n_ofdm_fft,
        cfg.n_slow,
    )
    assert received.impairment_intermediates["ideal_Y_active"].shape == (
        cfg.n_rx,
        cfg.n_sc,
        cfg.n_slow,
    )


def test_td_phase_noise_and_awgn_are_exactly_chunk_invariant():
    hardware = sim.HardwareImpairmentConfig(
        enabled=True,
        cfo_hz=100.0,
        sfo_ppm=10.0,
        phase_noise_linewidth_hz=50.0,
    )
    cfg_one = td_small_config(hardware, td_symbol_chunk=1)
    cfg_three = replace(cfg_one, td_symbol_chunk=3)
    beam, target = td_scene(cfg_one)
    X = sim.make_qpsk_reference(np.random.default_rng(25), cfg_one)

    first = sim.simulate_td_echo_multi(
        cfg_one,
        beam,
        (target,),
        X,
        np.random.default_rng(26),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(27),
        return_components=True,
        return_impairment_intermediates=True,
    )
    second = sim.simulate_td_echo_multi(
        cfg_three,
        beam,
        (target,),
        X,
        np.random.default_rng(26),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(27),
        return_components=True,
        return_impairment_intermediates=True,
    )

    assert np.array_equal(first.Y_active, second.Y_active)
    assert first.component_Y_active is not None
    assert second.component_Y_active is not None
    assert np.array_equal(first.component_Y_active[0], second.component_Y_active[0])
    assert first.impairment_intermediates is not None
    assert second.impairment_intermediates is not None
    for name in first.impairment_intermediates:
        assert np.array_equal(
            first.impairment_intermediates[name],
            second.impairment_intermediates[name],
        )
