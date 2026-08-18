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


def small_config() -> sim.SimConfig:
    """Use a small valid cube for algebraic echo tests."""

    return replace(
        sim.default_config(),
        n_prb=2,
        n_sc=24,
        n_range_fft=64,
        n_slots_cpi=4,
        n_slow=8,
        n_doppler_fft=8,
        train_r=2,
        train_d=1,
        guard_r=1,
        guard_d=0,
    )


def test_reference_re_snr_maps_to_voltage_amplitude():
    cfg = replace(sim.default_config(), noise_var=2.5)

    assert sim.target_voltage_magnitude(cfg, 0.0) ** 2 == pytest.approx(2.5)
    assert sim.target_voltage_magnitude(cfg, -10.0) ** 2 == pytest.approx(0.25)


def test_beam_power_gain_changes_actual_re_snr():
    assert sim.actual_re_snr_db(-10.0, beam_voltage_gain=1.0) == pytest.approx(-10.0)
    assert sim.actual_re_snr_db(-10.0, beam_voltage_gain=0.5) == pytest.approx(-16.0205999)
    assert sim.actual_re_snr_db(-10.0, beam_voltage_gain=0.0) == -np.inf


def test_machine_readable_snr_definition_excludes_processing_gain():
    cfg = sim.default_config()
    definition = sim.snr_definition(cfg)

    assert definition["name"] == "per_receive_element_per_occupied_RE_reference_input_SNR"
    assert definition["amplitude_mode"] == "radar_equation"
    assert "range_processing_gain" in definition["excluded_gains"]
    assert "FFT_zero_padding" in definition["excluded_gains"]
    assert definition["complex_noise_power_per_re"] == pytest.approx(
        sim.thermal_noise_power_per_re_w(cfg)
    )


def test_multitarget_echo_equals_sum_of_single_target_components():
    cfg = small_config()
    sim.validate_config(cfg)
    beam = next(item for item in sim.build_beams(cfg) if item.beam_id == "H0V1")
    targets = (
        sim.make_target(120.0, +15.0, -8.0, 34.0, snr_in_db=-4.0),
        sim.make_target(185.0, -11.0, -22.0, 32.0, snr_in_db=-7.0),
    )
    rng = np.random.default_rng(19)
    X = sim.make_qpsk_reference(rng, cfg)
    phases = (0.2, 1.1)

    multi = sim.simulate_fd_echo_multi(
        cfg,
        beam,
        targets,
        X,
        rng,
        noise_enabled=False,
        phases_rad=phases,
    )
    expected = sum(
        (
            sim.simulate_target_component(
                cfg, beam, target, X, phase_rad=phase
            )
            for target, phase in zip(targets, phases)
        ),
        np.zeros_like(multi),
    )

    assert multi.shape == (cfg.n_rx, cfg.n_sc, cfg.n_slow)
    assert multi.dtype == np.complex64
    assert np.allclose(multi, expected)


def test_rectangular_out_of_beam_target_component_is_exactly_zero():
    cfg = small_config()
    beam = next(item for item in sim.build_beams(cfg) if item.beam_id == "H0V1")
    target = sim.make_target(120.0, 15.0, +20.0, 34.0, snr_in_db=30.0)
    X = np.ones((cfg.n_sc, cfg.n_slow), dtype=np.complex64)

    component = sim.simulate_target_component(
        cfg, beam, target, X, phase_rad=0.0
    )

    assert np.count_nonzero(component) == 0


def test_two_target_demo_estimates_and_associates_both_targets():
    result = sim.run_multi_target_demo(keep_intermediates=False)
    association = result["association"]

    assert len(result["targets"]) == 2
    assert len(result["detections"]) == 2
    assert len(association["matches"]) == 2
    assert association["missed_target_indices"] == []
    assert association["false_detection_indices"] == []
    for match in association["matches"]:
        assert abs(match["range_error_m"]) <= 1.3
        assert abs(match["velocity_error_mps"]) <= 0.6
        assert abs(match["azimuth_error_deg"]) <= 6.0


def test_association_is_one_to_one_when_two_detections_compete_for_one_target():
    target = sim.make_target()
    detections = [
        sim.Detection("H0V1", 98, 154, 119.6, 15.2, -8.5, 34.0, 10.0),
        sim.Detection("H0V1", 99, 154, 120.7, 15.2, -7.5, 34.0, 8.0),
    ]

    association = sim.associate_detections_to_targets(detections, [target])

    assert len(association["matches"]) == 1
    assert len(association["false_detection_indices"]) == 1
    assert association["missed_target_indices"] == []
