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


def test_general_ls_channel_estimator_supports_nonunit_references():
    X = np.asarray([[2.0 + 0.0j, 0.5j], [1.0 - 1.0j, -3.0j]], dtype=np.complex64)
    channel = np.asarray([[1.0 + 2.0j, -0.5j], [0.25 + 0.5j, 2.0]], dtype=np.complex64)
    Y = channel[None, :, :] * X[None, :, :]

    estimated = sim.estimate_channel(Y, X)

    assert np.allclose(estimated[0], channel)


def test_cfar_roi_masks_peaks_and_valid_cut_count_consistently():
    cfg = replace(
        sim.default_config(),
        n_prb=2,
        n_sc=24,
        n_range_fft=64,
        n_slots_cpi=4,
        n_slow=8,
        n_doppler_fft=16,
        train_r=2,
        train_d=1,
        guard_r=1,
        guard_d=0,
    )
    power = np.ones((64, 16), dtype=np.float32)
    power[10, 8] = 100.0
    power[30, 8] = 100.0
    roi = np.zeros(64, dtype=bool)
    roi[20:40] = True
    mask, threshold = sim.ca_cfar_2d(power, cfg, search_mask=roi)

    assert not mask[10, 8]
    assert mask[30, 8]
    assert np.all(np.isinf(threshold[~roi, :]))
    assert sim.cfar_valid_cut_count(power.shape, cfg, search_mask=roi) == 20 * 14


def test_detection_event_accepts_any_peak_inside_truth_gate():
    target = sim.make_target(range_m=120.0, radial_velocity_mps=15.0)
    false_strongest = sim.Detection("H0V1", 200, 100, 240.0, -5.0, 0.0, 34.0, 100.0)
    correct_weaker = sim.Detection("H0V1", 98, 154, 119.6, 15.2, -8.0, 34.0, 10.0)
    result = {
        "target": target,
        "detection": false_strongest,
        "detections": [false_strongest, correct_weaker],
    }

    evaluation = sim.evaluate_detection(result)

    assert evaluation == {"detected": True, "correct_gate": True}


def test_explicit_noise_only_scene_has_no_target_aliases_and_uses_roi():
    cfg = replace(sim.default_config(), signal_engine="fd_reference")
    beam = next(beam for beam in sim.build_beams(cfg) if beam.beam_id == "H0V1")
    X = sim.make_qpsk_reference(np.random.default_rng(20), cfg)
    result = sim.run_one_beam_drop(
        cfg,
        beam,
        (),
        X,
        np.random.default_rng(21),
        keep_intermediates=False,
    )

    assert result["target"] is None
    assert result["targets"] == ()
    assert result["target_signal_present"] is False
    assert result["snr_diagnostics"] == []
    assert result["cfar_valid_cut_count"] < cfg.n_range_fft * cfg.n_doppler_fft


def test_fd_baseline_is_frozen_after_integer_bin_and_roi_changes():
    cfg = replace(sim.default_config(), signal_engine="fd_reference")
    result = sim.run_single_target_demo(cfg, keep_intermediates=False)
    detection = result["detection"]

    assert detection is not None
    assert (detection.range_bin, detection.doppler_bin) == (98, 154)
    assert detection.range_m == pytest.approx(119.5461461751302)
    assert detection.radial_velocity_mps == pytest.approx(15.223835757812498)
    assert detection.azimuth_deg == pytest.approx(-8.0, abs=0.25)
    assert detection.elevation_deg == pytest.approx(34.0, abs=0.25)
    assert result["signal_engine"] == "fd_reference"


def test_default_td_demo_matches_fd_main_bins_and_angle_branch():
    td = sim.run_single_target_demo(
        replace(sim.default_config(), signal_engine="td_ofdm"),
        keep_intermediates=False,
    )
    fd = sim.run_single_target_demo(
        replace(sim.default_config(), signal_engine="fd_reference"),
        keep_intermediates=False,
    )

    assert td["signal_engine"] == "td_ofdm"
    assert td["detection"] is not None
    assert fd["detection"] is not None
    assert td["detection"].range_bin == fd["detection"].range_bin
    assert td["detection"].doppler_bin == fd["detection"].doppler_bin
    assert td["detection"].azimuth_deg == pytest.approx(
        fd["detection"].azimuth_deg, abs=0.5
    )
    assert td["detection"].elevation_deg == pytest.approx(
        fd["detection"].elevation_deg, abs=0.5
    )
    assert td["snr_diagnostics"][0]["signal_engine"] == "td_ofdm"


def test_noise_only_pfa_reports_map_cut_and_wilson_interval():
    cfg = replace(
        sim.default_config(),
        signal_engine="fd_reference",
        n_prb=2,
        n_sc=24,
        n_ofdm_fft=64,
        n_range_fft=64,
        n_slots_cpi=4,
        n_slow=8,
        n_doppler_fft=16,
        n_cp_short=12,
        n_cp_long=16,
        train_r=2,
        train_d=1,
        guard_r=1,
        guard_d=0,
        pfa_per_cut=1e-2,
        range_search_max_m=500.0,
    )
    stats = sim.estimate_noise_only_pfa(cfg, n_trials=20, seed=22)

    assert 0.0 <= stats["empirical_pfa_map"] <= 1.0
    assert 0.0 <= stats["empirical_pfa_per_cut"] <= 1.0
    assert stats["map_pfa_confidence_interval"][0] <= stats["empirical_pfa_map"]
    assert stats["map_pfa_confidence_interval"][1] >= stats["empirical_pfa_map"]
    assert stats["valid_cuts_per_map"] > 0


def test_cfar_calibration_returns_replayable_uniform_scale():
    cfg = replace(
        sim.default_config(),
        signal_engine="fd_reference",
        n_prb=2,
        n_sc=24,
        n_ofdm_fft=64,
        n_range_fft=64,
        n_slots_cpi=4,
        n_slow=8,
        n_doppler_fft=16,
        n_cp_short=12,
        n_cp_long=16,
        train_r=2,
        train_d=1,
        guard_r=1,
        guard_d=0,
        pfa_per_cut=1e-2,
        pfa_map_target=0.2,
        range_search_max_m=500.0,
    )
    first = sim.calibrate_cfar_scale(cfg, n_trials=20, seed=23)
    second = sim.calibrate_cfar_scale(cfg, n_trials=20, seed=23)

    assert first == second
    assert first["recommended_cfar_scale_override"] > 0.0
    assert first["empirical_pfa_map"] <= cfg.pfa_map_target
