from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import single_target_fd as sim


def test_default_shapes_and_axes():
    cfg = sim.default_config()
    sim.validate_config(cfg)
    axes = sim.derived_axes(cfg)
    rng = np.random.default_rng(cfg.seed)
    X = sim.make_qpsk_reference(rng, cfg)

    assert cfg.n_sc == 3276
    assert cfg.n_range_fft == 4096
    assert cfg.n_slow == cfg.n_doppler_fft == 256
    assert X.shape == (3276, 256)
    assert X.dtype == np.complex64
    assert np.all(np.abs(X) == 1.0)
    assert np.all(np.diff(axes["range_m"]) > 0)
    assert axes["velocity_mps"][cfg.n_doppler_fft // 2] == pytest.approx(0.0)
    assert len(sim.build_beams(cfg)) == 8


def test_derived_baseline_numbers_and_cfar_count():
    cfg = sim.default_config()
    axes = sim.derived_axes(cfg)
    bandwidth_hz = cfg.n_sc * cfg.scs_hz

    assert bandwidth_hz == pytest.approx(98.28e6)
    assert cfg.c_mps / (2.0 * bandwidth_hz) == pytest.approx(1.5252, abs=1e-3)
    assert axes["range_m"][1] == pytest.approx(1.21986, abs=1e-3)
    assert axes["doppler_hz"][1] - axes["doppler_hz"][0] == pytest.approx(15.625)
    assert axes["velocity_mps"][1] - axes["velocity_mps"][0] == pytest.approx(0.58553, abs=1e-3)
    assert sim.cfar_training_cell_count(cfg) == 300


def test_slow_times_and_rectangular_beam_isolation():
    cfg = sim.default_config()
    beams = sim.build_beams(cfg)
    target = sim.make_target(azimuth_deg=-15.0, elevation_deg=34.0)
    illuminated = [beam.beam_id for beam in beams if sim.beam_contains(beam, target)]

    assert illuminated == ["H0V1"]
    for beam in beams:
        times = sim.slow_times_for_beam(beam, cfg)
        assert times.shape == (256,)
        assert np.allclose(np.diff(times), cfg.pri_s, rtol=0.0, atol=1e-15)
        assert times[0] >= beam.cpi_start_s


@pytest.mark.parametrize("truth_range_m", [60.0, 120.0, 180.0])
def test_noiseless_range_peak_is_positive_and_monotonic(truth_range_m):
    cfg = sim.default_config()
    axes = sim.derived_axes(cfg)
    tau_s = 2.0 * truth_range_m / cfg.c_mps
    H = np.exp(-1j * 2.0 * np.pi * axes["f_sc_hz"] * tau_s).astype(np.complex64)
    HR = sim.range_process(H[None, :, None], cfg)
    peak = int(np.argmax(np.abs(HR[0, :, 0]) ** 2))
    estimate_m = axes["range_m"][peak]

    assert peak < cfg.n_range_fft // 2
    assert estimate_m == pytest.approx(truth_range_m, abs=1.3)


@pytest.mark.parametrize("velocity_mps", [15.0, -15.0])
def test_noiseless_doppler_sign(velocity_mps):
    cfg = sim.default_config()
    axes = sim.derived_axes(cfg)
    fd_hz = 2.0 * velocity_mps / float(axes["wavelength_m"])
    HR = np.exp(1j * 2.0 * np.pi * fd_hz * axes["slow_time_s"]).astype(np.complex64)
    RD = sim.doppler_process(HR[None, None, :], cfg)
    peak = int(np.argmax(np.abs(RD[0, 0, :]) ** 2))
    estimate_mps = axes["velocity_mps"][peak]

    assert np.sign(estimate_mps) == np.sign(velocity_mps)
    assert estimate_mps == pytest.approx(velocity_mps, abs=0.6)


def test_channel_estimation_removes_two_qpsk_references():
    cfg = replace(sim.default_config(), n_sc=24, n_prb=2, n_range_fft=64, n_slow=8, n_slots_cpi=4, n_doppler_fft=8)
    rng = np.random.default_rng(7)
    channel = np.exp(1j * np.linspace(0.0, 1.0, cfg.n_sc * cfg.n_slow)).reshape(cfg.n_sc, cfg.n_slow).astype(np.complex64)
    estimates = []
    for _ in range(2):
        X = sim.make_qpsk_reference(rng, cfg)
        Y = channel[None, :, :] * X[None, :, :]
        estimates.append(sim.estimate_channel(Y, X))
    assert np.allclose(estimates[0][0], channel)
    assert np.allclose(estimates[1][0], channel)


def test_cfar_detects_isolated_cell_and_rejects_zero_map():
    cfg = sim.default_config()
    power = np.ones((64, 64), dtype=np.float32)
    mask, threshold = sim.ca_cfar_2d(power, cfg)
    assert not np.any(mask)
    assert np.all(np.isfinite(threshold[10:-10, 7:-7]))

    power[32, 32] = 100.0
    mask, _ = sim.ca_cfar_2d(power, cfg)
    peaks = sim.extract_local_peaks(mask, power)
    assert sim.select_strongest_peak(peaks, power) == (32, 32)


def test_spatial_fft_angle_sign_monotonicity_and_accuracy():
    cfg = sim.default_config()
    truths = np.asarray([-20.0, -10.0, 0.0, 10.0, 20.0])
    estimates = []
    for truth in truths:
        snapshot = sim.rx_ula_steering(truth, 34.0, cfg)
        estimate, spectrum, angle_axis = sim.estimate_azimuth_fft(snapshot, 34.0, cfg)
        estimates.append(estimate)
        assert spectrum.shape == angle_axis.shape == (64,)
        assert estimate == pytest.approx(truth, abs=6.0)
    assert np.all(np.diff(estimates) > 0)
    assert estimates[2] == pytest.approx(0.0, abs=1e-12)


def test_default_demo_is_detected_reproducible_and_has_expected_shapes():
    first = sim.run_single_target_demo(keep_intermediates=True)
    second = sim.run_single_target_demo(keep_intermediates=False)
    expected_shapes = {
        "X": (3276, 256),
        "Y": (8, 3276, 256),
        "H": (8, 3276, 256),
        "RD": (8, 4096, 256),
        "P_RD": (4096, 256),
    }

    assert first["detected"] is True
    assert first["target_signal_present"] is True
    assert first["intermediate_shapes"] == expected_shapes
    for name in ("Y", "H", "RD", "P_RD"):
        assert np.all(np.isfinite(first[name]))
    assert first["detection"] == second["detection"]
    assert first["detection"].range_m == pytest.approx(120.0, abs=1.3)
    assert first["detection"].radial_velocity_mps == pytest.approx(15.0, abs=0.6)
    assert first["detection"].azimuth_deg == pytest.approx(-8.0, abs=6.0)
    assert first["detection"].elevation_deg == pytest.approx(34.0, abs=0.5)


def test_propagation_updates_cpi_b_range_without_changing_angles():
    target = sim.make_target()
    propagated = sim.propagate_target(target, 0.512)
    assert propagated.range_m == pytest.approx(112.32)
    assert propagated.azimuth_deg == target.azimuth_deg
    assert propagated.elevation_deg == target.elevation_deg
