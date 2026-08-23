from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import uav_sensing_sim as sim
import uav_sensing_sim.monte_carlo as monte_carlo


def _fake_result(
    cfg,
    beam,
    target,
    X,
    rng,
    *,
    phases_rad,
    keep_intermediates,
    impairment_rng,
):
    del X, rng, impairment_rng
    assert phases_rad in {(0.0,), ()}
    assert keep_intermediates is False
    return {
        "beam": beam,
        "target": target,
        "detection": None,
        "detections": [],
        "detected": False,
        "peaks": [],
        "cfar_detection_cell_count": 0,
        "cfar_valid_cut_count": 10,
        "beam_gain_voltage": 1.0,
        "signal_engine": cfg.signal_engine,
        "cp_safe_range_m": sim.cp_safe_range_m(cfg),
        "snr_diagnostics": [] if target == () else [
            {
                "beam_voltage_gain": 1.0,
                "snr_re_ref_db": -10.0,
                "snr_re_beam_db": -10.0,
                "snr_rd_db": 5.0,
                "sinr_rd_db": 5.0,
                "gamma_cfar_db": 2.0,
            }
        ],
    }


def test_position_mc_fixes_waveform_and_phase_but_splits_position_and_noise_rng(
    monkeypatch,
):
    cfg = replace(
        sim.default_config(),
        signal_engine="td_ofdm",
        n_prb=1,
        n_sc=12,
        n_ofdm_fft=32,
        n_range_fft=32,
        n_slots_cpi=2,
        n_slow=4,
        n_doppler_fft=8,
        n_cp_short=8,
        n_cp_long=10,
        train_r=1,
        train_d=1,
        guard_r=0,
        guard_d=0,
        range_search_max_m=250.0,
    )
    mc_cfg = sim.PositionMonteCarloConfig(
        n_trials=4,
        master_seed=101,
        waveform_seed=202,
        fixed_target_phase_rad=0.0,
        range_min_m=50.0,
        range_max_m=200.0,
    )
    waveforms: list[np.ndarray] = []

    def capture(*args, **kwargs):
        waveforms.append(args[3].copy())
        return _fake_result(*args, **kwargs)

    monkeypatch.setattr(monte_carlo, "run_one_beam_drop", capture)
    first = sim.run_position_monte_carlo(cfg, mc_cfg)
    second = sim.run_position_monte_carlo(cfg, mc_cfg)

    assert first["trials"] == second["trials"]
    assert all(np.array_equal(waveforms[0], waveform) for waveform in waveforms)
    for row in first["trials"]:
        assert row["position_seed"] != row["noise_seed"]
        assert row["impairment_seed"] not in {
            row["position_seed"],
            row["noise_seed"],
        }
        assert row["signal_engine"] == "td_ofdm"
        assert row["cp_safe_range_m"] == sim.cp_safe_range_m(cfg)
    assert first["summary"]["waveform_seed"] == mc_cfg.waveform_seed
    assert first["summary"]["fixed_target_phase_rad"] == 0.0
    assert first["summary"]["signal_engine"] == "td_ofdm"
    assert first["summary"]["seed_contract"]["hardware_impairments"] == (
        "independent child seed per trial"
    )
    assert first["summary"]["false_alarm_results"]["n_noise_only_trials"] == 4
