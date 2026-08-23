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
import uav_sensing_sim.monte_carlo as monte_carlo


def test_position_mc_config_rejects_invalid_experiment_controls():
    with pytest.raises(ValueError, match="n_trials"):
        sim.validate_position_monte_carlo_config(
            sim.PositionMonteCarloConfig(n_trials=0)
        )
    with pytest.raises(ValueError, match="range_min_m"):
        sim.validate_position_monte_carlo_config(
            sim.PositionMonteCarloConfig(range_min_m=250.0, range_max_m=50.0)
        )
    with pytest.raises(ValueError, match="beam_selection_mode"):
        sim.validate_position_monte_carlo_config(
            sim.PositionMonteCarloConfig(beam_selection_mode="round_robin")
        )


def test_sampled_targets_stay_inside_selected_beam_with_fixed_velocity_and_rcs():
    cfg = sim.default_config()
    mc_cfg = sim.PositionMonteCarloConfig(
        n_trials=1000,
        master_seed=12345,
        range_min_m=50.0,
        range_max_m=250.0,
        fixed_velocity_mps=17.5,
        fixed_rcs_dbsm=-9.25,
    )
    rng = np.random.default_rng(mc_cfg.master_seed)
    seen_beams: set[str] = set()

    for _ in range(mc_cfg.n_trials):
        beam = sim.sample_random_beam(cfg, rng)
        target = sim.sample_target_position_in_beam(beam, mc_cfg, rng)
        seen_beams.add(beam.beam_id)

        assert sim.beam_contains(beam, target)
        assert mc_cfg.range_min_m <= target.range_m <= mc_cfg.range_max_m
        assert target.radial_velocity_mps == mc_cfg.fixed_velocity_mps
        assert target.rcs_dbsm == mc_cfg.fixed_rcs_dbsm

    assert seen_beams == {beam.beam_id for beam in sim.build_beams(cfg)}


def _fake_one_beam_drop(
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
    del cfg, X, rng, impairment_rng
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
        "signal_engine": "td_ofdm",
        "cp_safe_range_m": 351.0,
        "snr_diagnostics": [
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


def test_monte_carlo_seed_reproduces_trials_and_each_trial_runs_one_beam(monkeypatch):
    cfg = replace(
        sim.default_config(),
        n_prb=1,
        n_sc=12,
        n_range_fft=32,
        n_slots_cpi=2,
        n_slow=4,
        n_doppler_fft=4,
        train_r=1,
        train_d=1,
        guard_r=0,
        guard_d=0,
    )
    mc_cfg = sim.PositionMonteCarloConfig(n_trials=20, master_seed=12345)
    calls: list[str] = []

    def counted_drop(*args, **kwargs):
        calls.append(args[1].beam_id)
        return _fake_one_beam_drop(*args, **kwargs)

    monkeypatch.setattr(monte_carlo, "run_one_beam_drop", counted_drop)
    first = sim.run_position_monte_carlo(cfg, mc_cfg)
    second = sim.run_position_monte_carlo(cfg, mc_cfg)

    assert first["trials"] == second["trials"]
    first_summary = {key: value for key, value in first["summary"].items() if key != "performance"}
    second_summary = {key: value for key, value in second["summary"].items() if key != "performance"}
    assert first_summary == second_summary
    assert len(first["trials"]) == mc_cfg.n_trials
    assert len(calls) == 4 * mc_cfg.n_trials
    assert all(row["correct_gate"] is False for row in first["trials"])

    replay_row = first["trials"][7]
    replay_rng = np.random.default_rng(replay_row["trial_seed"])
    replay_beam = sim.sample_random_beam(cfg, replay_rng)
    replay_target = sim.sample_target_position_in_beam(replay_beam, mc_cfg, replay_rng)
    assert replay_beam.beam_id == replay_row["beam_id"]
    assert replay_target.range_m == replay_row["truth_range_m"]
    assert replay_target.azimuth_deg == replay_row["truth_azimuth_deg"]
    assert replay_target.elevation_deg == replay_row["truth_elevation_deg"]

    changed = sim.run_position_monte_carlo(
        cfg, replace(mc_cfg, master_seed=54321)
    )
    first_positions = [
        (row["beam_id"], row["truth_range_m"], row["truth_azimuth_deg"], row["truth_elevation_deg"])
        for row in first["trials"]
    ]
    changed_positions = [
        (row["beam_id"], row["truth_range_m"], row["truth_azimuth_deg"], row["truth_elevation_deg"])
        for row in changed["trials"]
    ]
    assert first_positions != changed_positions


def test_summary_uses_correct_gate_for_pd_and_builds_requested_tables():
    cfg = sim.default_config()
    mc_cfg = sim.PositionMonteCarloConfig(
        n_trials=2, range_min_m=50.0, range_max_m=100.0
    )
    rows = [
        {
            "beam_id": "H0V0",
            "truth_range_m": 60.0,
            "normalized_beam_offset": 0.1,
            "detected": True,
            "correct_gate": True,
        },
        {
            "beam_id": "H0V1",
            "truth_range_m": 90.0,
            "normalized_beam_offset": 0.9,
            "detected": True,
            "correct_gate": False,
        },
    ]

    result = sim.summarize_position_monte_carlo(cfg, mc_cfg, rows)

    summary_results = result["summary"]["results"]
    assert summary_results["overall_pd"] == 0.5
    assert summary_results["detected_trials"] == 1
    assert summary_results["missed_trials"] == 1
    assert summary_results["trials_with_any_cfar_peak"] == 2
    assert summary_results["rmse_correct_detections"] == {
        "range_m": None,
        "velocity_mps": None,
        "azimuth_deg": None,
        "elevation_deg": None,
    }
    assert len(result["pd_by_beam"]) == 8
    assert sum(row["n_trials"] for row in result["pd_by_beam"]) == 2
    assert sum(row["n_trials"] for row in result["pd_vs_range"]) == 2
    assert sum(row["n_trials"] for row in result["pd_vs_beam_offset"]) == 2


def test_execute_position_monte_carlo_writes_all_artifacts(tmp_path, monkeypatch):
    expected = {
        "trials": [{"trial_id": 0, "correct_gate": True}],
        "summary": {
            "experiment": "random_position_single_beam_monte_carlo",
            "results": {"overall_pd": 1.0},
        },
        "pd_by_beam": [{"beam_id": "H0V0", "n_trials": 1, "pd": 1.0}],
        "pd_vs_range": [
            {"range_min_m": 50.0, "range_max_m": 75.0, "n_trials": 1, "pd": 1.0}
        ],
        "pd_vs_beam_offset": [
            {"offset_min": 0.0, "offset_max": 0.2, "n_trials": 1, "pd": 1.0}
        ],
    }
    monkeypatch.setattr(
        "uav_sensing_sim.cli.run_position_monte_carlo",
        lambda cfg, mc_cfg: expected,
    )

    artifacts = sim.execute_position_monte_carlo(
        tmp_path, sim.PositionMonteCarloConfig(n_trials=1)
    )

    assert artifacts["result"] == expected
    assert {path.name for path in artifacts["artifacts"]} == {
        "position_mc_trials.csv",
        "position_mc_summary.json",
        "pd_by_beam.csv",
        "pd_vs_range.csv",
        "pd_vs_beam_offset.csv",
    }
    assert all(path.is_file() for path in artifacts["artifacts"])


def test_cli_exposes_position_monte_carlo_controls():
    args = sim.build_parser().parse_args(
        [
            "mc-position",
            "--trials",
            "12",
            "--engine",
            "fd-reference",
            "--td-symbol-chunk",
            "4",
            "--mc-seed",
            "77",
            "--range-min",
            "40",
            "--range-max",
            "160",
            "--fixed-velocity",
            "9",
            "--fixed-rcs-dbsm",
            "-7.5",
        ]
    )

    assert args.command == "mc-position"
    assert args.trials == 12
    assert args.engine == "fd-reference"
    assert args.td_symbol_chunk == 4
    assert args.mc_seed == 77
    assert args.range_min == 40.0
    assert args.range_max == 160.0
    assert args.fixed_velocity == 9.0
    assert args.fixed_rcs_dbsm == -7.5
