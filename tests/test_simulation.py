from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from zte_isac_sim.config import TrackingArrayConfig
from zte_isac_sim.simulation import (
    aggregate_phy_metrics,
    empirical_cdf,
    run_phy_monte_carlo,
    run_sls_calibration,
    run_snapshot,
)


def test_empirical_cdf_is_finite_and_monotonic():
    cdf = empirical_cdf(np.array([3.0, 1.0, 2.0, 2.0]))
    assert cdf["percentile"] == list(range(101))
    assert np.all(np.isfinite(cdf["value"]))
    assert np.all(np.diff(cdf["value"]) >= 0.0)


def test_sls_calibration_uses_only_unambiguous_pathloss_reference(baseline_config):
    reference = Path("reference/r4_2611910_monostatic_cdfs.csv")
    result = run_sls_calibration(
        baseline_config,
        reference_path=reference,
        count=3000,
        seed=77,
    )
    assert result["reference"]["hard_check_sheet"] == "UMa, Step.1"
    assert abs(result["checks"]["pathloss_median_error_db"]) < 5.0
    assert abs(result["checks"]["ideal_coupling_median_error_db"]) < 10.0
    assert result["checks"]["ideal_steering_improvement_median_db"] >= 20.0
    assert result["checks"]["all_cdfs_finite_and_monotonic"]
    assert result["passed"]
    assert "UMa, Step.2" in result["reference"]["reference_only_sheets"]
    assert result["reference"]["proposal_figure_sheet"] == "Uma,Step 5"


def test_sls_calibration_is_seeded(baseline_config):
    reference = Path("reference/r4_2611910_monostatic_cdfs.csv")
    first = run_sls_calibration(baseline_config, reference, count=128, seed=9)
    second = run_sls_calibration(baseline_config, reference, count=128, seed=9)
    assert first == second


def _beam_center_config(tracking_config):
    return replace(
        tracking_config,
        tracking_beam=replace(
            tracking_config.tracking_beam,
            target_direction_mode="beam_center",
        ),
    )


def _small_tracking_config(tracking_config):
    return replace(
        _beam_center_config(tracking_config),
        waveform=replace(
            tracking_config.waveform,
            n_rbs=2,
            fft_size=32,
            cp_samples=16,
            sensing_symbols=32,
        ),
        cfar=replace(
            tracking_config.cfar,
            pfa_cell=0.001,
            training_range=2,
            training_doppler=2,
            guard_range=1,
            guard_doppler=1,
        ),
        target=replace(tracking_config.target, range_m=850.0),
    )


def test_tracking_snapshot_uses_coherent_single_look_detection(tracking_config):
    config = _beam_center_config(tracking_config)
    result = run_snapshot(
        config,
        snr_db_per_port_at_beam_center=15.0,
        extra_noise_degradation_db=0.0,
        seed=9,
    )
    assert result["detected"]
    assert result["cfar"]["pfa_cell"] == config.cfar.pfa_cell
    assert result["cfar"]["looks"] == 1
    assert result["tracking_beam"]["tx_relative_gain"] == pytest.approx(1.0)
    assert result["tracking_beam"]["rx_relative_gain"] == pytest.approx(1.0)
    assert result["tracking_beam"]["coherent_center_gain_db"] == pytest.approx(
        10.0 * np.log10(16)
    )
    assert result["effective_snr_db"] == pytest.approx(
        15.0 + 10.0 * np.log10(16)
    )
    assert result["processing"]["matching_range_gate_bins"] == 2
    assert result["processing"]["matching_doppler_gate_bins"] == 2
    assert result["detection_peak"]["radial_velocity_mps"] > 0.0
    assert result["detection_peak"]["radial_velocity_mps"] == pytest.approx(
        result["truth"]["radial_velocity_mps"],
        abs=result["processing"]["velocity_bin_mps"] / 2.0,
    )
    assert "errors" not in result
    assert "vertical_spatial_aliasing_diagnostic_only" in result["warnings"]


def test_phy_metrics_keep_map_probabilities_and_cluster_fraction_separate(
    tracking_config,
):
    target_results = []
    for index in range(20):
        detected = index < 19
        target_results.append(
            {
                "detected": detected,
                "tracking_beam": {
                    "gain_region": "beam_center",
                    "tx_relative_gain_db": 0.0,
                },
                "cfar": {
                    "detected_clusters": (2 if index == 0 else 1) if detected else 0,
                    "unmatched_clusters": 1 if index == 0 else 0,
                },
            }
        )
    target_free_clusters = [1] + [0] * 19
    evaluated_config = replace(
        tracking_config,
        monte_carlo=replace(
            tracking_config.monte_carlo,
            evaluation_trials=20,
        ),
    )
    metrics = aggregate_phy_metrics(
        target_results, target_free_clusters, evaluated_config
    )
    assert metrics["pd"] == pytest.approx(0.95)
    assert metrics["pmiss"] == pytest.approx(0.05)
    assert metrics["pf1_map"] == pytest.approx(0.05)
    assert metrics["pf2_map"] == pytest.approx(0.05)
    assert metrics["false_clusters_per_empty_map"] == pytest.approx(0.05)
    assert metrics["false_clusters_per_target_map"] == pytest.approx(0.05)
    assert metrics["detected_cluster_fraction_false"] == pytest.approx(0.05)
    assert metrics["kpi_status"] == "evaluated"
    assert not any(
        "horizontal" in name or "vertical" in name or "velocity" in name
        for name in metrics["checks"]
    )


def test_smoke_trial_count_does_not_issue_kpi_conclusion(tracking_config):
    target_results = [
        {
            "detected": True,
            "tracking_beam": {
                "gain_region": "beam_center",
                "tx_relative_gain_db": 0.0,
            },
            "cfar": {"detected_clusters": 1, "unmatched_clusters": 0},
        }
        for _ in range(tracking_config.monte_carlo.smoke_trials)
    ]
    metrics = aggregate_phy_metrics(
        target_results,
        [0] * len(target_results),
        tracking_config,
    )
    assert metrics["kpi_status"] == "insufficient_trials"
    assert metrics["kpi_pass"] is None


def test_snr_and_degradation_equivalent_points_are_identical(tracking_config):
    config = _beam_center_config(tracking_config)
    degraded = run_snapshot(
        config,
        snr_db_per_port_at_beam_center=10.0,
        extra_noise_degradation_db=6.0,
        seed=41,
    )
    reduced_snr = run_snapshot(
        config,
        snr_db_per_port_at_beam_center=4.0,
        extra_noise_degradation_db=0.0,
        seed=41,
    )
    assert degraded["effective_snr_db"] == pytest.approx(
        reduced_snr["effective_snr_db"]
    )
    assert degraded["detected"] == reduced_snr["detected"]
    assert degraded["cfar"] == reduced_snr["cfar"]


def test_small_monte_carlo_runs_target_and_empty_maps_through_full_chain(
    tracking_config,
):
    small = _small_tracking_config(tracking_config)
    result = run_phy_monte_carlo(
        small,
        snr_db_per_port_at_beam_center=10.0,
        trials=3,
        seed=23,
    )
    metrics = result["metrics"]
    assert metrics["trials"] == 3
    assert 0.0 <= metrics["pd"] <= 1.0
    assert 0.0 <= metrics["pf1_map"] <= 1.0
    assert 0.0 <= metrics["pf2_map"] <= 1.0
    assert metrics["kpi_status"] == "insufficient_trials"


def test_detection_probability_trends_follow_snr_noise_and_beam_gain(
    tracking_config,
):
    small = _small_tracking_config(tracking_config)
    snr_points = (-40.0, -30.0, -20.0)
    pd_by_snr = [
        run_phy_monte_carlo(
            small,
            snr_db_per_port_at_beam_center=snr_db,
            trials=30,
            seed=77,
        )["metrics"]["pd"]
        for snr_db in snr_points
    ]
    assert pd_by_snr == sorted(pd_by_snr)

    degraded = run_phy_monte_carlo(
        small,
        snr_db_per_port_at_beam_center=-20.0,
        extra_noise_degradation_db=10.0,
        trials=30,
        seed=77,
    )["metrics"]["pd"]
    assert degraded == pytest.approx(pd_by_snr[1])
    assert degraded <= pd_by_snr[2]

    edge = replace(
        small,
        tracking_beam=replace(
            small.tracking_beam,
            target_direction_mode="fixed_offset",
            fixed_offset_azimuth_deg=6.0,
            fixed_offset_elevation_deg=0.0,
        ),
    )
    edge_pd = run_phy_monte_carlo(
        edge,
        snr_db_per_port_at_beam_center=-30.0,
        trials=30,
        seed=77,
    )["metrics"]["pd"]
    assert pd_by_snr[1] >= edge_pd

    single_port = replace(
        small,
        array=TrackingArrayConfig(
            rows=1,
            cols=1,
            spacing_horizontal_lambda=0.5,
            spacing_vertical_lambda=0.5,
            rx_ports=1,
        ),
    )
    single_port_pd = run_phy_monte_carlo(
        single_port,
        snr_db_per_port_at_beam_center=-30.0,
        trials=30,
        seed=77,
    )["metrics"]["pd"]
    assert pd_by_snr[1] >= single_port_pd
