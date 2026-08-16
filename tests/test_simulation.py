from pathlib import Path

import numpy as np
import pytest

from zte_isac_sim.simulation import (
    aggregate_phy_metrics,
    empirical_cdf,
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


def test_full_baseline_snapshot_recovers_target_and_uses_map_pfa(baseline_config):
    result = run_snapshot(
        baseline_config,
        snr_db=15.0,
        aci_degradation_db=0.0,
        range_m=150.0,
        radial_velocity_mps=20.0,
        azimuth_deg=10.0,
        elevation_deg=5.0,
        seed=9,
    )
    assert result["detected"]
    assert result["errors"]["range_m"] < 1.0
    assert result["errors"]["radial_velocity_mps"] < 1.0
    assert result["errors"]["azimuth_deg"] < 1.0
    assert result["errors"]["elevation_deg"] < 1.0
    assert result["cfar"]["cell_pfa"] < 1e-7
    assert result["cfar"]["looks"] == baseline_config.antenna.rx_ports
    assert "vertical_spatial_aliasing" in result["warnings"]


def test_phy_metrics_keep_pf1_and_pf2_definitions_separate():
    target_results = []
    for index in range(20):
        detected = index < 19
        target_results.append(
            {
                "detected": detected,
                "errors": {
                    "horizontal_m": 1.0,
                    "vertical_m": 2.0,
                    "range_m": 0.5,
                    "radial_velocity_mps": 1.0,
                }
                if detected
                else None,
                "cfar": {
                    "detected_clusters": (2 if index == 0 else 1) if detected else 0,
                    "unmatched_clusters": 1 if index == 0 else 0,
                },
            }
        )
    target_free_clusters = [1] + [0] * 19
    metrics = aggregate_phy_metrics(target_results, target_free_clusters)
    assert metrics["pd"] == pytest.approx(0.95)
    assert metrics["pmiss"] == pytest.approx(0.05)
    assert metrics["pf1"] == pytest.approx(0.05)
    assert metrics["pf2"] == pytest.approx(1.0 / 20.0)
    assert metrics["trial_resolution"] == pytest.approx(0.05)
    assert metrics["kpi_status"] == "evaluated"
