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


def test_default_physical_link_budget_and_range_scaling():
    cfg = sim.default_config()

    assert cfg.amplitude_mode == "radar_equation"
    assert cfg.tx_power_dbm == pytest.approx(37.0)
    assert cfg.noise_figure_db == pytest.approx(5.0)
    assert sim.thermal_noise_power_per_re_w(cfg) > 0.0
    near = sim.reference_received_power_w(cfg, sim.make_target(range_m=100.0))
    far = sim.reference_received_power_w(cfg, sim.make_target(range_m=200.0))

    assert near > far > 0.0
    assert near / far == pytest.approx(16.0)


def test_physical_snr_is_derived_from_range_and_rcs():
    cfg = sim.default_config()
    baseline = sim.reference_re_snr_db(cfg, sim.make_target(range_m=120.0))
    twice_range = sim.reference_re_snr_db(cfg, sim.make_target(range_m=240.0))
    plus_ten_dbsm = sim.reference_re_snr_db(
        cfg, sim.make_target(range_m=120.0, rcs_dbsm=-2.81)
    )

    assert baseline - twice_range == pytest.approx(12.0411998)
    assert plus_ten_dbsm - baseline == pytest.approx(10.0)


def test_controlled_snr_mode_remains_available_for_sensitivity_sweeps():
    cfg = replace(sim.default_config(), amplitude_mode="snr_controlled", noise_var=2.5)

    assert sim.target_voltage_magnitude(cfg, -10.0) ** 2 == pytest.approx(0.25)
    sim.validate_config(cfg)


@pytest.mark.parametrize(
    "azimuth_deg,elevation_deg,beam_id",
    [
        (-8.0, 34.0, "H0V1"),
        (-8.0, 56.0, "H0V2"),
        (-8.0, 78.0, "H0V3"),
    ],
)
def test_bartlett_estimates_elevation_with_vertical_spacing_above_half_lambda(
    azimuth_deg, elevation_deg, beam_id
):
    cfg = sim.default_config()
    beam = next(item for item in sim.build_beams(cfg) if item.beam_id == beam_id)
    snapshot = sim.rx_upa_steering(azimuth_deg, elevation_deg, cfg)

    azimuth_hat, elevation_hat, spectrum, azimuth_axis, elevation_axis = (
        sim.estimate_angles_bartlett(snapshot, beam, cfg)
    )

    assert snapshot.shape == (cfg.n_rx_h * cfg.n_rx_v,)
    assert spectrum.shape == (elevation_axis.size, azimuth_axis.size)
    assert azimuth_hat == pytest.approx(azimuth_deg, abs=cfg.angle_grid_step_deg)
    assert elevation_hat == pytest.approx(elevation_deg, abs=cfg.angle_grid_step_deg)


def test_physical_demo_exports_interpretable_snr_levels_and_measured_elevation():
    result = sim.run_single_target_demo(keep_intermediates=False)
    row = result["snr_diagnostics"][0]
    detection = result["detection"]

    assert detection is not None
    assert detection.elevation_deg == pytest.approx(result["target"].elevation_deg, abs=0.5)
    assert set(
        (
            "snr_re_ref_db",
            "snr_re_beam_db",
            "snr_rd_db",
            "sinr_rd_db",
            "gamma_cfar_db",
        )
    ) <= set(row)
    assert row["amplitude_mode"] == "radar_equation"
    assert row["snr_re_ref_db"] == pytest.approx(row["snr_re_beam_db"])
    assert row["snr_rd_db"] >= row["sinr_rd_db"] - 1e-10
    assert np.isfinite(row["gamma_cfar_db"])


def test_multitarget_rd_sinr_includes_other_target_leakage():
    result = sim.run_multi_target_demo(keep_intermediates=False)

    assert len(result["snr_diagnostics"]) == 2
    for row in result["snr_diagnostics"]:
        assert row["snr_rd_db"] >= row["sinr_rd_db"] - 1e-10
        assert row["other_target_leakage_power"] >= 0.0
