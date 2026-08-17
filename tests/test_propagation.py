import numpy as np
import pytest

from zte_isac_sim.propagation import (
    antenna_gain_components,
    array_relative_gain,
    array_steering_vector,
    coupling_loss_db,
    drop_uma_target_scenarios,
    sample_tracked_target_direction,
    simulate_sls,
    target_channel_loss_db,
    tracking_beam_weights,
    uma_av_los_probability,
    uma_av_pathloss_db,
)


def test_los_probability_is_one_above_100_m():
    assert uma_av_los_probability(np.array([500.0]), np.array([101.0]))[0] == 1.0


def test_los_pathloss_matches_36777_closed_form():
    d3d = np.array([500.0])
    got = uma_av_pathloss_db(d3d, np.array([100.0]), 6.4, np.array([True]))[0]
    expected = 28.0 + 22.0 * np.log10(500.0) + 20.0 * np.log10(6.4)
    assert abs(got - expected) < 1e-12


def test_nlos_is_not_applied_above_its_100_m_applicability_limit():
    d3d = np.array([500.0])
    got = uma_av_pathloss_db(d3d, np.array([101.0]), 6.4, np.array([False]))[0]
    expected = 28.0 + 22.0 * np.log10(500.0) + 20.0 * np.log10(6.4)
    assert abs(got - expected) < 1e-12


def test_coupling_loss_is_sum_of_two_legs_and_radar_terms():
    got = coupling_loss_db(100.0, 105.0, 6.4e9, -12.81, 8.0, 9.0)
    wavelength_term = 10.0 * np.log10(
        299792458.0 ** 2 / (4.0 * np.pi * (6.4e9) ** 2)
    )
    expected = 100.0 + 105.0 + wavelength_term + 12.81 - 8.0 - 9.0
    assert abs(float(got) - expected) < 1e-12


def test_target_channel_loss_keeps_antenna_gain_out_of_propagation_term():
    got = target_channel_loss_db(100.0, 105.0, 6.4e9, -12.81, 1.0, -2.0)
    wavelength_term = 10.0 * np.log10(
        299792458.0 ** 2 / (4.0 * np.pi * (6.4e9) ** 2)
    )
    expected = 100.0 + 105.0 + wavelength_term + 12.81 + 1.0 - 2.0
    assert abs(float(got) - expected) < 1e-12


def test_scenario_drop_enforces_ran1_counts_and_3d_separation(baseline_config):
    scenarios = drop_uma_target_scenarios(
        baseline_config,
        n_drops=4,
        rng=np.random.RandomState(123),
    )
    assert scenarios["x_m"].shape == (4, 15)
    expected_sector_counts = np.full((4, 3), 5)
    got_sector_counts = np.stack(
        [
            np.sum(scenarios["sector_index"] == sector, axis=1)
            for sector in range(3)
        ],
        axis=1,
    )
    assert np.array_equal(got_sector_counts, expected_sector_counts)

    xyz = np.stack(
        [scenarios["x_m"], scenarios["y_m"], scenarios["z_m"]], axis=-1
    )
    pairwise = np.linalg.norm(xyz[:, :, None, :] - xyz[:, None, :, :], axis=-1)
    diagonal = np.eye(pairwise.shape[1], dtype=bool)[None, :, :]
    assert np.all(pairwise[~np.broadcast_to(diagonal, pairwise.shape)] >= 10.0)

    bs_distance = np.sqrt(
        scenarios["x_m"] ** 2
        + scenarios["y_m"] ** 2
        + (scenarios["z_m"] - baseline_config.scenario.bs_height_m) ** 2
    )
    assert np.all(bs_distance >= 10.0)


def test_ideal_steering_has_peak_array_gain(baseline_config):
    ideal = antenna_gain_components(
        np.array([70.0]),
        np.array([25.0]),
        np.array([30.0]),
        baseline_config.antenna,
        "ideal_target",
    )
    boresight = antenna_gain_components(
        np.array([70.0]),
        np.array([25.0]),
        np.array([30.0]),
        baseline_config.antenna,
        "boresight",
    )
    assert ideal["total_dbi"][0] > boresight["total_dbi"][0]
    assert ideal["element_dbi"][0] == pytest.approx(boresight["element_dbi"][0])


def test_fixed_tracking_gain_matches_ideal_when_beam_points_at_target(
    baseline_config,
):
    ideal = antenna_gain_components(
        np.array([70.0]),
        np.array([25.0]),
        np.array([30.0]),
        baseline_config.antenna,
        "ideal_target",
    )
    fixed = antenna_gain_components(
        np.array([70.0]),
        np.array([25.0]),
        np.array([30.0]),
        baseline_config.antenna,
        "fixed_tracking",
        steering_azimuth_deg=70.0,
        steering_elevation_deg=25.0,
    )
    assert np.allclose(fixed["array_db"], ideal["array_db"])
    assert np.allclose(fixed["total_dbi"], ideal["total_dbi"])


def test_sls_is_seeded_and_finite(baseline_config):
    first = simulate_sls(baseline_config, count=128, seed=11)
    second = simulate_sls(baseline_config, count=128, seed=11)
    assert np.array_equal(first["ideal_coupling_loss_db"], second["ideal_coupling_loss_db"])
    assert np.all(np.isfinite(first["ideal_snr_db"]))
    assert np.allclose(
        first["ideal_coupling_loss_db"],
        first["target_channel_loss_db"] - first["ideal_tx_gain_dbi"],
    )


def test_tracking_array_gain_is_unity_at_beam_center(tracking_config):
    beam = tracking_config.tracking_beam
    gain = array_relative_gain(
        beam.azimuth_deg,
        beam.elevation_deg,
        beam.azimuth_deg,
        beam.elevation_deg,
        tracking_config.array,
    )
    assert gain == pytest.approx(1.0, abs=1e-12)


def test_tracking_weights_are_unit_norm_and_center_gain_is_12_db(tracking_config):
    beam = tracking_config.tracking_beam
    weights = tracking_beam_weights(
        beam.azimuth_deg, beam.elevation_deg, tracking_config.array
    )
    response = array_steering_vector(
        beam.azimuth_deg, beam.elevation_deg, tracking_config.array
    )
    coherent_power_gain = abs(np.vdot(weights, response)) ** 2
    assert np.vdot(weights, weights).real == pytest.approx(1.0, abs=1e-12)
    assert 10.0 * np.log10(coherent_power_gain) == pytest.approx(12.0412, abs=1e-3)


def test_offset_gain_matches_direct_array_factor(tracking_config):
    beam = tracking_config.tracking_beam
    target_azimuth = beam.azimuth_deg + 5.0
    target_elevation = beam.elevation_deg + 1.0
    weights = tracking_beam_weights(
        beam.azimuth_deg, beam.elevation_deg, tracking_config.array
    )
    response = array_steering_vector(
        target_azimuth, target_elevation, tracking_config.array
    )
    expected = abs(np.vdot(weights, response)) ** 2 / tracking_config.array.rx_ports
    got = array_relative_gain(
        target_azimuth,
        target_elevation,
        beam.azimuth_deg,
        beam.elevation_deg,
        tracking_config.array,
    )
    assert got == pytest.approx(expected, abs=1e-12)


def test_uniform_in_beam_samples_are_seeded_and_meet_threshold(tracking_config):
    first_rng = np.random.RandomState(17)
    second_rng = np.random.RandomState(17)
    first = [
        sample_tracked_target_direction(tracking_config, first_rng)
        for _ in range(100)
    ]
    second = [
        sample_tracked_target_direction(tracking_config, second_rng)
        for _ in range(100)
    ]
    assert first == second
    assert min(sample["tx_relative_gain_db"] for sample in first) >= (
        tracking_config.tracking_beam.minimum_tx_relative_gain_db - 1e-12
    )
