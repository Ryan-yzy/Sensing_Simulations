from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import uav_sensing_sim as sim
from uav_sensing_sim.channel.isac38901 import (
    DEBUG_RCS_DBMS,
    SMALL_UAV_MODEL1_RCS_DBMS,
    RandomStreams,
    build_free_space_channel,
    build_minimal_uma_av_channel,
    calibration_6ghz_minimal,
    compute_monostatic_geometry,
    engineering_4ghz_ofdm,
    engineering_4ghz_ofdm_standard_rcs,
)


def _e0_positions() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return (0.0, 0.0, 25.0), (200.0, 0.0, 200.0)


def _target_for_position(
    bs_position_m: tuple[float, float, float],
    uav_position_m: tuple[float, float, float],
    *,
    radial_velocity_mps: float = 0.0,
) -> sim.Target:
    delta = np.asarray(uav_position_m) - np.asarray(bs_position_m)
    distance = float(np.linalg.norm(delta))
    return sim.make_target(
        range_m=distance,
        radial_velocity_mps=radial_velocity_mps,
        azimuth_deg=math.degrees(math.atan2(delta[1], delta[0])),
        elevation_deg=math.degrees(math.asin(delta[2] / distance)),
    )


def test_profiles_keep_standard_and_engineering_parameters_separate():
    calibration = calibration_6ghz_minimal()
    engineering_debug = engineering_4ghz_ofdm()
    engineering_standard = engineering_4ghz_ofdm_standard_rcs()

    assert calibration.name == "calibration_6ghz_minimal"
    assert calibration.standard.standard_version == "3GPP TR 38.901 V19.4.0"
    assert calibration.fc_hz == 6e9
    assert calibration.bandwidth_hz == 100e6
    assert calibration.bs_height_m == 25.0
    assert calibration.uav_height_m == 200.0
    assert calibration.rcs_dbsm == pytest.approx(SMALL_UAV_MODEL1_RCS_DBMS)
    assert calibration.antenna_profile == "isotropic"
    assert calibration.shadow_fading_enabled

    assert engineering_debug.name == "engineering_4ghz_ofdm_debug_rcs"
    assert engineering_debug.fc_hz == 4e9
    assert engineering_debug.rcs_dbsm == pytest.approx(DEBUG_RCS_DBMS)
    assert engineering_debug.antenna_profile == "ideal_beam"
    assert not engineering_debug.shadow_fading_enabled

    assert engineering_standard.fc_hz == engineering_debug.fc_hz
    assert engineering_standard.rcs_dbsm == pytest.approx(
        SMALL_UAV_MODEL1_RCS_DBMS
    )


def test_geometry_is_single_source_for_range_angles_and_closing_speed():
    geometry = compute_monostatic_geometry(
        bs_position_m=(0.0, 0.0, 25.0),
        uav_position_m=(200.0, 200.0, 200.0),
        bs_velocity_mps=(0.0, 0.0, 0.0),
        uav_velocity_mps=(-10.0, -10.0, 0.0),
    )

    assert geometry.distance_2d_m == pytest.approx(math.sqrt(2.0) * 200.0)
    assert geometry.distance_3d_m == pytest.approx(math.sqrt(200.0**2 * 2 + 175.0**2))
    assert geometry.aod_rad[0] == pytest.approx(math.pi / 4.0)
    assert geometry.aod_rad[1] > 0.0
    assert geometry.closing_speed_mps > 0.0
    assert geometry.return_direction == pytest.approx(
        tuple(-value for value in geometry.forward_direction)
    )


def test_e0_standard_anchor_and_path_metadata():
    bs_position, uav_position = _e0_positions()
    result = build_minimal_uma_av_channel(
        calibration_6ghz_minimal(),
        bs_position_m=bs_position,
        uav_position_m=uav_position,
        shadow_fading_db=0.0,
        initial_phase_rad=0.25,
    )
    path = result.paths[0]

    assert len(result.paths) == 1
    assert path.kind == "target"
    assert path.target_id == 0
    assert path.spst_id == 0
    assert path.metadata["distance_3d_m"] == pytest.approx(265.7536, abs=5e-5)
    assert path.metadata["one_way_pathloss_db"] == pytest.approx(96.9016, abs=5e-5)
    assert path.metadata["target_coupling_loss_db"] == pytest.approx(
        169.5944, abs=5e-5
    )
    assert path.delay_s == pytest.approx(
        2.0 * path.metadata["distance_3d_m"] / sim.SPEED_OF_LIGHT_MPS
    )
    assert path.doppler_hz == pytest.approx(0.0)
    assert abs(path.complex_gain) ** 2 == pytest.approx(path.power_gain)
    assert np.angle(path.complex_gain) == pytest.approx(0.25)
    assert path.metadata["rcs_dbsm"] == pytest.approx(-12.81)
    assert path.metadata["profile_name"] == "calibration_6ghz_minimal"
    assert not path.metadata["complex_gain_includes_carrier_phase"]


def test_free_space_power_obeys_range_rcs_delay_and_doppler_scaling():
    profile = engineering_4ghz_ofdm()
    near = build_free_space_channel(
        profile,
        bs_position_m=(0.0, 0.0, 0.0),
        uav_position_m=(100.0, 0.0, 0.0),
        uav_velocity_mps=(-15.0, 0.0, 0.0),
        rcs_dbsm=0.0,
    ).paths[0]
    far = build_free_space_channel(
        profile,
        bs_position_m=(0.0, 0.0, 0.0),
        uav_position_m=(200.0, 0.0, 0.0),
        uav_velocity_mps=(-15.0, 0.0, 0.0),
        rcs_dbsm=0.0,
    ).paths[0]
    double_rcs = build_free_space_channel(
        profile,
        bs_position_m=(0.0, 0.0, 0.0),
        uav_position_m=(100.0, 0.0, 0.0),
        uav_velocity_mps=(-15.0, 0.0, 0.0),
        rcs_dbsm=10.0 * math.log10(2.0),
    ).paths[0]
    departing = build_free_space_channel(
        profile,
        bs_position_m=(0.0, 0.0, 0.0),
        uav_position_m=(100.0, 0.0, 0.0),
        uav_velocity_mps=(15.0, 0.0, 0.0),
        rcs_dbsm=0.0,
    ).paths[0]

    assert 10.0 * math.log10(near.power_gain / far.power_gain) == pytest.approx(
        12.0411998
    )
    assert 10.0 * math.log10(double_rcs.power_gain / near.power_gain) == pytest.approx(
        3.01029996
    )
    assert near.delay_s == pytest.approx(2.0 * 100.0 / sim.SPEED_OF_LIGHT_MPS)
    assert near.doppler_hz == pytest.approx(
        2.0 * 15.0 / (sim.SPEED_OF_LIGHT_MPS / profile.fc_hz)
    )
    assert departing.doppler_hz == pytest.approx(-near.doppler_hz)
    assert departing.power_gain == pytest.approx(near.power_gain)


def test_monostatic_forward_and_return_legs_share_one_shadow_draw():
    bs_position, uav_position = _e0_positions()
    result = build_minimal_uma_av_channel(
        calibration_6ghz_minimal(),
        bs_position_m=bs_position,
        uav_position_m=uav_position,
        shadow_rng=np.random.default_rng(3),
    )
    metadata = result.paths[0].metadata

    assert metadata["shadow_tx_db"] == metadata["shadow_rx_db"]
    assert metadata["shadow_fading_db"] == metadata["shadow_tx_db"]
    assert metadata["shadow_fading_std_db"] == pytest.approx(
        4.64 * math.exp(-0.0066 * 200.0)
    )


def test_random_streams_are_replayable_and_independent():
    first = RandomStreams.from_root_seed(7)
    expected = (first.position.normal(), first.shadow.normal())

    second = RandomStreams.from_root_seed(7)
    second.noise.normal(size=1000)
    actual = (second.position.normal(), second.shadow.normal())

    assert actual == pytest.approx(expected)


def test_legacy_default_is_unchanged_and_minimal_mode_uses_uma_av_loss():
    legacy = sim.default_config()
    assert legacy.channel_model == "legacy_free_space"
    target_100m = sim.make_target(range_m=100.0, rcs_dbsm=0.0)
    wavelength_m = legacy.c_mps / legacy.fc_hz
    expected_legacy = (
        sim.dbm_to_w(legacy.tx_power_dbm)
        * sim.db_to_linear(legacy.tx_peak_gain_dbi)
        * sim.db_to_linear(legacy.rx_element_gain_dbi)
        * wavelength_m**2
        / ((4.0 * math.pi) ** 3 * 100.0**4 * sim.db_to_linear(legacy.system_loss_db))
    )
    assert sim.reference_received_power_w(legacy, target_100m) == pytest.approx(
        expected_legacy
    )

    bs_position, uav_position = _e0_positions()
    target = _target_for_position(bs_position, uav_position)
    minimal = replace(
        legacy,
        channel_model="tr38901_uma_av_fixed_rcs",
        standard_version="3GPP TR 38.901 V19.4.0",
        fc_hz=6e9,
        bs_height_m=25.0,
        channel_rcs_dbsm=-12.81,
        shadow_fading_enabled=False,
        shadow_fading_db=0.0,
    )
    power_w = sim.reference_received_power_w(minimal, target)
    propagation_loss_db = -10.0 * math.log10(
        power_w
        / (
            sim.dbm_to_w(minimal.tx_power_dbm)
            * sim.db_to_linear(minimal.tx_peak_gain_dbi)
            * sim.db_to_linear(minimal.rx_element_gain_dbi)
            / sim.db_to_linear(minimal.system_loss_db)
        )
    )

    assert propagation_loss_db == pytest.approx(169.5944, abs=5e-5)
    path = sim.build_target_channel_realization(minimal, target).paths[0]
    assert path.delay_s == pytest.approx(2.0 * target.range_m / minimal.c_mps)
    assert path.doppler_hz == pytest.approx(0.0)
    assert path.metadata["profile_name"] == "calibration_6ghz_minimal"


def test_minimal_mode_requires_supported_high_altitude_los_geometry():
    cfg = replace(
        sim.default_config(),
        channel_model="tr38901_uma_av_fixed_rcs",
        fc_hz=6e9,
        bs_height_m=25.0,
    )
    low_target = sim.make_target(range_m=100.0, elevation_deg=0.0)

    with pytest.raises(ValueError, match="UAV height"):
        sim.build_target_channel_realization(cfg, low_target)


def test_minimal_rcs_is_fixed_by_profile_not_anonymous_target_override():
    cfg = sim.minimal_rcs_config(fc_hz=6e9)
    bs_position, uav_position = _e0_positions()
    target = _target_for_position(bs_position, uav_position)
    weak_truth_field = replace(target, rcs_dbsm=-80.0)
    strong_truth_field = replace(target, rcs_dbsm=30.0)

    weak_power = sim.reference_received_power_w(cfg, weak_truth_field)
    strong_power = sim.reference_received_power_w(cfg, strong_truth_field)

    assert weak_power == pytest.approx(strong_power)
    assert (
        sim.build_target_channel_realization(cfg, weak_truth_field)
        .paths[0]
        .metadata["rcs_dbsm"]
        == pytest.approx(-12.81)
    )


def test_minimal_channel_drives_both_fd_and_td_ofdm_paths():
    cfg = replace(
        sim.minimal_rcs_config(fc_hz=6e9),
        signal_engine="td_ofdm",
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
        td_symbol_chunk=2,
        range_search_max_m=250.0,
    )
    beam = next(item for item in sim.build_beams(cfg) if item.beam_id == "H0V1")
    target = sim.make_target(
        range_m=200.0,
        radial_velocity_mps=0.0,
        azimuth_deg=-8.0,
        elevation_deg=40.0,
    )
    X = sim.make_qpsk_reference(np.random.default_rng(31), cfg)
    phase = 0.37

    fd = sim.simulate_target_component(cfg, beam, target, X, phase_rad=phase)
    td = sim.simulate_td_echo_multi(
        cfg,
        beam,
        (target,),
        X,
        np.random.default_rng(32),
        noise_enabled=False,
        phases_rad=(phase,),
        return_components=True,
    )

    assert np.linalg.norm(fd) > 0.0
    relative_error = np.linalg.norm(td.Y_active - fd) / np.linalg.norm(fd)
    assert relative_error < 5e-5
    assert td.component_Y_active is not None


def test_channel_selection_and_path_metadata_are_machine_readable():
    legacy_definition = sim.snr_definition(sim.default_config())
    minimal_definition = sim.snr_definition(sim.minimal_rcs_config())

    assert legacy_definition["channel_model"] == "legacy_free_space"
    assert legacy_definition["standard_version"] == "legacy"
    assert legacy_definition["fixed_channel_rcs_dbsm"] is None
    assert minimal_definition["channel_model"] == "tr38901_uma_av_fixed_rcs"
    assert minimal_definition["standard_version"] == "3GPP TR 38.901 V19.4.0"
    assert minimal_definition["fixed_channel_rcs_dbsm"] == pytest.approx(-12.81)

    target = sim.make_target()
    legacy_path = sim.build_target_channel_realization(
        sim.default_config(), target
    ).paths[0]
    assert legacy_path.metadata["standard_version"] == "legacy"
