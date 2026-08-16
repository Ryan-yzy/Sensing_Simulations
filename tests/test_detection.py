import numpy as np
import pytest

from zte_isac_sim.config import WaveformConfig
from zte_isac_sim.detection import (
    ca_cfar_2d,
    cfar_alpha,
    cell_pfa_from_map_pfa,
    cluster_detection_peaks,
    construct_range_doppler,
    estimate_peak,
    estimate_spatial_angle,
    map_pfa_from_cell_pfa,
    training_cell_count,
)
from zte_isac_sim.propagation import SPEED_OF_LIGHT_MPS
from zte_isac_sim.waveform import make_known_grid, simulate_echo


@pytest.fixture()
def small_waveform():
    return WaveformConfig(
        scs_hz=30e3,
        n_rbs=2,
        fft_size=32,
        cp_samples=4,
        sensing_symbols=32,
        beams_per_scan=1,
        scan_period_s=0.01,
    )


def test_cfar_alpha_matches_proposal_equation():
    count = training_cell_count(
        training_range=8,
        training_doppler=4,
        guard_range=2,
        guard_doppler=1,
    )
    expected = count * (0.05 ** (-1.0 / count) - 1.0)
    assert cfar_alpha(0.05, count) == pytest.approx(expected, abs=1e-12)


def test_cfar_edges_are_unavailable_and_noise_pfa_is_statistical():
    rng = np.random.RandomState(12)
    noise_power = rng.exponential(scale=1.0, size=(256, 512))
    result = ca_cfar_2d(
        noise_power,
        pfa=0.01,
        training_range=4,
        training_doppler=3,
        guard_range=1,
        guard_doppler=1,
    )
    assert not np.any(result["available"][:4, :])
    assert not np.any(result["available"][:, :5])
    empirical = np.mean(result["detections"][result["available"]])
    assert empirical == pytest.approx(0.01, rel=0.2)


def test_cfar_gamma_correction_preserves_pfa_after_port_power_sum():
    rng = np.random.RandomState(13)
    looks = 4
    summed_port_power = rng.gamma(shape=looks, scale=1.0, size=(256, 512))
    result = ca_cfar_2d(
        summed_port_power,
        pfa=0.01,
        training_range=4,
        training_doppler=3,
        guard_range=1,
        guard_doppler=1,
        looks=looks,
    )
    empirical = np.mean(result["detections"][result["available"]])
    assert empirical == pytest.approx(0.01, rel=0.2)
    assert result["alpha"] < cfar_alpha(0.01, result["training_cells"])


def test_map_false_alarm_target_is_converted_to_cell_probability():
    map_pfa = 0.05
    cells = 800_976
    cell_pfa = cell_pfa_from_map_pfa(map_pfa, cells)
    assert cell_pfa < 1e-7
    assert map_pfa_from_cell_pfa(cell_pfa, cells) == pytest.approx(
        map_pfa, rel=1e-10
    )


def test_adjacent_cfar_cells_are_clustered_to_the_strongest_peak():
    detections = np.zeros((12, 12), dtype=bool)
    detections[2:4, 3:5] = True
    detections[8, 9:11] = True
    power = np.zeros((12, 12), dtype=float)
    power[3, 4] = 9.0
    power[8, 10] = 7.0
    peaks = cluster_detection_peaks(detections, power)
    assert peaks == [
        {"doppler_index": 3, "range_index": 4, "power": 9.0, "cell_count": 4},
        {"doppler_index": 8, "range_index": 10, "power": 7.0, "cell_count": 2},
    ]


def test_end_to_end_range_doppler_and_angle_recovery(small_waveform):
    carrier_hz = 6.4e9
    n_range = small_waveform.occupied_subcarriers
    delay_bin = 3
    range_m = (
        delay_bin
        * SPEED_OF_LIGHT_MPS
        / (2.0 * n_range * small_waveform.scs_hz)
    )
    doppler_bin = 2
    doppler_hz = doppler_bin / (
        small_waveform.sensing_symbols * small_waveform.symbol_period_s
    )
    radial_velocity_mps = -doppler_hz * SPEED_OF_LIGHT_MPS / (2.0 * carrier_hz)
    grid = make_known_grid(small_waveform, seed=3)
    echo = simulate_echo(
        grid,
        waveform=small_waveform,
        carrier_hz=carrier_hz,
        range_m=range_m,
        radial_velocity_mps=radial_velocity_mps,
        array_rows=4,
        array_cols=8,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=0.5,
        azimuth_deg=20.0,
        elevation_deg=10.0,
        snr_db=60.0,
        seed=4,
    )
    rd = construct_range_doppler(echo, grid, small_waveform, carrier_hz)
    peak = estimate_peak(rd)
    assert peak["range_m"] == pytest.approx(range_m, abs=rd["range_bin_m"] / 2)
    assert peak["radial_velocity_mps"] == pytest.approx(
        radial_velocity_mps, abs=rd["velocity_bin_mps"] / 2
    )
    angle = estimate_spatial_angle(
        peak["port_values"],
        array_rows=4,
        array_cols=8,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=0.5,
        oversampling=32,
    )
    assert angle["azimuth_deg"] == pytest.approx(20.0, abs=1.0)
    assert angle["elevation_deg"] == pytest.approx(10.0, abs=1.0)
