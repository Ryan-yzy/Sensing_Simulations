import numpy as np
import pytest

from zte_isac_sim.config import TrackingArrayConfig, WaveformConfig
from zte_isac_sim.detection import (
    beamform_channel_grid,
    ca_cfar_2d,
    cfar_alpha,
    cluster_detection_peaks,
    construct_range_doppler,
    construct_range_doppler_cube,
    estimate_channel_grid,
    estimate_peak,
    estimate_spatial_angle,
    range_doppler_port_values,
    training_cell_count,
)
from zte_isac_sim.propagation import SPEED_OF_LIGHT_MPS, tracking_beam_weights
from zte_isac_sim.waveform import make_known_grid, simulate_echo


@pytest.fixture()
def small_waveform():
    return WaveformConfig(
        scs_hz=30e3,
        n_rbs=2,
        fft_size=32,
        cp_samples=16,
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


def test_unit_norm_beamforming_preserves_noise_variance_and_center_gain():
    array = TrackingArrayConfig(
        rows=2,
        cols=8,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=2.1,
        rx_ports=16,
    )
    weights = tracking_beam_weights(0.0, 5.0, array)
    rng = np.random.RandomState(13)
    noise = (
        rng.standard_normal((50000, 1, 16))
        + 1j * rng.standard_normal((50000, 1, 16))
    ) / np.sqrt(2.0)
    combined_noise = beamform_channel_grid(noise, weights)[:, 0]
    assert np.mean(np.abs(combined_noise) ** 2) == pytest.approx(1.0, rel=0.03)

    centered_signal = np.broadcast_to(
        weights * np.sqrt(array.rx_ports), (10, 1, array.rx_ports)
    )
    combined_signal = beamform_channel_grid(centered_signal, weights)
    assert np.mean(np.abs(combined_signal) ** 2) == pytest.approx(16.0)


def test_beamforming_rejects_non_unit_weights():
    channel = np.ones((2, 3, 4), dtype=complex)
    with pytest.raises(ValueError, match="unit norm"):
        beamform_channel_grid(channel, np.ones(4, dtype=complex))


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


def test_end_to_end_range_doppler_and_optional_angle_diagnostic(small_waveform):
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
        snr_db_per_port_at_beam_center=60.0,
        seed=4,
    )
    channel = estimate_channel_grid(echo, grid)
    array = TrackingArrayConfig(
        rows=4,
        cols=8,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=0.5,
        rx_ports=32,
    )
    weights = tracking_beam_weights(20.0, 10.0, array)
    combined = beamform_channel_grid(channel, weights)
    rd = construct_range_doppler(combined, small_waveform, carrier_hz)
    peak = estimate_peak(rd)
    assert peak["range_m"] == pytest.approx(range_m, abs=rd["range_bin_m"] / 2)
    assert peak["radial_velocity_mps"] == pytest.approx(
        radial_velocity_mps, abs=rd["velocity_bin_mps"] / 2
    )
    diagnostic = construct_range_doppler_cube(
        channel, small_waveform, carrier_hz
    )
    port_values = diagnostic["cube"][
        peak["doppler_index"], peak["range_index"], :
    ]
    direct_port_values = range_doppler_port_values(
        channel,
        small_waveform,
        peak["doppler_index"],
        peak["range_index"],
    )
    assert np.allclose(direct_port_values, port_values, atol=2e-5)
    angle = estimate_spatial_angle(
        port_values,
        array_rows=4,
        array_cols=8,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=0.5,
        oversampling=32,
    )
    assert angle["azimuth_deg"] == pytest.approx(20.0, abs=1.0)
    assert angle["elevation_deg"] == pytest.approx(10.0, abs=1.0)


def test_beamforming_does_not_change_range_or_doppler_phase():
    slow_phase = np.exp(1j * np.linspace(0.0, 1.0, 6))[:, None]
    frequency_phase = np.exp(-1j * np.linspace(0.0, 2.0, 8))[None, :]
    scalar = slow_phase * frequency_phase
    spatial = np.exp(1j * np.arange(4))
    channel = scalar[:, :, None] * spatial[None, None, :]
    weights = spatial / np.linalg.norm(spatial)
    combined = beamform_channel_grid(channel, weights)
    normalized = combined / combined[0, 0]
    expected = scalar / scalar[0, 0]
    assert np.allclose(normalized, expected)
