import numpy as np
import pytest

from zte_isac_sim.config import WaveformConfig
from zte_isac_sim.propagation import SPEED_OF_LIGHT_MPS
from zte_isac_sim.waveform import (
    make_known_grid,
    noise_variances,
    occupied_subcarrier_indices,
    simulate_echo,
    waveform_timing_metadata,
)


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


def test_known_grid_is_unit_power_seeded_qpsk(small_waveform):
    first = make_known_grid(small_waveform, seed=7)
    second = make_known_grid(small_waveform, seed=7)
    assert first.shape == (32, 24)
    assert np.array_equal(first, second)
    assert np.allclose(np.abs(first), 1.0)
    assert np.array_equal(
        occupied_subcarrier_indices(small_waveform), np.arange(-12, 12)
    )


def test_echo_is_deterministic_and_has_expected_shape(small_waveform):
    grid = make_known_grid(small_waveform, seed=7)
    kwargs = dict(
        waveform=small_waveform,
        carrier_hz=6.4e9,
        range_m=150.0,
        radial_velocity_mps=20.0,
        array_rows=2,
        array_cols=4,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=0.5,
        azimuth_deg=20.0,
        elevation_deg=10.0,
        snr_db_per_port_at_beam_center=30.0,
        seed=9,
    )
    first = simulate_echo(grid, **kwargs)
    second = simulate_echo(grid, **kwargs)
    assert first.shape == (32, 24, 8)
    assert first.dtype == np.complex64
    assert np.array_equal(first, second)


def test_extra_noise_degradation_adds_the_requested_noise_power():
    variances = noise_variances(
        snr_db_per_port_at_beam_center=10.0,
        extra_noise_degradation_db=6.0,
    )
    assert variances["base"] == pytest.approx(0.1)
    assert variances["total"] == pytest.approx(0.1 * 10.0 ** 0.6)
    assert variances["extra"] == pytest.approx(
        variances["total"] - variances["base"]
    )
    with pytest.raises(ValueError, match="SNR"):
        noise_variances(snr_db_per_port_at_beam_center=-np.inf)


def test_sync_error_is_added_to_bistatic_delay(small_waveform):
    grid = make_known_grid(small_waveform, seed=1)
    total_path_m = 400.0
    sync_error_s = 1e-6
    echo = simulate_echo(
        grid,
        waveform=small_waveform,
        carrier_hz=6.4e9,
        range_m=1.0,
        radial_velocity_mps=0.0,
        array_rows=1,
        array_cols=1,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=0.5,
        azimuth_deg=0.0,
        elevation_deg=0.0,
        snr_db_per_port_at_beam_center=np.inf,
        seed=2,
        bistatic_total_path_m=total_path_m,
        sync_error_s=sync_error_s,
    )
    channel = echo[:, :, 0] / grid
    frequencies = occupied_subcarrier_indices(small_waveform) * small_waveform.scs_hz
    expected = np.exp(
        -1j
        * 2.0
        * np.pi
        * frequencies
        * (total_path_m / SPEED_OF_LIGHT_MPS + sync_error_s)
    )
    assert np.allclose(channel[0], expected, atol=2e-6)


def test_echo_rejects_delay_equal_to_or_greater_than_cp(small_waveform):
    grid = make_known_grid(small_waveform, seed=1)
    boundary_range = SPEED_OF_LIGHT_MPS * small_waveform.cp_duration_s / 2.0
    common = dict(
        known_grid=grid,
        waveform=small_waveform,
        carrier_hz=6.4e9,
        radial_velocity_mps=0.0,
        array_rows=1,
        array_cols=1,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=0.5,
        azimuth_deg=0.0,
        elevation_deg=0.0,
        snr_db_per_port_at_beam_center=np.inf,
        seed=2,
    )
    with pytest.raises(ValueError, match="target delay exceeds the CP"):
        simulate_echo(range_m=boundary_range, **common)
    with pytest.raises(ValueError, match="target delay exceeds the CP"):
        simulate_echo(range_m=boundary_range + 1.0, **common)


def test_transmit_relative_gain_scales_echo_power(small_waveform):
    grid = make_known_grid(small_waveform, seed=3)
    common = dict(
        known_grid=grid,
        waveform=small_waveform,
        carrier_hz=6.4e9,
        range_m=10.0,
        radial_velocity_mps=0.0,
        array_rows=1,
        array_cols=1,
        spacing_horizontal_lambda=0.5,
        spacing_vertical_lambda=0.5,
        azimuth_deg=0.0,
        elevation_deg=0.0,
        snr_db_per_port_at_beam_center=np.inf,
        seed=4,
    )
    center = simulate_echo(tx_relative_gain=1.0, **common)
    offset = simulate_echo(tx_relative_gain=0.25, **common)
    assert np.mean(np.abs(offset) ** 2) == pytest.approx(
        0.25 * np.mean(np.abs(center) ** 2), rel=1e-6
    )


def test_high_normalized_doppler_warns_and_timing_metadata_is_explicit(
    small_waveform,
):
    grid = make_known_grid(small_waveform, seed=5)
    high_doppler_hz = 0.2 * small_waveform.scs_hz
    with pytest.warns(RuntimeWarning, match="intra_symbol_doppler_not_modelled"):
        simulate_echo(
            grid,
            waveform=small_waveform,
            carrier_hz=6.4e9,
            range_m=10.0,
            radial_velocity_mps=0.0,
            array_rows=1,
            array_cols=1,
            spacing_horizontal_lambda=0.5,
            spacing_vertical_lambda=0.5,
            azimuth_deg=0.0,
            elevation_deg=0.0,
            snr_db_per_port_at_beam_center=np.inf,
            seed=6,
            doppler_hz=high_doppler_hz,
        )
    metadata = waveform_timing_metadata(
        small_waveform,
        carrier_hz=6.4e9,
        radial_velocity_mps=0.0,
        doppler_hz=high_doppler_hz,
    )
    assert len(metadata["symbol_times_s"]) == small_waveform.sensing_symbols
    assert metadata["normalized_doppler"] == pytest.approx(0.2)
    assert metadata["warnings"] == ["intra_symbol_doppler_not_modelled"]
