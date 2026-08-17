from pathlib import Path

import pytest
import yaml

from zte_isac_sim.config import load_config, load_tracking_config
from zte_isac_sim.propagation import SPEED_OF_LIGHT_MPS


def test_baseline_config_preserves_proposal_values():
    cfg = load_config(Path("configs/r4_2611910_baseline.yaml"))
    assert cfg.scenario.carrier_hz == 6.4e9
    assert cfg.scenario.isd_m == 500.0
    assert cfg.waveform.scs_hz == 30e3
    assert cfg.waveform.sensing_symbols == 256
    assert cfg.waveform.beams_per_scan == 4
    assert cfg.waveform.scan_period_s == 0.576
    assert cfg.bistatic.sync_error_s == 0.0
    assert cfg.waveform.occupied_subcarriers == 3276
    assert cfg.antenna.subarray_downtilt_deg == 3.0
    max_slant_range = (
        (cfg.scenario.isd_m / 3.0 ** 0.5) ** 2
        + (cfg.target.altitude_max_m - cfg.scenario.bs_height_m) ** 2
    ) ** 0.5
    assert cfg.waveform.cp_duration_s * SPEED_OF_LIGHT_MPS / 2.0 >= max_slant_range


def test_cfar_window_must_fit_the_range_doppler_map(tmp_path):
    source = Path("configs/r4_2611910_baseline.yaml")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["cfar"]["training_doppler"] = data["waveform"]["sensing_symbols"] // 2
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="CFAR window"):
        load_config(invalid)


def test_cp_must_cover_the_configured_monostatic_geometry(tmp_path):
    source = Path("configs/r4_2611910_baseline.yaml")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["waveform"]["cp_samples"] = 1
    invalid = tmp_path / "short-cp.yaml"
    invalid.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="cyclic prefix"):
        load_config(invalid)


def test_tracking_config_is_single_sector_detection_baseline(tracking_config):
    assert tracking_config.scenario.base_stations == 1
    assert tracking_config.scenario.sectors == 1
    assert tracking_config.scenario.targets == 1
    assert tracking_config.scenario.phase == "tracking"
    assert tracking_config.array.rows * tracking_config.array.cols == 16
    assert tracking_config.cfar.pfa_cell == 1.0e-5
    assert tracking_config.waveform.range_window == "hann"
    assert tracking_config.monte_carlo.smoke_trials == 20
    assert tracking_config.monte_carlo.evaluation_trials == 1000


def test_tracking_config_rejects_non_unit_scenario(tmp_path):
    source = Path("configs/single_sector_tracking_detection.yaml")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["scenario"]["sectors"] = 3
    invalid = tmp_path / "invalid-tracking.yaml"
    invalid.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="single base station"):
        load_tracking_config(invalid)


def test_tracking_config_rejects_invalid_array_and_delay(tmp_path):
    source = Path("configs/single_sector_tracking_detection.yaml")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["array"]["rx_ports"] = 15
    invalid_array = tmp_path / "invalid-array.yaml"
    invalid_array.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"rows \* cols"):
        load_tracking_config(invalid_array)

    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["target"]["range_m"] = 10000.0
    invalid_delay = tmp_path / "invalid-delay.yaml"
    invalid_delay.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="delay exceeds"):
        load_tracking_config(invalid_delay)
