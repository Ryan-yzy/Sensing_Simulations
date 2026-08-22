"""Configuration types for reference calibration and tracking detection."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass(frozen=True)
class ScenarioConfig:
    carrier_hz: float
    figure_2_1_1_carrier_hz: float
    bandwidth_hz: float
    isd_m: float
    bs_height_m: float
    sites: int
    sectors_per_site: int
    targets_per_sector: int
    min_bs_target_distance_m: float
    min_target_target_distance_m: float
    tx_power_dbm: float
    noise_figure_db: float


@dataclass(frozen=True)
class AntennaConfig:
    element_max_gain_dbi: float
    horizontal_hpbw_deg: float
    vertical_hpbw_deg: float
    front_back_cap_db: float
    vertical_cap_db: float
    subarray_elements_vertical: int
    subarray_spacing_vertical_lambda: float
    subarray_downtilt_deg: float
    array_rows: int
    array_cols: int
    spacing_horizontal_lambda: float
    spacing_vertical_lambda: float
    mechanical_downtilt_deg: float
    rx_ports: int


@dataclass(frozen=True)
class TargetConfig:
    size_m: List[float]
    altitude_min_m: float
    altitude_max_m: float
    horizontal_speed_min_mps: float
    horizontal_speed_max_mps: float
    vertical_speed_mps: float
    rcs_mean_dbsm: float
    rcs_std_db: float


@dataclass(frozen=True)
class PropagationConfig:
    fast_fading_k_db: float
    monostatic_shadow_correlation: float


@dataclass(frozen=True)
class WaveformConfig:
    scs_hz: float
    n_rbs: int
    fft_size: int
    cp_samples: int
    sensing_symbols: int
    beams_per_scan: int
    scan_period_s: float
    range_window: str = "blackmanharris"
    doppler_window: str = "blackmanharris"

    @property
    def occupied_subcarriers(self) -> int:
        return self.n_rbs * 12

    @property
    def sample_rate_hz(self) -> float:
        return self.fft_size * self.scs_hz

    @property
    def symbol_period_s(self) -> float:
        return (self.fft_size + self.cp_samples) / self.sample_rate_hz

    @property
    def cp_duration_s(self) -> float:
        return self.cp_samples / self.sample_rate_hz


@dataclass(frozen=True)
class CFARConfig:
    pfa: float
    training_range: int
    training_doppler: int
    guard_range: int
    guard_doppler: int


@dataclass(frozen=True)
class BistaticConfig:
    sync_error_s: float


@dataclass(frozen=True)
class MonteCarloConfig:
    seed: int
    sls_drops: int
    phy_trials: int


@dataclass(frozen=True)
class SimulationConfig:
    scenario: ScenarioConfig
    antenna: AntennaConfig
    target: TargetConfig
    propagation: PropagationConfig
    waveform: WaveformConfig
    cfar: CFARConfig
    bistatic: BistaticConfig
    monte_carlo: MonteCarloConfig


@dataclass(frozen=True)
class TrackingScenarioConfig:
    carrier_hz: float
    base_stations: int
    sectors: int
    targets: int
    phase: str


@dataclass(frozen=True)
class TrackingArrayConfig:
    rows: int
    cols: int
    spacing_horizontal_lambda: float
    spacing_vertical_lambda: float
    rx_ports: int


@dataclass(frozen=True)
class TrackingBeamConfig:
    azimuth_deg: float
    elevation_deg: float
    target_direction_mode: str
    minimum_tx_relative_gain_db: float
    receive_combining: str
    spatial_fft_diagnostic: bool
    fixed_offset_azimuth_deg: float = 0.0
    fixed_offset_elevation_deg: float = 0.0


@dataclass(frozen=True)
class TrackedTargetConfig:
    range_m: float
    radial_velocity_mps: float


@dataclass(frozen=True)
class TrackingWaveformConfig:
    scs_hz: float
    n_rbs: int
    fft_size: int
    cp_samples: int
    sensing_symbols: int
    range_window: str = "hann"
    doppler_window: str = "hann"

    @property
    def occupied_subcarriers(self) -> int:
        return self.n_rbs * 12

    @property
    def sample_rate_hz(self) -> float:
        return self.fft_size * self.scs_hz

    @property
    def symbol_period_s(self) -> float:
        return (self.fft_size + self.cp_samples) / self.sample_rate_hz

    @property
    def cp_duration_s(self) -> float:
        return self.cp_samples / self.sample_rate_hz


@dataclass(frozen=True)
class NoiseConfig:
    snr_db_per_port_at_beam_center: float
    extra_noise_degradation_db: float


@dataclass(frozen=True)
class TrackingCFARConfig:
    pfa_cell: float
    training_range: int
    training_doppler: int
    guard_range: int
    guard_doppler: int


@dataclass(frozen=True)
class MatchingConfig:
    range_gate_bins: int
    doppler_gate_bins: int


@dataclass(frozen=True)
class EvaluationConfig:
    pd_target: float
    pf1_map_target: float
    report_pf2_map: bool


@dataclass(frozen=True)
class TrackingMonteCarloConfig:
    seed: int
    smoke_trials: int
    evaluation_trials: int


@dataclass(frozen=True)
class TrackingSimulationConfig:
    scenario: TrackingScenarioConfig
    array: TrackingArrayConfig
    tracking_beam: TrackingBeamConfig
    target: TrackedTargetConfig
    waveform: TrackingWaveformConfig
    noise: NoiseConfig
    cfar: TrackingCFARConfig
    matching: MatchingConfig
    evaluation: EvaluationConfig
    monte_carlo: TrackingMonteCarloConfig


def _section(data: Dict[str, Any], name: str) -> Dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ValueError("missing or invalid configuration section: {}".format(name))
    return value


def _validate(cfg: SimulationConfig) -> None:
    if cfg.scenario.carrier_hz <= 0 or cfg.scenario.bandwidth_hz <= 0:
        raise ValueError("carrier and bandwidth must be positive")
    if cfg.scenario.isd_m <= 0 or cfg.scenario.bs_height_m <= 0:
        raise ValueError("ISD and BS height must be positive")
    if cfg.target.altitude_min_m < cfg.scenario.bs_height_m:
        raise ValueError("baseline target altitude must not be below the BS")
    if cfg.target.altitude_max_m <= cfg.target.altitude_min_m:
        raise ValueError("target altitude range is invalid")
    if cfg.target.horizontal_speed_max_mps < cfg.target.horizontal_speed_min_mps:
        raise ValueError("target speed range is invalid")
    if cfg.waveform.scs_hz <= 0 or cfg.waveform.sensing_symbols <= 0:
        raise ValueError("waveform spacing and symbol count must be positive")
    if cfg.waveform.cp_samples <= 0:
        raise ValueError("cyclic prefix must be positive")
    if cfg.waveform.fft_size < cfg.waveform.occupied_subcarriers:
        raise ValueError("FFT size is smaller than the occupied subcarrier count")
    if cfg.waveform.fft_size % 2 or cfg.waveform.sensing_symbols % 2:
        raise ValueError("FFT size and sensing symbol count must be even")
    supported_windows = {"rectangular", "hann", "blackmanharris"}
    if cfg.waveform.range_window not in supported_windows:
        raise ValueError("unsupported range window")
    if cfg.waveform.doppler_window not in supported_windows:
        raise ValueError("unsupported Doppler window")
    max_horizontal_range = cfg.scenario.isd_m / (3.0 ** 0.5)
    max_vertical_range = max(
        abs(cfg.target.altitude_min_m - cfg.scenario.bs_height_m),
        abs(cfg.target.altitude_max_m - cfg.scenario.bs_height_m),
    )
    max_monostatic_range = (
        max_horizontal_range ** 2 + max_vertical_range ** 2
    ) ** 0.5
    cp_monostatic_range = 299792458.0 * cfg.waveform.cp_duration_s / 2.0
    if cp_monostatic_range < max_monostatic_range:
        raise ValueError(
            "cyclic prefix does not cover the configured monostatic geometry"
        )
    if cfg.antenna.array_rows * cfg.antenna.array_cols != cfg.antenna.rx_ports:
        raise ValueError("rx_ports must equal array_rows * array_cols")
    if not 0.0 < cfg.cfar.pfa < 1.0:
        raise ValueError("CFAR Pfa must be between zero and one")
    if min(
        cfg.cfar.training_range,
        cfg.cfar.training_doppler,
        cfg.cfar.guard_range,
        cfg.cfar.guard_doppler,
    ) < 0:
        raise ValueError("CFAR window sizes cannot be negative")
    if cfg.cfar.training_range == 0 and cfg.cfar.training_doppler == 0:
        raise ValueError("CFAR needs at least one training-cell direction")
    range_half_width = cfg.cfar.training_range + cfg.cfar.guard_range
    doppler_half_width = cfg.cfar.training_doppler + cfg.cfar.guard_doppler
    if 2 * range_half_width + 1 > cfg.waveform.occupied_subcarriers:
        raise ValueError("CFAR window does not fit the range dimension")
    if 2 * doppler_half_width + 1 > cfg.waveform.sensing_symbols:
        raise ValueError("CFAR window does not fit the Doppler dimension")
    if not -1.0 <= cfg.propagation.monostatic_shadow_correlation <= 1.0:
        raise ValueError("shadow correlation must be in [-1, 1]")


def load_config(path: Path) -> SimulationConfig:
    """Load and validate a YAML configuration file."""

    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("configuration root must be a mapping")
    cfg = SimulationConfig(
        scenario=ScenarioConfig(**_section(data, "scenario")),
        antenna=AntennaConfig(**_section(data, "antenna")),
        target=TargetConfig(**_section(data, "target")),
        propagation=PropagationConfig(**_section(data, "propagation")),
        waveform=WaveformConfig(**_section(data, "waveform")),
        cfar=CFARConfig(**_section(data, "cfar")),
        bistatic=BistaticConfig(**_section(data, "bistatic")),
        monte_carlo=MonteCarloConfig(**_section(data, "monte_carlo")),
    )
    _validate(cfg)
    return cfg


def _is_non_negative_integer(value: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_tracking(cfg: TrackingSimulationConfig) -> None:
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in (
            cfg.scenario.base_stations,
            cfg.scenario.sectors,
            cfg.scenario.targets,
        )
    ):
        raise ValueError("tracking scenario counts must be positive integers")
    if (
        cfg.scenario.base_stations != 1
        or cfg.scenario.sectors != 1
        or cfg.scenario.targets != 1
        or cfg.scenario.phase != "tracking"
    ):
        raise ValueError(
            "tracking baseline requires a single base station, sector, and target"
        )
    if not math.isfinite(cfg.scenario.carrier_hz) or cfg.scenario.carrier_hz <= 0:
        raise ValueError("tracking carrier must be finite and positive")
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in (cfg.array.rows, cfg.array.cols, cfg.array.rx_ports)
    ):
        raise ValueError("array dimensions and ports must be positive integers")
    if min(
        cfg.array.spacing_horizontal_lambda,
        cfg.array.spacing_vertical_lambda,
    ) <= 0:
        raise ValueError("array dimensions, ports, and spacings must be positive")
    if cfg.array.rows * cfg.array.cols != cfg.array.rx_ports:
        raise ValueError("rx_ports must equal rows * cols")
    beam_values = (
        cfg.tracking_beam.azimuth_deg,
        cfg.tracking_beam.elevation_deg,
        cfg.tracking_beam.minimum_tx_relative_gain_db,
        cfg.tracking_beam.fixed_offset_azimuth_deg,
        cfg.tracking_beam.fixed_offset_elevation_deg,
    )
    if not all(math.isfinite(value) for value in beam_values):
        raise ValueError("tracking beam angles and gain threshold must be finite")
    if cfg.tracking_beam.minimum_tx_relative_gain_db > 0.0:
        raise ValueError("minimum relative transmit gain cannot exceed 0 dB")
    if cfg.tracking_beam.target_direction_mode not in {
        "beam_center",
        "fixed_offset",
        "uniform_in_beam",
    }:
        raise ValueError("unsupported target direction mode")
    if cfg.tracking_beam.receive_combining != "fixed_tracking_beam":
        raise ValueError("tracking baseline requires fixed coherent receive combining")
    if not math.isfinite(cfg.target.range_m) or cfg.target.range_m < 0.0:
        raise ValueError("target range must be finite and non-negative")
    if not math.isfinite(cfg.target.radial_velocity_mps):
        raise ValueError("target radial velocity must be finite")
    if cfg.waveform.scs_hz <= 0.0:
        raise ValueError("waveform spacing and resource blocks must be positive")
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in (
            cfg.waveform.n_rbs,
            cfg.waveform.fft_size,
            cfg.waveform.cp_samples,
            cfg.waveform.sensing_symbols,
        )
    ):
        raise ValueError("waveform sizes must be positive integers")
    if cfg.waveform.fft_size < cfg.waveform.occupied_subcarriers:
        raise ValueError("FFT size is smaller than the occupied subcarrier count")
    if cfg.waveform.fft_size % 2 or cfg.waveform.sensing_symbols % 2:
        raise ValueError("FFT size and sensing symbol count must be even")
    supported_windows = {"rectangular", "hann", "blackmanharris"}
    if cfg.waveform.range_window not in supported_windows:
        raise ValueError("unsupported range window")
    if cfg.waveform.doppler_window not in supported_windows:
        raise ValueError("unsupported Doppler window")
    delay_s = 2.0 * cfg.target.range_m / 299792458.0
    if delay_s >= cfg.waveform.cp_duration_s:
        raise ValueError("configured target delay exceeds the cyclic prefix")
    if math.isnan(cfg.noise.snr_db_per_port_at_beam_center):
        raise ValueError("per-port beam-center SNR cannot be NaN")
    if (
        not math.isfinite(cfg.noise.extra_noise_degradation_db)
        or cfg.noise.extra_noise_degradation_db < 0.0
    ):
        raise ValueError("extra noise degradation must be finite and non-negative")
    if not 0.0 < cfg.cfar.pfa_cell < 1.0:
        raise ValueError("CFAR cell Pfa must be between zero and one")
    cfar_sizes = (
        cfg.cfar.training_range,
        cfg.cfar.training_doppler,
        cfg.cfar.guard_range,
        cfg.cfar.guard_doppler,
    )
    if not all(_is_non_negative_integer(value) for value in cfar_sizes):
        raise ValueError("CFAR window sizes must be non-negative integers")
    if cfg.cfar.training_range == 0 and cfg.cfar.training_doppler == 0:
        raise ValueError("CFAR needs at least one training-cell direction")
    range_half_width = cfg.cfar.training_range + cfg.cfar.guard_range
    doppler_half_width = cfg.cfar.training_doppler + cfg.cfar.guard_doppler
    if 2 * range_half_width + 1 > cfg.waveform.occupied_subcarriers:
        raise ValueError("CFAR window does not fit the range dimension")
    if 2 * doppler_half_width + 1 > cfg.waveform.sensing_symbols:
        raise ValueError("CFAR window does not fit the Doppler dimension")
    matching_values = (
        cfg.matching.range_gate_bins,
        cfg.matching.doppler_gate_bins,
    )
    if not all(_is_non_negative_integer(value) for value in matching_values):
        raise ValueError("matching gates must be non-negative integers")
    if not 0.0 < cfg.evaluation.pd_target <= 1.0:
        raise ValueError("Pd target must be in (0, 1]")
    if not 0.0 <= cfg.evaluation.pf1_map_target < 1.0:
        raise ValueError("PF1 map target must be in [0, 1)")
    if not _is_non_negative_integer(cfg.monte_carlo.smoke_trials):
        raise ValueError("smoke trial count must be a non-negative integer")
    if (
        not isinstance(cfg.monte_carlo.evaluation_trials, int)
        or isinstance(cfg.monte_carlo.evaluation_trials, bool)
        or cfg.monte_carlo.evaluation_trials <= 0
    ):
        raise ValueError("evaluation trial count must be a positive integer")


def load_tracking_config(path: Path) -> TrackingSimulationConfig:
    """Load and validate the focused single-sector tracking PHY config."""

    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("configuration root must be a mapping")
    cfg = TrackingSimulationConfig(
        scenario=TrackingScenarioConfig(**_section(data, "scenario")),
        array=TrackingArrayConfig(**_section(data, "array")),
        tracking_beam=TrackingBeamConfig(**_section(data, "tracking_beam")),
        target=TrackedTargetConfig(**_section(data, "target")),
        waveform=TrackingWaveformConfig(**_section(data, "waveform")),
        noise=NoiseConfig(**_section(data, "noise")),
        cfar=TrackingCFARConfig(**_section(data, "cfar")),
        matching=MatchingConfig(**_section(data, "matching")),
        evaluation=EvaluationConfig(**_section(data, "evaluation")),
        monte_carlo=TrackingMonteCarloConfig(**_section(data, "monte_carlo")),
    )
    _validate_tracking(cfg)
    return cfg
