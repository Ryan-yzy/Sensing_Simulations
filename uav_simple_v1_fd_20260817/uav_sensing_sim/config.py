"""Physical configuration, geometry, axes, and sign conventions.

Local base-station coordinates
------------------------------
``+x`` is boresight, ``+y`` is positive horizontal azimuth, and ``+z`` is up.
Azimuth is measured from +x toward +y. Elevation is measured upward from the
horizontal plane. Positive radial velocity means that the target approaches
the base station; consequently its monostatic Doppler frequency is positive.

All dataclass field comments state the physical unit and meaning. Quantities
without a unit are explicitly described as counts, ratios, or identifiers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class HardwareImpairmentConfig:
    """Receiver oscillator and sampling-clock impairments.

    Positive CFO follows the positive target-Doppler convention. Residual SFO
    is measured after timing alignment at the first sensing symbol of a CPI.
    The Wiener linewidth is the Lorentzian 3 dB linewidth in hertz.
    """

    enabled: bool = False
    cfo_hz: float = 0.0
    cfo_initial_phase_rad: float = 0.0
    sfo_ppm: float = 0.0
    phase_noise_model: str = "wiener"
    phase_noise_linewidth_hz: float = 0.0
    phase_noise_initial_phase_rad: float = 0.0
    phase_noise_seed: int = 20260823
    fd_approximation: str = "cpe_phase_slope"


@dataclass(frozen=True)
class SimConfig:
    """Immutable simulation controls in SI units unless stated otherwise."""

    fc_hz: float = 4e9  # RF carrier frequency, hertz.
    scs_hz: float = 30e3  # Spacing between adjacent occupied subcarriers, hertz.
    n_prb: int = 273  # Number of occupied 12-subcarrier NR physical resource blocks.
    n_sc: int = 3276  # Number of contiguous sensing subcarriers (n_prb * 12).
    signal_engine: str = "td_ofdm"  # Received-grid engine: "fd_reference" or "td_ofdm".
    n_ofdm_fft: int = 4096  # OFDM modulation FFT length; independent of range display FFT.
    ofdm_fft_norm: str = "ortho"  # Unitary FFT contract preserving per-bin noise variance.
    n_cp_short: int = 288  # Normal-CP short prefix at 122.88 MHz, samples.
    n_cp_long: int = 352  # Normal-CP long prefix at 122.88 MHz, samples.
    cp_margin_samples: int = 0  # Reserved samples subtracted from the shortest usable CP.
    fractional_delay_method: str = "circular_fft"  # CP-valid single-path fractional delay backend.
    doppler_time_mode: str = "samplewise"  # Apply Doppler at every useful time-domain sample.
    td_symbol_chunk: int = 8  # Number of sensing symbols processed per TD working chunk.
    n_range_fft: int = 4096  # Range-IFFT length; excess bins are frequency zero padding.
    n_slots_cpi: int = 128  # Number of 0.5 ms slots in one beam's coherent processing interval.
    slot_s: float = 0.5e-3  # NR slot duration for 30 kHz SCS, seconds.
    n_slow: int = 256  # Slow-time samples per beam, two sensing symbols per slot.
    pri_s: float = 0.25e-3  # Effective interval between adjacent slow-time samples, seconds.
    n_doppler_fft: int = 256  # Doppler-FFT length; v1 uses no slow-time zero padding.
    n_rx_h: int = 4  # Number of horizontal receive elements in each UPA row.
    n_rx_v: int = 2  # Number of vertical receive rows; total receive elements are n_rx_h*n_rx_v.
    d_h_lambda: float = 0.5  # Horizontal element spacing divided by carrier wavelength.
    d_v_lambda: float = 0.8  # Vertical element spacing divided by carrier wavelength.
    n_angle_fft: int = 64  # Spatial-FFT length; samples beyond n_rx_h are zero padding.
    angle_window: str = "rect"  # Spatial-aperture window: "rect" or "hann".
    angle_grid_step_deg: float = 0.25  # Bartlett azimuth/elevation scan spacing, degrees.
    h_centers_deg: tuple[float, ...] = (-15.0, 15.0)  # Horizontal beam boresights, degrees.
    v_centers_deg: tuple[float, ...] = (12.0, 34.0, 56.0, 78.0)  # Vertical beam boresights, degrees.
    h_hpbw_deg: float = 30.0  # Nominal horizontal half-power beamwidth, degrees.
    v_hpbw_deg: float = 24.0  # Nominal vertical half-power beamwidth, degrees.
    cpi_starts_s: tuple[float, ...] = (0.0, 0.512)  # Absolute start time of each horizontal-beam CPI, seconds.
    beam_pattern: str = "rect"  # Ideal transmit-beam model: rectangular coverage or Gaussian power.
    amplitude_mode: str = "radar_equation"  # Default physical echo mode; "snr_controlled" is retained for sweeps.
    channel_model: str = "legacy_free_space"  # "legacy_free_space" or the Rel-19 minimal fixed-RCS channel.
    standard_version: str = "legacy"  # Traceability label; updated by minimal-channel profiles.
    bs_height_m: float = 25.0  # Global-coordinate base-station height, metres.
    channel_rcs_dbsm: float = -12.81  # Fixed RCS used only by the minimal Rel-19 channel, dBsm.
    shadow_fading_enabled: bool = False  # Enable a configured drop-level UMa-AV shadow value.
    shadow_fading_db: float = 0.0  # One shared monostatic SF realization for both legs, dB.
    tx_power_dbm: float = 37.0  # Total conducted sensing-symbol power across all occupied subcarriers, dBm.
    tx_peak_gain_dbi: float = 0.0  # Peak transmit antenna gain used by the reference radar equation, dBi.
    rx_element_gain_dbi: float = 0.0  # Gain of one receive element; receive-array gain is not included, dBi.
    noise_figure_db: float = 5.0  # Base-station receiver noise figure, dB.
    reference_temperature_k: float = 290.0  # Thermal-noise reference temperature, kelvin.
    system_loss_db: float = 0.0  # Aggregate implementation/feed loss in the monostatic link, dB.
    boltzmann_j_per_k: float = 1.380649e-23  # Exact Boltzmann constant, joule per kelvin.
    snr_in_db: float = 0.0  # Controlled-mode per-element, per-RE reference input SNR, dB.
    noise_var: float = 1.0  # Controlled-mode complex AWGN variance E{|W[p,k,m]|^2}.
    train_r: int = 8  # CA-CFAR training cells on each side in the range dimension.
    train_d: int = 6  # CA-CFAR training cells on each side in the Doppler dimension.
    guard_r: int = 2  # CA-CFAR guard cells on each side in the range dimension.
    guard_d: int = 1  # CA-CFAR guard cells on each side in the Doppler dimension.
    pfa_per_cut: float = 1e-7  # Designed false-alarm probability for one ideal exponential-noise CUT.
    pfa_map_target: float | None = None  # Optional empirical probability of any ROI false alarm.
    cfar_scale_override: float | None = None  # Multiplier on the nominal exponential CA-CFAR alpha.
    range_search_min_m: float = 0.0  # First physical range admitted to CFAR and peak extraction, metres.
    range_search_max_m: float = 250.0  # Last physical range admitted to CFAR and peak extraction, metres.
    range_window: str = "hann"  # Window across occupied subcarriers before range IFFT.
    doppler_window: str = "hann"  # Window across slow time before Doppler FFT.
    hardware: HardwareImpairmentConfig = field(
        default_factory=HardwareImpairmentConfig
    )
    seed: int = 20260817  # Seed for all NumPy random generators; dimensionless integer.
    c_mps: float = 299_792_458.0  # Vacuum propagation speed used for delay and wavelength, m/s.

    @property
    def n_rx(self) -> int:
        """Total number of flattened UPA receive elements."""

        return self.n_rx_h * self.n_rx_v


@dataclass(frozen=True)
class PositionMonteCarloConfig:
    """Controls for random-position, single-beam Monte Carlo experiments."""

    n_trials: int = 1000  # Number of independent target-present trials.
    n_noise_only_trials: int | None = None  # H0 trials; None reuses n_trials.
    master_seed: int = 20260818  # Root seed used to derive replayable trial seeds.
    waveform_seed: int = 20260819  # Seed for the one QPSK grid reused by every trial.
    range_min_m: float = 50.0  # Lower bound of the uniform target-range distribution, metres.
    range_max_m: float = 250.0  # Upper bound of the uniform target-range distribution, metres.
    fixed_velocity_mps: float = 15.0  # Fixed approaching radial velocity, metres per second.
    fixed_rcs_dbsm: float = -12.81  # Fixed target radar cross section, dBsm.
    fixed_target_phase_rad: float = 0.0  # Fixed target nuisance phase for position-only trials.
    beam_selection_mode: str = "uniform"  # Equal-probability sampling over configured beams.
    save_trial_rows: bool = True  # Whether the CLI writes position_mc_trials.csv.


@dataclass(frozen=True)
class Beam:
    """One independently processed horizontal/vertical transmit beam."""

    beam_id: str  # Stable identifier such as H0V1.
    h_id: int  # Horizontal-beam index; dimensionless.
    v_id: int  # Vertical-beam index and sensing-symbol offset; dimensionless.
    az_center_deg: float  # Beam boresight azimuth, degrees.
    el_center_deg: float  # Beam boresight elevation, degrees.
    az_hpbw_deg: float  # Horizontal half-power beamwidth, degrees.
    el_hpbw_deg: float  # Vertical half-power beamwidth, degrees.
    cpi_start_s: float  # Absolute start time of this beam's CPI, seconds.


@dataclass(frozen=True)
class Target:
    """Point-target truth at the scene reference time.

    ``rcs_dbsm`` drives the default physical radar-equation mode. ``snr_in_db``
    is only used by the explicit ``snr_controlled`` compatibility mode; ``None``
    then means to use :attr:`SimConfig.snr_in_db`.
    """

    range_m: float  # Monostatic slant range at scene reference time, metres.
    radial_velocity_mps: float  # Radial speed, m/s; positive means approaching.
    azimuth_deg: float  # Direction from +x toward +y, degrees.
    elevation_deg: float  # Direction above the local horizontal plane, degrees.
    rcs_dbsm: float = -12.81  # Radar cross section, dB relative to 1 square metre.
    snr_in_db: float | None = None  # Controlled-mode reference per-element, per-RE input SNR, dB.


@dataclass(frozen=True)
class Detection:
    """One local range-Doppler peak with joint azimuth/elevation estimates."""

    beam_id: str  # Beam in which this peak was estimated.
    range_bin: int  # Zero-based range-IFFT bin index.
    doppler_bin: int  # Zero-based shifted Doppler-FFT bin index.
    range_m: float  # Range-axis value at range_bin, metres.
    radial_velocity_mps: float  # Velocity-axis value at doppler_bin, m/s; approaching is positive.
    azimuth_deg: float  # Horizontal spatial-FFT estimate, degrees.
    elevation_deg: float  # UPA Bartlett elevation estimate, degrees.
    power: float  # Noncoherent mean receive-element power at the RD cell, arbitrary power units.


def default_config() -> SimConfig:
    """Return the backward-compatible previous free-space UAV configuration."""

    return SimConfig()


def minimal_rcs_config(*, fc_hz: float = 6e9, shadow_fading_db: float = 0.0) -> SimConfig:
    """Return a Rel-19 UMa-AV fixed-RCS configuration for the existing pipeline."""

    return replace(
        SimConfig(),
        fc_hz=fc_hz,
        channel_model="tr38901_uma_av_fixed_rcs",
        standard_version="3GPP TR 38.901 V19.4.0",
        channel_rcs_dbsm=-12.81,
        shadow_fading_enabled=not math.isclose(shadow_fading_db, 0.0),
        shadow_fading_db=shadow_fading_db,
        tx_power_dbm=56.0 if math.isclose(fc_hz, 6e9) else 37.0,
    )


def validate_config(cfg: SimConfig) -> None:
    """Reject inconsistent sampling, transform, beam, noise, or CFAR settings."""

    if cfg.n_sc != cfg.n_prb * 12:
        raise ValueError("n_sc must equal n_prb * 12")
    if cfg.signal_engine not in {"fd_reference", "td_ofdm"}:
        raise ValueError("signal_engine must be 'fd_reference' or 'td_ofdm'")
    if cfg.n_ofdm_fft < cfg.n_sc:
        raise ValueError("n_ofdm_fft must be at least n_sc")
    if cfg.ofdm_fft_norm != "ortho":
        raise ValueError("ofdm_fft_norm must be 'ortho'")
    if active_subcarrier_indices(cfg).size != np.unique(
        active_subcarrier_indices(cfg)
    ).size:
        raise ValueError("active subcarrier bins must be unique in n_ofdm_fft")
    if cfg.n_cp_short < 1 or cfg.n_cp_long < cfg.n_cp_short:
        raise ValueError("CP lengths must be positive and n_cp_long >= n_cp_short")
    if cfg.n_cp_long >= cfg.n_ofdm_fft:
        raise ValueError("CP lengths must be shorter than n_ofdm_fft")
    if not 0 <= cfg.cp_margin_samples < cfg.n_cp_short:
        raise ValueError("cp_margin_samples must be smaller than n_cp_short")
    if cfg.fractional_delay_method != "circular_fft":
        raise ValueError("fractional_delay_method must be 'circular_fft'")
    if cfg.doppler_time_mode != "samplewise":
        raise ValueError("doppler_time_mode must be 'samplewise'")
    if cfg.td_symbol_chunk < 1:
        raise ValueError("td_symbol_chunk must be positive")
    hardware = cfg.hardware
    if not isinstance(hardware.enabled, bool):
        raise ValueError("hardware.enabled must be boolean")
    for name, value in {
        "cfo_hz": hardware.cfo_hz,
        "cfo_initial_phase_rad": hardware.cfo_initial_phase_rad,
        "sfo_ppm": hardware.sfo_ppm,
        "phase_noise_linewidth_hz": hardware.phase_noise_linewidth_hz,
        "phase_noise_initial_phase_rad": hardware.phase_noise_initial_phase_rad,
    }.items():
        if not math.isfinite(value):
            raise ValueError(f"hardware {name} must be finite")
    if hardware.phase_noise_linewidth_hz < 0.0:
        raise ValueError("hardware phase-noise linewidth must be nonnegative")
    if hardware.phase_noise_model != "wiener":
        raise ValueError("hardware phase_noise_model must be 'wiener'")
    if not isinstance(hardware.phase_noise_seed, int) or isinstance(
        hardware.phase_noise_seed, bool
    ):
        raise ValueError("hardware phase_noise_seed must be a nonnegative integer")
    if hardware.phase_noise_seed < 0:
        raise ValueError("hardware phase_noise_seed must be a nonnegative integer")
    if hardware.fd_approximation != "cpe_phase_slope":
        raise ValueError("hardware fd_approximation must be 'cpe_phase_slope'")
    if cfg.n_range_fft < cfg.n_sc:
        raise ValueError("n_range_fft must be at least n_sc")
    if cfg.n_slow != 2 * cfg.n_slots_cpi:
        raise ValueError("n_slow must contain two samples per slot")
    if cfg.n_doppler_fft < cfg.n_slow:
        raise ValueError("n_doppler_fft must be at least n_slow")
    if not math.isclose(cfg.pri_s, cfg.slot_s / 2.0, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("pri_s must equal half the slot duration")
    if cfg.n_rx_h < 1 or cfg.n_rx_v < 1 or cfg.n_angle_fft < cfg.n_rx_h:
        raise ValueError("angle FFT must be at least as large as the receive array")
    if cfg.d_h_lambda <= 0.0 or cfg.d_v_lambda <= 0.0:
        raise ValueError("horizontal and vertical element spacings must be positive")
    if cfg.angle_grid_step_deg <= 0.0:
        raise ValueError("angle_grid_step_deg must be positive")
    if len(cfg.h_centers_deg) != len(cfg.cpi_starts_s):
        raise ValueError("one CPI start is required per horizontal beam")
    if cfg.h_hpbw_deg <= 0.0 or cfg.v_hpbw_deg <= 0.0:
        raise ValueError("beam widths must be positive")
    if cfg.beam_pattern not in {"rect", "gaussian"}:
        raise ValueError("beam_pattern must be 'rect' or 'gaussian'")
    if cfg.amplitude_mode not in {"radar_equation", "snr_controlled"}:
        raise ValueError("amplitude_mode must be 'radar_equation' or 'snr_controlled'")
    if cfg.channel_model not in {
        "legacy_free_space",
        "tr38901_uma_av_fixed_rcs",
    }:
        raise ValueError(
            "channel_model must be 'legacy_free_space' or "
            "'tr38901_uma_av_fixed_rcs'"
        )
    if not isinstance(cfg.standard_version, str) or not cfg.standard_version:
        raise ValueError("standard_version must be a nonempty string")
    if not math.isfinite(cfg.bs_height_m):
        raise ValueError("bs_height_m must be finite")
    if not math.isfinite(cfg.channel_rcs_dbsm):
        raise ValueError("channel_rcs_dbsm must be finite")
    if not isinstance(cfg.shadow_fading_enabled, bool):
        raise ValueError("shadow_fading_enabled must be boolean")
    if not math.isfinite(cfg.shadow_fading_db):
        raise ValueError("shadow_fading_db must be finite")
    if not cfg.shadow_fading_enabled and not math.isclose(cfg.shadow_fading_db, 0.0):
        raise ValueError(
            "shadow_fading_db must be zero when shadow_fading_enabled is false"
        )
    if cfg.noise_var <= 0.0:
        raise ValueError("noise_var must be positive")
    if cfg.reference_temperature_k <= 0.0 or cfg.boltzmann_j_per_k <= 0.0:
        raise ValueError("thermal-noise temperature and Boltzmann constant must be positive")
    if not all(
        math.isfinite(value)
        for value in (
            cfg.tx_power_dbm,
            cfg.tx_peak_gain_dbi,
            cfg.rx_element_gain_dbi,
            cfg.noise_figure_db,
            cfg.system_loss_db,
        )
    ):
        raise ValueError("physical link-budget values must be finite")
    if not 0.0 < cfg.pfa_per_cut < 1.0:
        raise ValueError("pfa_per_cut must lie strictly between zero and one")
    if cfg.pfa_map_target is not None and not 0.0 < cfg.pfa_map_target < 1.0:
        raise ValueError("pfa_map_target must lie strictly between zero and one")
    if cfg.cfar_scale_override is not None and cfg.cfar_scale_override <= 0.0:
        raise ValueError("cfar_scale_override must be positive")
    if not math.isfinite(cfg.range_search_min_m) or cfg.range_search_min_m < 0.0:
        raise ValueError("range_search_min_m must be finite and nonnegative")
    if not math.isfinite(cfg.range_search_max_m):
        raise ValueError("range_search_max_m must be finite")
    if cfg.range_search_max_m <= cfg.range_search_min_m:
        raise ValueError("range_search_max_m must exceed range_search_min_m")
    safe_range_m = (
        effective_cp_safe_range_m(cfg)
        if cfg.signal_engine == "td_ofdm"
        else cp_safe_range_m(cfg)
    )
    if cfg.range_search_max_m > safe_range_m + 1e-9:
        qualifier = "effective CP-safe range" if cfg.signal_engine == "td_ofdm" else "CP-safe range"
        raise ValueError(f"range_search_max_m must not exceed the {qualifier}")
    for value in (cfg.train_r, cfg.train_d, cfg.guard_r, cfg.guard_d):
        if value < 0:
            raise ValueError("CFAR training and guard sizes cannot be negative")
    r_margin = cfg.train_r + cfg.guard_r
    d_margin = cfg.train_d + cfg.guard_d
    if cfg.n_range_fft <= 2 * r_margin or cfg.n_doppler_fft <= 2 * d_margin:
        raise ValueError("FFT maps are too small for the configured CFAR stencil")
    for name, value in {
        "range_window": cfg.range_window,
        "doppler_window": cfg.doppler_window,
        "angle_window": cfg.angle_window,
    }.items():
        if value not in {"hann", "rect"}:
            raise ValueError(f"{name} must be 'hann' or 'rect'")


def validate_position_monte_carlo_config(mc_cfg: PositionMonteCarloConfig) -> None:
    """Reject invalid random-position experiment controls."""

    if not isinstance(mc_cfg.n_trials, int) or isinstance(mc_cfg.n_trials, bool):
        raise ValueError("n_trials must be an integer")
    if mc_cfg.n_trials < 1:
        raise ValueError("n_trials must be positive")
    if mc_cfg.n_noise_only_trials is not None:
        if not isinstance(mc_cfg.n_noise_only_trials, int) or isinstance(
            mc_cfg.n_noise_only_trials, bool
        ):
            raise ValueError("n_noise_only_trials must be an integer when provided")
        if mc_cfg.n_noise_only_trials < 1:
            raise ValueError("n_noise_only_trials must be positive when provided")
    if not isinstance(mc_cfg.master_seed, int) or isinstance(mc_cfg.master_seed, bool):
        raise ValueError("master_seed must be a nonnegative integer")
    if mc_cfg.master_seed < 0:
        raise ValueError("master_seed must be a nonnegative integer")
    if not isinstance(mc_cfg.waveform_seed, int) or isinstance(mc_cfg.waveform_seed, bool):
        raise ValueError("waveform_seed must be a nonnegative integer")
    if mc_cfg.waveform_seed < 0:
        raise ValueError("waveform_seed must be a nonnegative integer")
    if not math.isfinite(mc_cfg.range_min_m) or mc_cfg.range_min_m <= 0.0:
        raise ValueError("range_min_m must be finite and positive")
    if not math.isfinite(mc_cfg.range_max_m):
        raise ValueError("range_max_m must be finite")
    if mc_cfg.range_max_m <= mc_cfg.range_min_m:
        raise ValueError("range_max_m must be greater than range_min_m")
    if not math.isfinite(mc_cfg.fixed_velocity_mps):
        raise ValueError("fixed_velocity_mps must be finite")
    if not math.isfinite(mc_cfg.fixed_rcs_dbsm):
        raise ValueError("fixed_rcs_dbsm must be finite")
    if not math.isfinite(mc_cfg.fixed_target_phase_rad):
        raise ValueError("fixed_target_phase_rad must be finite")
    if mc_cfg.beam_selection_mode != "uniform":
        raise ValueError("beam_selection_mode must be 'uniform'")


def active_subcarrier_bins(cfg: SimConfig) -> np.ndarray:
    """Return contiguous signed integer OFDM bins from ``-K/2`` to ``K/2-1``."""

    return np.arange(-cfg.n_sc // 2, cfg.n_sc // 2, dtype=np.int64)


def active_subcarrier_indices(cfg: SimConfig) -> np.ndarray:
    """Return active signed bins mapped into natural ``n_ofdm_fft`` order."""

    return np.mod(active_subcarrier_bins(cfg), cfg.n_ofdm_fft).astype(np.int64)


def ofdm_sample_rate_hz(cfg: SimConfig) -> float:
    """Return the time-domain OFDM complex sample rate in samples per second."""

    return float(cfg.n_ofdm_fft * cfg.scs_hz)


def cp_samples_for_sensing_symbol(beam: Beam, slow_index: int, cfg: SimConfig) -> int:
    """Return NR-like long/short CP length for one of the two sensing symbols."""

    if not 0 <= slow_index < cfg.n_slow:
        raise IndexError("slow_index is outside the sensing CPI")
    nr_symbol_index = beam.v_id + (7 if slow_index % 2 else 0)
    return cfg.n_cp_long if nr_symbol_index % 7 == 0 else cfg.n_cp_short


def cp_safe_range_m(cfg: SimConfig) -> float:
    """Return the maximum two-way range protected by the shortest usable CP."""

    usable_cp_samples = cfg.n_cp_short - cfg.cp_margin_samples
    return cfg.c_mps * usable_cp_samples / (2.0 * ofdm_sample_rate_hz(cfg))


def sfo_max_timing_drift_samples(cfg: SimConfig) -> float:
    """Return worst residual sampling-clock drift over one sensing CPI."""

    if not cfg.hardware.enabled or cfg.hardware.sfo_ppm == 0.0:
        return 0.0
    sample_rate_hz = ofdm_sample_rate_hz(cfg)
    final_sample_time_s = (
        (cfg.n_slow - 1) * cfg.pri_s
        + (cfg.n_ofdm_fft - 1) / sample_rate_hz
    )
    return abs(cfg.hardware.sfo_ppm) * 1e-6 * sample_rate_hz * final_sample_time_s


def effective_cp_safe_range_m(cfg: SimConfig) -> float:
    """Return CP-safe range after reserving residual-SFO timing drift."""

    usable_samples = (
        cfg.n_cp_short
        - cfg.cp_margin_samples
        - sfo_max_timing_drift_samples(cfg)
    )
    return max(0.0, cfg.c_mps * usable_samples / (2.0 * ofdm_sample_rate_hz(cfg)))


def range_search_mask(cfg: SimConfig, axes: dict[str, np.ndarray]) -> np.ndarray:
    """Return the one-dimensional physical range ROI shared by CFAR and Pfa."""

    ranges = np.asarray(axes["range_m"])
    return (ranges >= cfg.range_search_min_m) & (ranges <= cfg.range_search_max_m)


def derived_axes(cfg: SimConfig) -> dict[str, np.ndarray]:
    """Build all physical axes once so plots and estimators use identical grids."""

    wavelength_m = cfg.c_mps / cfg.fc_hz  # Carrier wavelength lambda=c/fc, metres.
    # Integer FFT-bin frequencies shared by the FD oracle and TD OFDM mapper.
    f_sc_hz = active_subcarrier_bins(cfg).astype(np.float64) * cfg.scs_hz
    # Relative time inside one beam CPI; absolute CPI start only updates target range.
    slow_time_s = np.arange(cfg.n_slow, dtype=np.float64) * cfg.pri_s
    # Monostatic range corresponding to delay n/(N_range_fft*Delta_f): R=c*tau/2.
    range_m = (
        np.arange(cfg.n_range_fft, dtype=np.float64)
        * cfg.c_mps
        / (2.0 * cfg.n_range_fft * cfg.scs_hz)
    )
    # fftshift places zero Doppler at index n_doppler_fft//2.
    doppler_hz = np.fft.fftshift(np.fft.fftfreq(cfg.n_doppler_fft, d=cfg.pri_s))
    # Monostatic relation f_D=2*v/lambda, hence v=f_D*lambda/2.
    velocity_mps = doppler_hz * wavelength_m / 2.0
    # Cycles per receive-element index for the shifted spatial FFT.
    spatial_frequency = np.fft.fftshift(np.fft.fftfreq(cfg.n_angle_fft, d=1.0))
    return {
        "wavelength_m": np.asarray(wavelength_m),
        "f_sc_hz": f_sc_hz,
        "slow_time_s": slow_time_s,
        "range_m": range_m,
        "doppler_hz": doppler_hz,
        "velocity_mps": velocity_mps,
        "spatial_frequency": spatial_frequency,
    }


def build_beams(cfg: SimConfig) -> list[Beam]:
    """Construct H0V0 through H1V3 with independent CPI timestamps."""

    beams: list[Beam] = []
    for h_id, (azimuth, cpi_start) in enumerate(zip(cfg.h_centers_deg, cfg.cpi_starts_s)):
        for v_id, elevation in enumerate(cfg.v_centers_deg):
            beams.append(
                Beam(
                    beam_id=f"H{h_id}V{v_id}",
                    h_id=h_id,
                    v_id=v_id,
                    az_center_deg=azimuth,
                    el_center_deg=elevation,
                    az_hpbw_deg=cfg.h_hpbw_deg,
                    el_hpbw_deg=cfg.v_hpbw_deg,
                    cpi_start_s=cpi_start,
                )
            )
    return beams


def slow_times_for_beam(beam: Beam, cfg: SimConfig) -> np.ndarray:
    """Return 256 absolute sensing-symbol times for one vertical beam, seconds."""

    symbol_s = cfg.slot_s / 14.0  # Equal-symbol approximation; normal-CP differences are ignored.
    slot_indices = np.arange(cfg.n_slots_cpi, dtype=np.float64)
    first = beam.cpi_start_s + slot_indices * cfg.slot_s + beam.v_id * symbol_s
    second = first + 7.0 * symbol_s
    times = np.empty(cfg.n_slow, dtype=np.float64)
    times[0::2] = first
    times[1::2] = second
    return times


def beam_contains(beam: Beam, target: Target) -> bool:
    """Return whether a point target lies inside an ideal rectangular beam."""

    return (
        abs(target.azimuth_deg - beam.az_center_deg) <= beam.az_hpbw_deg / 2.0
        and abs(target.elevation_deg - beam.el_center_deg) <= beam.el_hpbw_deg / 2.0
    )


def ideal_beam_voltage_gain(beam: Beam, target: Target, mode: str = "rect") -> float:
    """Return dimensionless voltage gain; its squared magnitude is power gain."""

    if mode == "rect":
        return 1.0 if beam_contains(beam, target) else 0.0
    if mode == "gaussian":
        daz = (target.azimuth_deg - beam.az_center_deg) / beam.az_hpbw_deg
        dele = (target.elevation_deg - beam.el_center_deg) / beam.el_hpbw_deg
        power_gain = 2.0 ** (-4.0 * (daz * daz + dele * dele))
        return math.sqrt(power_gain)
    raise ValueError(f"unsupported beam pattern: {mode}")


def make_target(
    range_m: float = 120.0,
    radial_velocity_mps: float = 15.0,
    azimuth_deg: float = -8.0,
    elevation_deg: float = 34.0,
    rcs_dbsm: float = -12.81,
    snr_in_db: float | None = None,
) -> Target:
    """Create a point target using explicit physical units and sign conventions."""

    return Target(
        range_m=range_m,
        radial_velocity_mps=radial_velocity_mps,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        rcs_dbsm=rcs_dbsm,
        snr_in_db=snr_in_db,
    )


def propagate_target(target: Target, t_abs_s: float) -> Target:
    """Propagate range by R(t)=R0-v_r*t while holding both angles fixed."""

    range_m = target.range_m - target.radial_velocity_mps * t_abs_s
    if range_m <= 0.0:
        raise ValueError("constant-radial-velocity propagation reached nonpositive range")
    return replace(target, range_m=range_m)
