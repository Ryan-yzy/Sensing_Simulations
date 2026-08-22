"""Reference calibration and tracking-stage detection simulations."""

import csv
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import SimulationConfig, TrackingSimulationConfig
from .detection import (
    beamform_channel_grid,
    ca_cfar_2d,
    cfar_available_cell_count,
    cluster_detection_peaks,
    construct_range_doppler,
    estimate_channel_grid,
    estimate_spatial_angle,
    range_doppler_port_values,
)
from .propagation import (
    SPEED_OF_LIGHT_MPS,
    TrackedPointTarget,
    array_relative_gain,
    sample_tracked_target_direction,
    simulate_sls,
    tracking_beam_weights,
)
from .waveform import (
    make_known_grid,
    noise_variances,
    simulate_echo,
    simulate_noise_grid,
    waveform_timing_metadata,
)


def empirical_cdf(values) -> Dict[str, object]:
    """Return deterministic 0--100 percentile points for finite samples."""

    samples = np.asarray(values, dtype=float).reshape(-1)
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("CDF samples must be non-empty and finite")
    percentile = np.arange(101, dtype=float)
    cdf_values = np.percentile(samples, percentile)
    return {
        "percentile": [int(value) for value in percentile],
        "value": [float(value) for value in cdf_values],
    }


def _read_reference(path: Path) -> Dict[str, object]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("reference CDF is empty")
    sheets = sorted({row["sheet"] for row in rows})
    hard_rows = [
        row
        for row in rows
        if row["sheet"] == "UMa, Step.1"
        and "one way pathloss" in row["chart_axis_title"].lower()
    ]
    if len(hard_rows) != 101:
        raise ValueError("unambiguous one-way pathloss reference is missing")
    median_row = next(row for row in hard_rows if int(row["percentile"]) == 50)
    proposal_rows = [
        row
        for row in rows
        if row["sheet"] == "Uma,Step 5"
        and "round trip pathloss" in row["chart_axis_title"].lower()
        and "beam steered towards st" in row["series_label"].lower()
    ]
    if len(proposal_rows) != 101:
        raise ValueError("proposal ideal-steering reference is missing")
    proposal_median = next(
        row for row in proposal_rows if int(row["percentile"]) == 50
    )
    return {
        "hard_check_sheet": "UMa, Step.1",
        "pathloss_median_db": float(median_row["zte_value"]),
        "proposal_figure_sheet": "Uma,Step 5",
        "ideal_coupling_median_db": float(proposal_median["zte_value"]),
        "reference_only_sheets": [
            sheet
            for sheet in sheets
            if sheet not in ("UMa, Step.1", "Uma,Step 5")
        ],
        "anomalies": sorted(
            {
                anomaly
                for row in rows
                for anomaly in row["anomaly"].split(";")
                if anomaly
            }
        ),
    }


def run_sls_calibration(
    config: SimulationConfig,
    reference_path: Path,
    count: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    """Run the reproducible R4 reference calibration checks."""

    sample_count = config.monte_carlo.sls_drops if count is None else count
    random_seed = config.monte_carlo.seed if seed is None else seed
    if sample_count <= 0:
        raise ValueError("calibration count must be positive")
    reference = _read_reference(reference_path)
    samples = simulate_sls(config, count=sample_count, seed=random_seed)
    curve_names = [
        "one_way_pathloss_db",
        "boresight_coupling_loss_db",
        "ideal_coupling_loss_db",
    ]
    curves = {name: empirical_cdf(samples[name]) for name in curve_names}
    monotonic = all(
        np.all(np.isfinite(curve["value"]))
        and np.all(np.diff(curve["value"]) >= 0.0)
        for curve in curves.values()
    )
    simulated_median = float(np.median(samples["one_way_pathloss_db"]))
    median_error = simulated_median - reference["pathloss_median_db"]
    ideal_coupling_median = float(np.median(samples["ideal_coupling_loss_db"]))
    ideal_coupling_error = (
        ideal_coupling_median - reference["ideal_coupling_median_db"]
    )
    steering_improvement = float(
        np.median(
            samples["boresight_coupling_loss_db"]
            - samples["ideal_coupling_loss_db"]
        )
    )
    checks = {
        "pathloss_median_error_db": float(median_error),
        "pathloss_median_within_5_db": bool(abs(median_error) <= 5.0),
        "ideal_coupling_median_error_db": float(ideal_coupling_error),
        "ideal_coupling_median_within_10_db": bool(
            abs(ideal_coupling_error) <= 10.0
        ),
        "ideal_steering_improvement_median_db": steering_improvement,
        "ideal_steering_at_least_20_db": bool(steering_improvement >= 20.0),
        "all_cdfs_finite_and_monotonic": bool(monotonic),
    }
    return {
        "sample_count": int(sample_count),
        "seed": int(random_seed),
        "reference": reference,
        "curves": curves,
        "checks": checks,
        "passed": bool(
            checks["pathloss_median_within_5_db"]
            and checks["ideal_coupling_median_within_10_db"]
            and checks["ideal_steering_at_least_20_db"]
            and checks["all_cdfs_finite_and_monotonic"]
        ),
    }


def _target_direction(
    config: TrackingSimulationConfig,
    rng: np.random.RandomState,
    target_azimuth_deg: Optional[float],
    target_elevation_deg: Optional[float],
) -> Dict[str, float]:
    if target_azimuth_deg is None and target_elevation_deg is None:
        return sample_tracked_target_direction(config, rng)
    if target_azimuth_deg is None or target_elevation_deg is None:
        raise ValueError("target azimuth and elevation must be supplied together")
    gain = array_relative_gain(
        target_azimuth_deg,
        target_elevation_deg,
        config.tracking_beam.azimuth_deg,
        config.tracking_beam.elevation_deg,
        config.array,
    )
    gain_db = 10.0 * np.log10(max(gain, 1e-15))
    if gain_db < config.tracking_beam.minimum_tx_relative_gain_db - 1e-12:
        raise ValueError("target direction is outside the configured tracking beam")
    return {
        "azimuth_deg": float(target_azimuth_deg),
        "elevation_deg": float(target_elevation_deg),
        "azimuth_offset_deg": float(
            target_azimuth_deg - config.tracking_beam.azimuth_deg
        ),
        "elevation_offset_deg": float(
            target_elevation_deg - config.tracking_beam.elevation_deg
        ),
        "tx_relative_gain": float(gain),
        "tx_relative_gain_db": float(gain_db),
    }


def _gain_region(relative_gain_db: float) -> str:
    if relative_gain_db >= -0.05:
        return "beam_center"
    if relative_gain_db >= -1.5:
        return "beam_middle"
    return "beam_edge"


def _matching_clusters(
    clusters,
    truth_range_index: int,
    truth_doppler_index: int,
    config: TrackingSimulationConfig,
):
    matched = []
    unmatched = []
    for cluster in clusters:
        inside = (
            abs(cluster["range_index"] - truth_range_index)
            <= config.matching.range_gate_bins
            and abs(cluster["doppler_index"] - truth_doppler_index)
            <= config.matching.doppler_gate_bins
        )
        (matched if inside else unmatched).append(cluster)
    return matched, unmatched


def run_snapshot(
    config: TrackingSimulationConfig,
    snr_db_per_port_at_beam_center: Optional[float] = None,
    extra_noise_degradation_db: Optional[float] = None,
    range_m: Optional[float] = None,
    radial_velocity_mps: Optional[float] = None,
    target_azimuth_deg: Optional[float] = None,
    target_elevation_deg: Optional[float] = None,
    seed: Optional[int] = None,
    return_arrays: bool = False,
) -> Dict[str, object]:
    """Run one fixed-beam, single-target tracking-stage PHY snapshot."""

    random_seed = config.monte_carlo.seed if seed is None else seed
    input_snr_db = (
        config.noise.snr_db_per_port_at_beam_center
        if snr_db_per_port_at_beam_center is None
        else snr_db_per_port_at_beam_center
    )
    degradation_db = (
        config.noise.extra_noise_degradation_db
        if extra_noise_degradation_db is None
        else extra_noise_degradation_db
    )
    target_range_m = config.target.range_m if range_m is None else range_m
    target_velocity_mps = (
        config.target.radial_velocity_mps
        if radial_velocity_mps is None
        else radial_velocity_mps
    )
    rng = np.random.RandomState(random_seed)
    direction = _target_direction(
        config, rng, target_azimuth_deg, target_elevation_deg
    )
    target = TrackedPointTarget(
        range_m=float(target_range_m),
        radial_velocity_mps=float(target_velocity_mps),
        azimuth_deg=direction["azimuth_deg"],
        elevation_deg=direction["elevation_deg"],
    )
    beam = config.tracking_beam
    weights = tracking_beam_weights(
        beam.azimuth_deg, beam.elevation_deg, config.array
    )
    rx_relative_gain = array_relative_gain(
        target.azimuth_deg,
        target.elevation_deg,
        beam.azimuth_deg,
        beam.elevation_deg,
        config.array,
    )
    rx_relative_gain_db = 10.0 * np.log10(max(rx_relative_gain, 1e-15))
    coherent_center_gain_db = 10.0 * np.log10(config.array.rx_ports)
    effective_snr_db = (
        input_snr_db
        + coherent_center_gain_db
        + direction["tx_relative_gain_db"]
        + rx_relative_gain_db
        - degradation_db
    )

    grid = make_known_grid(config.waveform, random_seed)
    received = simulate_echo(
        grid,
        waveform=config.waveform,
        carrier_hz=config.scenario.carrier_hz,
        range_m=target.range_m,
        radial_velocity_mps=target.radial_velocity_mps,
        array_rows=config.array.rows,
        array_cols=config.array.cols,
        spacing_horizontal_lambda=config.array.spacing_horizontal_lambda,
        spacing_vertical_lambda=config.array.spacing_vertical_lambda,
        azimuth_deg=target.azimuth_deg,
        elevation_deg=target.elevation_deg,
        snr_db_per_port_at_beam_center=input_snr_db,
        extra_noise_degradation_db=degradation_db,
        tx_relative_gain=direction["tx_relative_gain"],
        complex_amplitude=target.complex_amplitude,
        seed=random_seed + 1,
    )
    channel = estimate_channel_grid(received, grid)
    beamformed_channel = beamform_channel_grid(channel, weights)
    rd = construct_range_doppler(
        beamformed_channel, config.waveform, config.scenario.carrier_hz
    )
    available_cells = cfar_available_cell_count(
        rd["power"].shape,
        config.cfar.training_range,
        config.cfar.training_doppler,
        config.cfar.guard_range,
        config.cfar.guard_doppler,
    )
    cfar = ca_cfar_2d(
        rd["power"],
        pfa=config.cfar.pfa_cell,
        training_range=config.cfar.training_range,
        training_doppler=config.cfar.training_doppler,
        guard_range=config.cfar.guard_range,
        guard_doppler=config.cfar.guard_doppler,
    )
    clusters = cluster_detection_peaks(cfar["detections"], rd["power"])
    truth_range_index = int(np.argmin(np.abs(rd["range_axis_m"] - target.range_m)))
    truth_doppler_index = int(
        np.argmin(np.abs(rd["velocity_axis_mps"] - target.radial_velocity_mps))
    )
    matched_clusters, unmatched_clusters = _matching_clusters(
        clusters, truth_range_index, truth_doppler_index, config
    )
    detected = bool(matched_clusters)
    selected = matched_clusters[0] if detected else None
    detection_peak = None
    if selected is not None:
        detection_peak = {
            "range_index": int(selected["range_index"]),
            "doppler_index": int(selected["doppler_index"]),
            "range_m": float(rd["range_axis_m"][selected["range_index"]]),
            "radial_velocity_mps": float(
                rd["velocity_axis_mps"][selected["doppler_index"]]
            ),
            "power": float(selected["power"]),
        }

    timing = waveform_timing_metadata(
        config.waveform,
        config.scenario.carrier_hz,
        target.radial_velocity_mps,
    )
    warnings_list = list(timing["warnings"])
    if config.array.spacing_horizontal_lambda > 0.5:
        warnings_list.append("horizontal_spatial_aliasing_diagnostic_only")
    if config.array.spacing_vertical_lambda > 0.5:
        warnings_list.append("vertical_spatial_aliasing_diagnostic_only")

    spatial_diagnostic = None
    if return_arrays and beam.spatial_fft_diagnostic and selected is not None:
        port_values = range_doppler_port_values(
            channel,
            config.waveform,
            selected["doppler_index"],
            selected["range_index"],
        )
        spatial_diagnostic = estimate_spatial_angle(
            port_values,
            array_rows=config.array.rows,
            array_cols=config.array.cols,
            spacing_horizontal_lambda=config.array.spacing_horizontal_lambda,
            spacing_vertical_lambda=config.array.spacing_vertical_lambda,
            oversampling=32,
        )

    result = {
        "seed": int(random_seed),
        "snr_db_per_port_at_beam_center": float(input_snr_db),
        "extra_noise_degradation_db": float(degradation_db),
        "effective_snr_db": float(effective_snr_db),
        "truth": {
            "range_m": target.range_m,
            "radial_velocity_mps": target.radial_velocity_mps,
            "azimuth_deg": target.azimuth_deg,
            "elevation_deg": target.elevation_deg,
            "range_index": truth_range_index,
            "doppler_index": truth_doppler_index,
        },
        "tracking_beam": {
            "azimuth_deg": beam.azimuth_deg,
            "elevation_deg": beam.elevation_deg,
            "target_direction_mode": beam.target_direction_mode,
            "azimuth_offset_deg": direction["azimuth_offset_deg"],
            "elevation_offset_deg": direction["elevation_offset_deg"],
            "tx_relative_gain": direction["tx_relative_gain"],
            "tx_relative_gain_db": direction["tx_relative_gain_db"],
            "rx_relative_gain": float(rx_relative_gain),
            "rx_relative_gain_db": float(rx_relative_gain_db),
            "coherent_center_gain_db": float(coherent_center_gain_db),
            "gain_region": _gain_region(direction["tx_relative_gain_db"]),
        },
        "detected": detected,
        "detection_peak": detection_peak,
        "spatial_diagnostic": spatial_diagnostic,
        "cfar": {
            "pfa_cell": float(config.cfar.pfa_cell),
            "available_cells": int(available_cells),
            "looks": 1,
            "alpha": float(cfar["alpha"]),
            "detected_cells": int(np.sum(cfar["detections"])),
            "detected_clusters": len(clusters),
            "matched_clusters": len(matched_clusters),
            "unmatched_clusters": len(unmatched_clusters),
        },
        "processing": {
            "model": "fast_post_fft_single_path_narrowband_array",
            "range_bin_m": rd["range_bin_m"],
            "velocity_bin_mps": rd["velocity_bin_mps"],
            "range_window": rd["range_window"],
            "doppler_window": rd["doppler_window"],
            "cp_duration_s": float(config.waveform.cp_duration_s),
            "target_delay_s": float(2.0 * target.range_m / SPEED_OF_LIGHT_MPS),
            "symbol_times_s": [float(value) for value in timing["symbol_times_s"]],
            "slow_time_sampling_interval_s": timing[
                "slow_time_sampling_interval_s"
            ],
            "coherent_processing_time_s": timing["coherent_processing_time_s"],
            "doppler_bin_hz": timing["doppler_bin_hz"],
            "unambiguous_doppler_hz": timing["unambiguous_doppler_hz"],
            "unambiguous_velocity_mps": timing["unambiguous_velocity_mps"],
            "normalized_doppler": timing["normalized_doppler"],
            "matching_range_gate_bins": config.matching.range_gate_bins,
            "matching_doppler_gate_bins": config.matching.doppler_gate_bins,
            "matching_range_gate_m": float(
                config.matching.range_gate_bins * rd["range_bin_m"]
            ),
            "matching_velocity_gate_mps": float(
                config.matching.doppler_gate_bins * rd["velocity_bin_mps"]
            ),
        },
        "warnings": sorted(set(warnings_list)),
    }
    if return_arrays:
        result["_arrays"] = {
            "power": rd["power"],
            "threshold": cfar["threshold"],
            "detections": cfar["detections"],
            "range_axis_m": rd["range_axis_m"],
            "velocity_axis_mps": rd["velocity_axis_mps"],
        }
    return result


def _target_free_cluster_count(
    config: TrackingSimulationConfig,
    grid_seed: int,
    noise_seed: int,
    snr_db_per_port_at_beam_center: float,
    extra_noise_degradation_db: float,
    weights: np.ndarray,
) -> int:
    grid = make_known_grid(config.waveform, grid_seed)
    variance = noise_variances(
        snr_db_per_port_at_beam_center, extra_noise_degradation_db
    )["total"]
    received = simulate_noise_grid(
        config.waveform,
        config.array.rx_ports,
        seed=noise_seed,
        variance=variance,
    )
    channel = estimate_channel_grid(received, grid)
    beamformed_channel = beamform_channel_grid(channel, weights)
    rd = construct_range_doppler(
        beamformed_channel, config.waveform, config.scenario.carrier_hz
    )
    cfar = ca_cfar_2d(
        rd["power"],
        pfa=config.cfar.pfa_cell,
        training_range=config.cfar.training_range,
        training_doppler=config.cfar.training_doppler,
        guard_range=config.cfar.guard_range,
        guard_doppler=config.cfar.guard_doppler,
    )
    return len(cluster_detection_peaks(cfar["detections"], rd["power"]))


def _wilson_bounds(successes: int, trials: int) -> Dict[str, float]:
    """Return one-sided 95% Wilson lower and upper probability bounds."""

    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("invalid binomial counts")
    z = 1.6448536269514722
    probability = successes / float(trials)
    denominator = 1.0 + z * z / trials
    center = (probability + z * z / (2.0 * trials)) / denominator
    radius = z * np.sqrt(
        probability * (1.0 - probability) / trials
        + z * z / (4.0 * trials * trials)
    ) / denominator
    return {
        "lower": float(max(0.0, center - radius)),
        "upper": float(min(1.0, center + radius)),
    }


def aggregate_phy_metrics(
    target_results,
    target_free_cluster_counts,
    config: TrackingSimulationConfig,
) -> Dict[str, object]:
    """Aggregate detection and map false-alarm metrics with distinct denominators."""

    target_results = list(target_results)
    target_free_cluster_counts = list(target_free_cluster_counts)
    trials = len(target_results)
    if trials == 0 or len(target_free_cluster_counts) != trials:
        raise ValueError("target and target-free trial lists must be non-empty and equal")
    detections = sum(bool(result["detected"]) for result in target_results)
    target_free_maps_with_detections = sum(
        count > 0 for count in target_free_cluster_counts
    )
    target_maps_with_false_clusters = sum(
        result["cfar"]["unmatched_clusters"] > 0 for result in target_results
    )
    total_target_clusters = sum(
        result["cfar"]["detected_clusters"] for result in target_results
    )
    total_false_target_clusters = sum(
        result["cfar"]["unmatched_clusters"] for result in target_results
    )
    total_false_empty_clusters = sum(target_free_cluster_counts)
    pd = detections / float(trials)
    pf1_map = target_free_maps_with_detections / float(trials)
    pf2_map = target_maps_with_false_clusters / float(trials)
    pd_bounds = _wilson_bounds(detections, trials)
    pf1_bounds = _wilson_bounds(target_free_maps_with_detections, trials)
    pf2_bounds = _wilson_bounds(target_maps_with_false_clusters, trials)

    gain_regions = {}
    for region in ("beam_center", "beam_middle", "beam_edge"):
        region_results = [
            result
            for result in target_results
            if result["tracking_beam"]["gain_region"] == region
        ]
        gain_regions[region] = {
            "trials": len(region_results),
            "pd": (
                float(np.mean([result["detected"] for result in region_results]))
                if region_results
                else None
            ),
        }
    tx_gain_samples = [
        result["tracking_beam"]["tx_relative_gain_db"]
        for result in target_results
    ]
    enough_trials = trials >= config.monte_carlo.evaluation_trials
    checks = {
        "pd_95_lower_at_least_target": bool(
            pd_bounds["lower"] >= config.evaluation.pd_target
        ),
        "pf1_map_95_upper_at_most_target": bool(
            pf1_bounds["upper"] <= config.evaluation.pf1_map_target
        ),
    }
    return {
        "trials": trials,
        "trial_resolution": 1.0 / trials,
        "pd": float(pd),
        "pmiss": float(1.0 - pd),
        "pf1_map": float(pf1_map),
        "pf2_map": float(pf2_map),
        "false_clusters_per_empty_map": float(
            total_false_empty_clusters / float(trials)
        ),
        "false_clusters_per_target_map": float(
            total_false_target_clusters / float(trials)
        ),
        "detected_cluster_fraction_false": float(
            total_false_target_clusters / float(total_target_clusters)
            if total_target_clusters
            else 0.0
        ),
        "confidence_95": {
            "pd_lower": pd_bounds["lower"],
            "pf1_map_upper": pf1_bounds["upper"],
            "pf2_map_upper": pf2_bounds["upper"],
        },
        "target_free_trials_with_detections": int(
            target_free_maps_with_detections
        ),
        "target_trials_with_false_clusters": int(
            target_maps_with_false_clusters
        ),
        "false_clusters_in_target_maps": int(total_false_target_clusters),
        "all_target_trial_clusters": int(total_target_clusters),
        "pd_by_tx_gain_region": gain_regions,
        "tx_relative_gain_db_cdf": empirical_cdf(tx_gain_samples),
        "checks": checks,
        "kpi_status": "evaluated" if enough_trials else "insufficient_trials",
        "kpi_pass": bool(all(checks.values())) if enough_trials else None,
    }


def run_phy_monte_carlo(
    config: TrackingSimulationConfig,
    snr_db_per_port_at_beam_center: Optional[float] = None,
    extra_noise_degradation_db: Optional[float] = None,
    trials: Optional[int] = None,
    range_m: Optional[float] = None,
    radial_velocity_mps: Optional[float] = None,
    target_azimuth_deg: Optional[float] = None,
    target_elevation_deg: Optional[float] = None,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate matched target and target-free trials through the same chain."""

    trial_count = config.monte_carlo.smoke_trials if trials is None else trials
    if trial_count <= 0:
        raise ValueError("PHY trial count must be positive")
    base_seed = config.monte_carlo.seed if seed is None else seed
    input_snr_db = (
        config.noise.snr_db_per_port_at_beam_center
        if snr_db_per_port_at_beam_center is None
        else snr_db_per_port_at_beam_center
    )
    degradation_db = (
        config.noise.extra_noise_degradation_db
        if extra_noise_degradation_db is None
        else extra_noise_degradation_db
    )
    weights = tracking_beam_weights(
        config.tracking_beam.azimuth_deg,
        config.tracking_beam.elevation_deg,
        config.array,
    )
    target_results = []
    target_free_clusters = []
    for trial_index in range(trial_count):
        target_seed = base_seed + 4 * trial_index
        target_results.append(
            run_snapshot(
                config,
                snr_db_per_port_at_beam_center=input_snr_db,
                extra_noise_degradation_db=degradation_db,
                range_m=range_m,
                radial_velocity_mps=radial_velocity_mps,
                target_azimuth_deg=target_azimuth_deg,
                target_elevation_deg=target_elevation_deg,
                seed=target_seed,
            )
        )
        target_free_clusters.append(
            _target_free_cluster_count(
                config,
                grid_seed=target_seed,
                noise_seed=target_seed + 2,
                snr_db_per_port_at_beam_center=input_snr_db,
                extra_noise_degradation_db=degradation_db,
                weights=weights,
            )
        )
    return {
        "snr_db_per_port_at_beam_center": float(input_snr_db),
        "extra_noise_degradation_db": float(degradation_db),
        "target_direction_mode": config.tracking_beam.target_direction_mode,
        "metrics": aggregate_phy_metrics(
            target_results, target_free_clusters, config
        ),
        "warnings": sorted(
            {
                warning
                for result in target_results
                for warning in result["warnings"]
            }
        ),
    }
