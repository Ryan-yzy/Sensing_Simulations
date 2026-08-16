"""System-level calibration and deterministic simulation result helpers."""

import csv
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import SimulationConfig
from .detection import (
    ca_cfar_2d,
    cell_pfa_from_map_pfa,
    cfar_available_cell_count,
    cluster_detection_peaks,
    construct_range_doppler,
    estimate_spatial_angle,
)
from .propagation import simulate_sls
from .waveform import make_known_grid, simulate_echo, simulate_noise_grid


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
    """Run the reproducible SLS calibration and its conservative checks."""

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
    ideal_coupling_median = float(
        np.median(samples["ideal_coupling_loss_db"])
    )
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


def _cartesian_from_spherical(range_m, azimuth_deg, elevation_deg):
    azimuth = np.deg2rad(azimuth_deg)
    elevation = np.deg2rad(elevation_deg)
    return np.array(
        [
            range_m * np.cos(elevation) * np.cos(azimuth),
            range_m * np.cos(elevation) * np.sin(azimuth),
            range_m * np.sin(elevation),
        ],
        dtype=float,
    )


def run_snapshot(
    config: SimulationConfig,
    snr_db: float,
    aci_degradation_db: float = 0.0,
    range_m: float = 150.0,
    radial_velocity_mps: float = 20.0,
    azimuth_deg: float = 10.0,
    elevation_deg: float = 5.0,
    seed: Optional[int] = None,
    return_arrays: bool = False,
) -> Dict[str, object]:
    """Run one proposal-aligned PHY snapshot with a strict map-level P_F1."""

    random_seed = config.monte_carlo.seed if seed is None else seed
    grid = make_known_grid(config.waveform, random_seed)
    received = simulate_echo(
        grid,
        waveform=config.waveform,
        carrier_hz=config.scenario.carrier_hz,
        range_m=range_m,
        radial_velocity_mps=radial_velocity_mps,
        array_rows=config.antenna.array_rows,
        array_cols=config.antenna.array_cols,
        spacing_horizontal_lambda=config.antenna.spacing_horizontal_lambda,
        spacing_vertical_lambda=config.antenna.spacing_vertical_lambda,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        snr_db=snr_db,
        aci_degradation_db=aci_degradation_db,
        seed=random_seed + 1,
        sync_error_s=config.bistatic.sync_error_s,
    )
    rd = construct_range_doppler(
        received, grid, config.waveform, config.scenario.carrier_hz
    )
    available_cells = cfar_available_cell_count(
        rd["power"].shape,
        config.cfar.training_range,
        config.cfar.training_doppler,
        config.cfar.guard_range,
        config.cfar.guard_doppler,
    )
    cell_pfa = cell_pfa_from_map_pfa(config.cfar.pfa, available_cells)
    cfar = ca_cfar_2d(
        rd["power"],
        pfa=cell_pfa,
        training_range=config.cfar.training_range,
        training_doppler=config.cfar.training_doppler,
        guard_range=config.cfar.guard_range,
        guard_doppler=config.cfar.guard_doppler,
        looks=config.antenna.rx_ports,
    )
    clusters = cluster_detection_peaks(cfar["detections"], rd["power"])
    truth_range_index = int(np.argmin(np.abs(rd["range_axis_m"] - range_m)))
    truth_velocity_index = int(
        np.argmin(np.abs(rd["velocity_axis_mps"] - radial_velocity_mps))
    )
    matched_clusters = [
        cluster
        for cluster in clusters
        if abs(cluster["range_index"] - truth_range_index) <= 3
        and abs(cluster["doppler_index"] - truth_velocity_index) <= 3
    ]
    detected = bool(matched_clusters)
    selected = matched_clusters[0] if detected else (clusters[0] if clusters else None)
    estimate = None
    errors = None
    angle = None
    if selected is not None:
        doppler_index = selected["doppler_index"]
        range_index = selected["range_index"]
        port_values = rd["cube"][doppler_index, range_index, :]
        angle = estimate_spatial_angle(
            port_values,
            array_rows=config.antenna.array_rows,
            array_cols=config.antenna.array_cols,
            spacing_horizontal_lambda=config.antenna.spacing_horizontal_lambda,
            spacing_vertical_lambda=config.antenna.spacing_vertical_lambda,
            oversampling=32,
        )
        estimate = {
            "range_m": float(rd["range_axis_m"][range_index]),
            "radial_velocity_mps": float(
                rd["velocity_axis_mps"][doppler_index]
            ),
            "azimuth_deg": angle["azimuth_deg"],
            "elevation_deg": angle["elevation_deg"],
        }
        truth_xyz = _cartesian_from_spherical(
            range_m, azimuth_deg, elevation_deg
        )
        estimate_xyz = _cartesian_from_spherical(
            estimate["range_m"],
            estimate["azimuth_deg"],
            estimate["elevation_deg"],
        )
        errors = {
            "range_m": float(abs(estimate["range_m"] - range_m)),
            "radial_velocity_mps": float(
                abs(estimate["radial_velocity_mps"] - radial_velocity_mps)
            ),
            "azimuth_deg": float(abs(estimate["azimuth_deg"] - azimuth_deg)),
            "elevation_deg": float(
                abs(estimate["elevation_deg"] - elevation_deg)
            ),
            "horizontal_m": float(
                np.linalg.norm(estimate_xyz[:2] - truth_xyz[:2])
            ),
            "vertical_m": float(abs(estimate_xyz[2] - truth_xyz[2])),
        }
    warnings = []
    if config.antenna.spacing_horizontal_lambda > 0.5:
        warnings.append("horizontal_spatial_aliasing")
    if config.antenna.spacing_vertical_lambda > 0.5:
        warnings.append("vertical_spatial_aliasing")
    result = {
        "seed": int(random_seed),
        "snr_db": float(snr_db),
        "aci_degradation_db": float(aci_degradation_db),
        "truth": {
            "range_m": float(range_m),
            "radial_velocity_mps": float(radial_velocity_mps),
            "azimuth_deg": float(azimuth_deg),
            "elevation_deg": float(elevation_deg),
        },
        "detected": detected,
        "estimate": estimate,
        "errors": errors,
        "cfar": {
            "map_p_f1_target": float(config.cfar.pfa),
            "cell_pfa": float(cell_pfa),
            "available_cells": int(available_cells),
            "looks": int(cfar["looks"]),
            "alpha": float(cfar["alpha"]),
            "detected_cells": int(np.sum(cfar["detections"])),
            "detected_clusters": len(clusters),
            "unmatched_clusters": len(clusters) - (1 if detected else 0),
        },
        "processing": {
            "range_bin_m": rd["range_bin_m"],
            "velocity_bin_mps": rd["velocity_bin_mps"],
            "range_window": rd["range_window"],
            "doppler_window": rd["doppler_window"],
        },
        "warnings": warnings,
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
    config: SimulationConfig,
    seed: int,
    aci_degradation_db: float,
) -> int:
    grid = make_known_grid(config.waveform, seed)
    variance = float(10.0 ** (aci_degradation_db / 10.0))
    received = simulate_noise_grid(
        config.waveform,
        config.antenna.rx_ports,
        seed=seed + 1,
        variance=variance,
    )
    rd = construct_range_doppler(
        received, grid, config.waveform, config.scenario.carrier_hz
    )
    available_cells = cfar_available_cell_count(
        rd["power"].shape,
        config.cfar.training_range,
        config.cfar.training_doppler,
        config.cfar.guard_range,
        config.cfar.guard_doppler,
    )
    cell_pfa = cell_pfa_from_map_pfa(config.cfar.pfa, available_cells)
    cfar = ca_cfar_2d(
        rd["power"],
        pfa=cell_pfa,
        training_range=config.cfar.training_range,
        training_doppler=config.cfar.training_doppler,
        guard_range=config.cfar.guard_range,
        guard_doppler=config.cfar.guard_doppler,
        looks=config.antenna.rx_ports,
    )
    return len(cluster_detection_peaks(cfar["detections"], rd["power"]))


def aggregate_phy_metrics(target_results, target_free_cluster_counts):
    """Aggregate RAN1 P_F1 and P_F2 without collapsing their definitions."""

    target_results = list(target_results)
    target_free_cluster_counts = list(target_free_cluster_counts)
    trials = len(target_results)
    if trials == 0 or len(target_free_cluster_counts) != trials:
        raise ValueError("target and target-free trial lists must be non-empty and equal")
    detections = sum(bool(result["detected"]) for result in target_results)
    pd = detections / float(trials)
    pf1 = sum(count > 0 for count in target_free_cluster_counts) / float(trials)
    total_detected_clusters = sum(
        result["cfar"]["detected_clusters"] for result in target_results
    )
    unmatched_clusters = sum(
        result["cfar"]["unmatched_clusters"] for result in target_results
    )
    pf2 = (
        unmatched_clusters / float(total_detected_clusters)
        if total_detected_clusters
        else 0.0
    )
    matched_errors = [
        result["errors"]
        for result in target_results
        if result["detected"] and result["errors"] is not None
    ]

    error_percentiles = {}
    for name in (
        "horizontal_m",
        "vertical_m",
        "range_m",
        "radial_velocity_mps",
    ):
        values = [errors[name] for errors in matched_errors]
        error_percentiles[name] = {
            "median": float(np.median(values)) if values else None,
            "p95": float(np.percentile(values, 95)) if values else None,
        }
    enough_trials = trials >= 20
    checks = {
        "pd_at_least_0_95": pd >= 0.95 - 1e-12,
        "pf1_at_most_0_05": pf1 <= 0.05 + 1e-12,
        "pf2_at_most_0_05": pf2 <= 0.05 + 1e-12,
        "horizontal_p95_at_most_5_m": bool(
            error_percentiles["horizontal_m"]["p95"] is not None
            and error_percentiles["horizontal_m"]["p95"] <= 5.0
        ),
        "vertical_p95_at_most_8_m": bool(
            error_percentiles["vertical_m"]["p95"] is not None
            and error_percentiles["vertical_m"]["p95"] <= 8.0
        ),
        "velocity_p95_at_most_4_mps": bool(
            error_percentiles["radial_velocity_mps"]["p95"] is not None
            and error_percentiles["radial_velocity_mps"]["p95"] <= 4.0
        ),
    }
    return {
        "trials": trials,
        "trial_resolution": 1.0 / trials,
        "pd": float(pd),
        "pmiss": float(1.0 - pd),
        "pf1": float(pf1),
        "pf2": float(pf2),
        "matched_trials": len(matched_errors),
        "target_free_trials_with_detections": int(
            sum(count > 0 for count in target_free_cluster_counts)
        ),
        "unmatched_clusters": int(unmatched_clusters),
        "all_target_trial_clusters": int(total_detected_clusters),
        "errors": error_percentiles,
        "checks": checks,
        "kpi_status": "evaluated" if enough_trials else "insufficient_trials",
        "kpi_pass": bool(all(checks.values())) if enough_trials else None,
    }


def run_phy_monte_carlo(
    config: SimulationConfig,
    snr_db: float,
    aci_degradation_db: float = 0.0,
    trials: Optional[int] = None,
    range_m: float = 150.0,
    radial_velocity_mps: float = 20.0,
    azimuth_deg: float = 10.0,
    elevation_deg: float = 5.0,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate representative target and strict target-free trials."""

    trial_count = config.monte_carlo.phy_trials if trials is None else trials
    if trial_count <= 0:
        raise ValueError("PHY trial count must be positive")
    base_seed = config.monte_carlo.seed if seed is None else seed
    target_results = []
    target_free_clusters = []
    for trial_index in range(trial_count):
        target_seed = base_seed + 4 * trial_index
        target_results.append(
            run_snapshot(
                config,
                snr_db=snr_db,
                aci_degradation_db=aci_degradation_db,
                range_m=range_m,
                radial_velocity_mps=radial_velocity_mps,
                azimuth_deg=azimuth_deg,
                elevation_deg=elevation_deg,
                seed=target_seed,
            )
        )
        target_free_clusters.append(
            _target_free_cluster_count(
                config,
                seed=target_seed + 2,
                aci_degradation_db=aci_degradation_db,
            )
        )
    return {
        "snr_db": float(snr_db),
        "aci_degradation_db": float(aci_degradation_db),
        "truth": {
            "range_m": float(range_m),
            "radial_velocity_mps": float(radial_velocity_mps),
            "azimuth_deg": float(azimuth_deg),
            "elevation_deg": float(elevation_deg),
        },
        "metrics": aggregate_phy_metrics(
            target_results, target_free_clusters
        ),
        "warnings": sorted(
            {
                warning
                for result in target_results
                for warning in result["warnings"]
            }
        ),
    }
