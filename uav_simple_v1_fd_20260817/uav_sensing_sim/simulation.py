"""Scene orchestration, multi-target estimation, association, scans, and sweeps."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import (
    Beam,
    Detection,
    SimConfig,
    Target,
    build_beams,
    default_config,
    derived_axes,
    ideal_beam_voltage_gain,
    make_target,
    propagate_target,
    validate_config,
)
from .model import (
    actual_re_snr_db,
    make_qpsk_reference,
    noise_power_per_re,
    reference_re_snr_db,
    reference_received_power_w,
    simulate_fd_echo_multi,
    simulate_target_component,
    target_reference_voltage_magnitude,
)
from .processing import (
    ca_cfar_2d,
    cfar_valid_cut_count,
    detections_from_peaks,
    estimate_angles_bartlett,
    estimate_channel,
    extract_local_peaks,
    extract_spatial_snapshot,
    make_rd_power,
    processing_window,
    range_doppler_cube,
)


def _target_tuple(targets: Target | Sequence[Target]) -> tuple[Target, ...]:
    """Normalize a single target or a target sequence to a non-empty tuple."""

    if isinstance(targets, Target):
        return (targets,)
    target_tuple = tuple(targets)
    if not target_tuple:
        raise ValueError("a scene must contain at least one target")
    if not all(isinstance(target, Target) for target in target_tuple):
        raise TypeError("every scene item must be a Target")
    return target_tuple


def _power_ratio_db(numerator: float, denominator: float) -> float:
    """Return a power ratio in dB, preserving zero as negative infinity."""

    if numerator < 0.0 or denominator <= 0.0:
        raise ValueError("power ratios require a nonnegative numerator and positive denominator")
    if numerator == 0.0:
        return float("-inf")
    return 10.0 * math.log10(numerator / denominator)


def expected_rd_noise_power(cfg: SimConfig) -> float:
    """Return expected noise power in one RD bin of one receive element."""

    range_window = processing_window(cfg.range_window, cfg.n_sc).astype(np.float64)
    doppler_window = processing_window(cfg.doppler_window, cfg.n_slow).astype(
        np.float64
    )
    return float(
        noise_power_per_re(cfg)
        * np.sum(range_window**2)
        / cfg.n_range_fft**2
        * np.sum(doppler_window**2)
    )


def _build_snr_diagnostics(
    cfg: SimConfig,
    beam: Beam,
    targets: tuple[Target, ...],
    X: np.ndarray,
    phases_rad: tuple[float, ...],
    snr_overrides_db: Sequence[float | None],
    axes: dict[str, np.ndarray],
    P_RD: np.ndarray,
    threshold: np.ndarray,
    cfar_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute the five requested per-target SNR/SINR/CFAR diagnostics."""

    target_cells = [
        (
            int(np.argmin(np.abs(axes["range_m"] - target.range_m))),
            int(
                np.argmin(
                    np.abs(axes["velocity_mps"] - target.radial_velocity_mps)
                )
            ),
        )
        for target in targets
    ]
    snapshots: list[list[np.ndarray]] = [
        [np.zeros(cfg.n_rx, dtype=np.complex64) for _ in targets]
        for _ in targets
    ]
    for component_index, (target, phase_rad, override_db) in enumerate(
        zip(targets, phases_rad, snr_overrides_db)
    ):
        Y_component = simulate_target_component(
            cfg,
            beam,
            target,
            X,
            phase_rad=phase_rad,
            snr_in_db=override_db,
        )
        H_component = estimate_channel(Y_component, X)
        RD_component = range_doppler_cube(H_component, cfg)
        for cell_index, (range_bin, doppler_bin) in enumerate(target_cells):
            snapshots[component_index][cell_index] = extract_spatial_snapshot(
                RD_component, range_bin, doppler_bin
            )

    rd_noise_power = expected_rd_noise_power(cfg)
    n_train = (
        (2 * (cfg.train_r + cfg.guard_r) + 1)
        * (2 * (cfg.train_d + cfg.guard_d) + 1)
        - (2 * cfg.guard_r + 1) * (2 * cfg.guard_d + 1)
    )
    cfar_alpha = n_train * (cfg.pfa_per_cut ** (-1.0 / n_train) - 1.0)
    rows: list[dict[str, Any]] = []
    for target_index, (target, override_db, cell) in enumerate(
        zip(targets, snr_overrides_db, target_cells)
    ):
        range_bin, doppler_bin = cell
        signal_snapshot = snapshots[target_index][target_index]
        other_snapshot = np.zeros(cfg.n_rx, dtype=np.complex64)
        for component_index in range(len(targets)):
            if component_index != target_index:
                other_snapshot += snapshots[component_index][target_index]
        signal_power = float(np.mean(np.abs(signal_snapshot) ** 2))
        leakage_power = float(np.mean(np.abs(other_snapshot) ** 2))
        beam_gain = ideal_beam_voltage_gain(beam, target, cfg.beam_pattern)
        snr_re_ref_db = reference_re_snr_db(cfg, target, override_db)
        background_power = float(threshold[range_bin, doppler_bin] / cfar_alpha)
        observed_cut_power = float(P_RD[range_bin, doppler_bin])
        reference_power_per_re = target_reference_voltage_magnitude(
            cfg, target, override_db
        ) ** 2
        rows.append(
            {
                "target_index": target_index,
                "amplitude_mode": cfg.amplitude_mode,
                "range_bin": range_bin,
                "doppler_bin": doppler_bin,
                "reference_received_power_w_total": (
                    reference_received_power_w(cfg, target)
                    if cfg.amplitude_mode == "radar_equation"
                    else None
                ),
                "reference_signal_power_per_re": reference_power_per_re,
                "noise_power_per_re": noise_power_per_re(cfg),
                "beam_voltage_gain": beam_gain,
                "snr_re_ref_db": snr_re_ref_db,
                "snr_re_beam_db": actual_re_snr_db(snr_re_ref_db, beam_gain),
                "isolated_target_rd_power": signal_power,
                "expected_noise_rd_power": rd_noise_power,
                "other_target_leakage_power": leakage_power,
                "snr_rd_db": _power_ratio_db(signal_power, rd_noise_power),
                "sinr_rd_db": _power_ratio_db(
                    signal_power, rd_noise_power + leakage_power
                ),
                "observed_cut_power": observed_cut_power,
                "cfar_background_power": background_power,
                "gamma_cfar_db": _power_ratio_db(
                    observed_cut_power, background_power
                ),
                "cfar_detected_at_truth_cell": bool(
                    cfar_mask[range_bin, doppler_bin]
                ),
            }
        )
    return rows


def run_one_beam_drop(
    cfg: SimConfig,
    beam: Beam,
    target: Target | Sequence[Target],
    X: np.ndarray,
    rng: np.random.Generator,
    *,
    snr_in_db: float | None = None,
    keep_intermediates: bool = True,
) -> dict[str, Any]:
    """Generate and independently process one beam containing one or more targets.

    ``snr_in_db`` is retained as a legacy override and applies to every target
    when supplied. New multi-target scenes should normally set
    ``Target.snr_in_db`` separately for each target.
    """

    targets = _target_tuple(target)
    beam_gains = tuple(
        ideal_beam_voltage_gain(beam, scene_target, cfg.beam_pattern)
        for scene_target in targets
    )
    overrides = [snr_in_db] * len(targets) if snr_in_db is not None else [None] * len(targets)
    phases = tuple(
        float(value) for value in rng.uniform(0.0, 2.0 * np.pi, len(targets))
    )
    Y = simulate_fd_echo_multi(
        cfg,
        beam,
        targets,
        X,
        rng,
        noise_enabled=True,
        phases_rad=phases,
        snr_overrides_db=overrides,
    )
    H = estimate_channel(Y, X)
    RD = range_doppler_cube(H, cfg)
    P_RD = make_rd_power(RD)
    mask, threshold = ca_cfar_2d(P_RD, cfg)
    peaks = extract_local_peaks(mask, P_RD)
    axes = derived_axes(cfg)
    detections = detections_from_peaks(RD, P_RD, peaks, beam, axes, cfg)
    strongest_detection = detections[0] if detections else None
    snr_diagnostics = _build_snr_diagnostics(
        cfg,
        beam,
        targets,
        X,
        phases,
        overrides,
        axes,
        P_RD,
        threshold,
        mask,
    )

    angle_spectra: list[np.ndarray] = []
    angle_azimuth_axes_deg: list[np.ndarray] = []
    angle_elevation_axes_deg: list[np.ndarray] = []
    if keep_intermediates:
        for detection in detections:
            snapshot = extract_spatial_snapshot(
                RD, detection.range_bin, detection.doppler_bin
            )
            _, _, spectrum, azimuth_axis_deg, elevation_axis_deg = (
                estimate_angles_bartlett(snapshot, beam, cfg)
            )
            angle_spectra.append(spectrum)
            angle_azimuth_axes_deg.append(azimuth_axis_deg)
            angle_elevation_axes_deg.append(elevation_axis_deg)

    result: dict[str, Any] = {
        "detected": bool(detections),
        "target_signal_present": any(gain > 0.0 for gain in beam_gains),
        "target_signal_present_by_target": tuple(gain > 0.0 for gain in beam_gains),
        "beam_gain_voltage": beam_gains[0] if len(beam_gains) == 1 else max(beam_gains),
        "beam_gains_voltage": beam_gains,
        "beam": beam,
        "target": targets[0],  # Backward-compatible single-target alias.
        "targets": targets,
        "detection": strongest_detection,  # Backward-compatible strongest alias.
        "detections": detections,
        "snr_diagnostics": snr_diagnostics,
        "peaks": [(d.range_bin, d.doppler_bin) for d in detections],
        "cfar_detection_cell_count": int(np.count_nonzero(mask)),
        "intermediate_shapes": {
            "X": tuple(X.shape),
            "Y": tuple(Y.shape),
            "H": tuple(H.shape),
            "RD": tuple(RD.shape),
            "P_RD": tuple(P_RD.shape),
        },
    }
    if keep_intermediates:
        result.update(
            {
                "X": X,
                "Y": Y,
                "H": H,
                "RD": RD,
                "P_RD": P_RD,
                "threshold": threshold,
                "cfar_mask": mask,
                "angle_spectra": angle_spectra,
                "angle_azimuth_axes_deg": angle_azimuth_axes_deg,
                "angle_elevation_axes_deg": angle_elevation_axes_deg,
                "angle_spectrum": angle_spectra[0] if angle_spectra else None,
                "angle_azimuth_axis_deg": (
                    angle_azimuth_axes_deg[0] if angle_azimuth_axes_deg else None
                ),
                "angle_elevation_axis_deg": (
                    angle_elevation_axes_deg[0] if angle_elevation_axes_deg else None
                ),
                "axes": axes,
            }
        )
    return result


def run_single_target_demo(
    cfg: SimConfig | None = None, *, keep_intermediates: bool = True
) -> dict[str, Any]:
    """Run the deterministic v1-compatible H0V1 target at 120 m and +15 m/s."""

    cfg = default_config() if cfg is None else cfg
    validate_config(cfg)
    rng = np.random.default_rng(cfg.seed)
    beam = next(item for item in build_beams(cfg) if item.beam_id == "H0V1")
    target = make_target()
    X = make_qpsk_reference(rng, cfg)
    result = run_one_beam_drop(
        cfg, beam, target, X, rng, keep_intermediates=keep_intermediates
    )
    result["cfg"] = cfg
    return result


def default_multi_targets() -> tuple[Target, Target]:
    """Return two resolvable H0V1 targets whose strengths follow range and RCS."""

    return (
        make_target(120.0, +15.0, -8.0, 34.0),
        make_target(185.0, -11.0, -22.0, 32.0),
    )


def associate_detections_to_targets(
    detections: Sequence[Detection],
    targets: Sequence[Target],
    *,
    range_gate_m: float = 3.05,
    velocity_gate_mps: float = 1.17,
) -> dict[str, Any]:
    """Perform gated one-to-one range/velocity association using Hungarian assignment.

    Angle is reported as an error after association but is not part of the cost,
    because four receive elements provide much coarser and SNR-dependent angular
    resolution than the range-Doppler grid.
    """

    target_list = tuple(targets)
    detection_list = tuple(detections)
    if range_gate_m <= 0.0 or velocity_gate_mps <= 0.0:
        raise ValueError("association gates must be positive")
    if not target_list or not detection_list:
        return {
            "matches": [],
            "missed_target_indices": list(range(len(target_list))),
            "false_detection_indices": list(range(len(detection_list))),
        }
    invalid_cost = 1e9
    cost = np.full((len(target_list), len(detection_list)), invalid_cost, dtype=np.float64)
    for target_index, truth in enumerate(target_list):
        for detection_index, estimate in enumerate(detection_list):
            range_error_m = estimate.range_m - truth.range_m
            velocity_error_mps = estimate.radial_velocity_mps - truth.radial_velocity_mps
            if abs(range_error_m) <= range_gate_m and abs(velocity_error_mps) <= velocity_gate_mps:
                cost[target_index, detection_index] = (
                    (range_error_m / range_gate_m) ** 2
                    + (velocity_error_mps / velocity_gate_mps) ** 2
                )
    target_indices, detection_indices = linear_sum_assignment(cost)
    matches: list[dict[str, float | int]] = []
    matched_targets: set[int] = set()
    matched_detections: set[int] = set()
    for target_index, detection_index in zip(target_indices, detection_indices):
        if cost[target_index, detection_index] >= invalid_cost:
            continue
        truth = target_list[target_index]
        estimate = detection_list[detection_index]
        matches.append(
            {
                "target_index": int(target_index),
                "detection_index": int(detection_index),
                "range_error_m": estimate.range_m - truth.range_m,
                "velocity_error_mps": estimate.radial_velocity_mps - truth.radial_velocity_mps,
                "azimuth_error_deg": estimate.azimuth_deg - truth.azimuth_deg,
                "elevation_error_deg": estimate.elevation_deg - truth.elevation_deg,
            }
        )
        matched_targets.add(int(target_index))
        matched_detections.add(int(detection_index))
    matches.sort(key=lambda item: int(item["target_index"]))
    return {
        "matches": matches,
        "missed_target_indices": [i for i in range(len(target_list)) if i not in matched_targets],
        "false_detection_indices": [i for i in range(len(detection_list)) if i not in matched_detections],
    }


def run_multi_target_demo(
    cfg: SimConfig | None = None, *, keep_intermediates: bool = True
) -> dict[str, Any]:
    """Run and associate two resolvable targets within the H0V1 beam."""

    cfg = default_config() if cfg is None else cfg
    validate_config(cfg)
    rng = np.random.default_rng(cfg.seed + 200)
    beam = next(item for item in build_beams(cfg) if item.beam_id == "H0V1")
    targets = default_multi_targets()
    X = make_qpsk_reference(rng, cfg)
    result = run_one_beam_drop(
        cfg, beam, targets, X, rng, keep_intermediates=keep_intermediates
    )
    result["cfg"] = cfg
    result["association"] = associate_detections_to_targets(result["detections"], targets)
    return result


def run_eight_beam_scan(
    cfg: SimConfig,
    target: Target | Sequence[Target],
    rng: np.random.Generator,
    *,
    keep_intermediates: bool = False,
) -> list[dict[str, Any]]:
    """Process eight beams independently; only compact detection results are fused."""

    validate_config(cfg)
    targets = _target_tuple(target)
    X = make_qpsk_reference(rng, cfg)
    results: list[dict[str, Any]] = []
    for beam in build_beams(cfg):
        propagated = tuple(propagate_target(item, beam.cpi_start_s) for item in targets)
        scene: Target | Sequence[Target] = propagated[0] if len(propagated) == 1 else propagated
        results.append(
            run_one_beam_drop(
                cfg, beam, scene, X, rng, keep_intermediates=keep_intermediates
            )
        )
    return results


def evaluate_detection(
    result: dict[str, Any], *, range_gate_m: float = 3.05, velocity_gate_mps: float = 1.17
) -> dict[str, bool]:
    """Evaluate the strongest detection against the first target for v1 sweeps."""

    detection = result["detection"]
    target = result["target"]
    if detection is None:
        return {"detected": False, "correct_gate": False}
    correct = (
        abs(detection.range_m - target.range_m) <= range_gate_m
        and abs(detection.radial_velocity_mps - target.radial_velocity_mps) <= velocity_gate_mps
    )
    return {"detected": True, "correct_gate": bool(correct)}


def run_snr_sweep(
    cfg: SimConfig, snr_grid_db: Iterable[float], n_trials: int
) -> list[dict[str, float | int]]:
    """Smoke-test detection versus the documented reference per-RE input SNR."""

    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    cfg = replace(cfg, amplitude_mode="snr_controlled")
    validate_config(cfg)
    beam = next(item for item in build_beams(cfg) if item.beam_id == "H0V1")
    target = make_target(azimuth_deg=beam.az_center_deg, elevation_deg=beam.el_center_deg)
    noise_only_target = replace(target, azimuth_deg=60.0, elevation_deg=0.0)
    axes = derived_axes(cfg)
    rows: list[dict[str, float | int]] = []
    for snr_index, snr_db in enumerate(snr_grid_db):
        rng = np.random.default_rng(cfg.seed + 1000 + snr_index)
        correct_count = 0
        exact_bin_count = 0
        noise_false_maps = 0
        noise_false_cuts = 0
        valid_cuts = cfar_valid_cut_count((cfg.n_range_fft, cfg.n_doppler_fft), cfg)
        expected_r = int(np.argmin(np.abs(axes["range_m"] - target.range_m)))
        expected_d = int(np.argmin(np.abs(axes["velocity_mps"] - target.radial_velocity_mps)))
        for _ in range(n_trials):
            X = make_qpsk_reference(rng, cfg)
            target_result = run_one_beam_drop(
                cfg, beam, target, X, rng, snr_in_db=float(snr_db), keep_intermediates=False
            )
            correct_count += int(evaluate_detection(target_result)["correct_gate"])
            detection = target_result["detection"]
            if detection is not None:
                exact_bin_count += int(
                    detection.range_bin == expected_r and detection.doppler_bin == expected_d
                )
            noise_result = run_one_beam_drop(
                cfg, beam, noise_only_target, X, rng, snr_in_db=float(snr_db), keep_intermediates=False
            )
            false_cut_count = noise_result["cfar_detection_cell_count"]
            noise_false_cuts += false_cut_count
            noise_false_maps += int(false_cut_count > 0)
        rows.append(
            {
                "snr_in_db": float(snr_db),
                "n_trials": n_trials,
                "pd_correct_gate": correct_count / n_trials,
                "correct_bin_rate": exact_bin_count / n_trials,
                "noise_false_map_rate": noise_false_maps / n_trials,
                "empirical_pfa_per_cut": noise_false_cuts / (n_trials * valid_cuts),
            }
        )
    return rows
