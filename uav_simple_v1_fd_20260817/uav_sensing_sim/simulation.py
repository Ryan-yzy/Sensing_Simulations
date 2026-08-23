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
    cp_safe_range_m,
    default_config,
    derived_axes,
    effective_cp_safe_range_m,
    ideal_beam_voltage_gain,
    make_target,
    propagate_target,
    range_search_mask,
    validate_config,
)
from .impairments import (
    apply_frequency_domain_impairments,
    frequency_domain_impairment_terms,
    hardware_impairment_metadata,
)
from .model import (
    actual_re_snr_db,
    build_target_channel_realization,
    make_qpsk_reference,
    noise_power_per_re,
    reference_re_snr_db,
    reference_received_power_w,
    simulate_fd_echo_multi,
    target_reference_voltage_magnitude,
)
from .processing import (
    ca_cfar_2d,
    cfar_threshold_factor,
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
from .time_channel import ReceivedGrid, simulate_td_echo_multi


def _target_tuple(targets: Target | Sequence[Target]) -> tuple[Target, ...]:
    """Normalize a target or sequence; an empty tuple is an explicit H0 scene."""

    if isinstance(targets, Target):
        return (targets,)
    target_tuple = tuple(targets)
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
    component_Y_active: Sequence[np.ndarray],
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
    if len(component_Y_active) != len(targets):
        raise ValueError("component_Y_active must contain one cube per target")
    for component_index, Y_component in enumerate(component_Y_active):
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
    cfar_alpha = cfar_threshold_factor(cfg)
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
                "signal_engine": cfg.signal_engine,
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


def simulate_received_grid(
    cfg: SimConfig,
    beam: Beam,
    targets: Sequence[Target],
    X: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_enabled: bool = True,
    phases_rad: Sequence[float] | None = None,
    snr_overrides_db: Sequence[float | None] | None = None,
    return_components: bool = False,
    impairment_rng: np.random.Generator | None = None,
    return_impairment_intermediates: bool = False,
) -> ReceivedGrid:
    """Route one scene through the selected FD oracle or TD OFDM engine."""

    if cfg.signal_engine == "td_ofdm":
        return simulate_td_echo_multi(
            cfg,
            beam,
            targets,
            X,
            rng,
            noise_enabled=noise_enabled,
            phases_rad=phases_rad,
            snr_overrides_db=snr_overrides_db,
            return_components=return_components,
            impairment_rng=impairment_rng,
            return_impairment_intermediates=return_impairment_intermediates,
        )
    if cfg.signal_engine == "fd_reference":
        output = simulate_fd_echo_multi(
            cfg,
            beam,
            targets,
            X,
            rng,
            noise_enabled=noise_enabled,
            phases_rad=phases_rad,
            snr_overrides_db=snr_overrides_db,
            return_components=return_components,
        )
        if return_components:
            Y_active, components = output
        else:
            Y_active = output
            components = None
        impairment_intermediates = None
        if cfg.hardware.enabled:
            impairment_rng = (
                np.random.default_rng(cfg.hardware.phase_noise_seed)
                if impairment_rng is None
                else impairment_rng
            )
            terms = frequency_domain_impairment_terms(cfg, beam, impairment_rng)
            if return_impairment_intermediates:
                impairment_intermediates = {
                    "ideal_Y_active": Y_active.copy(),
                    "receiver_phasor": terms.phasor.copy(),
                    "cfo_phase_rad": terms.cfo_phase_rad.copy(),
                    "phase_noise_rad": terms.phase_noise_rad.copy(),
                    "sfo_phase_rad": terms.sfo_phase_rad.copy(),
                }
            Y_active = apply_frequency_domain_impairments(Y_active, terms)
            if components is not None:
                components = tuple(
                    apply_frequency_domain_impairments(component, terms)
                    for component in components
                )
        return ReceivedGrid(
            Y_active=Y_active,
            component_Y_active=components,
            engine_name="fd_reference",
            noise_power_per_re=float(noise_power_per_re(cfg)),
            impairment_metadata=hardware_impairment_metadata(cfg, "fd_reference"),
            impairment_intermediates=impairment_intermediates,
        )
    raise ValueError(f"unsupported signal engine: {cfg.signal_engine}")


def run_one_beam_drop(
    cfg: SimConfig,
    beam: Beam,
    target: Target | Sequence[Target],
    X: np.ndarray,
    rng: np.random.Generator,
    *,
    snr_in_db: float | None = None,
    noise_enabled: bool = True,
    phases_rad: Sequence[float] | None = None,
    keep_intermediates: bool = True,
    impairment_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate and independently process one beam containing one or more targets.

    ``snr_in_db`` is retained as a legacy override and applies to every target
    when supplied. New multi-target scenes should normally set
    ``Target.snr_in_db`` separately for each target.
    """

    targets = _target_tuple(target)
    for scene_target in targets:
        if not cfg.range_search_min_m <= scene_target.range_m <= cfg.range_search_max_m:
            raise ValueError("every target range must lie inside the configured search ROI")
    beam_gains = tuple(
        ideal_beam_voltage_gain(beam, scene_target, cfg.beam_pattern)
        for scene_target in targets
    )
    overrides = [snr_in_db] * len(targets) if snr_in_db is not None else [None] * len(targets)
    phases = (
        tuple(float(value) for value in rng.uniform(0.0, 2.0 * np.pi, len(targets)))
        if phases_rad is None
        else tuple(float(value) for value in phases_rad)
    )
    if len(phases) != len(targets):
        raise ValueError("phases_rad must have one value per target")
    received = simulate_received_grid(
        cfg,
        beam,
        targets,
        X,
        rng,
        noise_enabled=noise_enabled,
        phases_rad=phases,
        snr_overrides_db=overrides,
        return_components=True,
        impairment_rng=impairment_rng,
        return_impairment_intermediates=(
            keep_intermediates and cfg.hardware.enabled
        ),
    )
    Y = received.Y_active
    H = estimate_channel(Y, X)
    RD = range_doppler_cube(H, cfg)
    P_RD = make_rd_power(RD)
    axes = derived_axes(cfg)
    search_mask = range_search_mask(cfg, axes)
    mask, threshold = ca_cfar_2d(P_RD, cfg, search_mask=search_mask)
    peaks = extract_local_peaks(mask, P_RD)
    detections = detections_from_peaks(RD, P_RD, peaks, beam, axes, cfg)
    strongest_detection = detections[0] if detections else None
    snr_diagnostics = _build_snr_diagnostics(
        cfg,
        beam,
        targets,
        X,
        received.component_Y_active or (),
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
        "beam_gain_voltage": (
            beam_gains[0] if len(beam_gains) == 1 else max(beam_gains, default=0.0)
        ),
        "beam_gains_voltage": beam_gains,
        "beam": beam,
        "target": targets[0] if targets else None,
        "targets": targets,
        "detection": strongest_detection,  # Backward-compatible strongest alias.
        "detections": detections,
        "snr_diagnostics": snr_diagnostics,
        "peaks": [(d.range_bin, d.doppler_bin) for d in detections],
        "cfar_detection_cell_count": int(np.count_nonzero(mask)),
        "cfar_valid_cut_count": cfar_valid_cut_count(
            P_RD.shape, cfg, search_mask=search_mask
        ),
        "any_false_alarm": bool(detections) if not targets else None,
        "signal_engine": received.engine_name,
        "channel_model": cfg.channel_model,
        "standard_version": cfg.standard_version,
        "channel_path_metadata": tuple(
            build_target_channel_realization(cfg, target).paths[0].metadata
            for target in targets
        ),
        "noise_power_per_re": received.noise_power_per_re,
        "cp_safe_range_m": cp_safe_range_m(cfg),
        "effective_cp_safe_range_m": effective_cp_safe_range_m(cfg),
        "hardware_impairments": received.impairment_metadata,
        "range_search_min_m": cfg.range_search_min_m,
        "range_search_max_m": cfg.range_search_max_m,
        "pfa_per_cut": cfg.pfa_per_cut,
        "pfa_map_target": cfg.pfa_map_target,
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
        if received.impairment_intermediates is not None:
            result["impairment_intermediates"] = (
                received.impairment_intermediates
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
    beams = build_beams(cfg)
    impairment_children = np.random.SeedSequence(
        cfg.hardware.phase_noise_seed
    ).spawn(len(beams))
    for beam, impairment_child in zip(beams, impairment_children):
        propagated = tuple(propagate_target(item, beam.cpi_start_s) for item in targets)
        scene: Target | Sequence[Target] = propagated[0] if len(propagated) == 1 else propagated
        results.append(
            run_one_beam_drop(
                cfg,
                beam,
                scene,
                X,
                rng,
                keep_intermediates=keep_intermediates,
                impairment_rng=np.random.default_rng(impairment_child),
            )
        )
    return results


def evaluate_detection(
    result: dict[str, Any], *, range_gate_m: float = 3.05, velocity_gate_mps: float = 1.17
) -> dict[str, bool]:
    """Count a hit when any local CFAR peak lies inside the truth RD gate."""

    detections = result.get("detections", ())
    target = result["target"]
    if target is None or not detections:
        return {"detected": False, "correct_gate": False}
    correct = any(
        abs(detection.range_m - target.range_m) <= range_gate_m
        and abs(detection.radial_velocity_mps - target.radial_velocity_mps)
        <= velocity_gate_mps
        for detection in detections
    )
    return {"detected": bool(detections), "correct_gate": bool(correct)}


def wilson_interval(successes: int, trials: int, z_score: float = 1.959963984540054) -> tuple[float, float]:
    """Return a two-sided Wilson binomial proportion confidence interval."""

    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("Wilson interval requires 0 <= successes <= trials and trials > 0")
    proportion = successes / trials
    z2 = z_score * z_score
    denominator = 1.0 + z2 / trials
    center = (proportion + z2 / (2.0 * trials)) / denominator
    radius = (
        z_score
        * math.sqrt(
            proportion * (1.0 - proportion) / trials + z2 / (4.0 * trials * trials)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def estimate_noise_only_pfa(
    cfg: SimConfig, *, n_trials: int, seed: int
) -> dict[str, Any]:
    """Measure empirical ROI map and CUT false alarms with explicit H0 scenes."""

    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    validate_config(cfg)
    beam = next(item for item in build_beams(cfg) if item.beam_id == "H0V1")
    X = make_qpsk_reference(np.random.default_rng(seed + 1), cfg)
    trial_seeds = np.random.SeedSequence(seed).spawn(n_trials)
    impairment_seeds = np.random.SeedSequence(seed + 7919).spawn(n_trials)
    false_maps = 0
    false_cuts = 0
    valid_cuts = 0
    for child_seed, impairment_seed in zip(trial_seeds, impairment_seeds):
        rng = np.random.default_rng(child_seed)
        result = run_one_beam_drop(
            cfg,
            beam,
            (),
            X,
            rng,
            keep_intermediates=False,
            impairment_rng=np.random.default_rng(impairment_seed),
        )
        count = result["cfar_detection_cell_count"]
        false_maps += int(count > 0)
        false_cuts += count
        valid_cuts = result["cfar_valid_cut_count"]
    confidence_interval = wilson_interval(false_maps, n_trials)
    empirical_cut = false_cuts / (n_trials * valid_cuts)
    theoretical_map = 1.0 - (1.0 - cfg.pfa_per_cut) ** valid_cuts
    return {
        "signal_engine": cfg.signal_engine,
        "n_trials": n_trials,
        "pfa_per_cut_design": cfg.pfa_per_cut,
        "theoretical_independent_pfa_map": theoretical_map,
        "empirical_pfa_map": false_maps / n_trials,
        "map_pfa_confidence_interval": confidence_interval,
        "empirical_pfa_per_cut": empirical_cut,
        "false_alarm_maps": false_maps,
        "false_alarm_cuts": false_cuts,
        "valid_cuts_per_map": valid_cuts,
        "cfar_scale_override": cfg.cfar_scale_override,
    }


def calibrate_cfar_scale(
    cfg: SimConfig,
    *,
    n_trials: int,
    seed: int,
    pfa_map_target: float | None = None,
    binary_iterations: int = 48,
) -> dict[str, Any]:
    """Calibrate one ROI-wide threshold multiplier from replayed H0 maps."""

    if n_trials < 1 or binary_iterations < 1:
        raise ValueError("calibration trials and binary_iterations must be positive")
    target = cfg.pfa_map_target if pfa_map_target is None else pfa_map_target
    if target is None or not 0.0 < target < 1.0:
        raise ValueError("pfa_map_target must lie strictly between zero and one")
    baseline_cfg = replace(cfg, cfar_scale_override=1.0, pfa_map_target=target)
    validate_config(baseline_cfg)
    beam = next(item for item in build_beams(baseline_cfg) if item.beam_id == "H0V1")
    X = make_qpsk_reference(np.random.default_rng(seed + 1), baseline_cfg)
    trial_seeds = np.random.SeedSequence(seed).spawn(n_trials)
    impairment_seeds = np.random.SeedSequence(seed + 7919).spawn(n_trials)
    axes = derived_axes(baseline_cfg)
    search_mask = range_search_mask(baseline_cfg, axes)
    map_peak_ratios: list[float] = []

    for child_seed, impairment_seed in zip(trial_seeds, impairment_seeds):
        received = simulate_received_grid(
            baseline_cfg,
            beam,
            (),
            X,
            np.random.default_rng(child_seed),
            return_components=False,
            impairment_rng=np.random.default_rng(impairment_seed),
        )
        H = estimate_channel(received.Y_active, X)
        P_RD = make_rd_power(range_doppler_cube(H, baseline_cfg))
        _, nominal_threshold = ca_cfar_2d(
            P_RD, baseline_cfg, search_mask=search_mask
        )
        valid = np.isfinite(nominal_threshold) & (nominal_threshold > 0.0)
        ratios = P_RD[valid] / nominal_threshold[valid]
        map_peak_ratios.append(float(np.max(ratios)) if ratios.size else 0.0)

    ratio_array = np.asarray(map_peak_ratios, dtype=np.float64)
    lower = 0.0
    upper = max(1.0, float(np.max(ratio_array)) * 2.0)
    for _ in range(binary_iterations):
        midpoint = (lower + upper) / 2.0
        empirical = float(np.mean(ratio_array > midpoint))
        if empirical > target:
            lower = midpoint
        else:
            upper = midpoint
    false_maps = int(np.count_nonzero(ratio_array > upper))
    return {
        "signal_engine": cfg.signal_engine,
        "n_trials": n_trials,
        "pfa_map_target": target,
        "recommended_cfar_scale_override": upper,
        "empirical_pfa_map": false_maps / n_trials,
        "map_pfa_confidence_interval": wilson_interval(false_maps, n_trials),
        "binary_iterations": binary_iterations,
        "seed": seed,
    }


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
    axes = derived_axes(cfg)
    rows: list[dict[str, float | int]] = []
    for snr_index, snr_db in enumerate(snr_grid_db):
        rng = np.random.default_rng(cfg.seed + 1000 + snr_index)
        impairment_children = np.random.SeedSequence(
            cfg.hardware.phase_noise_seed + snr_index
        ).spawn(2 * n_trials)
        correct_count = 0
        exact_bin_count = 0
        noise_false_maps = 0
        noise_false_cuts = 0
        valid_cuts = cfar_valid_cut_count(
            (cfg.n_range_fft, cfg.n_doppler_fft),
            cfg,
            search_mask=range_search_mask(cfg, axes),
        )
        expected_r = int(np.argmin(np.abs(axes["range_m"] - target.range_m)))
        expected_d = int(np.argmin(np.abs(axes["velocity_mps"] - target.radial_velocity_mps)))
        for trial_index in range(n_trials):
            X = make_qpsk_reference(rng, cfg)
            target_result = run_one_beam_drop(
                cfg,
                beam,
                target,
                X,
                rng,
                snr_in_db=float(snr_db),
                keep_intermediates=False,
                impairment_rng=np.random.default_rng(
                    impairment_children[2 * trial_index]
                ),
            )
            correct_count += int(evaluate_detection(target_result)["correct_gate"])
            detection = target_result["detection"]
            if detection is not None:
                exact_bin_count += int(
                    detection.range_bin == expected_r and detection.doppler_bin == expected_d
                )
            noise_result = run_one_beam_drop(
                cfg,
                beam,
                (),
                X,
                rng,
                keep_intermediates=False,
                impairment_rng=np.random.default_rng(
                    impairment_children[2 * trial_index + 1]
                ),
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
