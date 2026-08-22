"""Random-position, random-beam, single-beam Monte Carlo orchestration."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .config import (
    Beam,
    PositionMonteCarloConfig,
    SimConfig,
    Target,
    build_beams,
    make_target,
    validate_config,
    validate_position_monte_carlo_config,
)
from .model import make_qpsk_reference
from .simulation import evaluate_detection, run_one_beam_drop


def sample_random_beam(cfg: SimConfig, rng: np.random.Generator) -> Beam:
    """Select one configured beam with equal probability."""

    beams = build_beams(cfg)
    if not beams:
        raise ValueError("at least one configured beam is required")
    return beams[int(rng.integers(0, len(beams)))]


def sample_target_position_in_beam(
    beam: Beam,
    mc_cfg: PositionMonteCarloConfig,
    rng: np.random.Generator,
) -> Target:
    """Sample range and angles uniformly while holding velocity and RCS fixed."""

    validate_position_monte_carlo_config(mc_cfg)
    return make_target(
        range_m=float(rng.uniform(mc_cfg.range_min_m, mc_cfg.range_max_m)),
        radial_velocity_mps=mc_cfg.fixed_velocity_mps,
        azimuth_deg=float(
            rng.uniform(
                beam.az_center_deg - beam.az_hpbw_deg / 2.0,
                beam.az_center_deg + beam.az_hpbw_deg / 2.0,
            )
        ),
        elevation_deg=float(
            rng.uniform(
                beam.el_center_deg - beam.el_hpbw_deg / 2.0,
                beam.el_center_deg + beam.el_hpbw_deg / 2.0,
            )
        ),
        rcs_dbsm=mc_cfg.fixed_rcs_dbsm,
    )


def _optional_detection_value(detection: Any, name: str) -> float | None:
    """Return one scalar estimate or ``None`` for a missed trial."""

    return None if detection is None else float(getattr(detection, name))


def build_position_trial_row(
    trial_id: int,
    trial_seed: int,
    beam: Beam,
    target: Target,
    result: dict[str, Any],
    evaluation: dict[str, bool],
) -> dict[str, Any]:
    """Flatten one processed trial into a compact CSV/JSON-safe row."""

    detection = result["detection"]
    diagnostics = result["snr_diagnostics"][0]
    azimuth_offset = target.azimuth_deg - beam.az_center_deg
    elevation_offset = target.elevation_deg - beam.el_center_deg
    normalized_azimuth_offset = abs(azimuth_offset) / (beam.az_hpbw_deg / 2.0)
    normalized_elevation_offset = abs(elevation_offset) / (beam.el_hpbw_deg / 2.0)
    normalized_beam_offset = max(
        normalized_azimuth_offset, normalized_elevation_offset
    )
    beam_voltage_gain = float(diagnostics["beam_voltage_gain"])
    beam_power_gain_db = (
        float("-inf")
        if beam_voltage_gain <= 0.0
        else 20.0 * math.log10(beam_voltage_gain)
    )

    estimated_range_m = _optional_detection_value(detection, "range_m")
    estimated_velocity_mps = _optional_detection_value(
        detection, "radial_velocity_mps"
    )
    estimated_azimuth_deg = _optional_detection_value(detection, "azimuth_deg")
    estimated_elevation_deg = _optional_detection_value(detection, "elevation_deg")

    return {
        "trial_id": int(trial_id),
        "trial_seed": int(trial_seed),
        "beam_id": beam.beam_id,
        "beam_az_center_deg": beam.az_center_deg,
        "beam_el_center_deg": beam.el_center_deg,
        "truth_range_m": target.range_m,
        "truth_azimuth_deg": target.azimuth_deg,
        "truth_elevation_deg": target.elevation_deg,
        "truth_velocity_mps": target.radial_velocity_mps,
        "truth_rcs_dbsm": target.rcs_dbsm,
        "azimuth_offset_from_beam_center_deg": azimuth_offset,
        "elevation_offset_from_beam_center_deg": elevation_offset,
        "normalized_azimuth_offset": normalized_azimuth_offset,
        "normalized_elevation_offset": normalized_elevation_offset,
        "normalized_beam_offset": normalized_beam_offset,
        "beam_voltage_gain": beam_voltage_gain,
        "beam_power_gain_db": beam_power_gain_db,
        "snr_re_ref_db": float(diagnostics["snr_re_ref_db"]),
        "snr_re_beam_db": float(diagnostics["snr_re_beam_db"]),
        "snr_rd_db": float(diagnostics["snr_rd_db"]),
        "sinr_rd_db": float(diagnostics["sinr_rd_db"]),
        "gamma_cfar_db": float(diagnostics["gamma_cfar_db"]),
        "detected": bool(evaluation["detected"]),
        "correct_gate": bool(evaluation["correct_gate"]),
        "estimated_range_m": estimated_range_m,
        "estimated_velocity_mps": estimated_velocity_mps,
        "estimated_azimuth_deg": estimated_azimuth_deg,
        "estimated_elevation_deg": estimated_elevation_deg,
        "range_error_m": (
            None if estimated_range_m is None else estimated_range_m - target.range_m
        ),
        "velocity_error_mps": (
            None
            if estimated_velocity_mps is None
            else estimated_velocity_mps - target.radial_velocity_mps
        ),
        "azimuth_error_deg": (
            None
            if estimated_azimuth_deg is None
            else estimated_azimuth_deg - target.azimuth_deg
        ),
        "elevation_error_deg": (
            None
            if estimated_elevation_deg is None
            else estimated_elevation_deg - target.elevation_deg
        ),
        "number_of_cfar_peaks": len(result["peaks"]),
    }


def _pd_row(count: int, correct_count: int) -> dict[str, int | float | None]:
    """Return common count and probability fields for one statistics bin."""

    return {
        "n_trials": count,
        "n_correct": correct_count,
        "pd": None if count == 0 else correct_count / count,
    }


def _range_edges(mc_cfg: PositionMonteCarloConfig) -> np.ndarray:
    """Create 25 m range bins, retaining a shorter final interval if needed."""

    bin_width_m = 25.0
    n_bins = max(1, int(math.ceil((mc_cfg.range_max_m - mc_cfg.range_min_m) / bin_width_m)))
    edges = mc_cfg.range_min_m + np.arange(n_bins + 1, dtype=np.float64) * bin_width_m
    edges[-1] = mc_cfg.range_max_m
    return edges


def _bin_rows(
    rows: Sequence[dict[str, Any]],
    edges: np.ndarray,
    *,
    value_key: str,
    lower_key: str,
    upper_key: str,
) -> list[dict[str, Any]]:
    """Aggregate correct-gate probability over left-closed numerical bins."""

    output: list[dict[str, Any]] = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        if index == len(edges) - 2:
            members = [
                row for row in rows if lower <= float(row[value_key]) <= upper
            ]
        else:
            members = [row for row in rows if lower <= float(row[value_key]) < upper]
        correct_count = sum(bool(row["correct_gate"]) for row in members)
        output.append(
            {
                lower_key: float(lower),
                upper_key: float(upper),
                **_pd_row(len(members), correct_count),
            }
        )
    return output


def summarize_position_monte_carlo(
    cfg: SimConfig,
    mc_cfg: PositionMonteCarloConfig,
    trial_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build overall, per-beam, range-bin, and beam-offset detection statistics."""

    validate_position_monte_carlo_config(mc_cfg)
    rows = list(trial_rows)
    if len(rows) != mc_cfg.n_trials:
        raise ValueError("trial_rows length must equal n_trials")
    correct_count = sum(bool(row["correct_gate"]) for row in rows)
    any_peak_count = sum(bool(row["detected"]) for row in rows)
    correct_rows = [row for row in rows if bool(row["correct_gate"])]

    def correct_rmse(error_key: str) -> float | None:
        values = [
            float(row[error_key])
            for row in correct_rows
            if row.get(error_key) is not None
        ]
        if not values:
            return None
        return math.sqrt(sum(value * value for value in values) / len(values))

    pd_by_beam: list[dict[str, Any]] = []
    for beam in build_beams(cfg):
        members = [row for row in rows if row["beam_id"] == beam.beam_id]
        beam_correct_count = sum(bool(row["correct_gate"]) for row in members)
        pd_by_beam.append(
            {"beam_id": beam.beam_id, **_pd_row(len(members), beam_correct_count)}
        )

    pd_vs_range = _bin_rows(
        rows,
        _range_edges(mc_cfg),
        value_key="truth_range_m",
        lower_key="range_min_m",
        upper_key="range_max_m",
    )
    pd_vs_beam_offset = _bin_rows(
        rows,
        np.linspace(0.0, 1.0, 6),
        value_key="normalized_beam_offset",
        lower_key="offset_min",
        upper_key="offset_max",
    )
    summary = {
        "experiment": "random_position_single_beam_monte_carlo",
        "n_trials": mc_cfg.n_trials,
        "master_seed": mc_cfg.master_seed,
        "fixed_parameters": {
            "velocity_mps": mc_cfg.fixed_velocity_mps,
            "rcs_dbsm": mc_cfg.fixed_rcs_dbsm,
            "tx_power_dbm": cfg.tx_power_dbm,
            "noise_figure_db": cfg.noise_figure_db,
            "beam_pattern": cfg.beam_pattern,
        },
        "position_distribution": {
            "beam_selection": mc_cfg.beam_selection_mode,
            "range_distribution": "uniform",
            "range_min_m": mc_cfg.range_min_m,
            "range_max_m": mc_cfg.range_max_m,
            "azimuth_distribution": "uniform_inside_selected_beam",
            "elevation_distribution": "uniform_inside_selected_beam",
        },
        "results": {
            "overall_pd": correct_count / mc_cfg.n_trials,
            "detected_trials": correct_count,
            "missed_trials": mc_cfg.n_trials - correct_count,
            "trials_with_any_cfar_peak": any_peak_count,
            "rmse_correct_detections": {
                "range_m": correct_rmse("range_error_m"),
                "velocity_mps": correct_rmse("velocity_error_mps"),
                "azimuth_deg": correct_rmse("azimuth_error_deg"),
                "elevation_deg": correct_rmse("elevation_error_deg"),
            },
        },
    }
    return {
        "summary": summary,
        "pd_by_beam": pd_by_beam,
        "pd_vs_range": pd_vs_range,
        "pd_vs_beam_offset": pd_vs_beam_offset,
    }


def run_position_monte_carlo(
    cfg: SimConfig,
    mc_cfg: PositionMonteCarloConfig,
) -> dict[str, Any]:
    """Run independent target-present trials through exactly one selected beam."""

    validate_config(cfg)
    validate_position_monte_carlo_config(mc_cfg)
    child_seeds = np.random.SeedSequence(mc_cfg.master_seed).spawn(mc_cfg.n_trials)
    trial_rows: list[dict[str, Any]] = []

    for trial_id, child_seed in enumerate(child_seeds):
        # Use the recorded integer as the actual Generator seed so a CSV row can
        # be replayed directly with np.random.default_rng(trial_seed).
        trial_seed = int(child_seed.generate_state(1, dtype=np.uint32)[0])
        rng = np.random.default_rng(trial_seed)
        beam = sample_random_beam(cfg, rng)
        target = sample_target_position_in_beam(beam, mc_cfg, rng)
        X = make_qpsk_reference(rng, cfg)
        result = run_one_beam_drop(
            cfg,
            beam,
            target,
            X,
            rng,
            keep_intermediates=False,
        )
        evaluation = evaluate_detection(result)
        trial_rows.append(
            build_position_trial_row(
                trial_id,
                trial_seed,
                beam,
                target,
                result,
                evaluation,
            )
        )

    aggregates = summarize_position_monte_carlo(cfg, mc_cfg, trial_rows)
    return {"trials": trial_rows, **aggregates}
