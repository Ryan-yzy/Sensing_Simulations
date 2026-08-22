"""Command-line interface for demos, scans, sweeps, and Monte Carlo runs."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import (
    PositionMonteCarloConfig,
    SimConfig,
    default_config,
    make_target,
    validate_config,
    validate_position_monte_carlo_config,
)
from .monte_carlo import run_position_monte_carlo
from .plotting import (
    print_scene_summary,
    save_demo_plots,
    save_scene_plots,
    scan_rows,
    scene_summary,
    write_csv,
    write_json,
)
from .simulation import (
    run_eight_beam_scan,
    run_multi_target_demo,
    run_single_target_demo,
    run_snr_sweep,
)


def execute_all(
    output_dir: Path,
    *,
    snr_grid_db: Iterable[float] = (-45.0, -42.0, -40.0, -38.0),
    sweep_trials: int = 4,
) -> dict[str, Any]:
    """Execute the legacy single-target demo, eight-beam scan, and SNR smoke sweep."""

    cfg = default_config()
    validate_config(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    start = time.perf_counter()
    demo = run_single_target_demo(cfg, keep_intermediates=True)
    timings["demo_s"] = time.perf_counter() - start
    if not demo["detected"]:
        raise RuntimeError("default demo did not produce a CFAR detection")
    print_scene_summary(demo)
    plot_paths = save_demo_plots(demo, output_dir)
    summary = scene_summary(demo)
    summary_path = output_dir / "demo_summary.json"
    write_json(summary_path, summary)

    start = time.perf_counter()
    scan = run_eight_beam_scan(cfg, make_target(), np.random.default_rng(cfg.seed + 1))
    timings["eight_beam_scan_s"] = time.perf_counter() - start
    scan_path = output_dir / "eight_beam_scan.csv"
    write_csv(scan_path, scan_rows(scan))

    start = time.perf_counter()
    sweep = run_snr_sweep(cfg, snr_grid_db, sweep_trials)
    timings["snr_sweep_s"] = time.perf_counter() - start
    sweep_path = output_dir / "snr_sweep.csv"
    write_csv(sweep_path, sweep)
    timings["total_s"] = sum(timings.values())
    timings_path = output_dir / "execution_timings.json"
    write_json(timings_path, timings)
    print(f"artifacts={output_dir.resolve()}")
    print(f"timed_compute_seconds={timings['total_s']:.3f}")
    return {
        "demo_summary": summary,
        "scan_rows": scan_rows(scan),
        "sweep_rows": sweep,
        "timings": timings,
        "artifacts": [*plot_paths, summary_path, scan_path, sweep_path, timings_path],
    }


def execute_multi(output_dir: Path) -> dict[str, Any]:
    """Execute the deterministic two-target demo and save plots plus JSON."""

    start = time.perf_counter()
    result = run_multi_target_demo(keep_intermediates=True)
    print_scene_summary(result)
    paths = save_scene_plots(result, output_dir, prefix="multitarget")
    summary = scene_summary(result)
    summary["execution_seconds"] = time.perf_counter() - start
    summary_path = output_dir / "multitarget_summary.json"
    write_json(summary_path, summary)
    if result["association"]["missed_target_indices"]:
        raise RuntimeError("multi-target demo missed at least one configured truth")
    return {"result": result, "summary": summary, "artifacts": [*paths, summary_path]}


def execute_position_monte_carlo(
    output_dir: Path,
    mc_cfg: PositionMonteCarloConfig,
    *,
    cfg: SimConfig | None = None,
) -> dict[str, Any]:
    """Run the random-position experiment and write its tabular artifacts."""

    cfg = default_config() if cfg is None else cfg
    validate_config(cfg)
    validate_position_monte_carlo_config(mc_cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_position_monte_carlo(cfg, mc_cfg)
    artifact_paths: list[Path] = []

    if mc_cfg.save_trial_rows:
        trial_path = output_dir / "position_mc_trials.csv"
        write_csv(trial_path, result["trials"])
        artifact_paths.append(trial_path)

    summary_path = output_dir / "position_mc_summary.json"
    beam_path = output_dir / "pd_by_beam.csv"
    range_path = output_dir / "pd_vs_range.csv"
    offset_path = output_dir / "pd_vs_beam_offset.csv"
    write_json(summary_path, result["summary"])
    write_csv(beam_path, result["pd_by_beam"])
    write_csv(range_path, result["pd_vs_range"])
    write_csv(offset_path, result["pd_vs_beam_offset"])
    artifact_paths.extend((summary_path, beam_path, range_path, offset_path))
    print(
        f"mc_position_trials={mc_cfg.n_trials} "
        f"overall_pd={result['summary']['results']['overall_pd']:.6f}"
    )
    print(f"artifacts={output_dir.resolve()}")
    return {"result": result, "artifacts": artifact_paths}


def parse_snr_grid(value: str) -> list[float]:
    """Parse comma-separated reference input SNR values in dB."""

    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("SNR grid cannot be empty")
    return values


def build_parser() -> argparse.ArgumentParser:
    """Create the stable command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=("demo", "multi", "scan", "sweep", "mc-position", "all"),
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs",
    )
    parser.add_argument(
        "--snr-grid-db",
        type=parse_snr_grid,
        default=[-45.0, -42.0, -40.0, -38.0],
        help="comma-separated per-element, per-occupied-RE reference input SNR values",
    )
    parser.add_argument("--sweep-trials", type=int, default=4)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--mc-seed", "--seed", dest="mc_seed", type=int, default=20260818)
    parser.add_argument("--range-min", type=float, default=50.0)
    parser.add_argument("--range-max", type=float, default=250.0)
    parser.add_argument("--fixed-velocity", type=float, default=15.0)
    parser.add_argument("--fixed-rcs-dbsm", type=float, default=-12.81)
    parser.add_argument(
        "--beam-selection-mode", choices=("uniform",), default="uniform"
    )
    parser.add_argument(
        "--no-save-trial-rows",
        action="store_true",
        help="skip the per-trial CSV while retaining aggregate outputs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch one CLI command and return a process exit status."""

    args = build_parser().parse_args(argv)
    cfg = default_config()
    validate_config(cfg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "all":
        execute_all(
            args.output_dir,
            snr_grid_db=args.snr_grid_db,
            sweep_trials=args.sweep_trials,
        )
        return 0
    if args.command == "multi":
        execute_multi(args.output_dir)
        return 0
    if args.command == "demo":
        result = run_single_target_demo(cfg, keep_intermediates=True)
        print_scene_summary(result)
        save_demo_plots(result, args.output_dir)
        write_json(args.output_dir / "demo_summary.json", scene_summary(result))
        return 0
    if args.command == "scan":
        results = run_eight_beam_scan(
            cfg, make_target(), np.random.default_rng(cfg.seed + 1)
        )
        write_csv(args.output_dir / "eight_beam_scan.csv", scan_rows(results))
        return 0
    if args.command == "mc-position":
        mc_cfg = PositionMonteCarloConfig(
            n_trials=args.trials,
            master_seed=args.mc_seed,
            range_min_m=args.range_min,
            range_max_m=args.range_max,
            fixed_velocity_mps=args.fixed_velocity,
            fixed_rcs_dbsm=args.fixed_rcs_dbsm,
            beam_selection_mode=args.beam_selection_mode,
            save_trial_rows=not args.no_save_trial_rows,
        )
        execute_position_monte_carlo(args.output_dir, mc_cfg, cfg=cfg)
        return 0
    rows = run_snr_sweep(cfg, args.snr_grid_db, args.sweep_trials)
    write_csv(args.output_dir / "snr_sweep.csv", rows)
    return 0
