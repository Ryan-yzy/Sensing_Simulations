"""Command-line entry points for calibration, snapshots, and KPI sweeps."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import load_config
from .simulation import run_phy_monte_carlo, run_sls_calibration, run_snapshot


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _parse_range(value: str):
    parts = [float(part) for part in value.split(":")]
    if len(parts) == 1:
        return parts
    if len(parts) != 3 or parts[2] == 0.0:
        raise argparse.ArgumentTypeError("range must be value or start:stop:step")
    start, stop, step = parts
    if (stop - start) * step < 0.0:
        raise argparse.ArgumentTypeError("range step points away from stop")
    count = int(np.floor((stop - start) / step + 1e-12)) + 1
    return [start + index * step for index in range(count)]


def _calibrate(args) -> None:
    config = load_config(args.config)
    result = run_sls_calibration(config, args.reference)
    output = args.output_dir / "calibrate"
    _write_json(output / "metadata.json", result)
    with (output / "cdfs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["curve", "percentile", "value_db"])
        for curve_name, curve in result["curves"].items():
            for percentile, value in zip(curve["percentile"], curve["value"]):
                writer.writerow([curve_name, percentile, value])
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    for curve_name, curve in result["curves"].items():
        axis.plot(curve["value"], np.asarray(curve["percentile"]) / 100.0, label=curve_name)
    with args.reference.open("r", encoding="utf-8", newline="") as stream:
        reference_rows = list(csv.DictReader(stream))
    for sheet_name, label_name in (
        ("UMa, Step.1", "reference_one_way_pathloss"),
        ("Uma,Step 5", "reference_ideal_steering"),
    ):
        sheet_rows = [row for row in reference_rows if row["sheet"] == sheet_name]
        axis.plot(
            [float(row["zte_value"]) for row in sheet_rows],
            [float(row["percentile"]) / 100.0 for row in sheet_rows],
            linestyle="--",
            linewidth=1.4,
            label=label_name,
        )
    axis.set_xlabel("Loss [dB]")
    axis.set_ylabel("CDF")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "calibration_cdfs.png", dpi=160)
    plt.close(figure)
    print(json.dumps({"output": str(output), "passed": result["passed"]}))


def _snapshot(args) -> None:
    config = load_config(args.config)
    result = run_snapshot(
        config,
        snr_db=args.snr_db,
        aci_degradation_db=args.aci_degradation_db,
        range_m=args.range_m,
        radial_velocity_mps=args.velocity_mps,
        azimuth_deg=args.azimuth_deg,
        elevation_deg=args.elevation_deg,
        seed=args.seed,
        return_arrays=True,
    )
    arrays = result.pop("_arrays")
    output = args.output_dir / "snapshot"
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "metadata.json", result)
    detection_indices = np.argwhere(arrays["detections"])
    with (output / "detections.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["doppler_index", "range_index", "velocity_mps", "range_m", "power"])
        for doppler_index, range_index in detection_indices:
            writer.writerow(
                [
                    int(doppler_index),
                    int(range_index),
                    float(arrays["velocity_axis_mps"][doppler_index]),
                    float(arrays["range_axis_m"][range_index]),
                    float(arrays["power"][doppler_index, range_index]),
                ]
            )
    power_db = 10.0 * np.log10(np.maximum(arrays["power"], 1e-30))
    figure, axis = plt.subplots(figsize=(8.0, 5.0))
    image = axis.imshow(
        power_db[::-1, :],
        origin="lower",
        aspect="auto",
        extent=[
            arrays["range_axis_m"][0],
            arrays["range_axis_m"][-1],
            arrays["velocity_axis_mps"][-1],
            arrays["velocity_axis_mps"][0],
        ],
        cmap="viridis",
    )
    axis.set_xlim(0.0, min(500.0, arrays["range_axis_m"][-1]))
    axis.set_xlabel("Monostatic range [m]")
    axis.set_ylabel("Radial velocity [m/s]")
    figure.colorbar(image, ax=axis, label="RD power [dB]")
    figure.tight_layout()
    figure.savefig(output / "range_doppler.png", dpi=160)
    plt.close(figure)
    print(json.dumps({"output": str(output), "detected": result["detected"]}))


def _sweep(args) -> None:
    config = load_config(args.config)
    rows = []
    results = []
    for snr_db in _parse_range(args.snr_db):
        for aci_db in _parse_range(args.aci_degradation_db):
            result = run_phy_monte_carlo(
                config,
                snr_db=snr_db,
                aci_degradation_db=aci_db,
                trials=args.trials,
                seed=args.seed,
            )
            results.append(result)
            metrics = result["metrics"]
            rows.append(
                {
                    "snr_db": snr_db,
                    "aci_degradation_db": aci_db,
                    "trials": metrics["trials"],
                    "pd": metrics["pd"],
                    "pmiss": metrics["pmiss"],
                    "pf1": metrics["pf1"],
                    "pf2": metrics["pf2"],
                    "horizontal_p95_m": metrics["errors"]["horizontal_m"]["p95"],
                    "vertical_p95_m": metrics["errors"]["vertical_m"]["p95"],
                    "velocity_p95_mps": metrics["errors"]["radial_velocity_mps"]["p95"],
                    "kpi_status": metrics["kpi_status"],
                    "kpi_pass": metrics["kpi_pass"],
                }
            )
    output = args.output_dir / "sweep"
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "metadata.json", {"results": results})
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"output": str(output), "points": len(rows)}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zte-isac-sim")
    subparsers = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config", type=Path, default=Path("configs/r4_2611910_baseline.yaml")
    )
    common.add_argument("--output-dir", type=Path, default=Path("outputs"))

    calibrate = subparsers.add_parser("calibrate", parents=[common])
    calibrate.add_argument(
        "--reference",
        type=Path,
        default=Path("reference/r4_2611910_monostatic_cdfs.csv"),
    )
    calibrate.set_defaults(handler=_calibrate)

    snapshot = subparsers.add_parser("snapshot", parents=[common])
    snapshot.add_argument("--snr-db", type=float, default=15.0)
    snapshot.add_argument("--aci-degradation-db", type=float, default=0.0)
    snapshot.add_argument("--range-m", type=float, default=150.0)
    snapshot.add_argument("--velocity-mps", type=float, default=20.0)
    snapshot.add_argument("--azimuth-deg", type=float, default=10.0)
    snapshot.add_argument("--elevation-deg", type=float, default=5.0)
    snapshot.add_argument("--seed", type=int, default=9)
    snapshot.set_defaults(handler=_snapshot)

    sweep = subparsers.add_parser("sweep", parents=[common])
    sweep.add_argument("--snr-db", default="-10:20:5")
    sweep.add_argument("--aci-degradation-db", default="0:12:3")
    sweep.add_argument("--trials", type=int, default=None)
    sweep.add_argument("--seed", type=int, default=2611910)
    sweep.set_defaults(handler=_sweep)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
