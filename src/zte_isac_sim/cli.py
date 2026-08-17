"""Command-line entry points for reference calibration and tracking detection."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import load_config, load_tracking_config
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


def _calibrate_reference(args) -> None:
    config = load_config(args.config)
    result = run_sls_calibration(config, args.reference)
    output = args.output_dir / "calibrate-reference"
    _write_json(output / "metadata.json", result)
    with (output / "cdfs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["curve", "percentile", "value_db"])
        for curve_name, curve in result["curves"].items():
            for percentile, value in zip(curve["percentile"], curve["value"]):
                writer.writerow([curve_name, percentile, value])
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    for curve_name, curve in result["curves"].items():
        axis.plot(
            curve["value"],
            np.asarray(curve["percentile"]) / 100.0,
            label=curve_name,
        )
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
    config = load_tracking_config(args.config)
    result = run_snapshot(
        config,
        snr_db_per_port_at_beam_center=args.snr_db_per_port_at_beam_center,
        extra_noise_degradation_db=args.extra_noise_degradation_db,
        range_m=args.range_m,
        radial_velocity_mps=args.velocity_mps,
        target_azimuth_deg=args.target_azimuth_deg,
        target_elevation_deg=args.target_elevation_deg,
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
        writer.writerow(
            ["doppler_index", "range_index", "velocity_mps", "range_m", "power"]
        )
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
    truth = result["truth"]
    axis.scatter(
        [truth["range_m"]],
        [truth["radial_velocity_mps"]],
        marker="x",
        s=70,
        linewidths=1.5,
        color="white",
        label="truth",
    )
    if result["detection_peak"] is not None:
        peak = result["detection_peak"]
        axis.scatter(
            [peak["range_m"]],
            [peak["radial_velocity_mps"]],
            marker="o",
            s=55,
            facecolors="none",
            edgecolors="red",
            label="matched CFAR peak",
        )
    gain = result["tracking_beam"]
    axis.set_title(
        "Tx/Rx relative gain: {:.2f}/{:.2f} dB".format(
            gain["tx_relative_gain_db"], gain["rx_relative_gain_db"]
        )
    )
    axis.set_xlim(0.0, min(500.0, arrays["range_axis_m"][-1]))
    axis.set_xlabel("Monostatic range [m]")
    axis.set_ylabel("Radial velocity [m/s]")
    axis.legend(fontsize=8)
    figure.colorbar(image, ax=axis, label="Beamformed RD power [dB]")
    figure.tight_layout()
    figure.savefig(output / "range_doppler.png", dpi=160)
    plt.close(figure)
    print(json.dumps({"output": str(output), "detected": result["detected"]}))


def _write_sweep_plots(rows, results, output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.0, 7.2), sharex=True)
    metrics = (
        ("pd", "Pd"),
        ("pmiss", "Pmiss"),
        ("pf1_map", "PF1_map"),
        ("pf2_map", "PF2_map"),
    )
    degradation_values = sorted({row["extra_noise_degradation_db"] for row in rows})
    for degradation_db in degradation_values:
        selected = sorted(
            [row for row in rows if row["extra_noise_degradation_db"] == degradation_db],
            key=lambda row: row["snr_db_per_port_at_beam_center"],
        )
        x_values = [row["snr_db_per_port_at_beam_center"] for row in selected]
        for axis, (field, label) in zip(axes.reshape(-1), metrics):
            axis.plot(
                x_values,
                [row[field] for row in selected],
                marker="o",
                label="extra noise = {} dB".format(degradation_db),
            )
            axis.set_ylabel(label)
            axis.set_ylim(-0.02, 1.02)
            axis.grid(True, alpha=0.3)
    for axis in axes[-1, :]:
        axis.set_xlabel("Per-port beam-centre SNR [dB]")
    axes[0, 0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "detection_metrics.png", dpi=160)
    plt.close(figure)

    gain_cdf = results[0]["metrics"]["tx_relative_gain_db_cdf"]
    figure, axis = plt.subplots(figsize=(6.8, 4.5))
    axis.plot(gain_cdf["value"], np.asarray(gain_cdf["percentile"]) / 100.0)
    axis.set_xlabel("Tx relative tracking-beam gain [dB]")
    axis.set_ylabel("CDF")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / "tx_relative_gain_cdf.png", dpi=160)
    plt.close(figure)


def _sweep(args) -> None:
    config = load_tracking_config(args.config)
    rows = []
    results = []
    for snr_db in _parse_range(args.snr_db_per_port_at_beam_center):
        for degradation_db in _parse_range(args.extra_noise_degradation_db):
            result = run_phy_monte_carlo(
                config,
                snr_db_per_port_at_beam_center=snr_db,
                extra_noise_degradation_db=degradation_db,
                trials=args.trials,
                seed=args.seed,
            )
            results.append(result)
            metrics = result["metrics"]
            rows.append(
                {
                    "snr_db_per_port_at_beam_center": snr_db,
                    "extra_noise_degradation_db": degradation_db,
                    "trials": metrics["trials"],
                    "pd": metrics["pd"],
                    "pmiss": metrics["pmiss"],
                    "pf1_map": metrics["pf1_map"],
                    "pf2_map": metrics["pf2_map"],
                    "false_clusters_per_empty_map": metrics[
                        "false_clusters_per_empty_map"
                    ],
                    "false_clusters_per_target_map": metrics[
                        "false_clusters_per_target_map"
                    ],
                    "detected_cluster_fraction_false": metrics[
                        "detected_cluster_fraction_false"
                    ],
                    "pd_95_lower": metrics["confidence_95"]["pd_lower"],
                    "pf1_map_95_upper": metrics["confidence_95"][
                        "pf1_map_upper"
                    ],
                    "pf2_map_95_upper": metrics["confidence_95"][
                        "pf2_map_upper"
                    ],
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
    _write_sweep_plots(rows, results, output)
    print(json.dumps({"output": str(output), "points": len(rows)}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zte-isac-sim")
    subparsers = parser.add_subparsers(dest="command", required=True)

    calibrate = subparsers.add_parser("calibrate-reference")
    calibrate.add_argument(
        "--config",
        type=Path,
        default=Path("configs/r4_2611910_reference.yaml"),
    )
    calibrate.add_argument("--output-dir", type=Path, default=Path("outputs"))
    calibrate.add_argument(
        "--reference",
        type=Path,
        default=Path("reference/r4_2611910_monostatic_cdfs.csv"),
    )
    calibrate.set_defaults(handler=_calibrate_reference)

    snapshot = subparsers.add_parser("snapshot")
    snapshot.add_argument(
        "--config",
        type=Path,
        default=Path("configs/single_sector_tracking_detection.yaml"),
    )
    snapshot.add_argument("--output-dir", type=Path, default=Path("outputs"))
    snapshot.add_argument(
        "--snr-db-per-port-at-beam-center", type=float, default=None
    )
    snapshot.add_argument("--extra-noise-degradation-db", type=float, default=None)
    snapshot.add_argument("--range-m", type=float, default=None)
    snapshot.add_argument("--velocity-mps", type=float, default=None)
    snapshot.add_argument("--target-azimuth-deg", type=float, default=None)
    snapshot.add_argument("--target-elevation-deg", type=float, default=None)
    snapshot.add_argument("--seed", type=int, default=None)
    snapshot.set_defaults(handler=_snapshot)

    sweep = subparsers.add_parser("sweep")
    sweep.add_argument(
        "--config",
        type=Path,
        default=Path("configs/single_sector_tracking_detection.yaml"),
    )
    sweep.add_argument("--output-dir", type=Path, default=Path("outputs"))
    sweep.add_argument("--snr-db-per-port-at-beam-center", default="-10:20:5")
    sweep.add_argument("--extra-noise-degradation-db", default="0:12:3")
    sweep.add_argument("--trials", type=int, default=None)
    sweep.add_argument("--seed", type=int, default=None)
    sweep.set_defaults(handler=_sweep)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
