"""Diagnostic figures and compact machine-readable artifact formatting."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import (
    Detection,
    SimConfig,
    Target,
    cp_safe_range_m,
    derived_axes,
    ofdm_sample_rate_hz,
)
from .model import snr_definition
from .processing import cfar_threshold_factor, cfar_training_cell_count


def normalized_power_db(power: np.ndarray, floor_db: float = -80.0) -> np.ndarray:
    """Convert arbitrary linear power to dB relative to its maximum."""

    maximum = max(float(np.max(power)), np.finfo(np.float32).tiny)
    floor_linear = 10.0 ** (floor_db / 10.0)
    return 10.0 * np.log10(np.maximum(power / maximum, floor_linear))


def save_scene_plots(
    result: dict[str, Any], output_dir: Path, *, prefix: str
) -> list[Path]:
    """Save RD, CFAR, and per-detection angle plots for a processed scene."""

    if "P_RD" not in result:
        raise ValueError("scene intermediates are required for plotting")
    output_dir.mkdir(parents=True, exist_ok=True)
    axes = result["axes"]
    targets: tuple[Target, ...] = result["targets"]
    detections: list[Detection] = result["detections"]
    max_plot_range_m = max(300.0, max(target.range_m for target in targets) + 30.0)
    range_indices = axes["range_m"] <= max_plot_range_m
    extent = [
        float(axes["velocity_mps"][0]),
        float(axes["velocity_mps"][-1]),
        float(axes["range_m"][range_indices][-1]),
        float(axes["range_m"][0]),
    ]
    colors = plt.get_cmap("tab10")
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
    image = ax.imshow(
        normalized_power_db(result["P_RD"][range_indices, :]),
        aspect="auto",
        extent=extent,
        cmap="viridis",
        vmin=-60,
        vmax=0,
    )
    for index, target in enumerate(targets):
        ax.scatter(
            target.radial_velocity_mps,
            target.range_m,
            marker="x",
            s=75,
            linewidths=2,
            color=colors(index),
            label=f"truth {index}",
        )
    for index, detection in enumerate(detections):
        ax.scatter(
            detection.radial_velocity_mps,
            detection.range_m,
            marker="o",
            s=60,
            facecolors="none",
            edgecolors=colors(index),
            linewidths=1.6,
            label=f"estimate {index}",
        )
    ax.set_xlabel("Radial velocity (m/s), positive approaching")
    ax.set_ylabel("Range (m)")
    ax.set_title("Range-Doppler power (dB relative to peak)")
    ax.legend(loc="upper right", ncol=2)
    fig.colorbar(image, ax=ax, label="Relative power (dB)")
    path = output_dir / f"{prefix}_range_doppler.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
    ax.imshow(
        result["cfar_mask"][range_indices, :].astype(np.uint8),
        aspect="auto",
        extent=extent,
        cmap="gray_r",
        vmin=0,
        vmax=1,
    )
    for index, target in enumerate(targets):
        ax.scatter(
            target.radial_velocity_mps,
            target.range_m,
            marker="x",
            s=75,
            linewidths=2,
            color=colors(index),
            label=f"truth {index}",
        )
    for index, detection in enumerate(detections):
        ax.scatter(
            detection.radial_velocity_mps,
            detection.range_m,
            marker="o",
            s=60,
            facecolors="none",
            edgecolors=colors(index),
            linewidths=1.6,
            label=f"estimate {index}",
        )
    ax.set_xlabel("Radial velocity (m/s), positive approaching")
    ax.set_ylabel("Range (m)")
    ax.set_title("2-D CA-CFAR local detections")
    ax.legend(loc="upper right", ncol=2)
    path = output_dir / f"{prefix}_cfar.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    spectra: list[np.ndarray] = result.get("angle_spectra", [])
    azimuth_axes: list[np.ndarray] = result.get("angle_azimuth_axes_deg", [])
    elevation_axes: list[np.ndarray] = result.get("angle_elevation_axes_deg", [])
    if spectra:
        figure_name = (
            f"{prefix}_angle_spectrum.png"
            if len(spectra) == 1
            else f"{prefix}_angle_spectra.png"
        )
        fig, axes_plot = plt.subplots(
            len(spectra),
            1,
            figsize=(8.4, 3.6 * len(spectra)),
            constrained_layout=True,
            squeeze=False,
        )
        matches_by_detection = {
            int(item["detection_index"]): int(item["target_index"])
            for item in result.get("association", {}).get("matches", [])
        }
        for detection_index, (spectrum, azimuth_axis_deg, elevation_axis_deg) in enumerate(
            zip(spectra, azimuth_axes, elevation_axes)
        ):
            ax = axes_plot[detection_index, 0]
            detection = detections[detection_index]
            image = ax.imshow(
                normalized_power_db(spectrum, floor_db=-40.0),
                origin="lower",
                aspect="auto",
                extent=[
                    float(azimuth_axis_deg[0]),
                    float(azimuth_axis_deg[-1]),
                    float(elevation_axis_deg[0]),
                    float(elevation_axis_deg[-1]),
                ],
                vmin=-40.0,
                vmax=0.0,
                cmap="viridis",
            )
            ax.scatter(
                detection.azimuth_deg,
                detection.elevation_deg,
                marker="o",
                s=65,
                facecolors="none",
                edgecolors="white",
                linewidths=1.5,
                label="estimate",
            )
            if detection_index in matches_by_detection:
                truth_index = matches_by_detection[detection_index]
                ax.scatter(
                    targets[truth_index].azimuth_deg,
                    targets[truth_index].elevation_deg,
                    color=colors(truth_index),
                    marker="x",
                    s=70,
                    label=f"truth {truth_index}",
                )
            elif len(targets) == 1:
                ax.scatter(
                    targets[0].azimuth_deg,
                    targets[0].elevation_deg,
                    color="red",
                    marker="x",
                    s=70,
                    label="truth",
                )
            ax.set_xlabel("Azimuth (deg)")
            ax.set_ylabel("Elevation (deg)")
            ax.set_title(
                f"Detection {detection_index}: R={detection.range_m:.2f} m, "
                f"v={detection.radial_velocity_mps:.2f} m/s"
            )
            ax.legend()
            fig.colorbar(image, ax=ax, label="Bartlett power (dB relative to peak)")
        path = output_dir / figure_name
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def save_demo_plots(result: dict[str, Any], output_dir: Path) -> list[Path]:
    """Backward-compatible single-target plot writer."""

    return save_scene_plots(result, output_dir, prefix="demo")


def scene_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Create JSON-safe truth, detection, association, SNR, and grid metadata."""

    cfg: SimConfig = result["cfg"]
    axes = derived_axes(cfg)
    targets: tuple[Target, ...] = result["targets"]
    detections: list[Detection] = result["detections"]
    bandwidth_hz = cfg.n_sc * cfg.scs_hz
    target_snr_rows = result["snr_diagnostics"]
    n_train = cfar_training_cell_count(cfg)
    summary: dict[str, Any] = {
        "simulation_version": "time_domain_ofdm_impairments_v2",
        "signal_engine": result["signal_engine"],
        "channel": {
            "model": result["channel_model"],
            "standard_version": result["standard_version"],
            "paths": list(result["channel_path_metadata"]),
        },
        "seed": cfg.seed,
        "hardware_impairments": result["hardware_impairments"],
        "beam": result["beam"].beam_id,
        "detected": result["detected"],
        "truths": [asdict(target) for target in targets],
        "detections": [asdict(detection) for detection in detections],
        "association": result.get("association"),
        "snr_definition": snr_definition(cfg),
        "per_target_snr": target_snr_rows,
        "engine": {
            "n_ofdm_fft": cfg.n_ofdm_fft,
            "n_range_fft": cfg.n_range_fft,
            "ofdm_fft_norm": cfg.ofdm_fft_norm,
            "sample_rate_hz": ofdm_sample_rate_hz(cfg),
            "n_cp_short": cfg.n_cp_short,
            "n_cp_long": cfg.n_cp_long,
            "cp_margin_samples": cfg.cp_margin_samples,
            "cp_safe_range_m": cp_safe_range_m(cfg),
            "fractional_delay_method": cfg.fractional_delay_method,
            "doppler_time_mode": cfg.doppler_time_mode,
            "td_symbol_chunk": cfg.td_symbol_chunk,
        },
        "search_and_false_alarm": {
            "range_search_min_m": cfg.range_search_min_m,
            "range_search_max_m": cfg.range_search_max_m,
            "pfa_per_cut": cfg.pfa_per_cut,
            "pfa_map_target": cfg.pfa_map_target,
            "cfar_scale_override": cfg.cfar_scale_override,
            "valid_cuts": result["cfar_valid_cut_count"],
        },
        "derived": {
            "wavelength_m": float(axes["wavelength_m"]),
            "active_bandwidth_hz": bandwidth_hz,
            "physical_range_resolution_m": cfg.c_mps / (2.0 * bandwidth_hz),
            "display_range_spacing_m": float(axes["range_m"][1] - axes["range_m"][0]),
            "doppler_spacing_hz": float(axes["doppler_hz"][1] - axes["doppler_hz"][0]),
            "velocity_spacing_mps": float(axes["velocity_mps"][1] - axes["velocity_mps"][0]),
            "cfar_training_cells": n_train,
            "cfar_alpha": cfar_threshold_factor(cfg),
        },
        "intermediate_shapes": result["intermediate_shapes"],
        "impairment_intermediate_shapes": {
            name: tuple(value.shape)
            for name, value in result.get(
                "impairment_intermediates", {}
            ).items()
        },
        "number_of_cfar_local_peaks": len(result["peaks"]),
    }
    if len(targets) == 1:
        summary["truth"] = asdict(targets[0])
        summary["estimate"] = None if not detections else asdict(detections[0])
        if detections:
            estimate = detections[0]
            truth = targets[0]
            summary["errors"] = {
                "range_m": estimate.range_m - truth.range_m,
                "radial_velocity_mps": estimate.radial_velocity_mps - truth.radial_velocity_mps,
                "azimuth_deg": estimate.azimuth_deg - truth.azimuth_deg,
                "elevation_deg": estimate.elevation_deg - truth.elevation_deg,
            }
    return summary


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write UTF-8 JSON with readable indentation and non-ASCII text preserved."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_intermediates_npz(path: Path, result: dict[str, Any]) -> Path:
    """Write opt-in numeric receiver diagnostics without Python object arrays."""

    required = ("X", "Y", "H", "RD", "P_RD", "threshold", "cfar_mask")
    missing = [name for name in required if name not in result]
    if missing:
        raise ValueError(
            "intermediate arrays were not retained: " + ", ".join(missing)
        )
    arrays = {name: np.asarray(result[name]) for name in required}
    for name, value in result.get("impairment_intermediates", {}).items():
        arrays[f"impairment_{name}"] = np.asarray(value)
    for name, value in result.get("axes", {}).items():
        arrays[f"axis_{name}"] = np.asarray(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def scan_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten single-target eight-beam results for CSV output."""

    rows: list[dict[str, Any]] = []
    for result in results:
        beam = result["beam"]
        target: Target = result["target"]
        detection: Detection | None = result["detection"]
        diagnostics = result["snr_diagnostics"][0]
        rows.append(
            {
                "beam_id": beam.beam_id,
                "signal_engine": result["signal_engine"],
                "channel_model": result["channel_model"],
                "standard_version": result["standard_version"],
                "cpi_start_s": beam.cpi_start_s,
                "target_range_at_cpi_m": target.range_m,
                "target_signal_present": result["target_signal_present"],
                "beam_gain_voltage": result["beam_gain_voltage"],
                "detected_any_peak": result["detected"],
                "n_local_peaks": len(result["peaks"]),
                "estimate_range_m": "" if detection is None else detection.range_m,
                "estimate_velocity_mps": "" if detection is None else detection.radial_velocity_mps,
                "estimate_azimuth_deg": "" if detection is None else detection.azimuth_deg,
                "estimate_elevation_deg": "" if detection is None else detection.elevation_deg,
                "snr_re_ref_db": diagnostics["snr_re_ref_db"],
                "snr_re_beam_db": diagnostics["snr_re_beam_db"],
                "snr_rd_db": diagnostics["snr_rd_db"],
                "sinr_rd_db": diagnostics["sinr_rd_db"],
                "gamma_cfar_db": diagnostics["gamma_cfar_db"],
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of homogeneous dictionaries as UTF-8-with-BOM CSV."""

    if not rows:
        raise ValueError("cannot write a CSV without rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_scene_summary(result: dict[str, Any]) -> None:
    """Print one structured line per truth and per estimated local peak."""

    print(
        f"beam={result['beam'].beam_id} truths={len(result['targets'])} "
        f"detections={len(result['detections'])}"
    )
    for index, target in enumerate(result["targets"]):
        diagnostics = result["snr_diagnostics"][index]
        print(
            f"truth[{index}]: R={target.range_m:.2f} m, "
            f"v={target.radial_velocity_mps:.2f} m/s, az={target.azimuth_deg:.2f} deg, "
            f"el={target.elevation_deg:.2f} deg, "
            f"SNR_RE_ref={diagnostics['snr_re_ref_db']:.2f} dB, "
            f"SNR_RE_beam={diagnostics['snr_re_beam_db']:.2f} dB, "
            f"SNR_RD={diagnostics['snr_rd_db']:.2f} dB, "
            f"SINR_RD={diagnostics['sinr_rd_db']:.2f} dB, "
            f"Gamma_CFAR={diagnostics['gamma_cfar_db']:.2f} dB"
        )
    for index, detection in enumerate(result["detections"]):
        print(
            f"estimate[{index}]: R={detection.range_m:.2f} m, "
            f"v={detection.radial_velocity_mps:.2f} m/s, az={detection.azimuth_deg:.2f} deg, "
            f"el={detection.elevation_deg:.2f} deg"
        )
    if result.get("association") is not None:
        association = result["association"]
        print(
            f"matches={len(association['matches'])} misses={len(association['missed_target_indices'])} "
            f"false_detections={len(association['false_detection_indices'])}"
        )


def print_demo_summary(result: dict[str, Any]) -> None:
    """Backward-compatible name for the structured scene printer."""

    print_scene_summary(result)
