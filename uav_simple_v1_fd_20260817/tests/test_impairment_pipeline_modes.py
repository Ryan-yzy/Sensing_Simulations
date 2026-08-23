from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import uav_sensing_sim as sim


def small_pipeline_config(engine: str, *, enabled: bool = True) -> sim.SimConfig:
    hardware = sim.HardwareImpairmentConfig(
        enabled=enabled,
        cfo_hz=100.0,
        sfo_ppm=10.0,
        phase_noise_linewidth_hz=20.0,
        phase_noise_seed=31,
    )
    return replace(
        sim.default_config(),
        signal_engine=engine,
        amplitude_mode="snr_controlled",
        noise_var=1.0,
        n_prb=2,
        n_sc=24,
        n_ofdm_fft=64,
        n_range_fft=64,
        n_slots_cpi=2,
        n_slow=4,
        n_doppler_fft=8,
        n_cp_short=12,
        n_cp_long=16,
        train_r=1,
        train_d=1,
        guard_r=0,
        guard_d=0,
        range_search_max_m=250.0,
        hardware=hardware,
    )


def small_scene(cfg: sim.SimConfig):
    beam = next(beam for beam in sim.build_beams(cfg) if beam.beam_id == "H0V1")
    target = sim.make_target(
        range_m=120.25,
        radial_velocity_mps=0.0,
        azimuth_deg=-8.0,
        elevation_deg=34.0,
        snr_in_db=30.0,
    )
    X = sim.make_qpsk_reference(np.random.default_rng(32), cfg)
    return beam, target, X


def test_fd_impairment_terms_contain_cfo_cpe_and_sfo_subcarrier_slope():
    cfg = small_pipeline_config("fd_reference")
    beam, _, _ = small_scene(cfg)
    terms = sim.frequency_domain_impairment_terms(
        cfg,
        beam,
        np.random.default_rng(33),
    )

    assert terms.phasor.shape == (cfg.n_sc, cfg.n_slow)
    assert terms.cfo_phase_rad.shape == (cfg.n_slow,)
    assert terms.sfo_phase_rad.shape == (cfg.n_sc, cfg.n_slow)
    assert np.all(np.diff(terms.cfo_phase_rad) > 0.0)
    assert np.ptp(terms.sfo_phase_rad[:, -1]) > 0.0


def test_disabled_fd_impairments_are_bitwise_identity():
    ideal_cfg = small_pipeline_config("fd_reference", enabled=False)
    disabled_cfg = replace(
        ideal_cfg,
        hardware=replace(
            ideal_cfg.hardware,
            cfo_hz=900.0,
            sfo_ppm=30.0,
            phase_noise_linewidth_hz=100.0,
        ),
    )
    beam, target, X = small_scene(ideal_cfg)

    ideal = sim.simulate_received_grid(
        ideal_cfg,
        beam,
        (target,),
        X,
        np.random.default_rng(34),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(35),
        return_components=True,
    )
    disabled = sim.simulate_received_grid(
        disabled_cfg,
        beam,
        (target,),
        X,
        np.random.default_rng(34),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(35),
        return_components=True,
    )

    assert np.array_equal(ideal.Y_active, disabled.Y_active)
    assert disabled.component_Y_active is not None
    assert ideal.component_Y_active is not None
    assert np.array_equal(
        ideal.component_Y_active[0], disabled.component_Y_active[0]
    )


@pytest.mark.parametrize(
    ("engine", "model", "includes_ici"),
    [
        ("td_ofdm", "time_domain_samplewise", True),
        ("fd_reference", "frequency_domain_cpe_phase_slope", False),
    ],
)
def test_pipeline_reports_selected_engine_and_hardware_fidelity(
    engine,
    model,
    includes_ici,
):
    cfg = small_pipeline_config(engine)
    beam, target, X = small_scene(cfg)

    result = sim.run_one_beam_drop(
        cfg,
        beam,
        target,
        X,
        np.random.default_rng(36),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(37),
        keep_intermediates=False,
    )

    assert result["signal_engine"] == engine
    assert result["hardware_impairments"]["enabled"] is True
    assert result["hardware_impairments"]["model"] == model
    assert result["hardware_impairments"]["includes_ici"] is includes_ici
    assert "impairment_intermediates" not in result


def test_fd_pipeline_diagnostic_terms_are_opt_in_and_use_current_components():
    cfg = small_pipeline_config("fd_reference")
    beam, target, X = small_scene(cfg)

    result = sim.run_one_beam_drop(
        cfg,
        beam,
        target,
        X,
        np.random.default_rng(38),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(39),
        keep_intermediates=True,
    )

    intermediates = result["impairment_intermediates"]
    assert intermediates["receiver_phasor"].shape == (cfg.n_sc, cfg.n_slow)
    assert intermediates["ideal_Y_active"].shape == (
        cfg.n_rx,
        cfg.n_sc,
        cfg.n_slow,
    )
    assert result["snr_diagnostics"][0]["signal_engine"] == "fd_reference"


def test_scene_summary_and_npz_record_hardware_contract(tmp_path):
    cfg = small_pipeline_config("fd_reference")
    beam, target, X = small_scene(cfg)
    result = sim.run_one_beam_drop(
        cfg,
        beam,
        target,
        X,
        np.random.default_rng(40),
        phases_rad=(0.0,),
        impairment_rng=np.random.default_rng(41),
        keep_intermediates=True,
    )
    result["cfg"] = cfg

    summary = sim.scene_summary(result)
    path = sim.write_intermediates_npz(
        tmp_path / "demo_intermediates.npz",
        result,
    )

    assert summary["hardware_impairments"]["cfo_hz"] == cfg.hardware.cfo_hz
    assert summary["hardware_impairments"]["includes_ici"] is False
    assert summary["hardware_impairments"]["model"] == (
        "frequency_domain_cpe_phase_slope"
    )
    with np.load(path) as saved:
        assert {
            "X",
            "Y",
            "H",
            "RD",
            "P_RD",
            "threshold",
            "cfar_mask",
            "impairment_receiver_phasor",
            "impairment_ideal_Y_active",
        } <= set(saved.files)


def test_cli_exposes_hardware_diagnostic_and_statistics_only_modes():
    parser = sim.build_parser()
    diagnostic = parser.parse_args(
        [
            "demo",
            "--hardware-impairments",
            "--cfo-hz",
            "80",
            "--sfo-ppm",
            "5",
            "--phase-noise-linewidth-hz",
            "20",
            "--phase-noise-seed",
            "123",
            "--save-intermediates",
        ]
    )
    statistics = parser.parse_args(["mc-position", "--statistics-only"])

    assert diagnostic.hardware_impairments is True
    assert diagnostic.cfo_hz == 80.0
    assert diagnostic.sfo_ppm == 5.0
    assert diagnostic.phase_noise_linewidth_hz == 20.0
    assert diagnostic.phase_noise_seed == 123
    assert diagnostic.save_intermediates is True
    assert statistics.statistics_only is True
