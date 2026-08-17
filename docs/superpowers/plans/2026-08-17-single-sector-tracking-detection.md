# Single-Sector Tracking Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the existing multi-port noncoherent baseline into a single-site, single-sector, single-target tracking-stage OFDM detection baseline with fixed coherent beamforming and empirically measured map false alarms.

**Architecture:** Keep the R4 system-level calibration path and its source parameters isolated from a new tracking PHY configuration. The tracking chain generates an explicit multi-port echo, performs per-port LS estimation, coherently combines ports with a unit-norm tracking weight, builds one range-Doppler power map, applies single-look CA-CFAR, and aggregates detection-centered Monte Carlo metrics.

**Tech Stack:** Python 3.8+, NumPy, SciPy, Matplotlib, PyYAML, pytest

---

### Task 1: Separate reference and tracking configurations

**Files:**
- Create: `configs/r4_2611910_reference.yaml`
- Create: `configs/single_sector_tracking_detection.yaml`
- Modify: `src/zte_isac_sim/config.py`
- Modify: `tests/conftest.py`
- Test: `tests/test_config.py`

- [x] **Step 1: Write failing tracking configuration tests**

```python
def test_tracking_config_is_single_sector_detection_baseline(tracking_config):
    assert tracking_config.scenario.base_stations == 1
    assert tracking_config.scenario.sectors == 1
    assert tracking_config.scenario.targets == 1
    assert tracking_config.scenario.phase == "tracking"
    assert tracking_config.array.rows * tracking_config.array.cols == 16
    assert tracking_config.cfar.pfa_cell == 1.0e-5


def test_tracking_config_rejects_non_unit_scenario(tmp_path):
    data = yaml.safe_load(Path("configs/single_sector_tracking_detection.yaml").read_text())
    data["scenario"]["sectors"] = 3
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="single base station"):
        load_tracking_config(path)
```

- [x] **Step 2: Run tests and verify missing loader/config failure**

Run: `python -m pytest tests/test_config.py -q`

Expected: FAIL because `load_tracking_config` and the tracking YAML do not exist.

- [x] **Step 3: Add focused tracking dataclasses and validation**

```python
@dataclass(frozen=True)
class TrackingBeamConfig:
    azimuth_deg: float
    elevation_deg: float
    target_direction_mode: str
    minimum_tx_relative_gain_db: float
    receive_combining: str
    spatial_fft_diagnostic: bool
    fixed_offset_azimuth_deg: float = 0.0
    fixed_offset_elevation_deg: float = 0.0


@dataclass(frozen=True)
class NoiseConfig:
    snr_db_per_port_at_beam_center: float
    extra_noise_degradation_db: float
```

Implement `load_tracking_config()` with finite-value, array-size, window-fit, CP, matching-gate, and Monte Carlo validation. Preserve `load_config()` for the reference calibration path.

- [x] **Step 4: Run configuration tests**

Run: `python -m pytest tests/test_config.py -q`

Expected: PASS.

### Task 2: Add fixed tracking-beam spatial modelling

**Files:**
- Modify: `src/zte_isac_sim/propagation.py`
- Test: `tests/test_propagation.py`

- [x] **Step 1: Write failing array-gain and sampling tests**

```python
def test_tracking_array_gain_is_unity_at_beam_center(tracking_config):
    gain = array_relative_gain(0.0, 5.0, 0.0, 5.0, tracking_config.array)
    assert gain == pytest.approx(1.0, abs=1e-12)


def test_uniform_in_beam_samples_meet_gain_threshold(tracking_config):
    rng = np.random.RandomState(17)
    samples = [sample_tracked_target_direction(tracking_config, rng) for _ in range(100)]
    assert min(sample["tx_relative_gain_db"] for sample in samples) >= -3.0 - 1e-9
```

- [x] **Step 2: Run tests and verify missing-function failure**

Run: `python -m pytest tests/test_propagation.py -q`

Expected: FAIL because tracking steering utilities do not exist.

- [x] **Step 3: Implement array response, weights, relative gain, and sampling**

```python
def tracking_beam_weights(azimuth_deg, elevation_deg, array):
    response = array_steering_vector(azimuth_deg, elevation_deg, array)
    return response / np.linalg.norm(response)


def array_relative_gain(target_azimuth_deg, target_elevation_deg,
                        steering_azimuth_deg, steering_elevation_deg, array):
    weights = tracking_beam_weights(steering_azimuth_deg, steering_elevation_deg, array)
    response = array_steering_vector(target_azimuth_deg, target_elevation_deg, array)
    return float(abs(np.vdot(weights, response)) ** 2 / array.rx_ports)
```

Support `beam_center`, `fixed_offset`, and seeded rejection sampling for `uniform_in_beam` inside the local tracking lobe.

- [x] **Step 4: Run propagation tests**

Run: `python -m pytest tests/test_propagation.py -q`

Expected: PASS, including 16-port center gain of 12.04 dB.

### Task 3: Make the waveform boundary-safe and beam-aware

**Files:**
- Modify: `src/zte_isac_sim/waveform.py`
- Test: `tests/test_waveform.py`

- [x] **Step 1: Write failing CP, Doppler, gain, and reproducibility tests**

```python
def test_echo_rejects_delay_at_cp(small_tracking_waveform):
    boundary_range = SPEED_OF_LIGHT_MPS * small_tracking_waveform.cp_duration_s / 2.0
    with pytest.raises(ValueError, match="target delay exceeds the CP"):
        simulate_echo(..., range_m=boundary_range)


def test_extra_noise_degradation_matches_effective_snr():
    first = noise_variances(10.0, 6.0)
    second = noise_variances(4.0, 0.0)
    assert first["total"] == pytest.approx(second["total"])
```

- [x] **Step 2: Run waveform tests and verify failures**

Run: `python -m pytest tests/test_waveform.py -q`

Expected: FAIL on old ACI naming and missing runtime CP enforcement.

- [x] **Step 3: Implement the fast post-FFT model boundaries**

```python
if delay_s >= waveform.cp_duration_s:
    raise ValueError("target delay exceeds the CP; the fast post-FFT model is invalid")

scalar_echo *= np.sqrt(tx_relative_gain)
normalized_doppler = abs(doppler_hz) / waveform.scs_hz
if normalized_doppler > 0.1:
    warnings.warn("intra_symbol_doppler_not_modelled", RuntimeWarning)
```

Rename ACI fields to neutral extra-noise terminology and expose timing metadata.

- [x] **Step 4: Run waveform tests**

Run: `python -m pytest tests/test_waveform.py -q`

Expected: PASS.

### Task 4: Replace port-power summation with coherent beamforming

**Files:**
- Modify: `src/zte_isac_sim/detection.py`
- Test: `tests/test_detection.py`

- [x] **Step 1: Write failing beamforming and single-look CFAR tests**

```python
def test_beamforming_preserves_unit_noise_variance(tracking_config):
    rng = np.random.RandomState(13)
    noise = (rng.randn(200000, 16) + 1j * rng.randn(200000, 16)) / np.sqrt(2.0)
    weights = tracking_beam_weights(0.0, 5.0, tracking_config.array)
    combined = beamform_channel_grid(noise[:, None, :], weights)[:, 0]
    assert np.mean(abs(combined) ** 2) == pytest.approx(1.0, rel=0.02)
```

- [x] **Step 2: Run detection tests and verify old-interface failures**

Run: `python -m pytest tests/test_detection.py -q`

Expected: FAIL because `beamform_channel_grid` is missing and RD processing expects three dimensions.

- [x] **Step 3: Implement LS estimation, unit-norm combining, and 2D RD processing**

```python
def estimate_channel_grid(received_grid, known_grid):
    return np.asarray(received_grid) / np.asarray(known_grid)[:, :, None]


def beamform_channel_grid(channel_grid, weights):
    weights = np.asarray(weights).reshape(-1)
    if not np.isclose(np.vdot(weights, weights).real, 1.0):
        raise ValueError("tracking weights must have unit norm")
    return np.einsum("mkp,p->mk", channel_grid, np.conj(weights))
```

Make `construct_range_doppler()` accept the two-dimensional beamformed channel and make `ca_cfar_2d()` always use the standard exponential single-look alpha.

- [x] **Step 4: Run detection tests**

Run: `python -m pytest tests/test_detection.py -q`

Expected: PASS with empirical cell Pfa matching `pfa_cell`.

### Task 5: Rebuild detection-centred snapshot and Monte Carlo metrics

**Files:**
- Modify: `src/zte_isac_sim/simulation.py`
- Test: `tests/test_simulation.py`

- [x] **Step 1: Write failing metric and deterministic-chain tests**

```python
def test_phy_metrics_report_map_probabilities_and_no_estimation_kpis(tracking_config):
    metrics = aggregate_phy_metrics(target_results, target_free_counts, tracking_config)
    assert "pf1_map" in metrics
    assert "pf2_map" in metrics
    assert "detected_cluster_fraction_false" in metrics
    assert not any("horizontal" in key or "vertical" in key for key in metrics["checks"])
```

- [x] **Step 2: Run simulation tests and verify old-metric failures**

Run: `python -m pytest tests/test_simulation.py -q`

Expected: FAIL because the old pipeline reports estimation-error KPIs and a cluster-fraction `pf2`.

- [x] **Step 3: Implement target matching and empirical map metrics**

```python
pf2_map = sum(result["cfar"]["unmatched_clusters"] > 0 for result in target_results) / trials
false_clusters_per_empty_map = sum(target_free_cluster_counts) / trials
false_clusters_per_target_map = unmatched_clusters / trials
detected_cluster_fraction_false = unmatched_clusters / max(total_clusters, 1)
```

Add Wilson 95% bounds, configurable range/Doppler gates, effective output SNR metadata, direct target-free full-chain trials, gain-region Pd, and `insufficient_trials` until the configured evaluation count is reached.

- [x] **Step 4: Run simulation tests**

Run: `python -m pytest tests/test_simulation.py -q`

Expected: PASS.

### Task 6: Update commands, reports, and user documentation

**Files:**
- Modify: `src/zte_isac_sim/cli.py`
- Modify: `README.md`
- Create: `docs/recommendations/2026-08-17-single-sector-tracking-stage-baseline-modification-recommendations-zh.md`
- Test: `tests/test_cli.py`

- [x] **Step 1: Write CLI parser tests**

```python
def test_cli_uses_tracking_names_and_configs():
    parser = build_parser()
    args = parser.parse_args(["snapshot"])
    assert args.config.name == "single_sector_tracking_detection.yaml"
    assert hasattr(args, "extra_noise_degradation_db")
```

- [x] **Step 2: Run CLI tests and verify old command/naming failure**

Run: `python -m pytest tests/test_cli.py -q`

Expected: FAIL on the old `calibrate` and `aci_degradation_db` interface.

- [x] **Step 3: Implement tracking-stage commands and detection plots**

Use `calibrate-reference`, `snapshot`, and `sweep`; default the first to the reference YAML and the latter two to the tracking YAML. Write JSON/CSV metadata with `Pd`, `Pmiss`, `PF1_map`, `PF2_map`, confidence bounds, gain-region summaries, and neutral extra-noise names.

- [x] **Step 4: Run the complete validation suite and smoke commands**

Run: `python -m pytest -q`

Expected: all tests pass.

Run: `python -m zte_isac_sim.cli snapshot --snr-db-per-port-at-beam-center 0 --seed 9`

Expected: command completes and writes tracking snapshot metadata without estimation-error KPI checks.

Run: `python -m zte_isac_sim.cli sweep --snr-db-per-port-at-beam-center 0 --extra-noise-degradation-db 0 --trials 2`

Expected: command completes, reports `insufficient_trials`, and writes detection-centred CSV/JSON outputs.
