# ZTE RAN4#120 ISAC Coexistence Simulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Python baseline that follows ZTE R4-2611910 for UMa UAV sensing coexistence, reproduces its large-scale calibration trend, and evaluates range-Doppler/angle detection under AWGN plus adjacent-channel interference.

**Architecture:** Split the work into a standards-facing system-level simulator and a signal-processing simulator. The system-level part drops UAVs, evaluates 36.777 UMa-AV LOS/pathloss, small-UAV RCS, antenna gain, and mono/bistatic coupling loss; the PHY part turns a selected SLS SNR into an OFDM sensing cube, applies two-dimensional CA-CFAR and spatial FFT, and reports the R4-2611910 metrics. Every value is labelled as `R4-2611910`, `RAN1/3GPP agreement`, or `engineering default` so that later meeting updates can replace assumptions without rewriting algorithms.

**Tech Stack:** Python 3.8+, NumPy, Matplotlib, PyYAML, openpyxl (reference-data extraction only), pytest.

---

## Evidence and scope lock

The implementation must preserve these evidence levels:

- `R4-2611910` is a ZTE/Sanechips company proposal submitted for approval. It is not a RAN4 Agreement as of 2026-08-16 because RAN4#120 is scheduled for 2026-08-24 to 2026-08-28.
- `R4-2602286` is the referenced RAN4#118 approved WF. It says RAN4 should align coexistence scenarios, assumptions, metrics, and propagation characterization with RAN1 as much as possible.
- The RAN1 agreement block reproduced by ZTE in `R4-2601848` supplies the UAV drop, antenna, propagation, receiver-noise, and interference assumptions.
- The two XLSX files packaged with `R4-2611910` are calibration evidence. Their sheet labels and some repeated columns are internally inconsistent; tests may use them as CDF reference curves, but must not silently reinterpret mislabeled columns.

The baseline uses the following values:

| Item | Baseline | Evidence / handling |
|---|---:|---|
| Scenario | UMa-AV | RAN1 agreement reproduced in R4-2601848 |
| Layout | 7 sites, 3 sectors/site; center-site targets only | RAN1 agreement |
| ISD | 500 m | RAN1 agreement and R4-2611910 XLSX |
| BS height | 25 m | RAN1 agreement |
| UAV size | 0.3 m × 0.4 m × 0.2 m | RAN1 agreement |
| UAV count | 5 targets/sector | RAN1 agreement |
| UAV altitude | uniform 25–300 m | RAN1 agreement |
| UAV horizontal speed | uniform 0–180 km/h | RAN1 agreement |
| UAV vertical speed | 0 km/h | RAN1 agreement |
| Minimum BS-target and target-target distance | 10 m | RAN1 agreement |
| Carrier | 6.4 GHz | Exact R4-2611910 attachment calibration; add a separate 7.0 GHz profile because Figure 2.1.1 says 7 GHz |
| Bandwidth / SCS | 100 MHz / 30 kHz | RAN1 agreement reproduced in R4-2601848 |
| BS Tx power | 46 dBm | R4-2611910 XLSX and 36.777 UMa-AV calibration |
| BS NF | 5 dB | RAN1 agreement |
| Element pattern | 90° horizontal HPBW, 65° vertical HPBW, 30 dB caps, 6.4 dBi maximum gain | R4-2611910 XLSX |
| Array terms | Msub=3 at 0.7λ, M=2, N=8, dh=0.5λ, dv=2.1λ, mechanical tilt=6° | R4-2611910 XLSX; keep the original terms in configuration |
| Steering | ideal steering toward target; boresight retained as comparison | Proposal 1 and Figure 2.1.1 |
| Pathloss | 36.777 UMa-AV LOS/NLOS and shadow fading; Alternative 3 fast fading has K=15 dB | RAN1 agreement and TR 36.777 |
| Small-UAV RCS | lognormal in dBsm, μ=-12.81, σ=3.74 | TR 38.901 v19.2.0 Table 7.9.2.1-1 |
| Beams / sensing samples / scan period | 4 beams; 2×128 slow-time symbols per direction; 576 ms | R4-2611910 text |
| Bistatic synchronization | 0 μs error | Proposal 4 |
| Noise and ACI | AWGN; ACI represented as additional Gaussian noise or specified SINR degradation | R4-2611910 Step 3 |
| Detector | two-dimensional CA-CFAR | R4-2611910 Step 5 |
| KPI targets | Pd≥95%, Pfa≤5%, UMa horizontal≤5 m, vertical≤8 m, velocity≤4 m/s | R4-2611910 Proposal 2 / TR 38.914 table |

Engineering defaults required because R4-2611910 does not specify them:

- 273 occupied RBs and a 4096-point OFDM FFT for the 100 MHz / 30 kHz profile.
- QPSK known symbols generated from a fixed random seed.
- CA-CFAR training/guard half-widths `(8, 4)` and `(2, 1)` in range/Doppler, configurable in YAML.
- A single target for the first waveform test and Monte Carlo target/no-target trials for KPI sweeps.
- A 16× oversampled angle FFT; the physical array remains configurable.

## File map

- Create `pyproject.toml`: project metadata, dependencies, and CLI entry point.
- Create `README.md`: quick start, evidence-strength warning, outputs, and known limitations.
- Create `configs/r4_2611910_baseline.yaml`: proposal-aligned baseline plus explicit engineering defaults.
- Create `src/zte_isac_sim/config.py`: validated nested dataclasses and YAML loader.
- Create `src/zte_isac_sim/propagation.py`: UAV drops, 36.777 UMa-AV LOS/pathloss/shadowing, RCS, element/array gains, and coupling loss.
- Create `src/zte_isac_sim/waveform.py`: known OFDM signal, mono/bistatic delay-Doppler-spatial echo, and additive noise/ACI.
- Create `src/zte_isac_sim/detection.py`: range-Doppler construction, two-dimensional CA-CFAR, peak extraction, spatial FFT, and coordinate conversion.
- Create `src/zte_isac_sim/simulation.py`: SLS CDF calibration, PHY Monte Carlo, KPI aggregation, and deterministic result schema.
- Create `src/zte_isac_sim/cli.py`: `calibrate`, `snapshot`, and `sweep` commands.
- Create `scripts/extract_reference_cdfs.py`: read only the two official XLSX attachments and export labelled CSV reference curves.
- Create `tests/test_config.py`, `tests/test_propagation.py`, `tests/test_detection.py`, `tests/test_waveform.py`, and `tests/test_simulation.py`.
- Create `docs/source_analysis/R4-2611910-settings.md`: source manifest, proposal/Agreement distinction, parameter table, and unresolved differences.

## Task 1: Project skeleton and validated configuration

**Files:**
- Create: `pyproject.toml`
- Create: `configs/r4_2611910_baseline.yaml`
- Create: `src/zte_isac_sim/__init__.py`
- Create: `src/zte_isac_sim/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing configuration test**

```python
from pathlib import Path

from zte_isac_sim.config import load_config


def test_baseline_config_preserves_proposal_values():
    cfg = load_config(Path("configs/r4_2611910_baseline.yaml"))
    assert cfg.scenario.carrier_hz == 6.4e9
    assert cfg.scenario.isd_m == 500.0
    assert cfg.waveform.scs_hz == 30e3
    assert cfg.waveform.sensing_symbols == 256
    assert cfg.waveform.beams_per_scan == 4
    assert cfg.waveform.scan_period_s == 0.576
    assert cfg.bistatic.sync_error_s == 0.0
```

- [ ] **Step 2: Run the test and verify import/config failure**

Run: `python -m pytest tests/test_config.py -q`

Expected: FAIL because `zte_isac_sim.config` or the YAML file does not exist.

- [ ] **Step 3: Implement dataclasses, strict numeric checks, and YAML loading**

Define `ScenarioConfig`, `AntennaConfig`, `TargetConfig`, `WaveformConfig`, `CFARConfig`, `BistaticConfig`, `MonteCarloConfig`, and top-level `SimulationConfig`. Reject non-positive carrier/bandwidth/SCS, invalid altitude ranges, even FFT sizes smaller than occupied subcarriers, and CFAR windows that cannot fit inside the range-Doppler map.

- [ ] **Step 4: Add the baseline YAML with `source` comments on every non-engineering value**

The configuration must expose both `carrier_hz: 6.4e9` and an optional profile override `figure_2_1_1_carrier_hz: 7.0e9`; the default run uses 6.4 GHz.

- [ ] **Step 5: Run the configuration test**

Run: `python -m pytest tests/test_config.py -q`

Expected: `1 passed`.

## Task 2: UMa-AV propagation, RCS, and antenna calibration

**Files:**
- Create: `src/zte_isac_sim/propagation.py`
- Test: `tests/test_propagation.py`

- [ ] **Step 1: Write deterministic tests for the 36.777 formulas**

```python
import numpy as np

from zte_isac_sim.propagation import (
    coupling_loss_db,
    uma_av_los_probability,
    uma_av_pathloss_db,
)


def test_los_probability_is_one_above_100_m():
    assert uma_av_los_probability(np.array([500.0]), np.array([101.0]))[0] == 1.0


def test_los_pathloss_matches_36777_closed_form():
    d3d = np.array([500.0])
    got = uma_av_pathloss_db(d3d, np.array([100.0]), 6.4, np.array([True]))[0]
    expected = 28.0 + 22.0 * np.log10(500.0) + 20.0 * np.log10(6.4)
    assert abs(got - expected) < 1e-12


def test_coupling_loss_is_sum_of_two_legs_and_radar_terms():
    got = coupling_loss_db(100.0, 105.0, 6.4e9, -12.81, 8.0, 9.0, 0.0, 0.0)
    wavelength_term = 10.0 * np.log10(299792458.0**2 / (4.0 * np.pi * (6.4e9) ** 2))
    expected = 100.0 + 105.0 + wavelength_term + 12.81 - 8.0 - 9.0
    assert abs(got - expected) < 1e-12
```

- [ ] **Step 2: Run the tests and verify failure**

Run: `python -m pytest tests/test_propagation.py -q`

Expected: FAIL because propagation functions do not exist.

- [ ] **Step 3: Implement target drops and 36.777 UMa-AV large-scale propagation**

For target heights 22.5–100 m, use the height-dependent LOS probability, LOS pathloss, and NLOS maximum rules in TR 36.777 Tables B-1/B-2. Above 100 m, force LOS. Apply `σSF=4.64 exp(-0.0066 hUT)` for LOS and 6 dB for NLOS.

- [ ] **Step 4: Implement RCS and antenna modes**

Sample small-UAV RCS in dBsm with a seeded normal generator. Implement the attachment element pattern, coherent subarray factor, configurable planar array factor, `boresight` weights, and `ideal_target` weights. Return every gain term separately for auditability.

- [ ] **Step 5: Implement monostatic and bistatic coupling loss**

Use the proposal attachment equation:

```text
L = PL(d1) + PL(d2) + 10log10(c^2/(4πf^2)) - RCS_dBsm
    + SF1 + SF2 - Gtx - Grx
```

For monostatic mode, reuse the same geometry for both legs but draw/correlate shadowing according to a configurable coefficient. For bistatic mode, calculate both legs independently and enforce zero synchronization error in the baseline.

- [ ] **Step 6: Run propagation tests**

Run: `python -m pytest tests/test_propagation.py -q`

Expected: all tests pass.

## Task 3: Extract and compare the official calibration CDFs

**Files:**
- Create: `scripts/extract_reference_cdfs.py`
- Create: `reference/r4_2611910_monostatic_cdfs.csv`
- Create: `reference/r4_2611910_bistatic_cdfs.csv`
- Modify: `src/zte_isac_sim/simulation.py`
- Test: `tests/test_simulation.py`

- [ ] **Step 1: Write the reference-extraction test**

```python
from pathlib import Path

from scripts.extract_reference_cdfs import extract_workbook


def test_reference_extractor_keeps_percentile_and_sheet_label(tmp_path):
    source = next(Path("sources/RAN4_120_ZTE_ISAC_coexistence/extracted").rglob("*monostatic*.xlsx"))
    rows = extract_workbook(source)
    row = next(r for r in rows if r["sheet"] == "UMa, Step.1" and r["percentile"] == 50)
    assert abs(row["zte_value"] - 96.682911901314) < 1e-9
```

- [ ] **Step 2: Implement read-only extraction with explicit anomaly flags**

Export only `A27:A127` and ZTE `B27:B127`. Record workbook, sheet, `A1` sheet label, chart-axis title, percentile, value, and an `anomaly` string. Flag the repeated Step values and the 6.4/7 GHz discrepancy; do not repair source files.

- [ ] **Step 3: Implement SLS calibration runs**

Generate at least 20,000 deterministic target drops. Emit CDF points for one-way pathloss, boresight coupling loss, and ideal-steering coupling loss. Calculate median error against the matching attachment curve when a trustworthy mapping exists.

- [ ] **Step 4: Add calibration acceptance checks**

The baseline passes if:

- the simulated one-way pathloss median is within 5 dB of the monostatic attachment Step.1 median (96.6829 dB);
- the ideal-steering median coupling loss is at least 20 dB better than boresight;
- all emitted CDFs are monotonic and contain finite values;
- any attachment curve without an unambiguous label is reported as `reference_only`, not used as a hard assertion.

- [ ] **Step 5: Run extraction and calibration tests**

Run: `python scripts/extract_reference_cdfs.py`

Run: `python -m pytest tests/test_simulation.py -q`

Expected: two CSVs are created and all calibration tests pass.

## Task 4: Proposal-aligned OFDM sensing echo

**Files:**
- Create: `src/zte_isac_sim/waveform.py`
- Test: `tests/test_waveform.py`

- [ ] **Step 1: Write zero-noise delay/Doppler recovery tests**

```python
import numpy as np

from zte_isac_sim.waveform import make_known_grid, simulate_echo


def test_echo_cube_shape_and_determinism(baseline_config):
    grid = make_known_grid(baseline_config.waveform, seed=7)
    a = simulate_echo(grid, range_m=150.0, radial_velocity_mps=20.0, snr_db=80.0, seed=9)
    b = simulate_echo(grid, range_m=150.0, radial_velocity_mps=20.0, snr_db=80.0, seed=9)
    assert a.shape == (256, 4096, baseline_config.antenna.rx_ports)
    assert np.array_equal(a, b)
```

- [ ] **Step 2: Implement the known OFDM resource grid and time-domain symbols**

Map 273 RBs symmetrically around DC, generate fixed QPSK symbols, use a 4096-point IFFT, and append the configured CP. Keep `occupied_subcarriers`, `fft_size`, and symbol timing in the result metadata.

- [ ] **Step 3: Implement mono/bistatic target echo**

Apply per-subcarrier delay, per-symbol Doppler, and per-port spatial phase. In bistatic mode use total path length and the configured TX/RX geometry; reject non-zero sync error in baseline-validation mode but allow it for sensitivity sweeps.

- [ ] **Step 4: Add AWGN and adjacent-channel interference**

Convert SLS received power to SNR using `-174 dBm/Hz + 10log10(BW) + NF`. Model ACI as an independent complex Gaussian term whose power is either given directly in dBm or derived from an SINR-degradation value.

- [ ] **Step 5: Run waveform tests**

Run: `python -m pytest tests/test_waveform.py -q`

Expected: all waveform tests pass.

## Task 5: Range-Doppler, two-dimensional CA-CFAR, and angle estimation

**Files:**
- Create: `src/zte_isac_sim/detection.py`
- Test: `tests/test_detection.py`

- [ ] **Step 1: Write the CFAR scaling test from R4-2611910**

```python
from zte_isac_sim.detection import cfar_alpha, training_cell_count


def test_cfar_alpha_matches_proposal_equation():
    n = training_cell_count(training_range=8, training_doppler=4, guard_range=2, guard_doppler=1)
    expected = n * (0.05 ** (-1.0 / n) - 1.0)
    assert abs(cfar_alpha(0.05, n) - expected) < 1e-12
```

- [ ] **Step 2: Implement the range-Doppler pipeline**

FFT received time samples, divide by the known grid for channel estimation, IFFT over occupied subcarriers for delay, and FFT over the 256 slow-time symbols for Doppler. Noncoherently combine port powers for CFAR, while retaining the complex per-port value at each peak for angle processing.

- [ ] **Step 3: Implement two-dimensional CA-CFAR without wraparound leakage**

Use the exact R4-2611910 training-cell count and threshold scaling. Exclude guard and CUT cells, handle edges by marking them unavailable, and return threshold, detections, and local noise estimates.

- [ ] **Step 4: Implement peak matching and angle FFT**

Cluster adjacent detections, select peak cells, reshape port values into the configured spatial matrix, apply a two-dimensional FFT, recover sine-space `(u,v)`, and convert to azimuth/elevation using `u=cos(el)sin(az)` and `v=sin(el)`.

- [ ] **Step 5: Run detection tests**

Run: `python -m pytest tests/test_detection.py -q`

Expected: all detector tests pass, including a noise-only empirical false-alarm smoke test within a statistically reasonable tolerance.

## Task 6: Monte Carlo KPIs, CLI, plots, and technical handoff

**Files:**
- Modify: `src/zte_isac_sim/simulation.py`
- Create: `src/zte_isac_sim/cli.py`
- Create: `README.md`
- Create: `docs/source_analysis/R4-2611910-settings.md`
- Test: `tests/test_simulation.py`

- [ ] **Step 1: Implement metric definitions exactly as labelled by the proposal**

Report `Pd`, `Pmiss`, `PF1` (target-free trials), `PF2` (unmatched detections / all detections), horizontal error, vertical error, range error, radial-velocity error, and KPI pass/fail. Never collapse PF1 and PF2 into one value.

- [ ] **Step 2: Implement deterministic CLI commands**

```text
python -m zte_isac_sim.cli calibrate --config configs/r4_2611910_baseline.yaml
python -m zte_isac_sim.cli snapshot --config configs/r4_2611910_baseline.yaml --snr-db 10 --aci-db -inf
python -m zte_isac_sim.cli sweep --config configs/r4_2611910_baseline.yaml --snr-db -10:20:5 --aci-degradation-db 0:12:3
```

Each command writes a timestamp-free deterministic directory under `outputs/`, containing `metadata.json`, numeric CSVs, and PNG plots.

- [ ] **Step 3: Plot calibration and KPI outputs**

Create the following figures: proposal-reference vs simulated pathloss CDF, boresight vs ideal-steering coupling-loss CDF, one representative range-Doppler map with CFAR detections, Pd/PF1/PF2 vs SNR, and localization/velocity error vs ACI degradation.

- [ ] **Step 4: Write the source analysis and limitations**

Document the 6.4/7 GHz mismatch, attachment sheet-copy anomalies, unspecified waveform/CFAR-window values, the use of RCS model 1, the simplified Gaussian ACI assumption, and that the #120 contribution is a proposal rather than meeting consensus.

- [ ] **Step 5: Run the complete verification**

Run: `python -m pytest -q`

Run: `python -m zte_isac_sim.cli calibrate --config configs/r4_2611910_baseline.yaml`

Run: `python -m zte_isac_sim.cli snapshot --config configs/r4_2611910_baseline.yaml --snr-db 15 --aci-degradation-db 0`

Expected: tests pass, JSON/CSV/PNG files are produced, calibration acceptance is recorded, and the snapshot returns finite range/Doppler/angle estimates.

## Self-review result

- Spec coverage: official proposal retrieval, evidence extraction, mono/bistatic SLS, physical-layer processing, CA-CFAR, angle estimation, ACI, KPIs, and calibration are each mapped to tasks.
- Placeholder scan: every step is concrete; missing proposal values are explicit engineering defaults in YAML.
- Type consistency: all modules consume one `SimulationConfig`; carrier uses Hz in configuration and GHz only inside the 36.777 formulas; RCS is dBsm; loss/gain values are dB; time is seconds.
- Git note: `E:\标准相关资料\Sensing_simulations` is not currently recognized as a Git working tree, so this plan contains no commit steps and will not stage changes in the parent standards repository.
- Execution choice: the user requested “先规划再行动”; therefore use inline execution in this session after this plan is saved and reviewed.
