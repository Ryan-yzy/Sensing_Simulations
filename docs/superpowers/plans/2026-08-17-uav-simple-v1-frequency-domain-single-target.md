# UAV-Simple-v1 Frequency-Domain Single-Target Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and execute a reproducible Python frequency-domain simulation for one UAV target, including independent eight-beam processing, 2-D CA-CFAR detection, and horizontal spatial-FFT angle estimation.

**Architecture:** Keep the new work isolated in `uav_simple_v1_fd_20260817/`. The numerical chain is implemented as one readable program, as the source guide recommends for v1; a focused pytest file protects axes, signs, beam isolation, CFAR behavior, and deterministic end-to-end output. Generated PNG/CSV/JSON artifacts and the Chinese execution report remain inside the new directory.

**Tech Stack:** Python 3.11+, NumPy, SciPy, Matplotlib, pytest

**Execution status (2026-08-17):** Implemented and executed inline. All 13 new tests and all 45 pre-existing repository tests pass; actual results and limitations are recorded in `uav_simple_v1_fd_20260817/执行情况汇报.md`.

---

## File map

- `uav_simple_v1_fd_20260817/single_target_fd.py`: configuration, geometry, echo model, RD processing, CFAR, angle FFT, eight-beam scan, plotting, and CLI.
- `uav_simple_v1_fd_20260817/tests/test_single_target_fd.py`: deterministic unit and integration checks.
- `uav_simple_v1_fd_20260817/README.md`: commands, output layout, and model boundary summary.
- `uav_simple_v1_fd_20260817/outputs/`: generated figures and machine-readable summaries.
- `uav_simple_v1_fd_20260817/执行情况汇报.md`: actual environment, commands, results, and known issues after execution.

### Task 1: Create the isolated simulation skeleton

**Files:**
- Create: `uav_simple_v1_fd_20260817/single_target_fd.py`
- Create: `uav_simple_v1_fd_20260817/tests/test_single_target_fd.py`
- Create: `uav_simple_v1_fd_20260817/README.md`

- [ ] **Step 1: Define the fixed data model and axes**

Implement immutable `SimConfig`, `Beam`, `Target`, and `Detection` dataclasses with the guide's values (`3276` subcarriers, `4096` range bins, `256` slow-time samples, four receive elements), plus centralized `derived_axes()` and `validate_config()` functions. The core signatures are:

```python
def default_config() -> SimConfig: ...
def validate_config(cfg: SimConfig) -> None: ...
def derived_axes(cfg: SimConfig) -> dict[str, np.ndarray]: ...
def build_beams(cfg: SimConfig) -> list[Beam]: ...
```

- [ ] **Step 2: Add the initial failing shape/axis test**

```python
def test_default_shapes_and_axes():
    cfg = sim.default_config()
    sim.validate_config(cfg)
    axes = sim.derived_axes(cfg)
    assert cfg.n_sc == 3276
    assert cfg.n_range_fft == 4096
    assert cfg.n_slow == cfg.n_doppler_fft == 256
    assert np.all(np.diff(axes["range_m"]) > 0)
    assert axes["velocity_mps"][cfg.n_doppler_fft // 2] == pytest.approx(0.0)
    assert len(sim.build_beams(cfg)) == 8
```

- [ ] **Step 3: Run the focused test**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_single_target_fd.py -q`

Expected: the shape/axis test passes; later tests may still be absent.

### Task 2: Implement and verify the deterministic signal-processing chain

**Files:**
- Modify: `uav_simple_v1_fd_20260817/single_target_fd.py`
- Modify: `uav_simple_v1_fd_20260817/tests/test_single_target_fd.py`

- [ ] **Step 1: Implement reference, steering, echo, and channel estimation**

Use explicit RNG injection, unit-modulus QPSK, `exp(-j2*pi*f*tau)` delay, `exp(+j2*pi*fd*t)` Doppler, and the documented horizontal steering vector. Keep arrays ordered as `(rx, subcarrier, slow_time)`.

```python
def make_qpsk_reference(rng, cfg) -> np.ndarray: ...
def rx_ula_steering(az_deg, el_deg, cfg) -> np.ndarray: ...
def simulate_fd_echo(cfg, beam, target, X, rng, *, snr_in_db=None,
                     noise_enabled=True) -> np.ndarray: ...
def estimate_channel(Y, X) -> np.ndarray: ...
```

- [ ] **Step 2: Implement range, Doppler, and power processing**

Center active subcarriers in the 4096-point grid, apply Hann windows, run range IFFT and shifted Doppler FFT, and retain per-element complex RD values for angle estimation.

```python
def range_process(H, cfg) -> np.ndarray: ...
def doppler_process(HR, cfg) -> np.ndarray: ...
def range_doppler_cube(H, cfg) -> np.ndarray: ...
def make_rd_power(RD) -> np.ndarray: ...
```

- [ ] **Step 3: Add sign and monotonicity tests**

The tests generate noiseless analytic channels and require:

```python
assert abs(range_hat - 120.0) <= 1.3
assert velocity_hat_for_positive_target > 0
assert velocity_hat_for_negative_target < 0
assert np.all(np.diff(estimated_ranges_for_increasing_truth) > 0)
```

- [ ] **Step 4: Run the deterministic tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_single_target_fd.py -q`

Expected: all deterministic range/Doppler tests pass with finite arrays.

### Task 3: Add CA-CFAR and horizontal angle FFT

**Files:**
- Modify: `uav_simple_v1_fd_20260817/single_target_fd.py`
- Modify: `uav_simple_v1_fd_20260817/tests/test_single_target_fd.py`

- [ ] **Step 1: Implement vectorized 2-D CA-CFAR**

Use SciPy convolution over the power map with a binary training mask, calculate `N_T=300` and `alpha=N_T*(pfa**(-1/N_T)-1)`, invalidate map edges, and keep only 3x3 local maxima.

```python
def ca_cfar_2d(P_RD, cfg) -> tuple[np.ndarray, np.ndarray]: ...
def extract_local_peaks(mask, P_RD) -> list[tuple[int, int]]: ...
def select_strongest_peak(peaks, P_RD) -> tuple[int, int] | None: ...
```

- [ ] **Step 2: Implement angle estimation without receive-element summation**

Extract `RD[:, r_bin, d_bin]`, perform a 64-point shifted FFT, and map normalized spatial frequency through `asin(fs / (d_h_lambda*cos(el_prior)))`, clipping the inverse-sine argument.

```python
def extract_spatial_snapshot(RD, r_bin, d_bin) -> np.ndarray: ...
def estimate_azimuth_fft(snapshot, el_prior_deg, cfg) -> tuple[float, np.ndarray, np.ndarray]: ...
```

- [ ] **Step 3: Add CFAR/angle tests**

Require no detection on an all-zero map, a detection for an isolated strong interior cell, monotonic angle estimates for `[-20, -10, 0, 10, 20]` degrees, and at most six degrees noiseless angle error.

- [ ] **Step 4: Run the focused tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_single_target_fd.py -q`

Expected: CA-CFAR and angle tests pass; `N_T` is exactly 300.

### Task 4: Orchestrate demo and independent eight-beam scan

**Files:**
- Modify: `uav_simple_v1_fd_20260817/single_target_fd.py`
- Modify: `uav_simple_v1_fd_20260817/tests/test_single_target_fd.py`

- [ ] **Step 1: Add single-drop and scan orchestration**

Implement these calls so every beam independently creates and processes its own cube. Propagate the same target to each beam's CPI start via `R(t)=R0-v*t`; never concatenate or coherently combine beam data.

```python
def run_one_beam_drop(cfg, beam, target, X, rng, *, snr_in_db=None,
                      keep_intermediates=True) -> dict: ...
def run_single_target_demo(cfg=None) -> dict: ...
def run_eight_beam_scan(cfg, target, rng) -> list[dict]: ...
```

- [ ] **Step 2: Add beam-isolation and reproducibility tests**

For a target at `(-15, 34)` degrees under the rectangular pattern, assert that only `H0V1` has nonzero target gain. Run the demo twice with seed `20260817` and assert identical detection fields.

- [ ] **Step 3: Run integration tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_single_target_fd.py -q`

Expected: every test passes and the default demo detects the target in `H0V1`.

### Task 5: Generate plots, summaries, and an SNR smoke sweep

**Files:**
- Modify: `uav_simple_v1_fd_20260817/single_target_fd.py`
- Create: `uav_simple_v1_fd_20260817/outputs/demo_range_doppler.png`
- Create: `uav_simple_v1_fd_20260817/outputs/demo_cfar.png`
- Create: `uav_simple_v1_fd_20260817/outputs/demo_angle_spectrum.png`
- Create: `uav_simple_v1_fd_20260817/outputs/demo_summary.json`
- Create: `uav_simple_v1_fd_20260817/outputs/eight_beam_scan.csv`
- Create: `uav_simple_v1_fd_20260817/outputs/snr_sweep.csv`

- [ ] **Step 1: Add a noninteractive CLI and plotting functions**

The default `all` command runs the deterministic demo, eight-beam scan, and a small statistically labeled smoke sweep. Use Matplotlib's `Agg` backend and record truth/estimate markers on all diagnostic plots.

- [ ] **Step 2: Execute the complete simulation**

Run: `python uav_simple_v1_fd_20260817/single_target_fd.py all --output-dir uav_simple_v1_fd_20260817/outputs --snr-grid-db=-45,-42,-40,-38`

Expected: exit code zero, three PNG files, JSON/CSV summaries, and a printed structured detection line.

- [ ] **Step 3: Verify artifacts and rerun tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_single_target_fd.py -q`

Expected: all tests pass after the exact production execution path has run.

### Task 6: Write the execution report

**Files:**
- Create: `uav_simple_v1_fd_20260817/执行情况汇报.md`
- Modify: `uav_simple_v1_fd_20260817/README.md`

- [ ] **Step 1: Record measured outputs, not guide examples**

Copy the actual detected bins, range/velocity/angle errors, scan outcome, smoke-sweep table, test count, runtime, and artifact list into the report. Clearly label the short SNR sweep as a functional smoke test rather than a converged Pd/Pfa study.

- [ ] **Step 2: Document known limitations and issues**

At minimum discuss four-element angular resolution, zero-padding versus physical resolution, CFAR edge exclusion, small-sample Pfa uncertainty, rectangular beam discontinuities/overlap, CPI-B constant-angle motion approximation, memory use, and the deferred radar-equation/vertical-angle work.

- [ ] **Step 3: Perform final checks**

Run tests once more, list output file sizes, and scan the report for stale sample values or claims unsupported by generated artifacts.

Expected: implementation, artifacts, tests, and report are mutually consistent and reproducible from the README commands.
