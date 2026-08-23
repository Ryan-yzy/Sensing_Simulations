# UAV-Simple-v2 Modular Multi-Target and SNR Definition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor the validated v1 simulation into focused modules, document every physical quantity and sign convention, add actual multi-target estimation, and define an unambiguous input SNR suitable for algorithm evaluation.

**Architecture:** Create a `uav_sensing_sim` package with one responsibility per module while keeping `single_target_fd.py` as a backward-compatible CLI/API facade. Multi-target echoes are summed in the frequency domain, CA-CFAR returns all local peaks, every peak gets its own array snapshot and azimuth estimate, and gated one-to-one assignment evaluates estimates against truth. SNR is defined per target, per receive element, per occupied RE, before coherent range-Doppler processing, at unit transmit-beam voltage gain.

**Tech Stack:** Python 3.8-compatible syntax, NumPy, SciPy, Matplotlib, pytest

**Execution status (2026-08-17):** Completed inline. All 20 simulation tests and all 45 pre-existing repository tests pass. The two-target demo yields two gated matches, no misses, and no false local-peak detections.

---

## File map

- `uav_simple_v1_fd_20260817/uav_sensing_sim/config.py`: physical constants, dataclasses, validation, axes, beam timing and geometry.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/model.py`: QPSK, array steering, SNR conversion and single/multi-target frequency-domain echoes.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/processing.py`: range/Doppler FFT, power map, CA-CFAR, local peaks and per-peak angle estimates.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/simulation.py`: single/multi-target drops, scans, association and SNR sweep.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/plotting.py`: figures and machine-readable output formatting.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/cli.py`: command parsing and execution.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py`: supported public API.
- `uav_simple_v1_fd_20260817/single_target_fd.py`: compatibility re-export and legacy script entry.
- `uav_simple_v1_fd_20260817/tests/test_single_target_fd.py`: existing regression coverage.
- `uav_simple_v1_fd_20260817/tests/test_multitarget_and_snr.py`: new SNR and multi-target coverage.
- `uav_simple_v1_fd_20260817/SNR定义与选择说明.md`: mathematical definition, alternatives and recommendation.
- `uav_simple_v1_fd_20260817/README.md`: updated commands and module map.
- `uav_simple_v1_fd_20260817/执行情况汇报.md`: appended v2 execution results and limitations.

### Task 1: Lock the SNR contract and commented physical data model

**Files:**
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/config.py`
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/model.py`
- Create: `uav_simple_v1_fd_20260817/tests/test_multitarget_and_snr.py`

- [ ] **Step 1: Write SNR scaling tests**

```python
def test_reference_re_snr_maps_to_voltage_amplitude():
    cfg = replace(default_config(), noise_var=2.5)
    assert target_voltage_magnitude(cfg, 0.0) ** 2 == pytest.approx(2.5)
    assert target_voltage_magnitude(cfg, -10.0) ** 2 == pytest.approx(0.25)

def test_beam_power_gain_changes_actual_re_snr():
    assert actual_re_snr_db(-10.0, beam_voltage_gain=0.5) == pytest.approx(-16.0206)
```

- [ ] **Step 2: Define and comment every physical configuration field**

Every dataclass field carries its unit and physical meaning. `Target.snr_in_db` is the reference input SNR for that target, not an intrinsic target property; `None` uses `SimConfig.snr_in_db`.

```python
@dataclass(frozen=True)
class Target:
    range_m: float                    # Slant range at scene reference time, metres.
    radial_velocity_mps: float        # Positive means approaching the base station.
    azimuth_deg: float                # Angle from +x toward +y, degrees.
    elevation_deg: float              # Angle above local horizontal, degrees.
    rcs_dbsm: float = -12.81          # Reserved for physical radar-equation mode.
    snr_in_db: float | None = None    # Per-element, per-RE reference input SNR.
```

- [ ] **Step 3: Implement the SNR helpers**

Use the exact contract

```text
SNR_RE,ref = |alpha|^2 / E|W[p,k,m]|^2 = |alpha|^2 / noise_var
SNR_RE,beam[dB] = SNR_RE,ref[dB] + 20*log10(|g_b|)
```

with `g_b=1` at beam centre. Do not include receive-array gain, range/Doppler processing gain, window loss, or FFT zero padding in the configured input SNR.

- [ ] **Step 4: Run the focused tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_multitarget_and_snr.py -q`

Expected: SNR tests pass and changing `noise_var` preserves the requested ratio.

### Task 2: Split deterministic processing without changing v1 results

**Files:**
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/processing.py`
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py`
- Modify: `uav_simple_v1_fd_20260817/single_target_fd.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_single_target_fd.py`

- [ ] **Step 1: Move focused processing functions**

Move range/Doppler/window/CFAR/angle functions unchanged in numerical behavior. Add docstrings specifying units, dimensions, transform signs, and whether quantities are voltage, amplitude, or power.

- [ ] **Step 2: Create a compatibility facade**

```python
from uav_sensing_sim import *
from uav_sensing_sim.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
```

The old test import and all four legacy CLI commands must still work.

- [ ] **Step 3: Run existing regression tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_single_target_fd.py -q`

Expected: 13 tests pass and the fixed target still estimates approximately 119.546 m, 15.224 m/s and -8.672 degrees.

### Task 3: Implement multi-target echo generation and estimation

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/model.py`
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/simulation.py`
- Modify: `uav_simple_v1_fd_20260817/tests/test_multitarget_and_snr.py`

- [ ] **Step 1: Write a noiseless superposition test**

```python
def test_multitarget_echo_equals_sum_of_single_target_components():
    multi = simulate_fd_echo_multi(cfg, beam, [target_a, target_b], X, rng,
                                   noise_enabled=False, phases_rad=[0.2, 1.1])
    single_a = simulate_target_component(cfg, beam, target_a, X, phase_rad=0.2)
    single_b = simulate_target_component(cfg, beam, target_b, X, phase_rad=1.1)
    assert np.allclose(multi, single_a + single_b)
```

- [ ] **Step 2: Implement multi-target signal construction**

Each target gets an independent deterministic/random initial phase and its own `snr_in_db`; target voltage components sum before one shared AWGN cube is added. A target outside a rectangular beam contributes exactly zero.

```python
def simulate_target_component(cfg, beam, target, X, *, phase_rad) -> np.ndarray: ...
def simulate_fd_echo_multi(cfg, beam, targets, X, rng, *, noise_enabled=True,
                           phases_rad=None) -> np.ndarray: ...
```

- [ ] **Step 3: Return every local-peak detection**

```python
def detections_from_peaks(RD, P_RD, peaks, beam, axes, cfg) -> list[Detection]: ...
```

Sort detections by descending power. Preserve `result["detection"]` as the strongest-detection alias and add `result["detections"]` for all estimates.

- [ ] **Step 4: Add gated one-to-one truth association**

Use Hungarian assignment on normalized range/velocity errors, reject pairs outside 3.05 m and 1.17 m/s, and return matches, misses and false detections without allowing one detection to match two targets.

- [ ] **Step 5: Add a two-target end-to-end test**

Use two targets in H0V1 separated in both range and Doppler:

```python
targets = [
    make_target(120.0, +15.0, -8.0, 34.0, snr_in_db=0.0),
    make_target(185.0, -11.0, -22.0, 32.0, snr_in_db=-3.0),
]
```

Expected: both targets have gated matches and zero misses under the fixed seed.

### Task 4: Add multi-target demo, plots and CLI

**Files:**
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/plotting.py`
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/cli.py`
- Create: `uav_simple_v1_fd_20260817/outputs/multitarget_range_doppler.png`
- Create: `uav_simple_v1_fd_20260817/outputs/multitarget_cfar.png`
- Create: `uav_simple_v1_fd_20260817/outputs/multitarget_summary.json`

- [ ] **Step 1: Implement `run_multi_target_demo()`**

Run one H0V1 scene with the two targets from Task 3, keep complex per-element RD data until every peak is angle-estimated, then save compact truth/detection/association results.

- [ ] **Step 2: Plot all truths and all estimates**

The RD and CFAR figures use distinct truth and estimate markers for every target. The angle output may contain one subplot per matched detection because each target has a different range-Doppler cell.

- [ ] **Step 3: Add a `multi` CLI command**

Run: `python uav_simple_v1_fd_20260817/single_target_fd.py multi --output-dir uav_simple_v1_fd_20260817/outputs`

Expected: two target estimates are printed and the multi-target PNG/JSON files are generated.

### Task 5: Explain the selected SNR definition and update documentation

**Files:**
- Create: `uav_simple_v1_fd_20260817/SNR定义与选择说明.md`
- Modify: `uav_simple_v1_fd_20260817/README.md`
- Modify: `uav_simple_v1_fd_20260817/执行情况汇报.md`

- [ ] **Step 1: Compare four candidate definitions**

Document per-RE per-element input SNR, total received-power SNR, post-range-Doppler cell SNR, and detection/CFAR SINR. Explain that per-RE per-element input SNR is the cleanest algorithm-control parameter because it is independent of FFT size, receive-element count, window choice and zero padding.

- [ ] **Step 2: State the physical-mode bridge**

For a radar-equation version, first calculate received power at one element, allocate signal/noise consistently to occupied REs, and convert it to the same `SNR_RE,ref`; keep the beam power gain and processing gain explicit rather than hiding them inside the input value.

- [ ] **Step 3: Update commands and model boundaries**

Document that multi-target estimation is resolution-limited, has no extended-target clustering, and uses range/velocity gates for evaluation rather than angle-gated association.

### Task 6: Execute and verify the refactored simulation

**Files:**
- Update generated artifacts under `uav_simple_v1_fd_20260817/outputs/`
- Update: `uav_simple_v1_fd_20260817/执行情况汇报.md`

- [ ] **Step 1: Run both test suites**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests -q`

Expected: all old and new tests pass.

- [ ] **Step 2: Execute single- and multi-target production paths**

Run:

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py all --output-dir uav_simple_v1_fd_20260817/outputs
python uav_simple_v1_fd_20260817/single_target_fd.py multi --output-dir uav_simple_v1_fd_20260817/outputs
```

Expected: the legacy single-target outputs remain numerically consistent and both multi-target truths are matched.

- [ ] **Step 3: Run repository regression and artifact inspection**

Run: `python -m pytest -q`, compile every new module, inspect PNG files, and confirm JSON contains the mathematical SNR definition and per-target SNR values.

Expected: no repository regression, no NaN/Inf, and documentation matches measured outputs.
