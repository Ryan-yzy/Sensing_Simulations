# UAV Physical Link Budget and Elevation Estimation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the default controlled-SNR echo amplitude with a 37 dBm physical monostatic radar link budget, expose five interpretable SNR/SINR/CFAR diagnostics, and estimate elevation from a vertical receive aperture.

**Architecture:** Keep the existing frequency-domain range/Doppler chain, but make the default amplitude path derive per-RE signal and noise powers from SI-valued radio parameters. Extend the receive array from a horizontal ULA to a flattened vertical-by-horizontal UPA and use a transmit-beam-constrained two-dimensional Bartlett scan, which is suitable for a single spatial snapshot and resolves the vertical `0.8 lambda` ambiguity using the known vertical beam sector.

**Tech Stack:** Python 3.8+, NumPy, SciPy, Matplotlib, pytest

---

## File map

- `uav_simple_v1_fd_20260817/uav_sensing_sim/config.py`: physical RF/noise parameters, UPA geometry, validation, and detection metadata.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/model.py`: radar equation, thermal noise, UPA steering, and echo scaling.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/processing.py`: 2-D Bartlett angle estimator and CFAR background extraction.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/simulation.py`: per-target diagnostic orchestration.
- `uav_simple_v1_fd_20260817/uav_sensing_sim/plotting.py`: JSON/CSV/console diagnostics and 2-D angle plots.
- `uav_simple_v1_fd_20260817/tests/test_physical_link_and_elevation.py`: focused physical and angle tests.
- `uav_simple_v1_fd_20260817/README.md`, `SNR定义与选择说明.md`, `执行情况汇报.md`: user-facing model definitions and measured results.

### Task 1: Add failing physical-link and elevation tests

**Files:**
- Create: `uav_simple_v1_fd_20260817/tests/test_physical_link_and_elevation.py`

- [ ] **Step 1: Test thermal noise and radar-equation scaling**

```python
def test_default_physical_link_budget_and_range_scaling():
    cfg = sim.default_config()
    assert cfg.amplitude_mode == "radar_equation"
    assert cfg.tx_power_dbm == pytest.approx(37.0)
    assert sim.thermal_noise_power_per_re_w(cfg) > 0.0
    near = sim.reference_received_power_w(cfg, sim.make_target(range_m=100.0))
    far = sim.reference_received_power_w(cfg, sim.make_target(range_m=200.0))
    assert near / far == pytest.approx(16.0)
```

- [ ] **Step 2: Test the five diagnostic levels**

```python
def test_physical_demo_exports_interpretable_snr_levels():
    result = sim.run_single_target_demo(keep_intermediates=False)
    row = result["snr_diagnostics"][0]
    assert set(("snr_re_ref_db", "snr_re_beam_db", "snr_rd_db",
                "sinr_rd_db", "gamma_cfar_db")) <= set(row)
    assert row["snr_re_ref_db"] == pytest.approx(row["snr_re_beam_db"])
    assert row["snr_rd_db"] >= row["sinr_rd_db"]
```

- [ ] **Step 3: Test beam-constrained elevation estimation on aliased branches**

```python
@pytest.mark.parametrize("azimuth_deg,elevation_deg,beam_id", [
    (-8.0, 34.0, "H0V1"),
    (-8.0, 56.0, "H0V2"),
    (-8.0, 78.0, "H0V3"),
])
def test_bartlett_estimates_elevation_with_vertical_spacing_above_half_lambda(
    azimuth_deg, elevation_deg, beam_id
):
    cfg = sim.default_config()
    beam = next(item for item in sim.build_beams(cfg) if item.beam_id == beam_id)
    snapshot = sim.rx_upa_steering(azimuth_deg, elevation_deg, cfg)
    estimate = sim.estimate_angles_bartlett(snapshot, beam, cfg)
    assert estimate[0] == pytest.approx(azimuth_deg, abs=cfg.angle_grid_step_deg)
    assert estimate[1] == pytest.approx(elevation_deg, abs=cfg.angle_grid_step_deg)
```

- [ ] **Step 4: Run the focused test and verify it initially fails**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_physical_link_and_elevation.py -q`

Expected: FAIL because the physical-link and Bartlett APIs do not yet exist.

### Task 2: Implement the physical amplitude model

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/config.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/model.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py`

- [ ] **Step 1: Add explicit physical defaults**

```python
amplitude_mode: str = "radar_equation"
tx_power_dbm: float = 37.0
tx_peak_gain_dbi: float = 0.0
rx_element_gain_dbi: float = 0.0
noise_figure_db: float = 5.0
reference_temperature_k: float = 290.0
system_loss_db: float = 0.0
n_rx_v: int = 2
d_v_lambda: float = 0.8
angle_grid_step_deg: float = 0.25
```

- [ ] **Step 2: Implement physical power helpers**

```python
def thermal_noise_power_per_re_w(cfg):
    return cfg.boltzmann_j_per_k * cfg.reference_temperature_k \
        * 10.0 ** (cfg.noise_figure_db / 10.0) * cfg.scs_hz

def reference_received_power_w(cfg, target):
    wavelength = cfg.c_mps / cfg.fc_hz
    numerator = dbm_to_w(cfg.tx_power_dbm) * db_to_linear(cfg.tx_peak_gain_dbi) \
        * db_to_linear(cfg.rx_element_gain_dbi) * wavelength ** 2 \
        * db_to_linear(target.rcs_dbsm)
    denominator = (4.0 * math.pi) ** 3 * target.range_m ** 4 \
        * db_to_linear(cfg.system_loss_db)
    return numerator / denominator
```

- [ ] **Step 3: Scale target and noise cubes in watts per occupied RE**

Use `sqrt(reference_received_power_w / n_sc)` for reference target voltage and `thermal_noise_power_per_re_w` for complex AWGN variance. Keep `snr_controlled` as an explicit compatibility mode for controlled SNR sweeps.

- [ ] **Step 4: Run the physical-link tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_physical_link_and_elevation.py -q`

Expected: physical power and range-scaling tests pass.

### Task 3: Implement joint azimuth/elevation estimation

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/model.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/processing.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/simulation.py`

- [ ] **Step 1: Generate a flattened vertical-by-horizontal UPA response**

```python
def rx_upa_steering(az_deg, el_deg, cfg):
    u = cfg.d_h_lambda * np.cos(np.deg2rad(el_deg)) * np.sin(np.deg2rad(az_deg))
    v = cfg.d_v_lambda * np.sin(np.deg2rad(el_deg))
    rows = np.arange(cfg.n_rx_v)[:, None]
    cols = np.arange(cfg.n_rx_h)[None, :]
    return np.exp(1j * 2.0 * np.pi * (rows * v + cols * u)).reshape(-1)
```

- [ ] **Step 2: Scan only the current transmit beam support**

```python
score(el, az) = abs(vdot(a(el, az), snapshot)) ** 2 \
    / (vdot(a, a).real * vdot(snapshot, snapshot).real)
```

The azimuth grid is clipped to the configured scan sector and the elevation grid to `[0, 90]` intersected with the current vertical beam HPBW. This prior is what selects the correct `0.8 lambda` grating-lobe branch.

- [ ] **Step 3: Store both estimated angles on every detection**

Replace the beam-centre elevation assignment in `detections_from_peaks` with the Bartlett elevation estimate and retain a two-dimensional normalized spectrum for plots.

- [ ] **Step 4: Run angle and end-to-end tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_physical_link_and_elevation.py uav_simple_v1_fd_20260817/tests/test_single_target_fd.py -q`

Expected: all angle cases and the default detection pass.

### Task 4: Add SNR, SINR, and CFAR diagnostics

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/processing.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/simulation.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/plotting.py`

- [ ] **Step 1: Compute per-target diagnostic rows**

At each truth-nearest range-Doppler cell, compute:

```text
SNR_RE_ref  = reference received power / occupied-RE noise power
SNR_RE_beam = SNR_RE_ref * beam power gain
SNR_RD      = isolated target RD-cell power / expected RD noise power
SINR_RD     = isolated target RD-cell power / (expected RD noise + other-target leakage)
Gamma_CFAR  = observed CUT power / local CA-CFAR training mean
```

- [ ] **Step 2: Expose the rows everywhere**

Add `snr_diagnostics` to the result dictionary, JSON summary, console output, and eight-beam CSV. Retain `-inf` for zero beam gain and JSON-serialize it as the existing Python JSON behavior permits.

- [ ] **Step 3: Run focused and multi-target tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_physical_link_and_elevation.py uav_simple_v1_fd_20260817/tests/test_multitarget_and_snr.py -q`

Expected: all tests pass, and multi-target `SINR_RD` does not exceed isolated `SNR_RD`.

### Task 5: Update artifacts and verify the complete repository

**Files:**
- Modify: `uav_simple_v1_fd_20260817/README.md`
- Modify: `uav_simple_v1_fd_20260817/SNR定义与选择说明.md`
- Modify: `uav_simple_v1_fd_20260817/执行情况汇报.md`

- [ ] **Step 1: Document assumptions and equations**

State that 37 dBm and 5 dB NF are configured physical values, while 0 dBi peak/element gains and 0 dB implementation loss are explicit replaceable defaults. Explain that power is divided across 3276 occupied subcarriers exactly once.

- [ ] **Step 2: Generate fresh default artifacts**

Run: `python uav_simple_v1_fd_20260817/single_target_fd.py all --output-dir uav_simple_v1_fd_20260817/outputs`

Expected: exit code zero; JSON and CSV contain the five diagnostics; angle plots show azimuth and elevation cuts.

- [ ] **Step 3: Run all tests**

Run: `python -m pytest -q`

Expected: every repository test passes, apart from already documented environment warnings.

- [ ] **Step 4: Self-review**

Confirm that the default demo does not read `snr_in_db`, that the controlled sweep opts into `snr_controlled`, that no antenna gain is counted twice, and that detected elevation is not copied from the beam centre.
