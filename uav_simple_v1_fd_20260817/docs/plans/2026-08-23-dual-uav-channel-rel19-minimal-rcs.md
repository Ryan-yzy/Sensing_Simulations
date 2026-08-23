# Dual UAV Channel Rel-19 Minimal RCS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve the existing free-space UAV echo channel and add a separately selectable TR 38.901 Rel-19 minimal UMa-AV fixed-RCS channel that feeds the same OFDM processing chain.

**Architecture:** Keep the current `radar_equation` implementation as the legacy channel. Add a focused `channel/isac38901` package for profile data, geometry, UMa-AV LOS path loss and shadow fading, deterministic RCS Model 1, monostatic path construction, and independent random streams; adapt the existing power helper to select either channel without duplicating waveform configuration or carrier phase.

**Tech Stack:** Python dataclasses, NumPy, pytest, existing `uav_sensing_sim` FD/TD OFDM pipeline.

---

## File structure

- Create `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/__init__.py`: channel namespace.
- Create `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/config.py`: standard reference plus the 6 GHz calibration and 4 GHz engineering profiles.
- Create `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/geometry.py`: one authoritative Cartesian-to-monostatic geometry calculation.
- Create `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/uma_av.py`: 200 m UMa-AV LOS PL/SF rules and applicability validation.
- Create `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/rcs.py`: named debug and fixed Model-1 RCS profiles.
- Create `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/types.py`: immutable `Path` and `ChannelRealization` contracts.
- Create `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/random_streams.py`: stable independent position/SF/RCS/fading/background/noise generators.
- Create `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/target_link.py`: M0 free-space and M1 UMa-AV monostatic path builders.
- Modify `uav_simple_v1_fd_20260817/uav_sensing_sim/config.py`: explicit legacy/minimal channel selector and physical reference fields.
- Modify `uav_simple_v1_fd_20260817/uav_sensing_sim/model.py`: map the selected channel realization to receive power while leaving waveform logic unchanged.
- Modify `uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py`: export profiles and channel APIs.
- Create `uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py`: E0/E1, geometry, shared LSP, profile separation, RNG, and integration regression tests.
- Create `uav_simple_v1_fd_20260817/TR38901_UAV_parameter_registry.md`: parameter/source/layer registry.
- Modify `uav_simple_v1_fd_20260817/README.md`: usage and scope of both versions.

### Task 1: Freeze both channel profiles

**Files:**
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/config.py`
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/rcs.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py`

- [ ] **Step 1: Write failing profile tests**

```python
def test_profiles_do_not_mix_standard_and_engineering_parameters():
    calibration = calibration_6ghz_minimal()
    engineering = engineering_4ghz_ofdm()
    assert calibration.fc_hz == 6e9
    assert calibration.rcs_dbsm == pytest.approx(-12.81)
    assert calibration.antenna_profile == "isotropic"
    assert engineering.fc_hz == 4e9
    assert engineering.rcs_dbsm == pytest.approx(0.0)
    assert engineering.antenna_profile == "ideal_beam"
```

- [ ] **Step 2: Run the test and verify the missing API failure**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q`

Expected: collection fails because `calibration_6ghz_minimal` is not defined.

- [ ] **Step 3: Implement immutable standard/channel profiles**

```python
@dataclass(frozen=True)
class StandardReference:
    standard_version: str = "3GPP TR 38.901 V19.4.0"
    scenario: str = "UMa-AV"
    sensing_mode: str = "TRP monostatic"
    target_type: str = "small-size UAV"
    reference_channel: str = "TR 36.777 Annex A/B"

@dataclass(frozen=True)
class ChannelProfile:
    name: str
    fc_hz: float
    bandwidth_hz: float
    bs_height_m: float
    uav_height_m: float
    rcs_dbsm: float
    shadow_fading_enabled: bool
    antenna_profile: str
```

Return named `calibration_6ghz_minimal`, `engineering_4ghz_ofdm`, and `engineering_4ghz_ofdm_standard_rcs` values; expose `DEBUG_RCS_DBMS = 0.0` and `SMALL_UAV_MODEL1_RCS_DBMS = -12.81` rather than embedding anonymous literals.

- [ ] **Step 4: Run the focused profile tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q`

Expected: profile tests pass; remaining channel tests fail on their missing APIs.

### Task 2: Implement geometry and analytic channel equations

**Files:**
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/geometry.py`
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/uma_av.py`
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/types.py`
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/target_link.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py`

- [ ] **Step 1: Write failing E0/E1 and sign-convention tests**

```python
def test_e0_standard_anchor():
    realization = build_minimal_uma_av_channel(
        calibration_6ghz_minimal(),
        bs_position_m=(0.0, 0.0, 25.0),
        uav_position_m=(200.0, 0.0, 200.0),
        shadow_fading_db=0.0,
    )
    assert realization.paths[0].metadata["distance_3d_m"] == pytest.approx(265.7536, abs=5e-5)
    assert realization.paths[0].metadata["one_way_pathloss_db"] == pytest.approx(96.9016, abs=5e-5)
    assert realization.paths[0].metadata["target_coupling_loss_db"] == pytest.approx(169.5944, abs=5e-5)

def test_free_space_power_obeys_range_rcs_delay_and_doppler_scaling():
    near = build_free_space_channel(..., rcs_dbsm=0.0)
    far = build_free_space_channel(... twice the range ..., rcs_dbsm=0.0)
    double_rcs = build_free_space_channel(..., rcs_dbsm=10.0 * math.log10(2.0))
    assert 10.0 * math.log10(near.power_gain / far.power_gain) == pytest.approx(12.0412)
    assert 10.0 * math.log10(double_rcs.power_gain / near.power_gain) == pytest.approx(3.0103)
```

- [ ] **Step 2: Run the focused tests and verify missing builders**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q`

Expected: failures identify the missing geometry and channel builders.

- [ ] **Step 3: Implement one shared geometry result**

```python
delta = np.asarray(uav_position_m) - np.asarray(bs_position_m)
distance_3d_m = float(np.linalg.norm(delta))
unit_direction = delta / distance_3d_m
closing_speed_mps = -float(np.dot(np.asarray(uav_velocity_mps) - np.asarray(bs_velocity_mps), unit_direction))
azimuth_rad = math.atan2(unit_direction[1], unit_direction[0])
elevation_rad = math.asin(unit_direction[2])
```

Use the reverse unit vector for AoA, so forward and return geometry are coupled rather than generated independently.

- [ ] **Step 4: Implement LOS PL/SF and both target-path builders**

```python
pl_db = 28.0 + 22.0 * math.log10(distance_3d_m) + 20.0 * math.log10(fc_hz / 1e9)
sf_std_db = 4.64 * math.exp(-0.0066 * uav_height_m)
loss_db = 2.0 * pl_db + 10.0 * math.log10(wavelength_m**2 / (4.0 * math.pi)) - rcs_dbsm + 2.0 * shadow_fading_db
delay_s = 2.0 * distance_3d_m / SPEED_OF_LIGHT_MPS
doppler_hz = 2.0 * closing_speed_mps / wavelength_m
complex_gain = 10.0 ** (-loss_db / 20.0) * np.exp(1j * initial_phase_rad)
```

The M0 builder uses `sigma*lambda**2 / ((4*pi)**3*R**4)` and emits the same `Path` shape. Neither builder adds carrier phase, which remains solely in the existing delay response.

- [ ] **Step 5: Run E0/E1 tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q`

Expected: E0 equals the document values and E1 scaling/sign tests pass.

### Task 3: Make random variables replayable and monostatic

**Files:**
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/random_streams.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/channel/isac38901/target_link.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py`

- [ ] **Step 1: Write failing shared-SF and stable-stream tests**

```python
def test_monostatic_forward_and_return_legs_share_one_shadow_draw():
    result = build_minimal_uma_av_channel(..., shadow_rng=np.random.default_rng(3))
    md = result.paths[0].metadata
    assert md["shadow_tx_db"] == md["shadow_rx_db"]

def test_more_noise_draws_do_not_move_position_or_shadow_streams():
    a = RandomStreams.from_root_seed(7)
    expected = (a.position.normal(), a.shadow.normal())
    b = RandomStreams.from_root_seed(7)
    b.noise.normal(size=1000)
    assert (b.position.normal(), b.shadow.normal()) == pytest.approx(expected)
```

- [ ] **Step 2: Run and verify failures**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q`

Expected: missing `RandomStreams` and random-SF support failures.

- [ ] **Step 3: Derive named child generators from one SeedSequence**

```python
children = np.random.SeedSequence(root_seed).spawn(6)
return RandomStreams(*(np.random.default_rng(child) for child in children))
```

- [ ] **Step 4: Draw one SF sample per drop and reuse it on both legs**

When no explicit `shadow_fading_db` is passed and the profile enables SF, draw exactly one `normal(0, shadow_fading_std_db)` value. Store it as both `shadow_tx_db` and `shadow_rx_db`, along with profile name and root/drop seed metadata.

- [ ] **Step 5: Run replay and monostatic tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q`

Expected: both tests pass.

### Task 4: Integrate the two channel versions with existing OFDM

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/config.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/model.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py`

- [ ] **Step 1: Write a failing backward-compatibility and M1 integration test**

```python
def test_legacy_default_is_unchanged_and_minimal_mode_uses_uma_av_loss():
    legacy = default_config()
    assert legacy.channel_model == "legacy_free_space"
    target = make_target(range_m=265.7536, elevation_deg=math.degrees(math.asin(175.0 / 265.7536)))
    assert reference_received_power_w(legacy, target) == pytest.approx(legacy_radar_equation_value)
    minimal = replace(legacy, channel_model="tr38901_uma_av_fixed_rcs", fc_hz=6e9, bs_height_m=25.0)
    assert -10.0 * math.log10(reference_received_power_w(minimal, target) / dbm_to_w(minimal.tx_power_dbm)) == pytest.approx(169.5944, abs=1e-3)
```

- [ ] **Step 2: Run and verify the selector is missing**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q`

Expected: `SimConfig` has no `channel_model` field.

- [ ] **Step 3: Add explicit configuration fields and validation**

```python
channel_model: str = "legacy_free_space"
standard_version: str = "legacy"
bs_height_m: float = 25.0
shadow_fading_enabled: bool = False
shadow_fading_db: float = 0.0
```

Validate the selector against `legacy_free_space` and `tr38901_uma_av_fixed_rcs`; require finite heights/SF and enforce the M1 aerial-height and distance domain.

- [ ] **Step 4: Route receive-power computation through the selected builder**

For the legacy selector, preserve the current radar equation byte-for-byte. For the M1 selector, reconstruct the UAV Cartesian point from range/azimuth/elevation relative to the configured BS, call `build_minimal_uma_av_channel`, and compute `P_r = P_t * G_t * G_r * path.power_gain / system_loss` once. Continue dividing total echo power by `n_sc` exactly once in `target_reference_voltage_magnitude`.

- [ ] **Step 5: Run channel and existing physical-link tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py uav_simple_v1_fd_20260817/tests/test_physical_link_and_elevation.py -q`

Expected: new channel tests pass and all legacy tests remain green.

### Task 5: Document parameters and verify the complete repository

**Files:**
- Create: `uav_simple_v1_fd_20260817/TR38901_UAV_parameter_registry.md`
- Modify: `uav_simple_v1_fd_20260817/README.md`

- [ ] **Step 1: Write the parameter registry**

Record P01-P24 and A01-A05 from the supplied work plan with value, SI unit, source clause, layer, code field, and implementation status. Mark random RCS, XPR, clusters, background, and official 19-site calibration as deferred.

- [ ] **Step 2: Document selection and non-claims**

Show `default_config()` as the backward-compatible legacy version and `replace(default_config(), channel_model="tr38901_uma_av_fixed_rcs", fc_hz=6e9, ...)` as the minimal version. State that M1 is a single-TRP large-scale submodel, not complete Clause 7.9.6.2 calibration, and 4 GHz engineering output is not a 6 GHz standard curve.

- [ ] **Step 3: Run focused and complete tests**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q`

Expected: all new tests pass.

Run: `python -m pytest uav_simple_v1_fd_20260817/tests -q`

Expected: every test inside `uav_simple_v1_fd_20260817` passes; any pre-existing environmental warning is reported separately. No files outside this directory are changed.

- [ ] **Step 4: Run a small two-version smoke comparison**

Run: `python -c "... construct the same target with legacy and minimal configs; print profile, loss, delay, Doppler ..."`

Expected: both versions produce finite outputs, share delay for identical geometry, use carrier-dependent Doppler, and report distinct channel/profile metadata.

## Self-review

- Spec coverage: the plan covers parameter separation, M0/E1, M1/E0, geometry, LOS PL/SF, fixed Model-1 RCS, shared monostatic SF, `Path`, independent RNG streams, and existing OFDM integration. Position ECDF, full E4 RD validation, E5 statistics, background, fast fading, XPR, and 19-site calibration remain explicitly outside this dual-channel preparation update.
- Placeholder scan: no TBD/TODO placeholders or undefined implementation steps remain.
- Type consistency: both builders return `ChannelRealization(paths: tuple[Path, ...], profile_name: str, metadata: dict)`; waveform integration consumes the first path's linear `power_gain` and does not recalculate RCS or carrier phase.
