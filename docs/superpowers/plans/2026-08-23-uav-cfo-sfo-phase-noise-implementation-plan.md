# UAV CFO、采样频偏与相位噪声 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不破坏现有理想 FD/TD 仿真的前提下，加入可关闭的 CFO、残余采样频偏（SFO）和 Wiener 相位噪声，并同时支持单次诊断中间量输出与无中间量的统计仿真。

**Architecture:** `SimConfig` 持有独立、不可变的 `HardwareImpairmentConfig`。TD 引擎在接收机采样端对无噪声复电压执行周期 SFO 重采样和逐采样 CFO/相位噪声，再加入保持原每 RE 方差合同的 AWGN；FD 引擎使用逐符号 CPE 与子载波相位斜率近似，保留快速统计用途并明确标记不建模 ICI。`run_one_beam_drop()` 继续是唯一接收处理入口，`keep_intermediates` 只控制内存中的诊断数组，CLI 的 `--save-intermediates` 决定是否落盘 NPZ，Monte Carlo 始终不保留大数组。

**Tech Stack:** Python 3、NumPy、pytest、argparse、现有 `uav_sensing_sim` 模块与 CSV/JSON/NPZ 输出。

**Execution status:** 2026-08-23 已在当前工作区内完成实现；最终自动化与真实仿真结果见本计划 Task 7 的验收命令及任务交付说明。

---

## 文件职责

- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/impairments.py`：硬件非理想的纯数学原语、TD 符号项和 FD 近似项。
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/config.py`：硬件配置、验证、SFO 漂移与有效 CP 安全距离。
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/time_channel.py`：在目标回波与 AWGN 之间接入 TD 硬件模型，返回当前模型诊断量。
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/simulation.py`：FD 近似接入、独立 impairment RNG、统一结果字段和中间量开关。
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/monte_carlo.py`：每 trial 独立 impairment seed，统计运行不保存中间数组。
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/plotting.py`：硬件元数据进入 JSON，并可写压缩 NPZ。
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/cli.py`：硬件开关、参数、单次中间量与纯统计模式。
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py`：导出稳定的公共接口。
- Create: `uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`：数学原语和物理方向测试。
- Create: `uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py`：TD/FD/理想回归、输出模式与 Monte Carlo seed 测试。
- Modify: `uav_simple_v1_fd_20260817/README.md`：模型边界、命令示例与结果解释。

### Task 1: 配置合同与 CP/SFO 边界

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/config.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`

- [ ] **Step 1: 写配置与边界失败测试**

```python
def test_hardware_config_identity_and_validation():
    cfg = sim.default_config()
    assert cfg.hardware.enabled is False
    assert sim.effective_cp_safe_range_m(cfg) == pytest.approx(sim.cp_safe_range_m(cfg))
    with pytest.raises(ValueError, match="linewidth"):
        sim.validate_config(replace(cfg, hardware=replace(cfg.hardware, phase_noise_linewidth_hz=-1.0)))

def test_td_sfo_consumes_cp_timing_budget():
    cfg = replace(sim.default_config(), hardware=sim.HardwareImpairmentConfig(enabled=True, sfo_ppm=10.0))
    assert sim.sfo_max_timing_drift_samples(cfg) > 0.0
    assert sim.effective_cp_safe_range_m(cfg) < sim.cp_safe_range_m(cfg)
```

- [ ] **Step 2: 运行测试并确认因缺少接口失败**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`

Expected: FAIL，提示 `HardwareImpairmentConfig` 或 `effective_cp_safe_range_m` 尚不存在。

- [ ] **Step 3: 实现不可变硬件配置与派生量**

```python
@dataclass(frozen=True)
class HardwareImpairmentConfig:
    enabled: bool = False
    cfo_hz: float = 0.0
    cfo_initial_phase_rad: float = 0.0
    sfo_ppm: float = 0.0
    phase_noise_model: str = "wiener"
    phase_noise_linewidth_hz: float = 0.0
    phase_noise_initial_phase_rad: float = 0.0
    phase_noise_seed: int = 20260823
    fd_approximation: str = "cpe_phase_slope"

@dataclass(frozen=True)
class SimConfig:
    hardware: HardwareImpairmentConfig = field(default_factory=HardwareImpairmentConfig)
```

`sfo_max_timing_drift_samples()` 使用一个 CPI 内最后一个感知符号的相对时间计算 `abs(sfo_ppm)*1e-6*Fs*t`。`effective_cp_safe_range_m()` 从短 CP 样点预算中扣除 `cp_margin_samples` 和该漂移；仅当 TD 且硬件开关启用时，搜索 ROI 必须落在有效安全距离内。

- [ ] **Step 4: 运行配置测试**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`

Expected: 配置测试 PASS。

- [ ] **Step 5: 提交配置合同**

```powershell
git add uav_simple_v1_fd_20260817/uav_sensing_sim/config.py uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py
git commit -m "feat: define receiver hardware impairment contract"
```

### Task 2: 硬件非理想数学原语

**Files:**
- Create: `uav_simple_v1_fd_20260817/uav_sensing_sim/impairments.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`

- [ ] **Step 1: 写 CFO、SFO 和 Wiener 相位噪声测试**

```python
def test_positive_cfo_phase_has_positive_frequency():
    terms, _ = sim.td_symbol_impairment_terms(cfg, 0.0, 0, rng, None)
    ratio = terms.receiver_phasor[1] / terms.receiver_phasor[0]
    assert np.angle(ratio) == pytest.approx(2*np.pi*cfg.hardware.cfo_hz/sim.ofdm_sample_rate_hz(cfg))

def test_periodic_resampler_identity_and_integer_shift():
    x = np.arange(8, dtype=np.complex64)
    assert np.array_equal(sim.periodic_linear_resample(x, np.arange(8)), x)
    assert np.array_equal(sim.periodic_linear_resample(x, np.arange(8)+1), np.roll(x, -1))

def test_wiener_phase_noise_is_seed_replayable_and_continuous():
    first, state1 = sim.wiener_phase_noise(times, 100.0, np.random.default_rng(7))
    second, state2 = sim.wiener_phase_noise(times, 100.0, np.random.default_rng(7))
    assert np.array_equal(first, second)
    assert state1 == state2
```

- [ ] **Step 2: 运行原语测试并确认失败**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`

Expected: FAIL，提示三个数学函数尚不存在。

- [ ] **Step 3: 实现纯函数与状态类型**

```python
@dataclass(frozen=True)
class PhaseNoiseState:
    last_time_s: float | None
    last_phase_rad: float

@dataclass(frozen=True)
class TDSymbolImpairmentTerms:
    sample_positions: np.ndarray
    receiver_phasor: np.ndarray
    cfo_phase_rad: np.ndarray
    phase_noise_rad: np.ndarray
    sfo_offset_samples: np.ndarray
```

`periodic_linear_resample()` 沿最后一维进行复数周期线性插值；`wiener_phase_noise()` 的增量方差采用 `2*pi*linewidth_hz*delta_t`，并通过 `PhaseNoiseState` 跨稀疏感知符号连续；`td_symbol_impairment_terms()` 使用绝对符号内时间生成同一接收 LO 的公共 phasor。

- [ ] **Step 4: 运行原语测试**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`

Expected: 全部 PASS。

- [ ] **Step 5: 提交数学原语**

```powershell
git add uav_simple_v1_fd_20260817/uav_sensing_sim/impairments.py uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py
git commit -m "feat: add CFO SFO and phase-noise primitives"
```

### Task 3: TD 接收链逐采样硬件模型

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/time_channel.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`

- [ ] **Step 1: 写 TD 恒等、CFO/ICI、SFO 和 chunk 复现测试**

```python
def test_disabled_td_impairments_are_bitwise_identity():
    ideal = sim.simulate_td_echo_multi(ideal_cfg, beam, (target,), X, np.random.default_rng(4), phases_rad=(0.0,))
    disabled = sim.simulate_td_echo_multi(disabled_cfg, beam, (target,), X, np.random.default_rng(4), phases_rad=(0.0,))
    assert np.array_equal(ideal.Y_active, disabled.Y_active)

def test_td_cfo_shifts_slow_time_phase_and_creates_ici():
    received = sim.simulate_td_echo_multi(cfo_cfg, beam, (zero_velocity_target,), single_tone_X, rng, noise_enabled=False)
    assert adjacent_bin_power(received.Y_active) > 0.0

def test_td_phase_noise_is_chunk_invariant_with_separate_seed():
    assert np.array_equal(run(chunk=1).Y_active, run(chunk=3).Y_active)
```

- [ ] **Step 2: 运行 TD 测试并确认失败**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py`

Expected: FAIL，接收栅格尚未应用硬件项或没有诊断字段。

- [ ] **Step 3: 在 AWGN 前接入硬件项**

`simulate_td_echo_multi()` 增加：

```python
impairment_rng: np.random.Generator | None = None,
return_impairment_intermediates: bool = False,
```

对每个符号先构造无噪声目标和，再用同一 `sample_positions` 重采样聚合信号及每个目标分量，用同一 `receiver_phasor` 施加 CFO/相位噪声，最后添加独立 AWGN。诊断模式保存有效窗口的 `ideal_Y_active`、`receiver_phasor`、`cfo_phase_rad`、`phase_noise_rad`、`sfo_offset_samples`；统计模式不分配这些完整 CPI 数组。

- [ ] **Step 4: 运行 TD 与旧回归测试**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py uav_simple_v1_fd_20260817/tests/test_time_channel.py`

Expected: 新旧测试全部 PASS，硬件关闭时旧结果不变。

- [ ] **Step 5: 提交 TD 集成**

```powershell
git add uav_simple_v1_fd_20260817/uav_sensing_sim/time_channel.py uav_simple_v1_fd_20260817/tests/test_hardware_impairments.py
git commit -m "feat: apply samplewise receiver impairments in TD engine"
```

### Task 4: FD 快速近似与统一处理入口

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/impairments.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/simulation.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py`

- [ ] **Step 1: 写 FD 近似与统一结果测试**

```python
def test_fd_impairment_phase_has_cfo_cpe_and_sfo_subcarrier_slope():
    terms = sim.frequency_domain_impairment_terms(cfg, beam, np.random.default_rng(8))
    assert terms.phasor.shape == (cfg.n_sc, cfg.n_slow)
    assert np.std(np.angle(terms.phasor[:, -1] / terms.phasor[:, 0])) > 0.0

@pytest.mark.parametrize("engine", ["fd_reference", "td_ofdm"])
def test_pipeline_reports_selected_engine_and_hardware_model(engine):
    result = sim.run_single_target_demo(replace(cfg, signal_engine=engine), keep_intermediates=False)
    assert result["hardware_impairments"]["enabled"] is True
    assert result["hardware_impairments"]["model"]
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py`

Expected: FAIL，FD impairment terms 和统一结果元数据尚不存在。

- [ ] **Step 3: 实现 FD CPE/相位斜率近似并接入统一入口**

`frequency_domain_impairment_terms()` 生成：CFO 的逐符号公共相位、SFO 的 `f_k*epsilon*t_m` 子载波相位斜率、Wiener 相位噪声的逐符号 CPE。`simulate_received_grid()` 对 FD 的含噪栅格和无噪声目标分量使用同一 phasor；TD 则透传 `impairment_rng`。`ReceivedGrid` 统一增加 `impairment_metadata` 和可空 `impairment_intermediates`。

- [ ] **Step 4: 运行统一入口和 FD 基线测试**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py uav_simple_v1_fd_20260817/tests/test_td_pipeline_and_statistics.py`

Expected: 全部 PASS；硬件关闭时冻结的 FD bin、角度和检测结果保持不变。

- [ ] **Step 5: 提交统一入口**

```powershell
git add uav_simple_v1_fd_20260817/uav_sensing_sim/impairments.py uav_simple_v1_fd_20260817/uav_sensing_sim/simulation.py uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py
git commit -m "feat: add fast FD oscillator impairment approximation"
```

### Task 5: 单次诊断输出与纯统计输出

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/plotting.py`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/cli.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py`

- [ ] **Step 1: 写 JSON/NPZ 和 CLI 失败测试**

```python
def test_scene_summary_records_hardware_contract():
    summary = sim.scene_summary(result)
    assert summary["hardware_impairments"]["cfo_hz"] == cfg.hardware.cfo_hz
    assert summary["hardware_impairments"]["fd_includes_ici"] is False

def test_intermediate_npz_is_opt_in(tmp_path):
    path = sim.write_intermediates_npz(tmp_path / "demo_intermediates.npz", result)
    with np.load(path) as saved:
        assert {"X", "Y", "H", "RD", "P_RD", "impairment_receiver_phasor"} <= set(saved.files)
```

- [ ] **Step 2: 运行输出测试并确认失败**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py`

Expected: FAIL，摘要字段、NPZ writer 或 CLI 参数尚不存在。

- [ ] **Step 3: 实现输出与 CLI 开关**

新增参数：

```text
--hardware-impairments
--cfo-hz
--sfo-ppm
--phase-noise-linewidth-hz
--phase-noise-seed
--save-intermediates
--statistics-only
```

`demo --save-intermediates` 只运行一个固定场景并写 `demo_intermediates.npz`；`mc-position --statistics-only` 强制 `keep_intermediates=False` 且不写逐 trial CSV，仅保留汇总 JSON 和聚合 CSV。摘要始终写明硬件开关、参数、TD/FD 模型名以及是否包含 ICI。

- [ ] **Step 4: 运行 CLI 和输出测试**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py`

Expected: 全部 PASS。

- [ ] **Step 5: 提交输出模式**

```powershell
git add uav_simple_v1_fd_20260817/uav_sensing_sim/plotting.py uav_simple_v1_fd_20260817/uav_sensing_sim/cli.py uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py
git commit -m "feat: add diagnostic and statistics-only output modes"
```

### Task 6: Monte Carlo 独立硬件随机源

**Files:**
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/monte_carlo.py`
- Modify: `uav_simple_v1_fd_20260817/tests/test_td_position_monte_carlo.py`
- Test: `uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py`

- [ ] **Step 1: 写 impairment seed 与零中间量测试**

```python
def test_monte_carlo_splits_impairment_seed_and_keeps_no_large_arrays(monkeypatch):
    result = sim.run_position_monte_carlo(cfg, mc_cfg)
    assert result["trials"][0]["impairment_seed"] not in {
        result["trials"][0]["position_seed"], result["trials"][0]["noise_seed"]
    }
    assert result["summary"]["seed_contract"]["hardware_impairments"] == "independent child seed per trial"
```

- [ ] **Step 2: 运行 Monte Carlo 测试并确认失败**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py uav_simple_v1_fd_20260817/tests/test_td_position_monte_carlo.py`

Expected: FAIL，trial row 尚未记录 impairment seed。

- [ ] **Step 3: 拆分 H1/H0 硬件随机源**

主 `SeedSequence` 生成 `position/noise/impairment/h0_beam/h0_noise/h0_impairment` 六个父序列。每个 H1/H0 trial 把独立 `impairment_rng` 传入 `run_one_beam_drop()`；CSV 行和 summary 记录 seed 合同、硬件模型与参数。所有调用继续使用 `keep_intermediates=False`。

- [ ] **Step 4: 运行 Monte Carlo 回归**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests/test_position_monte_carlo.py uav_simple_v1_fd_20260817/tests/test_td_position_monte_carlo.py uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py`

Expected: 全部 PASS，同一 master seed 逐行复现。

- [ ] **Step 5: 提交统计随机源**

```powershell
git add uav_simple_v1_fd_20260817/uav_sensing_sim/monte_carlo.py uav_simple_v1_fd_20260817/tests/test_td_position_monte_carlo.py uav_simple_v1_fd_20260817/tests/test_impairment_pipeline_modes.py
git commit -m "feat: make impairment Monte Carlo replayable"
```

### Task 7: 文档与端到端验收

**Files:**
- Modify: `uav_simple_v1_fd_20260817/README.md`
- Modify: `uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py`

- [ ] **Step 1: 文档化物理含义和限制**

README 明确：正 CFO 与正接近 Doppler 同方向；SFO 是 CPI 起点完成定时同步后的残余时钟误差；TD 模型包含逐采样 ICI，FD 模型仅含 CPE/相位斜率；相位噪声为所有接收阵元共享的 Wiener LO；AWGN 在采样端加入以维持原方差合同；SFO 超出剩余 CP 预算时 fail fast。

- [ ] **Step 2: 运行完整自动化测试和编译检查**

Run: `python -m pytest -q uav_simple_v1_fd_20260817/tests`

Expected: 全部 PASS。

Run: `python -m pytest -q`

Expected: 全部 PASS。

Run: `python -m compileall -q uav_simple_v1_fd_20260817`

Expected: 退出码 0 且无输出。

- [ ] **Step 3: 运行一次 TD 硬件诊断场景**

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py demo --engine td-ofdm --hardware-impairments --cfo-hz 20 --sfo-ppm 0.2 --phase-noise-linewidth-hz 1 --phase-noise-seed 123 --save-intermediates --output-dir uav_simple_v1_fd_20260817/outputs/impairment_td_demo
```

Expected: 检测链完成，生成 `demo_summary.json`、图像和 `demo_intermediates.npz`，摘要模型为 `time_domain_samplewise` 且 `includes_ici=true`。

- [ ] **Step 4: 运行 FD 快速近似场景**

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py demo --engine fd-reference --hardware-impairments --cfo-hz 20 --sfo-ppm 0.2 --phase-noise-linewidth-hz 1 --phase-noise-seed 123 --output-dir uav_simple_v1_fd_20260817/outputs/impairment_fd_demo
```

Expected: 检测链完成，摘要模型为 `frequency_domain_cpe_phase_slope` 且 `includes_ici=false`。

- [ ] **Step 5: 运行无中间量统计 smoke test**

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py mc-position --engine td-ofdm --hardware-impairments --cfo-hz 20 --sfo-ppm 0.2 --phase-noise-linewidth-hz 1 --phase-noise-seed 123 --trials 2 --noise-only-trials 2 --statistics-only --range-min 119.9 --range-max 120.1 --output-dir uav_simple_v1_fd_20260817/outputs/impairment_mc_smoke
```

Expected: 仅生成聚合统计文件，不生成 `position_mc_trials.csv` 或中间 NPZ，summary 包含独立硬件 seed 合同。

- [ ] **Step 6: 检查差异并提交文档**

Run: `git diff --check`

Expected: 无空白错误。

```powershell
git add uav_simple_v1_fd_20260817/README.md uav_simple_v1_fd_20260817/uav_sensing_sim/__init__.py docs/superpowers/plans/2026-08-23-uav-cfo-sfo-phase-noise-implementation-plan.md
git commit -m "docs: explain receiver oscillator impairment modes"
```

## 自审结论

- 配置、TD 逐采样模型、FD 快速近似、独立随机源、单次中间量、纯统计模式、输出元数据和 CP/SFO fail-fast 均有对应任务。
- 接口名称在各任务中统一为 `HardwareImpairmentConfig`、`impairment_rng`、`impairment_metadata`、`impairment_intermediates`。
- 硬件关闭恒等回归、正 CFO 方向、SFO 重采样、Wiener 连续性、ICI 差异、chunk 不变性和统计复现均有独立判据。
