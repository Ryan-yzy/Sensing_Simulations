# Sensing Simulations

本仓库用于构建和验证面向 ISAC（Integrated Sensing and Communication）的可复现感知仿真基线。当前 `agent/single-sector-tracking-detection` 分支同时保留两条相互独立、复杂度不同的仿真主线：

1. **单基站 / 单扇区 / 跟踪阶段检测基线**：位于 `src/zte_isac_sim/`，重点评估固定跟踪波束下的目标检测概率和虚警行为，并保留 R4-2611910 参考校准能力。
2. **UAV-Simple-v3 频域感知仿真**：位于 `uav_simple_v1_fd_20260817/`，从物理链路预算出发，支持八波束扫描、多目标、距离–多普勒处理、二维 CA-CFAR 和二维角度估计。

两条主线共享“先把基础物理链路和检测流程做正确，再逐步增加复杂因素”的原则，但**不要把它们当成同一个接收机实现**。特别是：原跟踪基线在已知方向先验下进行固定波束相干合并；UAV-Simple-v3 则保留各接收阵元的复数 RD 数据，先做非相干功率合并和 CFAR，再在检出的 RD bin 上做二维测角。

---

## 1. 仓库结构

```text
Sensing_Simulations/
├─ README.md
├─ pyproject.toml
├─ configs/                         # 原跟踪检测基线的 YAML 配置
│  ├─ single_sector_tracking_detection.yaml
│  ├─ r4_2611910_reference.yaml
│  └─ r4_2611910_baseline.yaml
├─ src/
│  └─ zte_isac_sim/                 # 主线 A：单扇区跟踪阶段检测基线
│     ├─ __init__.py
│     ├─ cli.py                     # snapshot / sweep / reference calibration CLI
│     ├─ config.py                  # 配置数据结构、加载与校验
│     ├─ waveform.py                # 已知 OFDM RE、频域目标回波、噪声
│     ├─ propagation.py             # 传播、阵列、波束及 R4 系统级参考模型
│     ├─ detection.py               # LS、跟踪波束合并、RD、CA-CFAR、聚类
│     └─ simulation.py              # 单次快照、Monte Carlo、Pd/PF、参考校准
├─ tests/                           # 主线 A 的单元/回归测试
├─ scripts/
│  └─ extract_reference_cdfs.py     # 从参考材料提取 R4 CDF 数据
├─ reference/                       # R4-2611910 参考 CDF
│  ├─ r4_2611910_monostatic_cdfs.csv
│  └─ r4_2611910_bistatic_cdfs.csv
├─ docs/
│  ├─ recommendations/              # 仿真审查与修改建议
│  ├─ source_analysis/              # 参考材料/来源分析
│  └─ superpowers/                  # 分阶段实施计划
└─ uav_simple_v1_fd_20260817/       # 主线 B：UAV-Simple-v3
   ├─ README.md                     # UAV 子项目详细说明
   ├─ SNR定义与选择说明.md
   ├─ 执行情况汇报.md
   ├─ single_target_fd.py           # 兼容入口
   ├─ tests/
   └─ uav_sensing_sim/
      ├─ __init__.py
      ├─ cli.py                     # demo / scan / sweep / multi / all
      ├─ config.py                  # RF、噪声、UPA、波束、目标和坐标轴
      ├─ model.py                   # 雷达方程、热噪声、QPSK、多目标频域回波
      ├─ processing.py              # 距离/多普勒、非相干合并、CFAR、二维测角
      ├─ simulation.py              # 场景编排、多目标关联、扫描和 SNR 诊断
      └─ plotting.py                # PNG / JSON / CSV 输出
```

根目录 `pyproject.toml` 将 `src/zte_isac_sim` 安装为 `zte-ran4-isac-sim`，并提供命令行入口 `zte-isac-sim`。UAV-Simple-v3 目前作为仓库内的独立子项目直接运行，不属于该 setuptools package。

---

## 2. 主线 A：单扇区跟踪阶段检测基线

### 2.1 场景定位

该基线面向**单基站、单扇区、单个已跟踪点目标**。跟踪器已经提供方向先验，目标位于当前发射波束范围内；接收机使用相同固定方向构造单位范数接收权重，对多端口信道估计做相干合并。

该主线主要用于研究：

- 目标检测概率 `Pd`；
- 漏检概率 `Pmiss`；
- 空场景和目标场景下的虚警/误检；
- CA-CFAR 参数与 Monte Carlo 统计；
- R4-2611910 参考传播/耦合损耗 CDF 的可复现校准。

它**不以角度、距离、速度或三维位置估计精度作为主 KPI**。

### 2.2 处理链

```text
已知 OFDM 感知 RE
        │
        ▼
多接收端口频域回波 + 复高斯噪声
        │
        ▼
逐端口 LS 信道估计
        │
        ▼
固定跟踪方向单位范数相干波束合并
        │
        ▼
距离 IFFT
        │
        ▼
慢时间 Doppler FFT
        │
        ▼
单通道 Range-Doppler 功率图
        │
        ▼
2D CA-CFAR
        │
        ▼
8 邻域连通分量聚类 + 每簇峰值
        │
        ▼
truth gate 关联
        │
        ▼
Pd / Pmiss / PF1_map / PF2_map 等统计
```

`waveform.py` 直接生成 post-FFT 频域模型，因此目标的距离由跨子载波相位斜率表示，Doppler 由慢时间相位旋转表示，阵列方向由各接收端口空间相位表示。

在波束中心，若有 `N_rx` 个独立同方差噪声端口，单位范数匹配接收权重带来的理论信号功率增益为

```text
10 log10(N_rx) dB
```

例如 16 端口时为约 `12.04 dB`，而合并后的独立噪声方差保持不变。

### 2.3 模块职责

| 模块 | 主要职责 |
|---|---|
| `config.py` | 读取 YAML，定义 waveform / array / beam / target / CFAR / Monte Carlo 等配置并检查合法性 |
| `waveform.py` | 生成单位功率 QPSK 感知栅格、目标频域回波、目标空场景噪声和时延/Doppler 有效性元数据 |
| `propagation.py` | 跟踪目标方向、阵列相对增益、波束权重，以及与 R4 参考场景相关的传播/系统级模型 |
| `detection.py` | LS 信道估计、相干波束合并、距离–多普勒变换、2D CA-CFAR、检测簇提取及诊断测角 |
| `simulation.py` | 单快照、SNR/噪声扫描、目标/虚警关联、概率统计以及 R4 参考 CDF 校准 |
| `cli.py` | 将 snapshot、sweep、calibrate-reference 等流程暴露为命令行接口 |

### 2.4 快速运行

从仓库根目录执行：

```powershell
python -m pip install -e .
python -m pytest tests -q

# 单个跟踪目标快照
python -m zte_isac_sim.cli snapshot `
  --snr-db-per-port-at-beam-center 0 `
  --extra-noise-degradation-db 0

# 小规模功能扫描；正式概率评估建议使用 >= 1000 trials
python -m zte_isac_sim.cli sweep `
  --snr-db-per-port-at-beam-center=-5:5:5 `
  --extra-noise-degradation-db=0:6:3 `
  --trials 20

# 检查 R4 参考校准
python -m zte_isac_sim.cli calibrate-reference
```

安装后也可以使用：

```powershell
zte-isac-sim snapshot --snr-db-per-port-at-beam-center 0
```

### 2.5 配置与输入 SNR

- `configs/single_sector_tracking_detection.yaml`：跟踪阶段 PHY、固定波束、噪声、CFAR、匹配和评估参数；
- `configs/r4_2611910_reference.yaml`：保留用于系统级参考校准/CDF 检查的 R4 参数；
- `configs/r4_2611910_baseline.yaml`：兼容早期仓库版本。

主输入量 `snr_db_per_port_at_beam_center` 定义为：

> **接收波束形成之前，在目标位于发射波束中心时，一个接收端口、一个已占用 RE 上的目标信号 SNR。**

对于波束偏移目标，理论输出 SNR 可理解为：

```text
每端口输入 SNR
+ 10 log10(N_rx)
+ Tx relative beam gain
+ Rx relative beam gain
- extra Gaussian-noise degradation
```

其中 `extra_noise_degradation_db` 只是额外高斯噪声压力参数，**不是**真实邻频波形、ACLR/ACS/ACIR、blocking 或 RF 非线性模型。

### 2.6 检测指标

- `Pd`：目标存在的 RD 图中，truth gate 内至少出现一个检测簇的比例；
- `Pmiss = 1 - Pd`；
- `PF1_map`：完整空场景 RD 图中出现任意 CFAR 检测簇的比例；
- `PF2_map`：目标存在时，truth gate 外出现任意检测簇的比例；
- `false_clusters_per_empty_map`：空场景每图平均虚假簇数量；
- `false_clusters_per_target_map`：目标场景每图平均 gate 外簇数量；
- `detected_cluster_fraction_false`：目标场景中虚假簇数 / 全部检测簇数，该指标与 `PF2_map` 的分母不同。

`pfa_cell` 直接控制单次 CA-CFAR 的理论阈值。由于窗口、RD 变换、相邻 bin 相关性和聚类会改变 map-level 虚警行为，`PF1_map` 仍通过完整 Monte Carlo 链路实测，而不是简单用独立单元公式换算。

### 2.7 模型边界

当前目标回波是快速 post-FFT 频域近似，主要假设：

- 单点目标、单路径；
- 目标有效时延小于实际 CP；
- 符号内 Doppler/ICI 可忽略；
- 窄带阵列近似成立；
- 主检测器不做角度搜索，方向由跟踪先验给出。

当归一化 Doppler 超过约 `0.1 × SCS` 时，代码会标记 `intra_symbol_doppler_not_modelled`。

---

## 3. 主线 B：UAV-Simple-v3 频域感知仿真

### 3.1 场景定位

`uav_simple_v1_fd_20260817/` 是一套独立的简化 UAV 感知仿真。当前版本在频域直接生成 OFDM 回波，在不引入过多非理想因素的前提下，建立从**物理链路预算 → 多阵元 RD 处理 → CFAR → 检出 bin 二维测角**的完整基线。

默认关键设置包括：

- 载频约 `4 GHz`；
- `30 kHz` SCS；
- `3276` 个连续感知子载波；
- 每波束 `256` 个慢时间样本；
- 距离 IFFT `4096` 点，Doppler FFT `256` 点；
- `2 × 4` 接收 UPA；
- 水平阵元间距 `0.5 λ`，垂直阵元间距 `0.8 λ`；
- 理想矩形或高斯发射波束；
- 默认使用总发射功率、热噪声、噪声系数、RCS 和单站雷达方程确定回波幅度；
- 同时保留可控 SNR override，用于灵敏度和功能测试；
- H0V0～H1V3 共八个波束按顺序扫描，每个波束独立处理，不做跨波束相干积累。

### 3.2 实际处理顺序

UAV 主线的接收阵元在 CFAR 之前**不做相干波束合并**。代码中维度约定为：

```text
X    : (subcarrier, slow_time)
Y/H  : (rx_element, subcarrier, slow_time)
RD   : (rx_element, range_bin, doppler_bin)
P_RD : (range_bin, doppler_bin)
```

完整流程为：

```text
场景 / 目标 / 当前 Tx 波束
        │
        ▼
物理雷达方程或可控 SNR 确定回波幅度
        │
        ▼
生成多目标、多接收阵元频域回波 Y
        │
        ▼
逐阵元去调制 / LS：H = Y · conj(X)
        │
        ▼
逐阵元距离 IFFT
        │
        ▼
逐阵元慢时间 Doppler FFT
        │
        ▼
保留复数 RD cube
        │
        ├──────────────► 后续测角保留各阵元复相位
        │
        ▼
跨接收阵元非相干功率合并
P_RD = mean_rx |RD|²
        │
        ▼
2D CA-CFAR
        │
        ▼
3×3 局部峰值提取
        │
        ▼
对每个检出的 (range, Doppler) bin
提取各阵元复数 spatial snapshot
        │
        ▼
在当前发射波束覆盖范围内做二维 Bartlett 扫描
        │
        ▼
输出 range / velocity / azimuth / elevation
```

这种结构有两个重要目的：

1. **CFAR 只在一张二维功率图上执行**，而不是对每个阵元分别运行 CFAR，因此计算量更低、检测定义也更清楚；
2. **非相干功率合并不会破坏原始 RD cube 中的空间复相位**，所以仍可以在 CFAR 检出的 bin 上提取空间快照做二维角度估计。

### 3.3 UAV 模块职责

| 模块 | 主要职责 |
|---|---|
| `config.py` | RF/噪声参数、阵列几何、波束、目标数据类、坐标轴、默认配置与检查 |
| `model.py` | QPSK 参考信号、单站雷达方程、热噪声、阵列响应、单/多目标频域回波 |
| `processing.py` | 去调制、距离 IFFT、Doppler FFT、阵元功率非相干合并、2D CA-CFAR、局部峰值、二维 Bartlett |
| `simulation.py` | 单波束 drop、多目标场景、目标关联、八波束扫描、SNR/SINR/CFAR 诊断及扫描 |
| `plotting.py` | RD 图、CFAR 图、二维角谱、JSON、CSV 和终端摘要 |
| `cli.py` | `demo` / `scan` / `sweep` / `multi` / `all` 命令 |
| `single_target_fd.py` | 兼容旧命令和旧 import 的薄入口 |

### 3.4 快速运行

从仓库根目录执行：

```powershell
# UAV 子项目测试
python -m pytest uav_simple_v1_fd_20260817/tests -q

# 默认单目标演示 + 八波束扫描 + 小样本 SNR 扫描
python uav_simple_v1_fd_20260817/single_target_fd.py all `
  --output-dir uav_simple_v1_fd_20260817/outputs

# 同一波束中的双目标/多峰检测与二维测角
python uav_simple_v1_fd_20260817/single_target_fd.py multi `
  --output-dir uav_simple_v1_fd_20260817/outputs

# 单独做 SNR 功能扫描
python uav_simple_v1_fd_20260817/single_target_fd.py sweep `
  --snr-grid-db=-45,-42,-40,-38 `
  --sweep-trials 4
```

`all` 默认生成包括：

- `demo_range_doppler.png`；
- `demo_cfar.png`；
- `demo_angle_spectrum.png`；
- `demo_summary.json`；
- `eight_beam_scan.csv`；
- `snr_sweep.csv`；
- `execution_timings.json`。

`multi` 还会输出多目标 RD、CFAR、二维角谱和结构化结果文件。更完整的运行说明见 `uav_simple_v1_fd_20260817/README.md`。

### 3.5 SNR / SINR 诊断

UAV 主线对每个目标保留多级诊断量：

- `SNR_RE_ref`：参考方向/参考链路下单 RE 输入 SNR；
- `SNR_RE_beam`：加入当前发射波束相对增益后的单 RE SNR；
- `SNR_RD`：目标对应 RD bin 中，隔离目标功率相对理论 RD 噪声功率的比值；
- `SINR_RD`：目标功率相对“噪声 + 其他目标泄漏”的比值；
- `Gamma_CFAR`：CUT 实际功率相对 CFAR 局部背景估计的比值。

详细定义、公式和不同 SNR 的适用位置见：

```text
uav_simple_v1_fd_20260817/SNR定义与选择说明.md
```

### 3.6 UAV 模型边界

当前版本有意保持为简化基线，尚未加入：

- 时域 OFDM 波形和 CP 卷积；
- comb-4 稀疏感知 RE；
- 杂波和复杂多径；
- RF 非理想、相位噪声和非线性；
- 真实邻频通信干扰波形；
- 跨波束相干融合；
- 同一 RD 单元内多个不可分目标的高分辨率空间分离。

二维 Bartlett 目前基于**单个 RD bin 的一个空间快照**。它适合“每个 RD 单元至多一个主目标”的基线模型；若未来考虑同一 RD bin 内多个角度目标，需要进一步引入多快照协方差、空间平滑 MUSIC/ESPRIT 或稀疏重构。

---

## 4. 测试建议

两条主线的测试目录彼此独立。由于根目录 `pyproject.toml` 中 `pytest` 的默认 `testpaths` 是 `tests`，只执行：

```powershell
python -m pytest -q
```

主要覆盖 `src/zte_isac_sim` 主线。建议在修改仓库后显式执行：

```powershell
# 主线 A
python -m pytest tests -q

# 主线 B
python -m pytest uav_simple_v1_fd_20260817/tests -q
```

若修改了公共依赖、命令行或仓库结构，建议两组都运行。

---

## 5. 当前开发原则

当前分支优先保证仿真的**物理含义、处理顺序和统计定义清晰**，暂不追求一次性加入完整系统复杂度。新增模型时建议保持以下原则：

1. 先明确输入量位于链路的哪个位置，例如单 RE SNR、RD 后 SNR 或 CFAR 统计量；
2. 区分相干处理与非相干功率合并，避免重复计入阵列增益；
3. 检测和参数估计解耦：先在 RD 域完成 CFAR，再对检出 bin 做角度估计；
4. 虚警率等概率指标必须通过完整链路 Monte Carlo 验证，不能只依赖独立单元理论公式；
5. 邻频干扰、杂波、RF 非理想等新机制应作为显式模型加入，不用额外噪声参数冒充真实干扰链路。

相关审查、修改建议和阶段性实施计划位于 `docs/` 目录。
