# Sensing Simulations：3GPP/RAN4 UAV ISAC 仿真仓库

本仓库用于构建、验证和比较面向 UAV 感知的 ISAC（Integrated Sensing and Communication）物理层仿真基线。代码重点覆盖 UAV 目标信道、OFDM 回波、距离–多普勒处理、阵列测角、CA-CFAR 检测、Monte Carlo 统计以及接收机硬件非理想。

仓库中同时保留两套相关但定位不同的实现：

1. `src/zte_isac_sim/`：以 RAN4 提案参数、参考 CDF 校准和单基站单扇区跟踪检测为主的可安装 Python 包；
2. `uav_simple_v1_fd_20260817/`：当前重点维护的 UAV-Simple-v7，包含时域 OFDM、双版本 UAV 信道、位置 Monte Carlo、硬件非理想和更完整的端到端检测链。

这两套实现共享许多物理概念，但配置、输出和校准口径不同。使用结果前应先确认自己运行的是哪一套入口、哪一个信道 profile，以及结果属于标准大尺度校准还是工程波形实验。

代理执行与配置维护入口：

- [AGENTS.md](AGENTS.md)：项目范围、长期约定和交付要求；
- [ISAC 项目技能](.agents/skills/isac-simulation/SKILL.md)：仿真任务的触发、输入、执行及输出；
- [workflow.md](workflow.md)：两套实现的路由、实验分支、验证和上下文传递；
- [GPT-6 Astra 资产审计与变更清单](docs/agent-assets-audit-20260907.md)：官方依据、逐项修改及验证记录。

项目技能采用官方发现路径 `.agents/skills/isac-simulation/SKILL.md`，可用 `$isac-simulation` 调用。支持项目技能发现的宿主可按描述选择它；其他执行环境可直接阅读上述文件。历史实施计划按需作为设计记录查阅。

## 1. 项目状态概览

| 子项目 | 主要位置 | 当前定位 | 主要入口 |
|---|---|---|---|
| RAN4/reference baseline | `src/zte_isac_sim/` | R4-2611910 参考校准、UMa-AV 大尺度传播、单扇区跟踪检测 | `zte-isac-sim` |
| UAV-Simple-v7 | `uav_simple_v1_fd_20260817/` | 单/多 UAV 点目标、FD/TD OFDM、双信道版本、CA-CFAR、二维测角和 Monte Carlo | `single_target_fd.py` |

当前主要开发工作位于 `uav_simple_v1_fd_20260817/`。根包仍保留用于提案参数回归、参考 CDF 对照以及单扇区跟踪阶段实验。

### 当前已实现

- UMa-AV LOS 概率、路径损耗、阴影衰落和目标耦合损耗；
- 自由空间单站雷达方程与 TR 38.901 Rel-19 最简固定 RCS UAV 信道；
- 4 GHz 工程 OFDM 与 6 GHz 标准大尺度 profile 分离；
- 频域参考回波和显式 IFFT/CP/时域传播/FFT 接收链；
- 分数时延、连续逐采样 Doppler 和 CP 安全范围检查；
- 接收机 CFO、残余 SFO、Wiener 相位噪声以及 FD 快速近似；
- 单目标、多目标、八波束扫描和目标位置 Monte Carlo；
- 距离–多普勒处理、阵元非相干功率合并、二维 CA-CFAR；
- 检出 bin 上使用原始复阵列数据进行二维 Bartlett 方位角/俯仰角估计；
- H0/H1、经验 `P_FA,cut`、`P_FA,map`、Wilson 区间以及 CFAR 比例标定；
- 固定根种子、分离随机流和可回放的 trial/metadata 输出。

### 仍未宣称完成

- TR 38.901 Clause 7.9.6.2 的完整簇/射线级 UAV 快衰落校准；
- 随机/角度相关 RCS、UAV 姿态变化、旋翼微多普勒和扩展目标；
- LOS–NLOS、NLOS–LOS、NLOS–NLOS 目标相关多径；
- 三参考点背景信道、Type-2 EO、遮挡和空间一致性；
- 19 站点、3 扇区、最佳 4 个 STX/SRX 对的官方完整校准流程；
- 面向极低虚警率结论的大规模生产级 Monte Carlo 数据集。

## 2. 仓库结构

```text
Sensing_simulations/
├─ README.md                         # 本文件：仓库级说明
├─ pyproject.toml                    # zte_isac_sim 安装、依赖和 pytest 配置
├─ configs/                          # 根包的参考校准和跟踪检测 YAML
├─ reference/                        # 已提取并版本化的参考 CDF CSV
├─ scripts/                          # 参考数据提取工具
├─ src/zte_isac_sim/                 # RAN4/reference Python 包
│  ├─ config.py                      # YAML 数据类、校验和配置加载
│  ├─ propagation.py                 # UMa-AV、RCS、天线和空间响应
│  ├─ waveform.py                    # OFDM 网格、回波、噪声和波束形成
│  ├─ detection.py                   # RD、CFAR、聚类和角度诊断
│  ├─ simulation.py                  # 校准、快照和 Monte Carlo
│  └─ cli.py                         # zte-isac-sim 命令行入口
├─ tests/                            # 根包回归测试
├─ docs/
│  ├─ source_analysis/               # 提案参数证据和限制说明
│  ├─ recommendations/               # 单扇区跟踪基线设计建议
│  └─ superpowers/plans/             # 历史设计与实施记录
└─ uav_simple_v1_fd_20260817/
   ├─ README.md                      # UAV-Simple-v7 详细说明
   ├─ TR38901_UAV_parameter_registry.md
   ├─ SNR定义与选择说明.md
   ├─ 执行情况汇报.md
   ├─ single_target_fd.py            # 兼容入口
   ├─ tests/                         # UAV-Simple 单元/集成测试
   └─ uav_sensing_sim/
      ├─ config.py                   # 波形、阵列、信道、CFAR 和硬件配置
      ├─ channel/isac38901/          # 双版本 UAV 信道和 Path 接口
      ├─ ofdm.py                     # 子载波映射、unitary IFFT/FFT 和 CP
      ├─ time_channel.py             # TD 分数延迟、连续 Doppler 和 AWGN
      ├─ impairments.py              # CFO、SFO 和 Wiener 相位噪声
      ├─ model.py                    # FD oracle、链路功率和阵列响应
      ├─ processing.py               # RD、CFAR、峰值和二维测角
      ├─ monte_carlo.py              # 位置/H0/H1 随机试验
      ├─ simulation.py               # 场景编排和统计指标
      ├─ plotting.py                 # PNG、CSV、JSON 和 NPZ 输出
      └─ cli.py                      # demo/multi/scan/sweep/mc-position/all
```

`sources/`、`outputs/`、虚拟环境、缓存和本地编辑器配置不属于可复现源码，已由 `.gitignore` 排除。

## 3. 环境与安装

### 3.1 系统要求

- Python 3.10 或更高版本；
- Windows PowerShell、Linux shell 或兼容终端；
- NumPy、SciPy、Matplotlib、PyYAML、openpyxl 和 pytest。

虽然早期 `pyproject.toml` 元数据保留了更低的 Python 声明，当前代码使用了 `list[...]`、`tuple[...]` 和 `X | None` 等现代类型语法，实际建议使用 Python 3.10+。

### 3.2 创建虚拟环境并安装根包

从仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest
```

安装完成后会注册：

```text
zte-isac-sim
```

UAV-Simple 使用目录内的独立入口，不需要把 `uav_sensing_sim` 额外安装到全局环境。

## 4. 快速开始

### 4.1 根包：参考 CDF 校准

```powershell
zte-isac-sim calibrate-reference `
  --config configs/r4_2611910_reference.yaml `
  --reference reference/r4_2611910_monostatic_cdfs.csv `
  --output-dir outputs
```

主要输出：

- `outputs/calibrate-reference/metadata.json`；
- `outputs/calibrate-reference/cdfs.csv`；
- `outputs/calibrate-reference/calibration_cdfs.png`。

该入口用于对比一程路径损耗和理想波束目标耦合损耗的经验 CDF。参考 CSV 只保留可明确解释的曲线和百分位点，来源证据与异常说明见 `docs/source_analysis/R4-2611910-settings.md`。

### 4.2 根包：单扇区跟踪快照

```powershell
zte-isac-sim snapshot `
  --config configs/single_sector_tracking_detection.yaml `
  --range-m 150 `
  --velocity-mps 20 `
  --target-azimuth-deg 0 `
  --target-elevation-deg 5 `
  --output-dir outputs
```

该流程生成单目标回波、固定跟踪波束接收、距离–多普勒图、CA-CFAR 和匹配检测结果。

### 4.3 根包：检测性能扫描

```powershell
zte-isac-sim sweep `
  --config configs/single_sector_tracking_detection.yaml `
  --snr-db-per-port-at-beam-center=-10:20:5 `
  --extra-noise-degradation-db=0:12:3 `
  --trials 20 `
  --output-dir outputs
```

输出包括 `Pd`、`Pmiss`、目标图/空图虚警概率、置信界、检测簇统计和发射相对增益 CDF。默认小样本只能用于功能冒烟和趋势检查，不能直接作为严格 KPI 结论。

### 4.4 UAV-Simple：默认单目标 TD-OFDM

```powershell
python uav_simple_v1_fd_20260817\single_target_fd.py demo `
  --engine td-ofdm `
  --output-dir uav_simple_v1_fd_20260817\outputs
```

默认链路显式执行：

```text
QPSK active grid
  -> active-subcarrier mapping
  -> unitary IFFT
  -> CP
  -> fractional delay + samplewise Doppler
  -> AWGN / optional receiver impairments
  -> CP removal + FFT
  -> LS channel estimation
  -> range IFFT + Doppler FFT
  -> noncoherent receive-element power combine
  -> 2D CA-CFAR + local peaks
  -> complex-array snapshot + 2D Bartlett angle estimate
```

### 4.5 UAV-Simple：多目标与八波束扫描

```powershell
python uav_simple_v1_fd_20260817\single_target_fd.py multi
python uav_simple_v1_fd_20260817\single_target_fd.py scan
```

多目标在复电压域叠加，检测后通过距离/速度 gate 和 Hungarian assignment 做一对一关联。八波束按照 `H0V0` 至 `H1V3` 独立处理，当前不跨波束做相干积累。

### 4.6 UAV-Simple：位置 Monte Carlo

```powershell
python uav_simple_v1_fd_20260817\single_target_fd.py mc-position `
  --trials 100 `
  --noise-only-trials 100 `
  --mc-seed 20260818 `
  --waveform-seed 20260819 `
  --range-min 50 `
  --range-max 250 `
  --fixed-velocity 15 `
  --fixed-rcs-dbsm -12.81 `
  --output-dir uav_simple_v1_fd_20260817\outputs
```

位置、阴影衰落预留流、RCS 预留流和噪声使用可分离随机源。增加噪声 trial 数不会重排已有目标位置。使用 `--statistics-only` 可只保留汇总结果，避免生成较大的逐 trial 文件。

### 4.7 UAV-Simple：硬件非理想

```powershell
python uav_simple_v1_fd_20260817\single_target_fd.py demo `
  --engine td-ofdm `
  --hardware-impairments `
  --cfo-hz 100 `
  --sfo-ppm 0.5 `
  --phase-noise-linewidth-hz 20 `
  --phase-noise-seed 20260823
```

- 正 CFO 与“目标接近基站”的正 Doppler 同方向；
- SFO 在 CPI 第一个感知符号完成定时对齐后累积；
- Wiener 相位噪声在 CPI 内连续，并使用同一接收 LO 轨迹作用于全部阵元；
- 打开 SFO 后，有效 CP 安全距离会扣除最大采样时钟漂移预算。

`--save-intermediates` 会保存 X/Y/H/RD/CFAR 和硬件中间量，文件可能达到数百 MB，仅建议用于单次诊断。

## 5. UAV 双版本信道

UAV-Simple-v7 通过 `SimConfig.channel_model` 明确选择两种目标信道。

| 版本 | 选择值 | 传播与 RCS | 典型用途 |
|---|---|---|---|
| 之前版本 | `legacy_free_space` | 目标自身 `rcs_dbsm` + 自由空间单站雷达方程 | 保持原有工程仿真和测试可复现 |
| Rel-19 最简版本 | `tr38901_uma_av_fixed_rcs` | UMa-AV 高空 LOS PL + 固定 Model-1 −12.81 dBsm + 单基地共享 SF | 6 GHz 标准锚点和 4 GHz 工程接入 |

命名 profile 包括：

| Profile | 频率 | RCS | 天线口径 | 说明 |
|---|---:|---:|---|---|
| `calibration_6ghz_minimal` | 6 GHz | −12.81 dBsm | 各向同性 | 标准大尺度锚点，56 dBm、100 MHz、NF 5 dB |
| `engineering_4ghz_ofdm_debug_rcs` | 4 GHz | 0 dBsm（1 m²） | 理想波束 | 功率、时延和 RD 调试 |
| `engineering_4ghz_ofdm_standard_rcs` | 4 GHz | −12.81 dBsm | 理想波束 | 工程端到端固定 UAV RCS |

最简 UMa-AV 目标耦合损耗为：

```text
PL = 28 + 22 log10(d3D[m]) + 20 log10(fc[GHz])
L_target = 2 PL + 10 log10(lambda² / 4pi) - RCS_dBsm + 2 SF
G_target = 10^(-L_target/10)
delay = 2 R / c
Doppler = 2 v_r / lambda
```

当前数值锚点为 6 GHz、BS 高度 25 m、UAV 高度 200 m、水平距离 200 m、SF=0 dB、RCS=−12.81 dBsm：

```text
d3D = 265.7536 m
PL = 96.9016 dB
L_target = 169.5944 dB
```

每条 `Path` 使用 SI 单位，记录 delay、Doppler、复增益、AoD/AoA、目标/SPST 标识以及 PL、SF、RCS、profile 和相位口径。`complex_gain` 不重复包含载波传播相位。

完整参数来源和实现状态见：

- `uav_simple_v1_fd_20260817/TR38901_UAV_parameter_registry.md`；
- `uav_simple_v1_fd_20260817/README.md`。

## 6. 波形、阵列和检测默认值

UAV-Simple 默认工程配置：

| 参数 | 默认值 |
|---|---:|
| 载频 | 4 GHz |
| 子载波间隔 | 30 kHz |
| PRB / 有效子载波 | 273 / 3276 |
| OFDM FFT / 距离显示 FFT | 4096 / 4096 |
| normal CP | 288/352 samples |
| 每波束慢时间点 | 256 |
| Doppler FFT | 256 |
| 接收阵列 | 2 × 4 UPA |
| 水平/垂直间距 | 0.5λ / 0.8λ |
| 发射水平波束 | −15°、+15°，约 30° HPBW |
| 发射垂直波束 | 12°、34°、56°、78° |
| 默认总发射功率 | 37 dBm |
| 噪声系数 | 5 dB |
| 默认信号引擎 | `td_ofdm` |

功率口径：

- `tx_power_dbm` 是全部有效子载波上的总发射功率；
- 目标总接收功率只除以 `n_sc` 一次，得到每个 occupied RE 的参考复电压；
- 物理模式下每阵元每 RE 复噪声功率为 `k T F Δf`；
- 接收阵列增益、距离处理增益和 Doppler 处理增益不提前混入参考输入 SNR；
- CFAR 前使用 `mean_p |RD[p,r,d]|²` 做阵元非相干功率合并，测角仍使用对应 bin 的原始复阵列快照。

## 7. 配置与数据来源

### 根包配置

- `configs/r4_2611910_reference.yaml`：参考 CDF 校准；
- `configs/r4_2611910_baseline.yaml`：RAN4 提案对齐的大尺度/PHY 基线；
- `configs/single_sector_tracking_detection.yaml`：单基站、单扇区、单目标跟踪检测。

### 版本化参考数据

- `reference/r4_2611910_monostatic_cdfs.csv`；
- `reference/r4_2611910_bistatic_cdfs.csv`。

本仓库只版本化已提取、体积可控且可审计的参考表。标准原始文档、提案附件和渲染副本位于本地 `sources/` 时不会提交到 Git。

### 标准与工程参数分层

TR 38.901/TR 36.777 只定义信道和校准相关参数，不定义本工程的 FFT、CP、感知符号布局、窗函数、CA-CFAR 训练/保护单元或扫描策略。这些工程参数必须由代码配置单独管理，4 GHz 工程结果不能声称复现 6 GHz 标准校准曲线。

## 8. 输出文件

根据命令不同，输出可能包含：

- PNG：距离–多普勒、CFAR 掩码、角谱、CDF 和检测曲线；
- CSV：扫描结果、SNR sweep、Monte Carlo trial 和统计表；
- JSON：配置、种子、profile、引擎、信道 metadata、诊断和计时；
- NPZ：可选的大型 X/Y/H/RD/硬件中间数组。

所有 `outputs/` 目录均被忽略。建议正式实验记录：

- Git commit SHA；
- 根种子与子流种子；
- `channel_model` 和 profile 名；
- `signal_engine`；
- 试验数和有效 CUT 数；
- CFAR 的 `P_FA,cut`、目标 `P_FA,map` 和比例标定值；
- 是否启用 CFO/SFO/相位噪声及其参数。

## 9. 测试与验证

根包和 UAV-Simple 使用独立测试目录。建议分别运行，以避免 `pyproject.toml` 的根级 `testpaths` 隐藏 UAV 子目录测试。

```powershell
# RAN4/reference 和单扇区跟踪基线
python -m pytest tests -q

# UAV-Simple-v7 全部测试
python -m pytest uav_simple_v1_fd_20260817\tests -q
```

2026-08-23 本地发布前验证结果：根包 `45 passed`，UAV-Simple `90 passed`。两套测试均只出现当前 Python 环境中 `pyreadline` 的第三方弃用警告。

测试覆盖：

- 配置合法性、CP 安全范围和固定随机种子；
- UMa-AV LOS/PL/SF、RCS、双程损耗、单基地共享 LSP；
- E0 标准数值锚点和 E1 的 R⁻⁴/RCS/Doppler 缩放；
- OFDM 映射、Parseval、CP、分数延迟和 TD/FD 一致性；
- 热噪声、物理 SNR、可控 SNR 和多目标复电压叠加；
- CFO/SFO/相位噪声的符号、连续性、可回放性和分块不变性；
- RD 轴、CA-CFAR、ROI、Pfa、Wilson 区间和标定；
- 二维 Bartlett 方位角/俯仰角和多目标关联；
- 位置 Monte Carlo 的随机流隔离、输出文件和统计汇总。

## 10. 复现原则

1. 配置是物理假设的唯一入口，信道模块不复制 FFT/CP 参数；
2. dB 功率转换为复幅度必须使用 `10^(-L/20)`，不能使用功率比例直接乘样本；
3. RCS 只在目标耦合损耗中进入一次；
4. 单基地前后链路共享同一 SF realization；
5. SF、RCS 等慢变量在一个 CPI 内保持固定；
6. 载波/时延相位只能在一处施加；
7. 位置、SF、RCS、快衰落、背景和噪声使用独立随机流；
8. 低 Pfa 结论必须报告有效 CUT 数、样本数和置信区间；
9. 零填充只细化显示栅格，不提高物理分辨率；
10. 所有标准对齐结论必须注明频率、场景、profile 和未实现机制。

## 11. 推荐阅读顺序

如果重点是 UAV-Simple：

```text
uav_simple_v1_fd_20260817/README.md
  -> uav_sensing_sim/config.py
  -> uav_sensing_sim/channel/isac38901/
  -> uav_sensing_sim/model.py + time_channel.py
  -> uav_sensing_sim/processing.py
  -> uav_sensing_sim/simulation.py
  -> tests/
```

如果重点是 RAN4/reference baseline：

```text
docs/source_analysis/R4-2611910-settings.md
  -> configs/r4_2611910_baseline.yaml
  -> src/zte_isac_sim/propagation.py
  -> src/zte_isac_sim/waveform.py
  -> src/zte_isac_sim/detection.py
  -> src/zte_isac_sim/simulation.py
  -> tests/
```

设计和实施历史位于 `docs/superpowers/plans/` 和 `uav_simple_v1_fd_20260817/docs/plans/`，其中记录了频域单目标、多目标/物理 SNR、时域 OFDM/硬件非理想、双版本 UAV 信道等阶段的实施边界。当前执行流程以 [workflow.md](workflow.md) 为入口，历史复选框和命令不作为本轮待办。

## 12. 版本控制与仓库内容策略

应提交：

- Python 源码和测试；
- YAML 配置；
- 体积可控的参考 CSV；
- README、参数登记表、分析、建议和实施计划；
- 可复现实验所需的小型静态资源。

不应提交：

- `.venv/`、`__pycache__/`、`.pytest_cache/`；
- `.vscode/` 等个人编辑器状态；
- `outputs/` 和大型 NPZ 中间结果；
- `sources/` 下的标准原件和提案附件；
- 已有版本化目录的重复 ZIP 快照。

## 13. 许可与引用说明

仓库当前未提供独立的 `LICENSE` 文件。除非仓库所有者另行声明，不应假设代码或文档已授予特定开源许可。

3GPP、ETSI、提案编号和标准名称仅用于说明仿真参数来源和技术背景。本仓库不是 3GPP 或 ETSI 的官方实现，标准一致性结论应结合对应版本的规范原文和正式校准数据复核。
