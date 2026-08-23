# UAV-Simple-v7 双版本 UAV 信道、时域 OFDM 与接收机硬件非理想仿真

本目录是独立的 UAV 感知基线，不修改仓库中原有的跟踪阶段仿真。默认 `td_ofdm` 主链现在确实执行有效子载波映射、正交归一 IFFT、CP、时域单径传播、分数时延、逐采样 Doppler、独立热噪声、去 CP 和接收 FFT；原频域公式保留为 `fd_reference` 数学 oracle。

本版只在当前 `uav_simple_v1_fd_20260817` 目录内维护两种可明确选择的 UAV 目标信道：

| 版本 | `channel_model` | 用途 | RCS/传播 |
|---|---|---|---|
| 之前版本（默认） | `legacy_free_space` | 保持已有仿真和测试可复现 | 目标自身 `rcs_dbsm` + 自由空间单站雷达方程 |
| Rel-19 最简 RCS 版本 | `tr38901_uma_av_fixed_rcs` | 6 GHz 标准大尺度锚点或 4 GHz 工程接入 | 固定 Model-1 `-12.81 dBsm` + UMa-AV 高空 LOS PL，共享前后段 SF |

调试 RCS `1 m²`（`0 dBsm`）和 small-UAV 标准固定 RCS `-12.81 dBsm` 分别由命名 profile 管理，不在算法中匿名替换。最简版本仅实现单 TRP、单基地、单 SPST、LOS–LOS、标量极化和关闭背景/快衰落的目标路径；它是 38.901 UAV 大尺度子模型，不代表 Clause 7.9.6.2 完整快衰落校准。

快速选择示例：

```python
from dataclasses import replace
import math
import uav_sensing_sim as sim

# 之前版本：现有默认行为不变。
legacy_cfg = sim.default_config()

# Rel-19 最简固定 RCS：6 GHz、56 dBm、SF=0 dB 的解析/工程接入配置。
minimal_cfg = sim.minimal_rcs_config(fc_hz=6e9, shadow_fading_db=0.0)
d3d_m = math.hypot(200.0, 200.0 - minimal_cfg.bs_height_m)
target = sim.make_target(
    range_m=d3d_m,
    elevation_deg=math.degrees(math.atan2(175.0, 200.0)),
    radial_velocity_mps=0.0,
)
path = sim.build_target_channel_realization(minimal_cfg, target).paths[0]
assert abs(path.metadata["target_coupling_loss_db"] - 169.5944) < 1e-3
```

标准/工程 profile 可直接通过 `calibration_6ghz_minimal()`、`engineering_4ghz_ofdm()` 和 `engineering_4ghz_ofdm_standard_rcs()` 获取。标准参数、工程参数、来源与完成状态见 `TR38901_UAV_parameter_registry.md`。

实现范围：

- 4 GHz、30 kHz SCS、3276 个连续感知子载波；
- 独立的 4096 点 OFDM FFT 和 4096 点距离显示 FFT，两者语义不再绑定；
- 288/352 点 normal-CP profile，默认最短 CP 安全距离约 351.3 m；
- CP 有效范围内的 FFT 周期分数时延，以及 CPI 内连续、符号内逐采样 Doppler；
- 可关闭的接收机 CFO、残余 SFO 和所有阵元共享的 Wiener 相位噪声；
- 每波束 256 个慢时间样本，距离 IFFT 4096 点，多普勒 FFT 256 点；
- 2×4 接收 UPA，水平间距 0.5 波长、竖直间距 0.8 波长；
- 理想矩形或高斯发射波束；
- 默认 37 dBm 总发射功率、5 dB 噪声系数、目标 RCS 和单站雷达方程；
- 单目标或多个点目标、物理热噪声，以及保留给灵敏度扫描的可控 SNR 模式；
- 每波束独立去调制、距离–多普勒处理、二维 CA-CFAR 和波束约束二维 Bartlett 测角；
- CFAR 仅在配置的物理距离 ROI 内搜索，区分设计 `P_FA,cut` 与经验 `P_FA,map`；
- 每个目标输出 `SNR_RE_ref`、`SNR_RE_beam`、`SNR_RD`、`SINR_RD` 和 `Gamma_CFAR`；
- H0V0～H1V3 八波束顺序扫描，不跨波束相干积累；
- 目标位置 Monte Carlo：每个 trial 等概率选择一个 Beam，仅在该 Beam 内随机距离、方位角和俯仰角，并只运行一次单波束处理链。

## 模块结构

```text
uav_sensing_sim/
  channel/isac38901/
    config.py     # 6 GHz 校准、4 GHz 调试/标准 RCS profile
    geometry.py   # 统一距离、方向角、反向几何和径向闭合速度
    uma_av.py     # 高空 LOS 路径损耗、SF 标准差与适用域
    rcs.py        # 1 m² 调试值和 -12.81 dBsm Model-1 固定值
    target_link.py# 之前版自由空间与最简 UMa-AV Path 构造
    types.py      # SI 单位 Path、ChannelRealization
    random_streams.py # 位置/SF/RCS/噪声等独立随机流
  config.py       # RF/噪声物理量、UPA、数据类、坐标轴和波束几何
  ofdm.py         # 整数子载波映射、unitary IFFT/FFT、CP 添加和移除
  time_channel.py # 分块时域传播、分数时延、逐采样 Doppler 和 AWGN
  impairments.py  # CFO、SFO 周期重采样、Wiener 相位噪声和 FD 快速近似
  model.py        # 雷达方程、热噪声、QPSK、UPA响应和 FD reference oracle
  processing.py   # 一般 LS、距离/多普勒、ROI CA-CFAR、二维 Bartlett
  simulation.py   # 引擎路由、当前引擎诊断、空场景 Pfa 和 CFAR 标定
  monte_carlo.py  # 随机 Beam/位置采样、单波束 trial、Pd/RMSE 分箱统计
  plotting.py     # 图、JSON/CSV 摘要和结构化打印
  cli.py          # 命令行入口
single_target_fd.py  # 兼容旧命令和旧 import 的薄入口
```

所有配置字段均在 `config.py` 中标注单位和物理含义，主要计算函数也记录了数组形状、变换符号和功率/电压属性。

## 运行

从仓库根目录执行：

```powershell
python -m pytest uav_simple_v1_fd_20260817/tests/test_single_target_fd.py -q
python -m pytest uav_simple_v1_fd_20260817/tests/test_isac38901_channel.py -q
python uav_simple_v1_fd_20260817/single_target_fd.py demo `
  --engine td-ofdm `
  --output-dir uav_simple_v1_fd_20260817/outputs

# 两个目标位于同一 H0V1 波束，分别执行多峰检测与测角
python uav_simple_v1_fd_20260817/single_target_fd.py multi `
  --output-dir uav_simple_v1_fd_20260817/outputs
```

默认 `all` 命令会生成：

- `demo_range_doppler.png`：距离–多普勒功率图；
- `demo_cfar.png`：二维 CA-CFAR 掩码；
- `demo_angle_spectrum.png`：水平空间 FFT 角谱；
- `demo_summary.json`：固定样例的真值、估计值、误差和派生参数；
- `eight_beam_scan.csv`：八波束独立处理摘要；
- `snr_sweep.csv`：小样本 SNR 功能冒烟扫描；
- `execution_timings.json`：各阶段实测运行时间。

`multi` 还会生成 `multitarget_range_doppler.png`、`multitarget_cfar.png`、`multitarget_angle_spectra.png` 和 `multitarget_summary.json`。角谱图现在是方位角–俯仰角二维 Bartlett 功率图。

可单独运行 `demo`、`scan` 或 `sweep`。所有输出都会记录实际引擎。快速算法回归可显式选择 FD oracle：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py sweep `
  --engine fd-reference `
  --snr-grid-db=-45,-42,-40,-38 --sweep-trials 4
```

## CFO、采样频偏和相位噪声

硬件非理想默认关闭。`--hardware-impairments` 是总开关，CFO、SFO 和相位噪声参数可以分别设为零，从而做单因素或组合实验。正 CFO 与“目标接近基站”的正 Doppler 同方向，因此理想情况下产生
`Δv = CFO·λ/2` 的速度偏差；SFO 在每个 CPI 的第一个感知符号完成定时对齐后累计，造成子载波相关相位和等效距离漂移；Wiener 相位噪声的相位增量方差为 `2π·linewidth·Δt`，同一个接收 LO 轨迹应用到全部接收阵元，不会伪造空间角度差。

TD 和 FD 引擎对非理想的表示不同：

| 引擎 | CFO | SFO | 相位噪声 | ICI |
|---|---|---|---|---|
| `td_ofdm` | 符号内逐采样相位 | 周期 OFDM 符号的残余时钟重采样 | CPI 连续、逐采样 Wiener 相位 | 包含 |
| `fd_reference` | 逐符号 CPE | 子载波相位斜率 | 逐符号 Wiener CPE | 不包含 |

FD 模式适合快速统计和定位相位偏差，不应被解释为 CFO/SFO/相位噪声 ICI 的波形级结果。TD 的 SFO 使用周期线性插值，并要求目标两程时延与 CPI 累计采样漂移之和仍在最短 CP 内；超出 `effective_cp_safe_range_m` 会立即报错。AWGN 在受损的无噪声信号之后按实际 ADC 样点加入，因此保持原来的每 RE 噪声方差合同。

单次诊断并保存中间数组：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py demo `
  --engine td-ofdm `
  --hardware-impairments `
  --cfo-hz 20 `
  --sfo-ppm 0.2 `
  --phase-noise-linewidth-hz 1 `
  --phase-noise-seed 123 `
  --save-intermediates `
  --output-dir uav_simple_v1_fd_20260817/outputs/impairment_demo
```

除图和 `demo_summary.json` 外，该命令只执行一个固定场景并写出 `demo_intermediates.npz`，其中包含 `X/Y/H/RD/P_RD`、CFAR 阈值与掩码，以及 CFO 相位、相位噪声轨迹、SFO 样点偏移和硬件作用前的栅格。JSON 会同时记录等效速度偏差、最大等效距离漂移、CPI 相位噪声 RMS、模型名和是否包含 ICI。默认 4096×256 配置的 NPZ 可能达到数百 MB，因此该开关只适合少量诊断运行，不应用于 Monte Carlo。

不保存中间量、只输出聚合统计：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py mc-position `
  --engine td-ofdm `
  --hardware-impairments `
  --cfo-hz 20 `
  --sfo-ppm 0.2 `
  --phase-noise-linewidth-hz 1 `
  --trials 1000 `
  --noise-only-trials 1000 `
  --statistics-only `
  --output-dir uav_simple_v1_fd_20260817/outputs/impairment_statistics
```

`--statistics-only` 不写 `position_mc_trials.csv`，也不会分配或保存完整 CPI 中间量，只保留 Pd、RMSE、`P_FA,map`、Wilson 区间和分箱 CSV。Monte Carlo 的位置、AWGN 和硬件相位噪声分别使用独立 child seed；固定 waveform seed 和 target phase 的原合同不变。

需要经验标定整图虚警率时，可在目标命令前加：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py demo `
  --engine td-ofdm `
  --calibrate-cfar `
  --pfa-map-target 0.01 `
  --cfar-calibration-trials 100
```

程序会使用显式无目标场景，在同一个距离 ROI 内标定统一阈值乘子，并生成 `cfar_calibration.json`。经验概率同时给出 Wilson 置信区间；`P_FA,cut` 与 `P_FA,map` 不会混写。

位置随机、单波束 Monte Carlo 使用 `mc-position`。每个 trial 只调用一次
`run_one_beam_drop()`，不会运行 `run_eight_beam_scan()`：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py mc-position `
  --engine td-ofdm `
  --trials 1000 `
  --mc-seed 20260818 `
  --waveform-seed 20260819 `
  --range-min 50 `
  --range-max 250 `
  --fixed-velocity 15 `
  --fixed-rcs-dbsm -12.81 `
  --output-dir uav_simple_v1_fd_20260817/outputs/mc_position
```

该命令生成 `position_mc_trials.csv`、`position_mc_summary.json`、
`pd_by_beam.csv`、`pd_vs_range.csv` 和 `pd_vs_beam_offset.csv`。总体 `Pd`
只统计同时通过距离与速度门限的正确检测；“有任意 CFAR 峰”另行记录，避免把虚警计入
`Pd`。`normalized_beam_offset` 定义为方位、俯仰归一化偏移的较大值，0 表示波束中心，
1 表示到达任一半功率边界。整个实验固定一张 QPSK 感知栅格和目标初相，每个 trial 分别保存 `position_seed`、`noise_seed` 与 `impairment_seed`；改变 TD chunk 大小不会改变接收栅格或检测结果。程序还会单独运行显式 H0 trial（可用 `--noise-only-trials` 指定数量），在摘要中报告经验 `P_FA,map`、每 CUT 虚警率及 Wilson 置信区间。

## 默认物理量与边界

默认值为：总发射功率 `37 dBm`、载频 `4 GHz`、噪声系数 `5 dB`、温度 `290 K`、目标 RCS `-12.81 dBsm`。总发射功率覆盖 3276 个有效子载波，程序只在雷达方程输出端除以一次 `N_sc`。当前资料没有唯一规定峰值发射增益、单接收阵元增益和实现损耗，因此三者分别以 `0 dBi`、`0 dBi`、`0 dB` 明示为可替换假设；没有隐藏校准常数。

接收 UPA 采用 2 行×4 列。俯仰算法在当前竖直发射波束的半功率覆盖内进行二维 Bartlett 匹配扫描，因此能利用波束先验选择 `d_v=0.8λ` 的正确空间模糊分支。它适合当前“每个距离–多普勒单元至多一个主目标、只有一个空间快照”的模型；若同一 RD 单元内存在多个目标，需要多快照协方差、平滑 MUSIC/ESPRIT 或稀疏重构。

当前时域基线限定为 CP 内单径，不实现超 CP ISI、完整 64 ms 连续空白时间线、杂波、多径、扩展目标、定时捕获环路、CFO/SFO 估计与补偿、PLL 环路滤波、PA/ACLR/ACS 或跨波束相干融合。SFO 模型是完成 CPI 起点定时同步后的残余误差，不跨越到相邻数据符号；研究失锁或跨符号采样时必须改用连续串行波形。TD 引擎使用 256 个实际感知符号及其绝对慢时间戳，并按 `--td-symbol-chunk` 分块；超过有效 CP 安全距离会立即报错。零填充只细化显示栅格，不提高物理距离或角度分辨率。完整 SNR 定义和公式见 `SNR定义与选择说明.md`。

实际执行结果、环境和问题清单见 `执行情况汇报.md`。
