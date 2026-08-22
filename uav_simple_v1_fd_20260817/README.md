# UAV-Simple-v4 位置随机 Monte Carlo、物理链路预算与二维测角仿真

本目录是依据《UAV-Simple-v1：频域单目标仿真实现指南》（2026-08-17）建立的独立实现，不修改仓库中原有的跟踪阶段仿真。当前 v4 在 v3 的物理链路预算与二维测角能力之上，加入了仅目标位置随机变化的单波束 Monte Carlo 模式。

实现范围：

- 4 GHz、30 kHz SCS、3276 个连续感知子载波；
- 每波束 256 个慢时间样本，距离 IFFT 4096 点，多普勒 FFT 256 点；
- 2×4 接收 UPA，水平间距 0.5 波长、竖直间距 0.8 波长；
- 理想矩形或高斯发射波束；
- 默认 37 dBm 总发射功率、5 dB 噪声系数、目标 RCS 和单站雷达方程；
- 单目标或多个点目标、物理热噪声，以及保留给灵敏度扫描的可控 SNR 模式；
- 每波束独立去调制、距离–多普勒处理、二维 CA-CFAR 和波束约束二维 Bartlett 测角；
- 每个目标输出 `SNR_RE_ref`、`SNR_RE_beam`、`SNR_RD`、`SINR_RD` 和 `Gamma_CFAR`；
- H0V0～H1V3 八波束顺序扫描，不跨波束相干积累；
- 目标位置 Monte Carlo：每个 trial 等概率选择一个 Beam，仅在该 Beam 内随机距离、方位角和俯仰角，并只运行一次单波束处理链。

## 模块结构

```text
uav_sensing_sim/
  config.py       # RF/噪声物理量、UPA、数据类、坐标轴和波束几何
  model.py        # 雷达方程、热噪声、QPSK、UPA响应和多目标频域回波
  processing.py   # 距离/多普勒、CA-CFAR、逐峰二维 Bartlett 测角
  simulation.py   # 场景、五级SNR诊断、关联、八波束扫描和灵敏度扫描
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
python uav_simple_v1_fd_20260817/single_target_fd.py all `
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

可单独运行 `demo`、`scan` 或 `sweep`。例如：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py sweep `
  --snr-grid-db=-45,-42,-40,-38 --sweep-trials 4
```

位置随机、单波束 Monte Carlo 使用 `mc-position`。每个 trial 只调用一次
`run_one_beam_drop()`，不会运行 `run_eight_beam_scan()`：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py mc-position `
  --trials 1000 `
  --mc-seed 20260818 `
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
1 表示到达任一半功率边界。每行保存的 `trial_seed` 可直接用于重放该 trial 的随机序列。

## 默认物理量与边界

默认值为：总发射功率 `37 dBm`、载频 `4 GHz`、噪声系数 `5 dB`、温度 `290 K`、目标 RCS `-12.81 dBsm`。总发射功率覆盖 3276 个有效子载波，程序只在雷达方程输出端除以一次 `N_sc`。当前资料没有唯一规定峰值发射增益、单接收阵元增益和实现损耗，因此三者分别以 `0 dBi`、`0 dBi`、`0 dB` 明示为可替换假设；没有隐藏校准常数。

接收 UPA 采用 2 行×4 列。俯仰算法在当前竖直发射波束的半功率覆盖内进行二维 Bartlett 匹配扫描，因此能利用波束先验选择 `d_v=0.8λ` 的正确空间模糊分支。它适合当前“每个距离–多普勒单元至多一个主目标、只有一个空间快照”的模型；若同一 RD 单元内存在多个目标，需要多快照协方差、平滑 MUSIC/ESPRIT 或稀疏重构。

本版本仍没有时域 OFDM/CP、comb-4、杂波、多径、射频非理想或跨波束相干融合。零填充只细化显示栅格，不提高物理距离或角度分辨率。完整 SNR 定义和公式见 `SNR定义与选择说明.md`。

实际执行结果、环境和问题清单见 `执行情况汇报.md`。
