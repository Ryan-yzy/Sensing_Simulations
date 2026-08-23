# TR 38.901 Rel-19 最简 UAV 参数登记表

本表只描述 `uav_simple_v1_fd_20260817` 内的双版本 UAV 信道。标准校准参数与 4 GHz 工程波形参数分开登记；`legacy_free_space` 保持之前版本，`tr38901_uma_av_fixed_rcs` 是新增的单 TRP、单基地、单 SPST、LOS–LOS 大尺度子模型。

## 38.901 参数

| ID | 参数 | 冻结值/规则 | 来源 | 代码字段或实现 | 层级/状态 |
|---|---|---|---|---|---|
| P01 | 标准版本 | V19.4.0, Release 19 | 文档首页 | `StandardReference.standard_version` | M1 已实现 |
| P02 | 感知场景 | ISAC-UAV、UMa-AV | 7.9.1、7.9.6.1 | `StandardReference.scenario` | M1 已实现 |
| P03 | 感知模式 | TRP monostatic | 7.9.6.1 | `StandardReference.sensing_mode` | M0/M1 已实现 |
| P04 | 目标类型 | small-size UAV | 7.9.6.1 | `StandardReference.target_type` | M1 已实现 |
| P05 | 目标尺寸 | 0.3 × 0.4 × 0.2 m | 7.9.1、7.9.6.1 | `target_size_m` | 元数据已登记 |
| P06 | SPST 数量 | 1 | 7.9.2 | `num_spst=1`、`Path.spst_id=0` | 已实现 |
| P07 | 标准中心频率 | 6 GHz | 7.9.6.1 | `calibration_6ghz_minimal.fc_hz` | M1 已实现 |
| P08 | 校准带宽 | 100 MHz | 7.9.6.1 | `ChannelProfile.bandwidth_hz` | 已登记；不参与耦合损耗 |
| P09 | 扇区假设 | 单 360° sector | 7.9.6.1 | 本轮单 TRP 接口 | 已简化 |
| P10 | BS 天线 | 标量各向同性 0 dBi | 7.9.6.1 | `antenna_profile=isotropic` | 6 GHz profile 已实现 |
| P11 | BS 发射功率 | FR1 56 dBm | 7.9.6.1 | `tx_power_dbm` | 6 GHz profile/`minimal_rcs_config` 已实现 |
| P12 | BS 噪声系数 | 5 dB | 7.9.6.1 | `noise_figure_db` | 已实现 |
| P13 | BS 高度 | 25 m | 7.2 | `bs_height_m` | 已实现 |
| P14 | UAV 高度 | 200 m 基线 | 7.9.6.1 | profile + 全局坐标校验 | 已实现 E0；接口允许 100–300 m 高空 LOS |
| P15 | 目标水平分布 | 中心小区面积均匀 | 7.9.6.1 | 后续标准 ECDF | 未在本轮信道更新中实现 |
| P16 | 最小节点—目标距离 | 3D 至少 10 m | 7.9.6.1 | `validate_high_altitude_los_domain` | 已实现 |
| P17 | 固定 RCS 分量 | −12.81 dBsm | 7.9.2.1、7.9.6.1 | `SMALL_UAV_MODEL1_RCS_DBMS`、`channel_rcs_dbsm` | 已实现 |
| P18 | 角度 RCS 分量 | 线性 1（0 dB） | 7.9.2.1 | Path metadata | 已实现 |
| P19 | 参考信道 | TR 36.777 Annex A/B | 7.9.3 | `reference_channel` | 已实现 LOS PL/SF 子集 |
| P20 | 单基地 LSP 关系 | 前后段共享 LSP | 7.9.4.1 | 单个 `shadow_fading_db` 同时写入 TX/RX | 已实现并测试 |
| P21 | 目标路径 | 保留 LOS–LOS | 7.9.4.1 | 单一 `Path(kind=target)` | 已实现 |
| P22 | 目标耦合损耗 | 两段 PL/SF 与 RCS 耦合 | 7.9.6.1 | `build_minimal_uma_av_channel` | 已实现并通过 E0 |
| P23 | wrapping | 无干扰时关闭 | 7.9.6.1 | 单 TRP，不执行 wrapping | 已实现边界 |
| P24 | 校准指标 | target/background CL 分开 | 7.9.6.1 | 当前只输出 target CL；背景关闭 | target 已实现，background 延后 |

## 36.777 引用参数

| ID | 参数 | 当前规则 | 代码位置 | 状态 |
|---|---|---|---|---|
| A01 | LOS 条件 | UAV 高度 >100 m 且 ≤300 m 时固定 LOS | `uma_av.py` | 已实现；低空分段延后 |
| A02 | LOS 路径损耗 | `28 + 22log10(d3D[m]) + 20log10(fc[GHz])` dB | `uma_av_los_pathloss_db` | 已实现 |
| A03 | LOS SF 标准差 | `4.64 exp(-0.0066 h_u)` dB | `uma_av_los_shadow_fading_std_db` | 已实现 |
| A04 | 距离适用范围 | 当前限制 10–5000 m | `validate_high_altitude_los_domain` | 已实现输入检查 |
| A05 | UAV 高度范围 | 本轮高空强制 LOS 100–300 m，锚点 200 m | `validate_high_altitude_los_domain` | 已实现 |
| A06 | 快衰落参数 | Annex B.1.3 | profile 中 `fast_fading_enabled=False` | 延后 |

## 两套 profile

| 参数 | `calibration_6ghz_minimal` | `engineering_4ghz_ofdm_debug_rcs` | `engineering_4ghz_ofdm_standard_rcs` |
|---|---:|---:|---:|
| 载频 | 6 GHz | 4 GHz | 4 GHz |
| 带宽登记值 | 100 MHz | 100 MHz | 100 MHz |
| BS/UAV 高度 | 25/200 m | 25/200 m | 25/200 m |
| RCS | −12.81 dBsm | 0 dBsm（1 m²） | −12.81 dBsm |
| 天线口径 | 各向同性 | 理想波束 | 理想波束 |
| SF | 按 drop 可启用 | 关闭 | 默认关闭，可显式设置 |
| PL | UMa-AV LOS | 自由空间 M0 | UMa-AV LOS |
| 用途 | 标准大尺度锚点/ECDF 准备 | 功率和 OFDM 调试 | 工程端到端固定 UAV RCS |

`SimConfig.channel_model` 只选择传播/RCS 版本；SCS、FFT、CP、符号数、窗函数和 CFAR 始终继续由原 `SimConfig` 管理，信道模块不复制波形配置。

## 公式与相位口径

新增最简版本使用

```text
L_target = 2 PL + 10 log10(lambda² / 4pi) - RCS_dBsm + 2 SF
G_target = 10^(-L_target/10)
delay    = 2 R / c
Doppler  = 2 v_r / lambda
```

`Path.complex_gain` 是线性复幅度，`abs(complex_gain)²=G_target`。它不包含 `exp(-j 2π f_c tau)`；当前 FD/TD 波形路径只在基带延迟响应中施加一次时延相位，避免载波相位重复。

## 已延后范围

- 随机 RCS（3.74 dB）、角度相关 RCS、姿态和旋翼微多普勒；
- XPR、极化矩阵、双极化阵列以及完整簇/射线快衰落；
- LOS–NLOS、NLOS–LOS、NLOS–NLOS 目标相关路径；
- 三参考点背景、Type-2 EO、遮挡、空间一致性和移动散射体；
- 19 站点、3 扇区、最佳 4 个 STX/SRX 对和官方完整校准；
- 标准 ECDF、E5 大样本 Pd/Pfa 生产运行（现有框架可继续接入）。

## 当前验证锚点

- E0：6 GHz、BS 25 m、UAV 200 m、水平 200 m、SF 0 dB、RCS −12.81 dBsm：`d3D=265.7536 m`、`PL=96.9016 dB`、`L_target=169.5944 dB`。
- E1：距离翻倍功率下降 12.0412 dB；RCS 翻倍功率上升 3.0103 dB；速度反号只改变 Doppler 符号。
- 单基地：同一 realization 的 `shadow_tx_db == shadow_rx_db`。
- 随机流：噪声抽样次数不会改变位置或 SF 抽样。

对应自动化测试：`tests/test_isac38901_channel.py`。
