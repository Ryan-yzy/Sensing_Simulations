# 单基站单扇区追踪阶段感知基线仿真修改建议

> 审查基线：`Ryan-yzy/Sensing_Simulations`，`main@e79b7dc8c924f061097f5c7bf13edcac71aac529`  
> 文档版本：v2，2026-08-17  
> 修订重点：保留多端口空域信号处理；采用追踪阶段波束先验；评价目标检测和虚警性能，不评价参数估计精度。

---

## 1. 基线定位

修改后的代码建议明确定位为：

> **单基站、单扇区、单目标追踪阶段的 OFDM 感知检测基线。基站已经获得目标的大致方向，目标位于当前发射波束覆盖范围内；接收机保留多端口阵列响应和固定追踪波束形成，随后执行距离–多普勒处理和二维 CA-CFAR。**

这一阶段只评价检测器是否能够稳定发现目标，以及目标为空或目标存在时产生虚假检测的概率。

### 1.1 当前基线回答的问题

1. 目标位于当前追踪波束内时，空域相干合并能否提高距离–多普勒域检测性能；
2. 目标处于波束中心或波束边缘时，检测概率如何变化；
3. 输入 SNR、等效附加噪声和 CA-CFAR 参数如何影响 `Pd`、`Pmiss`、`PF1` 和目标存在图中的虚假峰；
4. 处理带宽、相干处理时间、窗函数和接收阵列增益如何影响检测性能。

### 1.2 当前基线不回答的问题

- 多基站、多扇区和多目标关联；
- 波束搜索、初始捕获和波束管理；
- 真实邻频发射波形、ACLR、ACS、ACIR、阻塞和射频非线性；
- 方位角、俯仰角、距离、速度和三维位置的估计精度 KPI；
- 跟踪滤波器的航迹预测误差和航迹连续性；
- 多径、杂波、微多普勒和完整双基地几何。

距离和速度仍然作为生成真值、构造回波和匹配检测峰所需的内部变量，但不把估计误差作为本轮性能通过条件。

---

## 2. 追踪阶段场景假设

### 2.1 最小场景

| 项目 | 基线设置 | 说明 |
|---|---:|---|
| 基站 | 1 个 | 不生成 7 站网络 |
| 扇区 | 1 个 | 保留一个扇区面板和阵列 |
| 目标 | 1 个点目标 | 每个目标存在试验只有一个目标 |
| 阶段 | 追踪阶段 | 已知目标大致空间方向 |
| 发射波束 | 固定追踪波束 | 波束中心由预测方向给出 |
| 目标角度 | 位于发射波束覆盖内 | 不要求恰好位于波束中心 |
| 接收处理 | 固定追踪方向相干波束形成 | 保留多接收端口和阵列响应 |
| 空域搜索 | 默认关闭 | 不在整幅空间谱上搜索目标 |
| 距离–多普勒 | 保留 | 信道估计、距离 IFFT、慢时间 FFT |
| 检测 | 二维 CA-CFAR | 最简单的单视数 CA-CFAR |
| 干扰 | AWGN 或等效附加高斯噪声 | 不表示真实邻频干扰链路 |
| 主要指标 | 检测和虚警 | 不评价参数估计精度 |

### 2.2 波束中心与目标方向

追踪器给出的预测方向记为：

\[
(\phi_b,\theta_b),
\]

其中 \(\phi_b\) 为相对当前扇区的方位角，\(\theta_b\) 为俯仰角。发射和接收追踪波束均指向该方向。

目标实际方向记为：

\[
(\phi_t,\theta_t)
=(\phi_b+\Delta\phi,\theta_b+\Delta\theta).
\]

本阶段不假设 \(\Delta\phi=\Delta\theta=0\)，只要求目标方向属于当前发射波束覆盖集合：

\[
(\phi_t,\theta_t)\in\Omega_b.
\]

为了避免用矩形角度范围错误代替真实二维波束范围，推荐用相对发射增益定义覆盖集合：

\[
\Omega_b
=\left\{(\phi,\theta):
G_{\mathrm{tx,rel}}(\phi,\theta\mid\phi_b,\theta_b)
\geq G_{\min}\right\}.
\]

第一版可以取 \(G_{\min}=-3\) dB，即目标位于当前发射波束的 3 dB 覆盖范围内。

### 2.3 三种建议的波束内目标设置

为区分理想中心点和波束边缘损失，建议同时支持：

| 模式 | 目标方向 | 用途 |
|---|---|---|
| `beam_center` | \(\Delta\phi=\Delta\theta=0\) | 验证相干合并和最高检测性能 |
| `fixed_offset` | 用户指定固定角度偏差 | 检查特定波束失配 |
| `uniform_in_beam` | 在满足相对增益门限的区域内随机采样 | 评价整个追踪波束覆盖内的平均检测性能 |

正式 Monte Carlo 推荐使用 `uniform_in_beam`，同时单独报告 `beam_center` 和接近 \(-3\) dB 边缘目标的结果。

### 2.4 目标状态

建议使用最小目标类型：

```python
@dataclass(frozen=True)
class TrackedPointTarget:
    range_m: float
    radial_velocity_mps: float
    azimuth_deg: float
    elevation_deg: float
    complex_amplitude: complex = 1.0 + 0.0j
```

角度用于生成各接收端口的空间相位和波束失配，不作为最终估计精度指标。

---

## 3. 发射和接收空域模型

### 3.1 保留多端口空间响应

设接收阵列共有 \(N_{\mathrm{rx}}\) 个端口，目标方向的阵列响应为：

\[
\mathbf a_{\mathrm{rx}}(\phi_t,\theta_t)
\in\mathbb C^{N_{\mathrm{rx}}}.
\]

目标回波在各端口上的空间响应应继续显式生成：

\[
\mathbf Y[m,k]
=X[m,k]h
e^{-j2\pi f_k\tau}
e^{j2\pi f_D t_m}
\mathbf a_{\mathrm{rx}}(\phi_t,\theta_t)
+\mathbf N[m,k].
\]

因此不再采用上一版建议中的“单等效接收端口直接生成”，而是保留当前代码的三维接收网格：

```python
received_grid.shape == (
    sensing_symbols,
    occupied_subcarriers,
    rx_ports,
)
```

### 3.2 发射追踪波束

发射权向量指向预测方向：

\[
\mathbf w_{\mathrm{tx}}
=\frac{\mathbf a_{\mathrm{tx}}(\phi_b,\theta_b)}
{\sqrt{N_{\mathrm{tx}}}}.
\]

目标相对发射波束中心的总归一化功率增益建议直接按总发射增益之差定义：

\[
\eta_{\mathrm{tx}}
=10^{\left[
G_{\mathrm{tx}}(\phi_t,\theta_t\mid\phi_b,\theta_b)
-G_{\mathrm{tx}}(\phi_b,\theta_b\mid\phi_b,\theta_b)
\right]/10}.
\]

其中总增益应包含单元方向图、子阵列因子和端口阵列因子，并且每一项只计算一次。如果第一版只保留端口阵列响应，上式退化为：

\[
\eta_{\mathrm{tx,array}}
=\frac{
\left|
\mathbf w_{\mathrm{tx}}^H
\mathbf a_{\mathrm{tx}}(\phi_t,\theta_t)
\right|^2
}{N_{\mathrm{tx}}}.
\]

在波束中心处 \(\eta_{\mathrm{tx}}=1\)。目标位于波束边缘时，\(\eta_{\mathrm{tx}}\) 进入回波幅度，不能仍然按“理想精确指向目标”处理。

当前 `antenna_gain_components()` 只有 `boresight` 和 `ideal_target` 两种模式。建议新增固定追踪波束模式：

```python
antenna_gain_components(
    target_azimuth_deg=target.azimuth_deg,
    target_elevation_deg=target.elevation_deg,
    steering_azimuth_deg=tracking.beam_azimuth_deg,
    steering_elevation_deg=tracking.beam_elevation_deg,
)
```

### 3.3 接收追踪波束形成

接收权向量同样指向追踪预测方向：

\[
\mathbf w_{\mathrm{rx}}
=\frac{\mathbf a_{\mathrm{rx}}(\phi_b,\theta_b)}
{\sqrt{N_{\mathrm{rx}}}},
\qquad
\|\mathbf w_{\mathrm{rx}}\|_2=1.
\]

对每个 RE 的多端口信道估计进行相干合并：

\[
\widehat H_b[m,k]
=\mathbf w_{\mathrm{rx}}^H
\widehat{\mathbf H}[m,k].
\]

端口阵列相对接收追踪波束中心的归一化增益为：

\[
\eta_{\mathrm{rx}}
=\frac{
\left|
\mathbf w_{\mathrm{rx}}^H
\mathbf a_{\mathrm{rx}}(\phi_t,\theta_t)
\right|^2
}{N_{\mathrm{rx}}}.
\]

如果还保留接收单元方向图和端口内子阵列响应，应将它们相对波束中心的标量增益乘入 \(\eta_{\mathrm{rx}}\)，不能既放入输入 SNR，又在波束形成后重复加入。单位范数权重保证独立同方差端口噪声经过波束形成后的方差不变，而波束中心目标获得 \(N_{\mathrm{rx}}\) 倍端口阵列功率增益。

默认 `rx_ports=16` 时，理想波束中心的接收相干增益应为：

\[
10\log_{10}(16)\approx12.04\text{ dB}.
\]

### 3.4 空域处理后的等效 SNR

建议把输入 SNR 明确定义为：

> `snr_db_per_port_at_beam_center`：目标位于发射波束中心时，接收波束形成之前单个接收端口、单个已占用 RE 上的目标信号功率与复噪声方差之比。

目标存在角度偏差时，波束形成输出端的等效 SNR 为：

\[
\mathrm{SNR}_{\mathrm{out,dB}}
=\mathrm{SNR}_{\mathrm{port,center,dB}}
+10\log_{10}N_{\mathrm{rx}}
+10\log_{10}\eta_{\mathrm{tx}}
+10\log_{10}\eta_{\mathrm{rx}}
-D,
\]

其中 \(D\) 为等效附加噪声恶化量。

这一公式需要通过单元测试验证，防止把阵列增益同时折算进输入 SNR、发射增益和接收相干合并而重复计算。

### 3.5 空间模糊的处理

当前垂直端口间距为 `2.1λ`，如果直接从完整空间 FFT 峰值反推俯仰角，会产生严重空间模糊。

追踪阶段采用固定方向波束形成后：

- 当前主流程不再从空间峰值估计目标角度；
- 已知追踪方向只用于构造波束权重；
- 垂直空间模糊不再导致错误的高度 KPI；
- 由于当前只有一个目标且没有外部干扰源，暂不评价栅瓣方向的虚假目标响应。

可以保留 `estimate_spatial_angle()` 作为可选诊断，但其结果不得进入 `kpi_pass`。

---

## 4. 建议的接收处理链

### 4.1 主处理流程

建议将主流程固定为：

```text
多端口接收资源网格 Y[m,k,p]
        ↓
逐端口 LS 信道估计 H_hat[m,k,p] = Y[m,k,p] / X[m,k]
        ↓
使用追踪方向权重进行接收相干波束形成
H_b[m,k] = w_rxᴴ H_hat[m,k,:]
        ↓
沿子载波维加窗并 IFFT：距离像
        ↓
沿慢时间维加窗并 FFT：距离–多普勒图
        ↓
单通道功率图 P = |Z_b|²
        ↓
二维单视数 CA-CFAR
        ↓
连通域聚类和峰值提取
        ↓
目标匹配、Pd/PF1/PF2 类指标统计
```

由于波束形成是线性操作，也可以先对接收网格进行波束形成再除以已知符号。为了便于检查每端口信道和空间相位，建议第一版先逐端口完成 LS 估计，再做空域合并。

### 4.2 不再使用端口功率非相干求和

当前代码使用：

\[
P[r,d]=\sum_{p=1}^{N_{\mathrm{rx}}}|Z_p[r,d]|^2,
\]

并为此实现 Gamma-aware beta-prime CA-CFAR 阈值。

追踪阶段已有方向先验，更合理且更简单的方式是先相干波束形成，再计算：

\[
P[r,d]=|Z_b[r,d]|^2.
\]

这样既保留空域信号处理和阵列增益，也使噪声功率重新符合单视数指数分布假设，可以直接使用最基本的 CA-CFAR 公式。

### 4.3 可选空间谱诊断

如果希望保留当前空间 FFT 代码，可在已经检测到的距离–多普勒峰处额外计算空间谱：

```python
spatial_spectrum = spatial_fft(
    rd_cube[doppler_index, range_index, :]
)
```

该结果只用于检查：

- 多端口空间相位是否正确；
- 峰值是否落在当前追踪波束覆盖附近；
- 固定波束形成相对空间谱最大值损失多少功率。

不报告角度误差、水平误差和垂直误差，也不将空间 FFT 结果用于搜索整幅场景。

---

## 5. 波形和回波模型

### 5.1 保留快速 post-FFT 模型

各接收端口的快速频域回波可以继续表示为：

\[
\mathbf Y[m,k]
=X[m,k]h
\sqrt{\eta_{\mathrm{tx}}}
e^{-j2\pi f_k\tau}
e^{j2\pi f_D t_m}
\mathbf a_{\mathrm{rx}}(\phi_t,\theta_t)
+\mathbf N[m,k].
\]

该模型适用于：

- 目标时延小于 CP；
- 单目标、单径；
- 符号内多普勒和 ICI 可以忽略；
- 阵列窄带假设成立。

README 应将其称为快速频域近似，而不是完整时域 OFDM 的无条件严格等价模型。

### 5.2 CP 运行时检查

必须根据每次实际输入距离计算：

\[
\tau=\frac{2R}{c},
\]

并执行：

```python
if delay_s >= waveform.cp_duration_s:
    raise ValueError(
        "target delay exceeds the CP; the fast post-FFT model is invalid"
    )
```

不能只在加载配置时检查一个默认最大距离。

### 5.3 慢时间和多普勒限制

显式保存：

```python
symbol_times_s = np.arange(sensing_symbols) * symbol_period_s
```

并在 metadata 中输出：

- 慢时间采样间隔；
- 相干处理时间；
- 多普勒 bin 间隔；
- 无模糊 Doppler/速度范围；
- 归一化多普勒 \(|f_D|/\Delta f\)。

若归一化多普勒超过 0.1，则输出：

```text
intra_symbol_doppler_not_modelled
```

本阶段仍可采用连续 256 个 OFDM 符号，不必立即实现 576 ms 多波束扫描时序，但应从简化 PHY 配置中移除尚未参与计算的 `beams_per_scan` 和 `scan_period_s`。

### 5.4 等效噪声恶化

不建立真实邻频链路，保留一个中性参数：

```yaml
noise:
  extra_noise_degradation_db: 0.0
```

定义总噪声方差为：

\[
\sigma_{\mathrm{total}}^2
=\sigma_n^2 10^{D/10}.
\]

结果中统一使用 `extra_noise_degradation_db` 或 `effective_snr_db`，不使用能够暗示已经生成通信邻频波形的 `aci_power` 等名称。

---

## 6. 基础二维 CA-CFAR

### 6.1 标准单视数公式

空域相干合并后的距离–多普勒单元功率为单视数统计量。训练单元数为：

\[
N_{\mathrm{tr}}
=\bigl[2(T_d+G_d)+1\bigr]
 \bigl[2(T_r+G_r)+1\bigr]
-\bigl(2G_d+1\bigr)
 \bigl(2G_r+1\bigr).
\]

CA-CFAR 阈值为：

\[
\widehat P_n
=\frac{1}{N_{\mathrm{tr}}}
\sum_{(i,j)\in\mathcal T}P[i,j],
\]

\[
\gamma
=\alpha\widehat P_n,
\qquad
\alpha=N_{\mathrm{tr}}
\left(P_{\mathrm{fa,cell}}^{-1/N_{\mathrm{tr}}}-1\right).
\]

现有积分图求和、边缘屏蔽和连通域聚类可以保留。主流程不再需要 `looks=16` 和 beta-prime 阈值。

### 6.2 单元 Pfa 与图级 PF1 分开

建议配置：

```yaml
cfar:
  pfa_cell: 1.0e-5
  training_range: 8
  training_doppler: 4
  guard_range: 2
  guard_doppler: 2

evaluation:
  pf1_target: 0.05
```

- `pfa_cell` 只用于 CA-CFAR 阈值计算；
- 图级 `PF1` 由完整目标为空 Monte Carlo 直接测量；
- 不使用独立单元假设把 5% 图级 PF1 强制换算成每单元 Pfa；
- 加窗和重叠训练窗造成的相关性由经验 PF1 自然体现。

### 6.3 窗函数和 guard

建议默认使用 Hann 窗，并保留 rectangular 配置作为解析校验基准。第一版可以从：

```yaml
range_window: hann
doppler_window: hann
guard_range: 2
guard_doppler: 2
```

开始，再用无噪声离栅格目标检查主瓣是否进入训练单元。若训练单元受到主瓣污染，应优先扩大 guard，而不是立即更换复杂 CFAR 算法。

---

## 7. 检测匹配与性能指标

### 7.1 检测匹配只用于区分真目标和虚假峰

虽然不评价距离和速度估计精度，但统计 Pd 时仍需判断某个检测峰是否对应真目标。建议使用分辨率相关的可配置真值门：

```yaml
matching:
  range_gate_bins: 2
  doppler_gate_bins: 2
```

若至少一个聚类峰进入真值门，则该试验记为目标被检出。真值门只用于关联，不作为距离或速度精度 KPI。

当前固定 ±3 bin 应改成配置项，并在 metadata 中记录其对应的米和米每秒范围。

### 7.2 主要检测指标

| 指标 | 建议定义 | 用途 |
|---|---|---|
| `Pd` | 目标存在时，至少一个峰进入真值门的试验比例 | 目标检测能力 |
| `Pmiss` | `1-Pd` | 漏检概率 |
| `PF1_map` | 目标为空时，至少出现一个 CFAR 聚类峰的试验比例 | 严格目标为空虚警 |
| `PF2_map` | 目标存在时，至少出现一个真值门外峰的试验比例 | 目标存在条件下的虚假检测 |
| `false_clusters_per_empty_map` | 目标为空图中的平均聚类数 | PF1 强度诊断 |
| `false_clusters_per_target_map` | 目标存在图中真值门外的平均聚类数 | 旁瓣或噪声虚假峰诊断 |
| `detected_cluster_fraction_false` | 所有目标存在图中，虚假聚类数占全部聚类数的比例 | 与现有 PF2 统计衔接 |

建议同时保留 `PF2_map` 和 `detected_cluster_fraction_false`，但在文档中明确两者分母不同，不要都笼统称为 `PF2`。

### 7.3 不作为 KPI 的输出

以下量可以作为调试信息输出，但不进入通过判定：

- 检测峰对应的距离和径向速度；
- 距离 bin 和 Doppler bin 索引；
- 可选空间 FFT 峰值方向；
- 固定接收波束相对空间谱最大值的功率损失；
- 目标发射和接收相对波束增益；
- 目标在波束内的角度偏差。

本轮应从 `kpi_pass` 中删除：

- `horizontal_p95_at_most_5_m`；
- `vertical_p95_at_most_8_m`；
- `velocity_p95_at_most_4_mps`；
- 方位角和俯仰角误差检查。

### 7.4 建议的结果曲线

至少输出：

1. `Pd`–SNR 曲线；
2. `Pmiss`–SNR 曲线；
3. `PF1_map`–`pfa_cell` 曲线；
4. `PF2_map`–SNR 曲线；
5. 波束中心、波束内均匀分布和波束边缘三种目标的 Pd 对比；
6. 不同等效噪声恶化量下的 Pd；
7. 目标相对波束增益 CDF；
8. 固定接收波束形成前后检测性能对比。

---

## 8. Monte Carlo 设计

### 8.1 目标存在试验

每次目标存在试验执行：

1. 生成或固定目标距离和径向速度；
2. 按配置生成波束中心；
3. 在 \(\Omega_b\) 中生成目标实际角度；
4. 计算发射相对波束增益 \(\eta_{\mathrm{tx}}\)；
5. 生成多端口目标回波和独立复高斯噪声；
6. 使用固定追踪方向完成接收相干波束形成；
7. 构造距离–多普勒图并执行 CA-CFAR；
8. 用真值门区分匹配峰和虚假峰；
9. 统计 Pd、Pmiss、PF2 类指标和虚假聚类数量。

### 8.2 目标为空试验

目标为空试验必须使用与目标存在试验相同的：

- 接收端口数量；
- 追踪波束权重；
- OFDM 网格；
- 窗函数；
- 距离–多普勒处理；
- CA-CFAR 参数；
- 可用单元范围。

唯一差别是目标复回波为零。这样测得的 `PF1_map` 才对应完整检测链，而不是人工生成独立功率单元的结果。

### 8.3 试验数和置信区间

建议区分：

```yaml
monte_carlo:
  seed: 2611910
  smoke_trials: 20
  evaluation_trials: 1000
```

- 20 次只用于检查程序能否运行；
- 正式检测概率和虚警概率至少使用数百次，推荐 1000 次起步；
- `Pd` 输出 95% 置信下界；
- `PF1_map` 和 `PF2_map` 输出 95% 置信上界；
- 试验不足时输出 `insufficient_trials`，不得给出 KPI 通过结论。

### 8.4 建议分层报告波束内性能

仅报告波束内平均 Pd 可能掩盖波束边缘的显著下降。建议至少分成：

| 分组 | 条件 |
|---|---|
| 波束中心 | 相对 Tx 增益接近 0 dB |
| 波束中部 | 相对 Tx 增益在 −1.5 至 0 dB |
| 波束边缘 | 相对 Tx 增益在 −3 至 −1.5 dB |

输出各组 Pd，可以直接判断“目标仍位于当前波束内”是否足以维持检测性能。

---

## 9. 配置文件建议

### 9.1 参考配置与追踪阶段配置分开

建议保留原始 R4 参数配置，并新增：

```text
configs/
├── r4_2611910_reference.yaml
└── single_sector_tracking_detection.yaml
```

前者只用于保存来源参数和参考曲线校准；后者只包含当前追踪检测基线真正使用的参数。

### 9.2 建议的配置骨架

```yaml
scenario:
  carrier_hz: 6400000000.0
  base_stations: 1
  sectors: 1
  targets: 1
  phase: tracking

array:
  rows: 2
  cols: 8
  spacing_horizontal_lambda: 0.5
  spacing_vertical_lambda: 2.1
  rx_ports: 16

tracking_beam:
  azimuth_deg: 0.0
  elevation_deg: 5.0
  target_direction_mode: uniform_in_beam
  minimum_tx_relative_gain_db: -3.0
  receive_combining: fixed_tracking_beam
  spatial_fft_diagnostic: true

target:
  range_m: 150.0
  radial_velocity_mps: 20.0

waveform:
  scs_hz: 30000.0
  n_rbs: 273
  fft_size: 4096
  cp_samples: 384
  sensing_symbols: 256
  range_window: hann
  doppler_window: hann

noise:
  snr_db_per_port_at_beam_center: 0.0
  extra_noise_degradation_db: 0.0

cfar:
  pfa_cell: 1.0e-5
  training_range: 8
  training_doppler: 4
  guard_range: 2
  guard_doppler: 2

matching:
  range_gate_bins: 2
  doppler_gate_bins: 2

evaluation:
  pd_target: 0.95
  pf1_map_target: 0.05
  report_pf2_map: true

monte_carlo:
  seed: 2611910
  smoke_trials: 20
  evaluation_trials: 1000
```

### 9.3 配置校验

至少增加：

- 阵列行列数、端口数和间距为正；
- `rows * cols == rx_ports`；
- 波束中心角和目标角有限；
- 目标采样结果满足 `minimum_tx_relative_gain_db`；
- 波束权重为单位范数；
- `snr_db_per_port_at_beam_center` 不是 NaN；
- `extra_noise_degradation_db >= 0`；
- 实际目标时延小于 CP；
- 归一化 Doppler 超限时输出 warning；
- CA-CFAR 窗能够放入距离–多普勒图；
- Monte Carlo 试验数和匹配门限为非负整数。

---

## 10. 逐文件修改建议

### 10.1 `config.py`

1. 新增 `TrackingBeamConfig`、`NoiseConfig`、`MatchingConfig` 和 `EvaluationConfig`；
2. 保留阵列配置，不把 `rx_ports` 改成 1；
3. 将 `pfa` 重命名为 `pfa_cell`；
4. 区分 smoke 和正式 evaluation 试验数；
5. 增加波束覆盖、单位范数、CP 和参数有限性校验。

### 10.2 `propagation.py`

1. 将 `ideal_target` 扩展为任意固定追踪方向；
2. 返回目标相对发射波束增益；
3. 增加在相对增益门限内采样目标方向的函数；
4. 参考 SLS 校准和追踪 PHY 配置分开；
5. 当前主流程不必生成 7 站和多扇区几何。

### 10.3 `waveform.py`

1. 继续生成三维多端口接收网格；
2. 目标回波乘以发射相对波束幅度 `sqrt(tx_relative_gain)`；
3. 保留目标实际方向的接收阵列空间相位；
4. 增加实际 delay 与 CP 的运行时检查；
5. 输出慢时间时间戳、归一化 Doppler 和角度偏差；
6. 将 `aci_degradation_db` 重命名为 `extra_noise_degradation_db`。

### 10.4 `detection.py`

1. 新增 `beamform_channel_grid()`；
2. 使用单位范数追踪权重对多端口 LS 信道估计相干合并；
3. `construct_range_doppler()` 的主输入改为空域合并后的二维信道网格；
4. 主检测图使用 `abs(beamformed_rd) ** 2`；
5. 主流程使用标准单视数 `cfar_alpha()`；
6. 不再使用端口非相干功率求和和 beta-prime 阈值；
7. 保留 `estimate_spatial_angle()` 或空间 FFT 作为可选诊断，不评价角度误差。

### 10.5 `simulation.py`

1. 每次试验生成波束中心和波束内目标方向；
2. 记录 Tx/Rx 相对波束增益和波束形成后理论 SNR；
3. 将固定 ±3 bin 匹配门改成配置项；
4. 直接通过目标为空试验统计 `PF1_map`；
5. 增加 `PF2_map`、目标为空平均虚假聚类数和目标存在平均虚假聚类数；
6. 增加 Pd/PF1/PF2 的二项置信区间；
7. 移除距离、速度、水平、垂直和角度精度通过条件；
8. 按波束中心、中部和边缘分层汇总 Pd。

### 10.6 `cli.py`

建议命令调整为：

```text
calibrate-reference   # 保留现有 R4 参考曲线校准
snapshot              # 追踪波束内单目标快照
sweep                 # SNR × 噪声恶化 × 波束内位置扫描
```

`snapshot` 图中可以标注：

- 真目标距离–Doppler bin；
- CA-CFAR 检测峰；
- 当前目标 Tx/Rx 相对波束增益；
- 固定接收波束形成增益；
- 可选空间谱诊断。

`sweep` 至少输出检测和虚警曲线，不再以定位误差曲线作为主结果。

---

## 11. 必须新增的测试

### 11.1 空域响应和波束形成

1. 目标位于波束中心时，`tx_relative_gain == 1`；
2. 单位范数接收权重作用于独立端口噪声后，输出噪声方差保持不变；
3. 16 端口波束中心目标获得约 12.04 dB 接收相干增益；
4. 目标偏离波束中心时，仿真增益与阵列因子解析结果一致；
5. `uniform_in_beam` 生成的所有目标均满足 Tx 相对增益门限；
6. 空域合并前后距离和 Doppler 相位不发生变化。

### 11.2 波形边界

1. 时延等于或超过 CP 时必须报错；
2. 归一化 Doppler 超限时产生 warning；
3. 正径向速度仍对应负 Doppler，并在速度轴上恢复正确符号；
4. 相同随机种子产生完全相同的目标角、回波和噪声。

### 11.3 CA-CFAR 和虚警

1. 指数噪声功率图上的单元虚警率与 `pfa_cell` 一致；
2. 完整“多端口噪声 → 固定波束形成 → 窗函数 → RD FFT → CA-CFAR”链路直接测量经验 `PF1_map`；
3. 目标为空试验与目标存在试验使用相同波束权重和检测参数；
4. 相邻检测单元聚类为一个峰；
5. 窗函数主瓣不明显污染训练单元。

### 11.4 检测趋势

1. Pd 随输入 SNR 增大总体不下降；
2. 等效噪声恶化增大时 Pd 总体不升高；
3. 波束中心 Pd 不低于波束边缘 Pd；
4. 启用固定相干波束形成后的 Pd 不低于单端口基线；
5. `(SNR=S, degradation=D)` 与 `(SNR=S-D, degradation=0)` 的统计结果一致；
6. 少量 smoke trials 不输出 KPI 通过结论。

---

## 12. 推荐实施顺序

### 阶段 A：建立追踪波束空域链路

1. 新增 `single_sector_tracking_detection.yaml`；
2. 增加任意追踪方向的发射和接收波束权重；
3. 在发射波束覆盖范围内生成目标方向；
4. 新增多端口 LS 信道的固定方向相干合并；
5. 验证波束中心 12.04 dB 接收相干增益和单位范数噪声保持关系。

### 阶段 B：修复距离–多普勒和 CA-CFAR 硬伤

1. 增加实际 CP 越界检查；
2. 显式记录慢时间时间戳和归一化 Doppler；
3. 空域合并后使用单视数 CA-CFAR；
4. 用 `pfa_cell` 设置阈值，用目标为空 Monte Carlo 测量 `PF1_map`；
5. 根据窗函数主瓣调整 guard。

### 阶段 C：建立检测中心的 Monte Carlo

1. 配置化真值匹配门；
2. 统计 Pd、Pmiss、PF1_map、PF2_map 和虚假聚类数量；
3. 增加二项置信区间；
4. 按波束中心、中部和边缘分层报告 Pd；
5. 删除估计精度相关的通过条件；
6. 生成 SNR、噪声恶化和波束内位置三类检测曲线。

---

## 13. 完成判据

完成本轮调整后，代码应满足：

- 场景明确限定为单基站、单扇区、单目标追踪阶段；
- 目标实际方向位于当前发射波束覆盖内，但不强制处于波束中心；
- 多端口空间响应被显式生成；
- 接收机使用当前追踪方向完成单位范数相干波束形成；
- 接收相干增益、发射波束失配和接收波束失配不被重复计数；
- 主检测器在空域合并后的距离–多普勒功率图上执行基础二维 CA-CFAR；
- 不再使用 16 端口非相干功率和对应的 beta-prime CFAR 阈值；
- `PF1_map` 由完整目标为空 Monte Carlo 直接测量；
- 同时报告目标存在场景中的虚假峰概率和平均虚假聚类数；
- 距离、速度、角度和位置估计误差不进入 KPI 通过条件；
- 空间 FFT 可以保留为诊断，但不用于角度精度结论；
- 实际时延超出 CP 时停止使用快速 post-FFT 模型；
- 等效附加高斯噪声明确标注为压力模型，不代表真实邻频干扰链路；
- smoke test 和正式概率评估被清晰区分；
- 原始 R4 参考参数和校准能力与追踪阶段 PHY 检测配置分开保存。

在这一设定下，基线既保留了阵列空域处理的物理意义，又把评价目标收敛到检测和虚警性能，适合作为后续加入波束预测误差、多目标、杂波或结构化邻频干扰时的对照组。
