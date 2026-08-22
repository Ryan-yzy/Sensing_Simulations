# UAV Frequency-Domain Sensing Simulation

本仓库当前重点维护 `uav_simple_v1_fd_20260817/` 下的 **UAV-Simple-v3 频域感知仿真**。该仿真从一个尽量清晰、可验证的物理基线出发：使用频域 OFDM 感知信号、单站雷达方程和热噪声建立回波，在每个波束内独立完成距离–多普勒处理、非相干阵元功率合并、二维 CA-CFAR，并仅在检出的距离–多普勒 bin 上执行二维角度估计。

当前目标不是一次性加入复杂信道、杂波、邻频干扰、RF 非理想和高阶跟踪，而是先保证 **物理链路、数组维度、FFT 符号、SNR 定义、CFAR 和角度估计之间的关系清楚且可验证**。

---

## 1. 当前代码在哪里

主代码全部位于：

```text
uav_simple_v1_fd_20260817/
```

目录结构如下：

```text
uav_simple_v1_fd_20260817/
├─ README.md
├─ SNR定义与选择说明.md
├─ 执行情况汇报.md
├─ single_target_fd.py
├─ tests/
│  ├─ test_single_target_fd.py
│  ├─ test_multitarget_and_snr.py
│  └─ test_physical_link_and_elevation.py
└─ uav_sensing_sim/
   ├─ __init__.py
   ├─ cli.py
   ├─ config.py
   ├─ model.py
   ├─ processing.py
   ├─ simulation.py
   └─ plotting.py
```

其中真正需要理解的核心代码只有五个文件：

```text
config.py
model.py
processing.py
simulation.py
cli.py
```

`plotting.py` 主要负责结果输出，`__init__.py` 主要负责公共 API 导出，`single_target_fd.py` 则只是为了兼容旧命令保留的薄入口。

---

## 2. 代码入口在哪里

### 2.1 用户运行入口：`single_target_fd.py`

最直观的运行方式是：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py demo
```

或者：

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py all `
  --output-dir uav_simple_v1_fd_20260817/outputs
```

但是需要特别注意：

> `single_target_fd.py` 本身几乎没有仿真逻辑。

它只是：

```text
single_target_fd.py
        │
        └──> uav_sensing_sim.cli.main()
```

因此如果目的是**阅读代码和理解算法**，不建议从 `single_target_fd.py` 深挖。

### 2.2 真正的程序入口：`uav_sensing_sim/cli.py`

`cli.py` 提供五个命令：

```text
demo
multi
scan
sweep
all
```

对应关系为：

```text
demo
  └── run_single_target_demo()

multi
  └── run_multi_target_demo()

scan
  └── run_eight_beam_scan()

sweep
  └── run_snr_sweep()

all
  ├── run_single_target_demo()
  ├── run_eight_beam_scan()
  └── run_snr_sweep()
```

因此从程序执行角度，最重要的调用路径是：

```text
single_target_fd.py
        │
        ▼
cli.main()
        │
        ▼
run_single_target_demo()
        │
        ▼
run_one_beam_drop()
```

其中 **`run_one_beam_drop()` 是整套仿真最核心的单波束端到端入口**。

---

## 3. 一次完整仿真到底做了什么

以默认单目标 `demo` 为例，代码执行链可以概括为：

```text
default_config()
        │
        ▼
build_beams()
        │
        ▼
选择 H0V1 波束
        │
        ▼
make_target()
        │
        ▼
make_qpsk_reference()
        │
        ▼
run_one_beam_drop()
        │
        ├── simulate_fd_echo_multi()
        │       │
        │       ├── 雷达方程 / SNR 控制得到目标幅度
        │       ├── 距离 -> 跨子载波时延相位
        │       ├── 速度 -> 慢时间 Doppler 相位
        │       ├── 方位/俯仰 -> UPA 空间相位
        │       ├── 发射波束增益
        │       └── 叠加复高斯热噪声
        │
        ├── estimate_channel()
        │
        ├── range_doppler_cube()
        │       ├── range_process()
        │       └── doppler_process()
        │
        ├── make_rd_power()
        │       └── mean(|RD|^2, receive element)
        │
        ├── ca_cfar_2d()
        │
        ├── extract_local_peaks()
        │
        ├── detections_from_peaks()
        │       └── estimate_angles_bartlett()
        │
        └── _build_snr_diagnostics()
```

这个调用链基本就是整个工程的骨架。

---

## 4. 信号处理链

### 4.1 频域接收数据

已知 QPSK 感知参考信号记为：

```text
X[k,m]
```

其中：

- `k`：子载波；
- `m`：慢时间采样。

接收数据保留接收阵元维度：

```text
Y[p,k,m]
```

代码中的维度固定为：

```text
X    : (subcarrier, slow_time)
Y/H  : (rx_element, subcarrier, slow_time)
RD   : (rx_element, range_bin, doppler_bin)
P_RD : (range_bin, doppler_bin)
```

默认接收阵列为 `2 × 4 UPA`，因此：

```text
n_rx = 8
```

### 4.2 去调制 / 信道估计

由于 QPSK 参考信号模长为 1，代码直接执行：

```text
H[p,k,m] = Y[p,k,m] X*[k,m]
```

对应函数：

```python
estimate_channel()
```

这里可以理解为最简单的频域 LS 信道估计。

### 4.3 距离处理

对每个阵元、每个慢时间样本，沿子载波维执行：

```text
window
  -> frequency-grid zero padding
  -> IFFT
```

对应：

```python
range_process()
```

目标距离通过频域回波中的两程时延相位：

```text
exp(-j 2π f_k τ)
```

体现，其中：

```text
τ = 2R/c
```

### 4.4 Doppler 处理

在距离处理之后沿慢时间维执行：

```text
window
  -> Doppler FFT
  -> fftshift
```

对应：

```python
doppler_process()
```

完整复数 RD cube 为：

```text
RD[p,r,d]
```

这里仍保留每个接收阵元的复数相位，因此后续仍然可以测角。

### 4.5 非相干阵元功率合并

CFAR 之前不做接收波束相干合并，而是计算：

```text
P_RD[r,d] = mean_p |RD[p,r,d]|²
```

对应：

```python
make_rd_power()
```

这一步非常关键：

- CFAR 只处理一个二维 `range × Doppler` 功率图；
- 不需要对每个阵元分别运行 CFAR；
- 但原始复数 `RD[p,r,d]` 并没有被删除；
- 因而检出后仍可从对应 RD bin 提取阵列空间快照。

### 4.6 CA-CFAR

对 `P_RD` 运行二维 Cell-Averaging CFAR：

```python
ca_cfar_2d()
```

理论阈值系数为：

```text
alpha = N_T (P_FA^(-1/N_T) - 1)
```

其中 `N_T` 是训练单元数量。

之后：

```python
extract_local_peaks()
```

只保留超过 CFAR 阈值的 `3 × 3` 局部峰值，避免一个目标主瓣产生大量重复检测。

### 4.7 检出后二维测角

CFAR 输出一个检测 bin：

```text
(r_hat, d_hat)
```

然后回到保存的复数 RD cube：

```text
z[p] = RD[p, r_hat, d_hat]
```

对应：

```python
extract_spatial_snapshot()
```

之后使用二维 Bartlett 匹配扫描：

```python
estimate_angles_bartlett()
```

最终每个 Detection 包含：

```text
range
radial velocity
azimuth
 elevation
power
beam_id
```

因此当前接收链的准确顺序是：

```text
频域接收信号
    ↓
逐阵元信道估计
    ↓
逐阵元距离 IFFT
    ↓
逐阵元 Doppler FFT
    ↓
保留复数 RD cube
    ↓
阵元维非相干功率平均
    ↓
单张二维 RD 功率图
    ↓
2D CA-CFAR
    ↓
局部峰值提取
    ↓
在检出的 RD bin 提取阵列空间快照
    ↓
2D Bartlett 方位角 + 俯仰角估计
```

---

## 5. 各个核心文件负责什么

### 5.1 `config.py`：所有物理假设的源头

这是建议首先阅读的文件。

主要定义：

```text
SimConfig
Beam
Target
Detection
```

以及：

```text
default_config()
validate_config()
derived_axes()
build_beams()
slow_times_for_beam()
ideal_beam_voltage_gain()
make_target()
propagate_target()
```

当前默认关键参数包括：

- `fc = 4 GHz`；
- `SCS = 30 kHz`；
- `273 PRB = 3276` 个连续子载波；
- 距离 IFFT：`4096` 点；
- 每波束：`128 slots`；
- 每 slot 两个感知慢时间采样，共 `256` 点；
- Doppler FFT：`256` 点；
- 接收阵列：`2 × 4 UPA`；
- 水平间距：`0.5 λ`；
- 垂直间距：`0.8 λ`；
- 水平波束中心：`-15° / +15°`；
- 垂直波束中心：`12° / 34° / 56° / 78°`；
- 共 `2 × 4 = 8` 个波束。

`config.py` 还定义了整个工程的符号约定：

```text
+x : 基站 boresight
+y : 正方位角方向
+z : 向上
正 radial velocity : 目标靠近基站
正 velocity -> 正 Doppler
```

理解这些约定之后再读 FFT 和测角代码，会容易很多。

---

### 5.2 `model.py`：回答“接收到了什么”

`model.py` 是物理信号模型。

最重要的几个函数是：

```python
make_qpsk_reference()
reference_received_power_w()
thermal_noise_power_per_re_w()
rx_upa_steering()
simulate_target_component()
simulate_fd_echo_multi()
```

单个目标回波可以概括为：

```text
Y_i[p,k,m]
 = alpha_i
 × g_beam,i
 × a_p(theta_i, phi_i)
 × X[k,m]
 × exp(-j 2π f_k tau_i)
 × exp(+j 2π f_D,i t_m)
```

多个目标在**复电压域**相加：

```text
Y = sum_i Y_i + W
```

而不是把各目标功率直接相加。

默认 `amplitude_mode = radar_equation`，因此目标幅度来自单站雷达方程；另有：

```text
amplitude_mode = snr_controlled
```

用于 SNR sweep 和单元测试。

这个文件最值得检查的三个物理问题是：

1. 发射总功率如何换算到单个 occupied RE；
2. `k T F Δf` 如何形成每阵元每 RE 热噪声；
3. 距离、Doppler、二维角度如何分别进入频率、时间和空间相位。

---

### 5.3 `processing.py`：回答“接收信号怎么处理”

这是整个接收机算法的核心。

建议重点按以下顺序阅读：

```text
estimate_channel()
    ↓
range_process()
    ↓
doppler_process()
    ↓
range_doppler_cube()
    ↓
make_rd_power()
    ↓
ca_cfar_2d()
    ↓
extract_local_peaks()
    ↓
extract_spatial_snapshot()
    ↓
estimate_angles_bartlett()
    ↓
detections_from_peaks()
```

这个文件中最重要的设计决定是：

> **在 CFAR 前只对阵元功率做非相干平均，不对复数阵列数据做相干合并。**

因此检测和测角是自然衔接的：

```text
检测使用 P_RD
测角使用 RD
```

而不是为了测角重新生成数据。

---

### 5.4 `simulation.py`：整个仿真的中枢

如果只选择一个文件理解“这个仿真究竟怎么跑”，应该读 `simulation.py`。

其中最核心的是：

```python
run_one_beam_drop()
```

它把模型和处理算法串起来：

```text
生成回波
 -> 信道估计
 -> RD cube
 -> 非相干功率图
 -> CFAR
 -> 峰值
 -> 测角
 -> SNR/SINR/CFAR 诊断
```

在它之上是几个不同场景封装：

```python
run_single_target_demo()
run_multi_target_demo()
run_eight_beam_scan()
run_snr_sweep()
```

其中：

#### `run_single_target_demo()`

固定选择 `H0V1`，运行默认单目标，是最简单的调试入口。

#### `run_multi_target_demo()`

在同一个波束中放置两个可分辨目标，对所有 CFAR 峰分别测角，然后使用：

```python
associate_detections_to_targets()
```

通过距离/速度 gate + Hungarian assignment 完成一对一关联。

#### `run_eight_beam_scan()`

按照：

```text
H0V0
H0V1
H0V2
H0V3
H1V0
H1V1
H1V2
H1V3
```

依次运行八个波束。

每个波束都独立执行完整的：

```text
回波生成 -> RD -> CFAR -> 测角
```

当前**不进行跨波束相干积累**。

#### `run_snr_sweep()`

把配置切换到：

```text
amplitude_mode = snr_controlled
```

重复运行目标存在和 noise-only 场景，用于检查：

```text
Pd
correct-bin rate
noise false-map rate
empirical Pfa per CUT
```

当前 sweep 更接近功能/趋势验证，而不是最终大样本统计仿真。

---

### 5.5 `cli.py`：场景选择与文件输出入口

`cli.py` 不负责核心算法，只决定“运行哪一种 simulation”。

因此理解完 `simulation.py` 后再看它即可。

最关键的是：

```python
main()
```

以及：

```python
execute_all()
execute_multi()
```

它们负责将结果交给 `plotting.py` 保存为 PNG / CSV / JSON。

---

### 5.6 `plotting.py`：结果可视化和序列化

主要输出：

```text
Range-Doppler power map
CFAR mask
2D Bartlett angle spectrum
JSON summary
CSV scan/sweep result
```

它不会改变主要检测结果，因此在理解算法时可以最后阅读。

---

## 6. 推荐阅读顺序

如果目的是**真正理解并继续修改这套代码**，推荐按照下面顺序，而不是按照程序 import 顺序阅读。

### 第一遍：先理解系统模型

```text
1. config.py
2. model.py
3. processing.py
4. simulation.py
5. cli.py
6. plotting.py
```

原因是：

```text
config.py      告诉你“系统是什么”
model.py       告诉你“接收到了什么”
processing.py  告诉你“怎么处理”
simulation.py  告诉你“怎么把整个链路串起来”
cli.py         告诉你“用户怎么调用”
plotting.py    告诉你“结果怎么展示”
```

### 第二遍：沿一个单目标运行链跟代码

重点只跟下面这一条：

```text
cli.main()
  ↓
run_single_target_demo()
  ↓
run_one_beam_drop()
  ↓
simulate_fd_echo_multi()
  ↓
estimate_channel()
  ↓
range_doppler_cube()
  ↓
make_rd_power()
  ↓
ca_cfar_2d()
  ↓
extract_local_peaks()
  ↓
detections_from_peaks()
  ↓
estimate_angles_bartlett()
```

如果这条链完全理解，整个单目标仿真基本就理解了。

### 第三遍：再读扩展功能

按照：

```text
run_multi_target_demo()
  ↓
associate_detections_to_targets()

run_eight_beam_scan()

run_snr_sweep()
```

理解多目标、跨波束扫描和统计评估。

### 第四遍：最后读测试

推荐：

```text
test_single_target_fd.py
    ↓
test_physical_link_and_elevation.py
    ↓
test_multitarget_and_snr.py
```

测试文件实际上是很好的“设计约束说明”：它们能帮助确认作者希望哪些物理量、符号、维度和结果长期保持不变。

---

## 7. 推荐的调试入口

### 7.1 调信号处理：只跑单目标

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py demo `
  --output-dir uav_simple_v1_fd_20260817/outputs
```

优先观察：

```text
demo_range_doppler.png
demo_cfar.png
demo_angle_spectrum.png
demo_summary.json
```

### 7.2 调多目标

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py multi `
  --output-dir uav_simple_v1_fd_20260817/outputs
```

### 7.3 调波束扫描

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py scan `
  --output-dir uav_simple_v1_fd_20260817/outputs
```

### 7.4 调检测概率和虚警

```powershell
python uav_simple_v1_fd_20260817/single_target_fd.py sweep `
  --snr-grid-db=-45,-42,-40,-38 `
  --sweep-trials 4
```

正式研究 Pd/Pfa 时应显著增加 Monte Carlo 次数；默认值主要用于 smoke test。

---

## 8. SNR / SINR 在代码中的位置

当前代码同时区分了多个处理阶段的 SNR。

主要诊断在：

```python
simulation.py::_build_snr_diagnostics()
```

输出包括：

```text
SNR_RE_ref
SNR_RE_beam
SNR_RD
SINR_RD
Gamma_CFAR
```

其中可以粗略理解为：

```text
SNR_RE_ref
  │  物理链路 / RCS / 热噪声
  ▼
SNR_RE_beam
  │  发射波束增益
  ▼
距离 + Doppler 相干处理
  ▼
SNR_RD
  │  若存在其他目标泄漏
  ▼
SINR_RD
  │
  ▼
CFAR CUT / background
  ▼
Gamma_CFAR
```

详细公式和定义见：

```text
uav_simple_v1_fd_20260817/SNR定义与选择说明.md
```

---

## 9. 测试

从仓库根目录运行：

```powershell
python -m pytest uav_simple_v1_fd_20260817/tests -q
```

当前测试分成三组：

```text
test_single_target_fd.py
  单目标、FFT、CFAR、基础角度估计和维度

test_physical_link_and_elevation.py
  雷达方程、热噪声、RCS、物理 SNR 和二维俯仰测角

test_multitarget_and_snr.py
  多目标、目标关联以及多级 SNR/SINR 诊断
```

---

## 10. 当前模型边界

当前版本有意保留以下简化：

- 频域 post-FFT OFDM 回波模型；
- 暂不显式生成时域 OFDM 和 CP；
- 不考虑符号内 Doppler 引起的 ICI；
- 单站点目标模型；
- 暂无杂波和多径；
- 暂无真实邻频干扰波形；
- 暂无 ACLR / ACS / ACIR / blocking / RF 非线性；
- 不使用 comb-4；
- 不跨波束相干积累；
- 当前二维 Bartlett 假设一个 RD bin 内只有一个主导空间目标；
- 零填充只细化显示栅格，不提高物理分辨率。

这套代码更适合作为后续复杂仿真的**物理与算法基线**。增加新机制时，建议始终保持以下分层：

```text
config.py      增加参数和物理假设
model.py       增加信号 / 信道 / 干扰
processing.py  增加接收算法
simulation.py  增加场景和评估流程
plotting.py    增加结果展示
```

这样可以避免把物理模型、接收算法和 Monte Carlo 场景混在同一个文件中。