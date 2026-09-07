# ISAC 仿真工作流

本文件是项目技能使用的业务流程。`AGENTS.md` 保存长期项目约定；本文件维护任务路由、仿真调用关系、条件分支和续接信息。它不创建定时任务或自动发布作业。

## 任务路由

先检查当前分支、工作区和用户目标，按下表读取需要的实现。操作性入口以当前代码为准，历史实施计划用于理解设计来源。

| 任务 | 首先读取 | 执行/交付 |
| --- | --- | --- |
| UAV 波形、检测或端到端实验 | `uav_simple_v1_fd_20260817/README.md`、对应配置/函数 | `single_target_fd.py` 或 `uav_sensing_sim` 公共接口 |
| UAV 信道/profile | `uav_simple_v1_fd_20260817/TR38901_UAV_parameter_registry.md`、`channel/isac38901/` | 核对参数、适用域和耦合损耗，再接入同一波形链 |
| R4-2611910 参考校准 | `docs/source_analysis/R4-2611910-settings.md`、`configs/` | `zte-isac-sim calibrate-reference` 与版本化参考 CSV |
| 根包单扇区跟踪 | `configs/single_sector_tracking_detection.yaml`、`src/zte_isac_sim/` | `zte-isac-sim snapshot` 或 `sweep` |
| 解释、审计或执行方案 | 所问模块及相关测试/结果 | 交付解释、发现或方案；只有用户要求运行/修改时执行相应操作 |

在仓库根目录使用 Python 3.10+ 工作环境，依赖见 `pyproject.toml`；运行测试还需 pytest。先复用可用环境，仅补齐当前步骤缺失依赖。根包需要命令入口时执行 `python -m pip install -e .`。项目元数据仍声明 Python >=3.8，该下限未经本次验证，不能视为已证明兼容。

## 仿真链路与分支

### 1. 固定实验合同

记录所选实现、问题和变更变量；实验至少明确实际配置、信道及 profile、信号引擎、随机种子和规模。比较实验控制其余条件一致，报告实际改变的因素。

以下简称在本文中的含义：频域（Frequency Domain，FD）、时域（Time Domain，TD）、正交频分复用（Orthogonal Frequency Division Multiplexing，OFDM）、循环前缀（Cyclic Prefix，CP）、相干处理间隔（Coherent Processing Interval，CPI）、距离—多普勒（Range-Doppler，RD）、单元平均恒虚警率（Cell-Averaging Constant False Alarm Rate，CA-CFAR）。

| 分支 | 选择规则 | 实现位置/约束 |
| --- | --- | --- |
| `fd_reference` | 频域数学对照或用户选择的快速实验 | `model.py`、`simulation.py`；命令参数 `--engine fd-reference` |
| `td_ofdm` | 时域波形、CP、采样效应或硬件引起的子载波间干扰 | `ofdm.py`、`time_channel.py`；命令参数 `--engine td-ofdm`，当前默认 |
| `legacy_free_space` | 保持自由空间基线 | `channel/isac38901/target_link.py`，目标自带散射参数 |
| `tr38901_uma_av_fixed_rcs` | 仓库已实现的最简标准参数子集 | 同一信道接口；核对参数登记表中的高度、频率、固定散射及实现范围 |

CLI 的引擎名使用连字符，配置值使用下划线。当前 CLI 没有 `--channel-model` 或 `--profile` 参数；选择非默认信道时使用 README 中已存在的 `minimal_rcs_config()` 等 Python 接口，不杜撰命令参数。

雷达散射截面（Radar Cross Section，RCS）、阴影衰落（Shadow Fading，SF）及相位的处理沿用选中基线：RCS、增益和载波相位不重复施加；单基地最简信道的前后段使用同一 SF 样本。现有慢变量在一个 CPI 内固定。改变这些假设是显式模型扩展，需要独立配置和验证。

### 2. 按实现执行接收与检测

UAV-Simple 的统一单波束入口是 `uav_sensing_sim/simulation.py::run_one_beam_drop()`：

| 顺序 | 数据/函数 | 保留的信息 |
| --- | --- | --- |
| 1 | 配置校验、波束/目标、`make_qpsk_reference()` | 几何、已知发射网格、种子、所选引擎 |
| 2 | `simulate_received_grid()` 路由 FD 或 TD | 复接收网格 `Y_active`、噪声功率、引擎元数据 |
| 3 | `estimate_channel(Y, X)` | 每阵元复信道，数组形状见函数 |
| 4 | `range_doppler_cube()`：距离逆变换、多普勒变换 | 复 RD 数据，保留阵元维度 |
| 5 | `make_rd_power()`：阵元功率取平均 | 二维非相干功率图；复 RD 数据另行保留 |
| 6 | 搜索区域掩码、`ca_cfar_2d()`、`extract_local_peaks()` | 有效检测单元、阈值和局部峰 |
| 7 | `detections_from_peaks()` | 在检出 bin 提取复阵列快照，做二维 Bartlett 测角 |
| 8 | 关联、统计、`plotting.py` 导出 | 真值/检测匹配、指标及实际实验元数据 |

TD 支路先映射有效子载波、正交归一逆变换、加 CP，再做分数时延和逐采样多普勒传播；可选接收机非理想作用于无噪声信号，随后加噪声、去 CP 并变换到接收网格。FD 支路直接形成参考接收网格，不能被写成执行过 TD 波形传播。

根包 `src/zte_isac_sim/` 的跟踪链在构造 RD 功率图前做单位范数权重的相干端口合并，采用自己的单路检测和指标定义。不得把 UAV-Simple 的非相干合并步骤复制到根包报告中。

### 3. 单次、扫描与 Monte Carlo

| 需求 | 入口 | 执行边界 |
| --- | --- | --- |
| 单目标诊断 | `demo` | 需要中间量才用 `--save-intermediates` |
| 多目标 | `multi` | 复电压叠加；检出后做带门限的一对一关联 |
| 八波束扫描 | `scan` | 各波束独立处理，现有基线不跨波束相干积累 |
| 输入信噪比扫描 | `sweep` | 明确输入信噪比（Signal-to-Noise Ratio，SNR）的定义及受控模式 |
| 目标位置 Monte Carlo | `mc-position` | 每个 trial 选一个波束并在其内部生成目标，只执行该波束的处理链 |
| 全部演示 | `all` | 仅在需要整套演示时运行；省略子命令也会进入 `all` |

统计任务显式设置 `--trials` 和 `--noise-only-trials`，保留波形与各类试验的独立随机流。未要求大数组时不保存中间 NPZ；只需汇总时用 `--statistics-only`。需要逐 trial 回放时保留试验行和种子，不用纯汇总代替回放证据。

### 4. 硬件、检测与证据分支

- 载波频偏（Carrier Frequency Offset，CFO）、采样频偏（Sampling Frequency Offset，SFO）及相位噪声由独立开关控制。研究其子载波间干扰（Inter-Carrier Interference，ICI）时采用 TD；FD 的公共相位/相位斜率近似不支持此结论。
- 目标两程时延与采样漂移必须满足当前实现的有效 CP 范围。出现范围校验错误时解释原因并修正实验配置；不通过切换 FD、截断目标或关闭校验隐去问题。确需超 CP 模型时，将其作为另一个实现任务。
- 区分无目标假设 H0 与有目标假设 H1，区分检测概率 `Pd`、单检测单元（Cell Under Test，CUT）虚警率 `P_FA,cut` 和整张图虚警率 `P_FA,map`。报告有效 CUT 数、试验数、计数及适用的置信区间；零次虚警不等于真实虚警率为零。
- `cfar_threshold_factor()` 当前使用独立指数功率样本的名义公式。阵元功率平均、窗函数和栅格相关性会改变适用条件；不要把配置中的名义虚警率直接写成实测性能。需要指定整图虚警率时，使用 `calibrate_cfar_scale()`/`--calibrate-cfar`，并用独立的无目标样本评估结果。
- 6 GHz 标准参数 profile 与 4 GHz 工程波形的结果分别标识。当前最简信道不代表完整簇/射线校准。只有核对了原始标准版本和相关条款，才能新增“符合标准”的结论；原文不可用时保留明确的待核验项。

## 验证与完成条件

下表是选择范围，不要求每次全部执行。命令从仓库根目录运行。

| 改动或结论 | 有意义的检查 |
| --- | --- |
| 仅说明/提示词/流程 | 链接和路径、当前命令参数、规则冲突；技能 frontmatter 含 `name`、`description` |
| 根包逻辑 | 对应 `tests/test_*.py`；完整根包回归为 `python -m pytest tests -q` |
| OFDM 编解码/时域传播 | `test_ofdm_codec.py`、`test_time_channel.py`、`test_td_pipeline_and_statistics.py` 中受影响的测试 |
| 信道/物理链路 | `test_isac38901_channel.py`、`test_physical_link_and_elevation.py` |
| 硬件非理想 | `test_hardware_impairments.py`、`test_impairment_pipeline_modes.py` |
| 检测、关联、位置统计 | `test_single_target_fd.py`、`test_multitarget_and_snr.py`、`test_position_monte_carlo.py`；涉及 TD 时加对应 TD 统计测试 |
| UAV 公共接口或多模块改动 | `python -m pytest uav_simple_v1_fd_20260817/tests -q` |
| 模型扩展或性能结论 | 除相关测试外，验证物理不变量/对照实验和实际统计精度 |

UAV 测试文件都位于 `uav_simple_v1_fd_20260817/tests/`。根目录不带路径的 pytest 只发现根包测试；旧文档中的测试数量和通过记录是历史证据。

命令入口可用以下轻量检查验证，不会启动仿真：

```bash
python uav_simple_v1_fd_20260817/single_target_fd.py --help
python -m zte_isac_sim.cli --help
```

第二条要求已安装根包，或运行环境已将 `src/` 加入 Python 模块搜索路径。不要直接执行包内的 `simulation.py` 来绕过包入口。

需要小规模功能冒烟时可使用下面的显式 FD 对照；它不验证 TD 或低虚警率指标，用户指定 TD 的正式实验仍使用 TD：

```bash
python uav_simple_v1_fd_20260817/single_target_fd.py mc-position --engine fd-reference --trials 2 --noise-only-trials 2 --mc-seed 20260818 --waveform-seed 20260819 --statistics-only --output-dir outputs/isac-smoke
```

完成条件：交付与用户目标一致；相关检查通过或阻塞已说明；产物与命令/配置能够对应；结果明确区分实测、静态分析和预期。失败时查明原因再作有依据的修正，不重复运行同一失败步骤来碰运气，也不默默降低精度。

## 上下文传递与恢复

短任务在当前对话中保留必要信息即可。任务跨会话、耗时较长或需要委派时，保存以下最小状态，优先引用文件而不是复制整段日志或数组：

| 状态 | 内容 |
| --- | --- |
| `goal` / `scope` | 用户目标、实现分支、产物和已授权操作 |
| `baseline` | 仓库分支、提交、用户已有改动、配置/profile/引擎 |
| `experiment` | 变量、种子、规模、统计定义及运行命令 |
| `evidence` | 来源版本/位置，关键发现及不确定项 |
| `progress` | 已完成变更、检查及结果、失败或尚未完成的步骤 |
| `artifacts` / `next` | 结果路径、仍在运行的进程/输出位置、下一步及真正阻塞 |

恢复前检查文件和运行状态，复用已完成且仍有效的工作。用户中途更正时更新受影响的目标和步骤，保留其余有效进展；回答临时问题后继续主任务，除非用户取消或替换目标。

独立资料读取可以并行。共享配置、产物路径和依赖步骤保持有序；主代理汇总和验证结果。只有宿主允许且子任务独立、能节省时间或改善质量时才委派，交付上述必要上下文并明确文件范围。无委派能力时可在单代理中完成流程。

用户请求提交或发布时，先准备完整可审阅的差异和必要验证；只暂存本次文件，按已授权目标提交。未经授权的后续发布在具体结果可审阅时再询问，不重新请求已经给出的授权，也不沿用历史计划里的固定远端分支。
