# UAV-Simple-v3 物理链路预算与 SNR/SINR 定义

## 0. v3 结论

默认场景不再接受一个人为给定的 SNR 来决定目标强度。程序从以下物理量出发：

- 总发射功率：`37 dBm`，覆盖全部 3276 个有效感知子载波；
- 载频：`4 GHz`；
- 接收机噪声系数：`5 dB`；
- 参考温度：`290 K`；
- 目标 RCS：默认 `-12.81 dBsm`；
- 峰值发射增益、单阵元接收增益、系统损耗：当前分别为显式可替换假设 `0 dBi / 0 dBi / 0 dB`。

单站自由空间雷达方程先给出一个接收阵元、全占用带宽上的参考接收功率：

\[
P_{r,\mathrm{ref}}=
\frac{P_tG_{t,\max}G_{r,\mathrm{elem}}\lambda^2\sigma}
{(4\pi)^3R^4L_{\mathrm{sys}}}.
\]

随后严格按有效子载波数分配信号功率，并计算每 RE 热噪声：

\[
P_{s,\mathrm{RE,ref}}=P_{r,\mathrm{ref}}/N_{sc},\qquad
P_{n,\mathrm{RE}}=kT_0F\Delta f.
\]

因此 37 dBm 不会被错误地重复赋给每个子载波。旧的 `snr_controlled` 模式只用于 `sweep` 灵敏度扫描和单元测试。

## 0.1 五级输出

每个目标均输出以下中间量：

1. `snr_re_ref_db`：峰值参考波束方向、单接收阵元、单有效 RE、处理前的物理输入 SNR；
2. `snr_re_beam_db`：加入当前发射波束相对功率增益后的实际逐 RE SNR；
3. `snr_rd_db`：把该目标单独处理到其真值最近 RD 单元后，相对于理论 RD 噪声功率的 SNR；
4. `sinr_rd_db`：在 `SNR_RD` 分母中继续加入其他目标泄漏功率；
5. `gamma_cfar_db`：实际含噪 CUT 功率与该 CUT 的 CA-CFAR 训练单元均值之比。

对应关系正是：物理目标有多强、当前波束实际照到多强、相干积累后的理论峰值、多目标中的真实可见度、以及检测器看到的峰/背景比。

## 1. 波束后的实际输入 SNR

`ideal_beam_voltage_gain()` 返回相对于峰值增益的电压增益 `g_b`。峰值发射增益已经在雷达方程中计入一次，所以回波模型只再乘相对电压增益：

\[
\mathrm{SNR}_{\mathrm{RE,beam},i,\mathrm{dB}}
=\mathrm{SNR}_{\mathrm{RE,ref},i,\mathrm{dB}}
+20\log_{10}|g_{b,i}|.
\]

矩形波束内部 `g_b=1`，两个输入 SNR 相同；波束外部 `g_b=0`，实际 SNR 为负无穷。高斯波束会产生随角偏移连续变化的 `SNR_RE_beam`。

## 2. 距离–多普勒处理后的 SNR

程序不把处理增益混入输入定义。对恰好位于 FFT 栅格的单目标，单阵元理论处理增益为：

\[
G_{\mathrm{proc}}=
\frac{(\sum_k w_r[k])^2}{\sum_k w_r^2[k]}
\frac{(\sum_m w_d[m])^2}{\sum_m w_d^2[m]}.
\]

实际 `snr_rd_db` 不直接套近似式，而是把每个目标的无噪声复回波单独通过同一套距离 IFFT、Hann 窗和多普勒 FFT，在真值最近单元读取功率，再除以解析计算的 RD 噪声功率。因此它自然包含栅格失配和窗函数损失，但不会把 4096 点距离补零当作处理增益。

8 个接收阵元的功率图取 `mean(|RD|^2)`。平均不会把目标/噪声功率比凭空增加 9.03 dB；其收益是减小功率统计波动。二维 Bartlett 测角在空间域执行相干匹配，但该阵列增益没有重复加进逐 RE 的链路预算。

## 3. 多目标 SINR

多目标回波按复电压叠加：

\[
Y=\sum_iY_i+W.
\]

在目标 `i` 的真值最近 RD 单元，程序分别保留目标 `i` 的复空间快照和所有其他目标在该单元的复泄漏快照：

\[
\mathrm{SINR}_{\mathrm{RD},i}=
\frac{\operatorname{mean}|\mathbf{s}_i|^2}
{P_{n,\mathrm{RD}}+\operatorname{mean}|\sum_{j\ne i}\mathbf{s}_{j\rightarrow i}|^2}.
\]

当前分母包含热噪声和其他点目标的距离/多普勒旁瓣泄漏；尚未包含杂波、多径、通信干扰或残余自干扰。加入这些模型后，应把对应功率继续放入同一分母。

## 4. CFAR 峰/背景比

CA-CFAR 门限满足 `threshold = alpha * training_mean`，因此程序可直接恢复当前 CUT 的局部背景均值，并输出：

\[
\Gamma_{\mathrm{CFAR}}=
10\log_{10}\frac{P_{\mathrm{CUT,observed}}}{P_{\mathrm{training,mean}}}.
\]

它是实际含噪功率图上的局部峰/背景比，不等同于解析 SNR。训练单元被强目标旁瓣或杂波污染时，`Gamma_CFAR` 会下降，这正是该诊断量的用途。

## 5. 可控 SNR 模式的保留范围

`amplitude_mode="snr_controlled"` 仍采用

\[
|\alpha_i|=\sqrt{\texttt{noise_var}\,10^{\mathrm{SNR}_{\mathrm{RE,ref},i}/10}},
\]

但只供 `sweep` 命令绘制算法灵敏度曲线，以及用小尺寸数据做代数单测。`demo`、`multi`、`scan` 和 `all` 的场景回波默认均由物理量产生。

## 6. 防止重复计数的检查表

- 37 dBm 是全占用带宽总功率，不是每子载波功率；
- `tx_peak_gain_dbi` 只进入参考雷达方程一次，`g_b` 只是相对波束衰减；
- `rx_element_gain_dbi` 是单阵元增益，不含 UPA 相干处理增益；
- 4096 点距离补零和角度扫描网格细化不增加物理处理增益；
- `SNR_RD`、`SINR_RD`、`Gamma_CFAR` 是输出诊断量，不再反向作为目标幅度输入。
