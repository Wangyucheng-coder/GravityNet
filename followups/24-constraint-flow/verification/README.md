# 演化、频谱与误差的计算记录

[任务范围](research-task.md) · [运行清单](accel-runs.json) · [离线校验](../verify.py)

使用已授权的 ACCEL 远程 Windows 电脑和 UU CLI，单任务计算，线性代数、PyTorch 算子和算子间线程数均限制为 1。计算开始要求至少 3 GiB 可用内存。Python 3.9.13、NumPy 2.0.2、SciPy 1.13.1、psutil 7.2.2、PyTorch 2.5.1+cu121。PyTorch 计算在 CPU 上完成。计时和峰值工作集见各个原始文件，墙钟时间不含导入、传输和排版。

## 从程序到证据

| 入口 | 结果 | 覆盖与局限 |
|---|---|---|
| [adm_flow.py](adm_flow.py) | [记录](adm_flow.json) | 中心修正的三维非线性演化，6 个度规分量和 2 个标量各带一个正则动量。完整节点自动微分，末态用密度方向导数和传播式分别计算。 |
| [tensor_modes.py](tensor_modes.py) | [记录](tensor_modes.json) | 平直 Hessian、张量双偏振、纯坐标残差、不同迹符号、四次色散条件换算。 |
| [triaxial.py](triaxial.py) | [记录](triaxial.json) | 非对角初值的解析对照。第一个时刻与终点才读解析场。 |
| [staggered.py](staggered.py) | [记录](staggered.json) | 普通交错、低频括号和线性约束。 |
| [branch_sweep.py](branch_sweep.py) | [记录](branch_sweep.json) | 变分顺序检查和大剪切的失效扫描。未通过的样例仍在表内。 |
| [symplectic_mesh.py](symplectic_mesh.py) | [记录](symplectic_mesh.json) | 成对正则搬移、普通插值下的三阶 Weyl 项、低频括号与时间演化。 |
| [frame_test.py](frame_test.py) | [记录](frame_test.json) | 角点特征值、正则交错的强剪切失败、适配固定标架的独立对照。 |
| [local_frames.py](local_frames.py) | [记录](local_frames.json) | 4 个常正定背景，每个 511 个非零格点波数，分别检验线性约束秩、传播和物理商空间。 |
| [adaptive_line.py](adaptive_line.py) | [记录](adaptive_line.json) | 仅沿一个轴变化，仍保留度规的全部分量，直接对标架系数求导。 |
| [adaptive_box.py](adaptive_box.py) | [记录](adaptive_box.json) | 三维小网格、独立单轴回代、随机扰动与常背景符号比较、实际非线性轨道。 |
| [adaptive_refine.py](adaptive_refine.py) | [记录](adaptive_refine.json) | 额外的奇数和偶数网格，另含一档时间步加密。 |

从第24稿正文复用了 [polynomial_adm.py](polynomial_adm.py) 的几何张量、曲率和位移函数。这里的新正规密度一律取零宇宙学常数。各程序有独立输出，使用到的本地模块也记录了 SHA-256。回传采用压缩和编号分段，缺失的分段单独补齐，解压后的原始字节核对远端长度和 SHA-256。程序重绘、回传和计时都不作为物理论证。

### 用表时需保留的差别

- 半离散定理用奇数网格的三角插值。有限程序另外使用偶数网格检验交替模式和非线性求解。区边重根的浮点数值不能替代解析块矩阵。
- 物质失配检验同时变更计算生成元和比较目标中的物质梯度项。错误系数使正规与正规之间的物质流失配，切向协变性可以继续保持。
- 强剪切下的固定标架使用初始坐标变换中的上三角矩阵。自适应方案从当前度规取系数，在正则变分中保留其导数。两者的误差不可拼成同一收敛序列。
- 自适应三维程序保留全部格点模式。为使独立实现便于核对，它按频率和输出位置直接求和，仅将位置划分成计算批次。因此程序成本不等于稀疏实现的成本。固定插值阶的理论算符有有限支撑，小盒子上支撑可以覆盖整个方向。
- 直接时间积分都列出所用步数，半步对照只覆盖注明的算例。表中不同网格同时改变了间距和插值阶，不能用相邻两行反推固定阶的渐近收敛率。

## 原样保留的失败

[branch_probe.py](branch_probe.py) 在写入强剪切末态时遇到非有限浮点数。原程序使用严格 JSON，输出在第一组 $9^3,r=1$ 的 C 数值处中断。[截断原件](attempts/branch_probe.incomplete.txt) 的 6301 字节全部保留，不解析成成功结果。分段传输已核对原文件摘要。原程序中的纯函数还被后续脚本导入，保留它的运行入口便于检查失败条件。

后续扫描每个整步检查有限性、幅度和正定性。场或动量绝对值大于 100 是防止溢出的停止条件，不是理论阈值。状态为 finished 只说明演化走到终点，仍需核对该行场误差。末态误差很大的设置也完整保留。这里的失败不由时间步加密消除，常剪切角点矩阵另有解析不稳定性证明。

## 如何复跑

在本目录上一级运行命令。原始证据入口保留主机和空文件保护，要求启用 Python 断言。不带求解的离线校验在其它电脑上也可直接运行。新计算只写新文件，勿用它替换已核对的参考字节。

~~~text
python -B verify.py
python -B verification/adm_flow.py flow.new.json
python -B verification/tensor_modes.py tensor.new.json
python -B verification/triaxial.py triaxial.new.json
python -B verification/staggered.py staggered.new.json
python -B verification/branch_sweep.py sweep.new.json
python -B verification/symplectic_mesh.py symplectic.new.json
python -B verification/frame_test.py frame.new.json
python -B verification/local_frames.py symbols.new.json
python -B verification/adaptive_line.py line.new.json
python -B verification/adaptive_box.py box.new.json
python -B verification/adaptive_refine.py refine.new.json
~~~

## 数据许可与口径

[dispersion.json](dispersion.json) 是[第02稿的结果](https://github.com/Wangyucheng-coder/GravityNet/blob/main/studies/02-equivalence/verification/dispersion.json)的原样副本。其底层数据来自 LIGO、Virgo 和 KAGRA 合作组的 [GWTC-4.0 参数化检验后验发布](https://doi.org/10.5281/zenodo.21403342)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。这里继承[原数据清单、处理说明和致谢](https://github.com/Wangyucheng-coder/GravityNet/blob/main/studies/02-equivalence/sources.md)，只对连续时间四次系数对应的间距重新标度。没有把同一批事件重复计入似然。合作组并未对本研究的模型和解释背书。

## GW150914 双台相位检验

[预先记录的扫描设置](gw-event-plan.md) · [HTTPS 获取记录](gwosc_verified.json) · [双台扫描](gw150914.json) · [实测背景噪声与波包对照](gw_controls.json)

使用 [GWOSC GW150914 专页](https://gwosc.org/events/GW150914/) 发布的 H1 和 L1 V2 应变与 SXS 教程波形。两份 32 秒压缩文本使用 4096 Hz，起始 GPS 为 1126259446，分别包含 131072 个值。二者均匹配 [GWOSC 发布的文件校验值](https://gwosc.org/GW150914data/md5.txt)。参考信号为 [SXS:BBH:0305](https://zenodo.org/records/13182440) 的 [GWOSC 教程版本](https://gwosc.org/s/events/GW150914/GW150914_tutorial.html)，共 2769 行。GWOSC 已将其时间轴调整到探测器参考系质量 74.6 个太阳质量并调整振幅和相位。没有把这个模板对本事件的一致性解释为独立的源模型证据。

首次用 Python 标准库请求数据时，远程环境无法建立受信任的证书链。[首次获取记录](gwosc_inputs.json) 标为未完成。改用同一电脑的 Windows HTTPS 客户端并保留证书验证，按已查明的文件列表取得数据。两个分析程序读取文件时再次核对内容。下载的原始数值保留在计算机的工作目录，仓库只发布入口、摘要、程序和派生结果。

从附录根目录在参考环境运行以下命令。获取脚本会重用已经校验的本地缓存。默认不覆盖结果。首次失败入口提供文件名与校验值，后两个科学程序不依赖下载器生成的推断结果。

~~~text
python -B verification/gwosc_verified.py receipt.new.json
python -B verification/gw150914.py event.new.json
python -B verification/gw_controls.py background.new.json
~~~

- 两台的输入采用同一方向因子和同一传播时延。时刻允许不同，但相差最多 10.02 ms。振幅和相位分别消去，不施加完整天空位置和天线响应约束。
- 参考时刻取 GPS 1126259462.422。第 14 至 18 秒为分析窗，18 Hz 四阶 Butterworth 双向高通，窗形参数 0.2。模板重采样采用三次样条与边缘渐变。主频带 40 至 260 Hz，在 60 Hz 的整数倍附近各剔除 1.5 Hz 半宽。粗扫用 25 档时间伸缩和每秒 8192 个到达时刻采样，局部复核用 49 档和每秒 16384 个采样。
- 噪声谱从 0、2、4、6、8、10、18、20、22、24、26 和 28 秒开始的十二段 4 秒 Hann 窗估计。中位数修正只在独立指数周期图假设下精确。均值谱和两次变更频带是单独的敏感性检查。
- 表中的“正侧标尺”由离散剖面对数似然差定义，不作统计置信解释。零时延的六组实测背景注入共享同一噪声谱，不能视为独立的显著性校准。半宽、方向、红移、噪声和模板选择可影响长度换算。
- 单事件分析与已有的 83 事件四次项计算分开报告。两者没有合并为联合结果，也没有将六次项的灵敏度标尺与四次项的后验上限互换。

### 数据来源与致谢

感谢 LIGO、Virgo、KAGRA 合作组和 Gravitational Wave Open Science Center 提供开放数据与工具，感谢 SXS Collaboration 提供数值相对论波形。数据说明与资助信息见 [GWOSC 致谢页面](https://gwosc.org/acknowledgement/) 和 [R. Abbott 等关于 O1/O2 数据的说明](https://doi.org/10.1016/j.softx.2021.100658)。GWOSC 数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本文对信号作了滤波、频域加权、模板伸缩、时延扫描和有条件的距离换算。所有判断均由本项目负责，不代表合作组的结论或认可。
