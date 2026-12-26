# 计算与复验

原始输出来自同一台已获准的 Windows 远程电脑 ACCEL。通过 UU CLI 传输和运行，使用单个计算进程及单线程设置。每项运行前要求至少 3 GiB 可用内存。源程序分别在上传后核对 SHA-256，复验结果逐份回传并核对未压缩文件的 SHA-256。公开目录保留结果字节，省去带个人目录的终端日志。结果里的运行时间是脚本计时，通常不含 Python 启动、导入和网络传输。

| 计算 | 论文采用的结果 | 墙钟秒数 | 峰值进程工作集 MiB |
|---|---|---:|---:|
| 经典双极化轨道、闭环与反例 | [canonical_gowdy.replay.json](canonical_gowdy.replay.json) | 1.704 | 64.1 |
| 双极化量子矩阵与路径积分 | [translation_quantum.replay.json](translation_quantum.replay.json) | 0.091 | 88.0 |
| 三维 ADM 三括号和越带初值 | [polynomial_adm.json](polynomial_adm.json) | 8.006 | 531.4 |
| 离散 Weyl 交换子、标量钟和尺的精确样例 | [canonical_checks.json](canonical_checks.json) | 0.601 | 53.9 |
| 固有长度终点测量 | [proper_length.json](proper_length.json) | 0.814 | 85.9 |
| 双环的匹配干涉与钟相位 | [matching_clocks.json](matching_clocks.json) | 0.011 | 45.9 |
| 双环的有隙基态、失谐与局部制备 | [ground_clock.json](ground_clock.json) | 0.072 | 59.3 |

经典和量子 Gowdy 的最早成功输出也原样保留。[经典原始结果](canonical_gowdy.json)与[量子原始结果](translation_quantum.json)未作为新求解输入。

## 离线核验与科学复跑

在附录目录运行 `python -B verification/verify_followup.py`。它读取 [ACCEL 结果清单](accel-runs.json)，检查结果文件、所用程序、导入依赖、失败检查器和主要数值判据。它不会重新求解动力学。

原样复跑脚本绑定 Windows ACCEL 和空的输出路径。实际环境为 Python 3.9.13、NumPy 2.0.2、SciPy 1.13.1、SymPy 1.13.1、psutil 7.2.2，以及三维检查专用的 PyTorch 2.5.1+cu121。三维检查用 CPU。已有环境无需重装。下面的命令在附录目录执行，每次用新的结果名。

~~~text
python -B verification/canonical_gowdy.py canonical_gowdy.new.json
python -B verification/translation_quantum.py translation_quantum.new.json
python -B verification/polynomial_adm.py polynomial_adm.new.json
python -B verification/canonical_checks.py canonical_checks.new.json
python -B verification/proper_length_task.py proper_length.new.json
python -B verification/matching_clocks.py matching_clocks.new.json
python -B verification/ground_clock.py ground_clock.new.json
~~~

在其它平台可检查源代码、读取并校验结果，再按需要移植计算入口。新运行的结果有自己的版本、摘要和来源。浮点复跑应比较数值判据，运行资源等字段会改变。

## 如何理解对照

- ADM 的近邻和投影两个对照使用同一个连续目标。改物质梯度的记录中，正规–正规残差隔离了物质耦合改变。该记录中的正规–切向残差是对未改物质目标的差，不能据此声称修改后的密度本身不协变。
- 双极化量子回路检查用线性算符积分。它既不检验路径有序乘积，也不检验不同时刻之间的非线性固有长度。
- 双环首次执行保留在[失败记录](attempts/README.md)。成功版用投影比较条件态，允许量子态有整体相位。基态检查另外比较无交换、反号交换和轻微失谐。
- 固有长度检查比较有限宽度的第一矩与零宽投影。算符正性由解析构造保证。窗口效应中个别约 $10^{-14}$ 的负值与浮点误差一致，直接阈值对照的负值则可达到 $10^{-3}$ 以上。
