# ACCEL 复验记录

[程序与结果摘要清单](accel-runs.json) · [检验范围](research-task.md) · [离线校验程序](../verify.py)

2026 年 12 月 26 日，六项计算均在 Windows 远程电脑 ACCEL 上通过 UU CLI 完成。每次使用一个计算进程，线性代数库限制为一个线程。各程序在运行前检查至少 3 GiB 可用内存。发送程序后检查源文件的 SHA-256，回传时用带编号的压缩数据分段，在本地解压后核对长度和远端原始 SHA-256。保留了各项结果中的程序摘要、环境字段和资源计数。

| 复验内容 | 程序 | 原始结果 | 程序计时（秒） |
|---|---|---|---:|
| 四环制备、相位分布和长波失谐 | [exchange_clock.py](exchange_clock.py) | [JSON](exchange_clock.json) | 0.1503 |
| 两类倍率的强交换与固定偏差 | [averaged_rate.py](averaged_rate.py) | [JSON](averaged_rate.json) | 0.0367 |
| 虚中继的交换符号与可逆反应 | [relay_port.py](relay_port.py) | [JSON](relay_port.json) | 0.0709 |
| 从守恒跳转组装单元并直接求低谱 | [integrated_cell.py](integrated_cell.py) | [JSON](integrated_cell.json) | 0.0973 |
| 全空间张量积、消元复核及制备路径 | [schur_path.py](schur_path.py) | [JSON](schur_path.json) | 0.7297 |
| 质心能带、引力响应与模板误差 | [mobile_band.py](mobile_band.py) | [JSON](mobile_band.json) | 0.0227 |

表内时间是程序中计算段的墙钟时间，不含导入、网络传输与排版。部分 CPU 时间低于系统计时粒度。最高记录峰值工作集为 64,978,944 字节。

## 解释差别

- 开放制备与静态选态有不同边界条件。四环制备保留固定总占据。联合单元增加中继，并将中继角动量计入守恒荷。两者都不等于宇宙任意初态下自动出现普适时间。
- 相位分布的精确部分用整数二项式恒等式。最大 $r=64$ 只做计数与相位求积，没有构造 128 个环的完整矩阵。
- 两份低谱程序没有互相读取结果。直接法用确定性初始向量启动稀疏本征求解。消元法把逆矩阵的 Neumann 级数保留到 12 阶，并检查重建向量在原方程中的残差。它们属于同一项工作的交叉核对，不代表外部同行评审。
- 第 14 节给出有隙控制路径的解析证明。9 个位置的计算检验瞬时谱，未声称对含 48,000,000 能量尺度的完整单元直接做了实时绝热模拟。
- 第 17 节简化三点环的 24 维运动矩阵用数值差分读能带曲率。联合六环单元的运动部分用额外假定的正能色散，结合计算得到的静止内态。第 18 节的固定物理动量例子不检验整个布里渊区。

## 复算

原始程序的证据入口保留运行机标识保护及空输出路径检查。参考环境为 Python 3.9.13、NumPy 2.0.2、SciPy 1.13.1 和 psutil 7.2.2。每项独立，不需要下载外部数据。原环境中从补篇根目录运行以下命令，使用新文件名并保留 Python 断言。

~~~text
python -B verification/exchange_clock.py exchange_clock.new.json
python -B verification/averaged_rate.py averaged_rate.new.json
python -B verification/relay_port.py relay_port.new.json
python -B verification/integrated_cell.py integrated_cell.new.json
python -B verification/schur_path.py schur_path.new.json
python -B verification/mobile_band.py mobile_band.new.json
~~~

其它平台可以直接运行离线校验程序，并阅读独立的计算函数。移植复算要另记程序摘要与平台，比较物理量、误差界和残差，避免覆盖原数据。十张正文表格均由已保存的 JSON 排版，使用补篇目录中的 make_tables.py 重新生成。
