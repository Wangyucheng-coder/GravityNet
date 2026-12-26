# 计算与复验记录

[来源清单](accel-runs.json) · [任务范围](research-task.md) · [离线核对](../verify.py)

从此前的[六环独立消元记录](https://github.com/Wangyucheng-coder/GravityNet/blob/35d5eea590c939b23f1d3b9e038c6a442f489e12/followups/24-clock-network/verification/schur_path.json)取最后一档最低三个能级。本目录的 [schur_path.json](schur_path.json) 与其字节相同。其余结果分别来自 ACCEL 上本轮运行。所有科学程序通过 UU CLI 在已授权电脑上执行，发送的程序与接收的未压缩结果均核对 SHA-256。Python 3.9.13、NumPy 2.0.2、SciPy 1.13.1、psutil 7.2.2。单计算进程与单线程，运行前要求至少 3 GiB 可用内存。

| 程序 | 原始输出 | 实际检验 |
|---|---|---|
| [triple_cell](triple_cell.py) | [JSON](triple_cell.json) | 全三份标签的 27 和 216 维模型，分解交换扇区、校验 Pauli 代数与相位投影。高能级对照是合成的。 |
| [spin_fields](spin_fields.py) | [JSON](spin_fields.json) | 3、5、8 个两态的全自旋矩阵，随后在精确对称表示中比较三格点标量和齐次对角引力项。 |
| [clock_path](clock_path.py) | [JSON](clock_path.json) | 六个进度位置和两个四级振子，全部 1,024 维，另核对六边环的能谱、错误补偿与不同标记数。 |
| [whole_path](whole_path.py) | [JSON](whole_path.json) | 独立组装 4,096 维和 19,683 维的小复制模型，未先筛成二维寄存器。 |
| [vacuum_bracket](vacuum_bracket.py) | [JSON](vacuum_bracket.json) | 在两个小网格上用实空间矩阵核对频率公式，再按横向对称性加权求和至每轴 1,023 个波数。 |
| [three_brackets](three_brackets.py) | [JSON](three_brackets.json) | 自由标量的三个括号，分离真空均值和粒子对。另在三维非均匀随机测试上直接作实矩阵检查。 |
| [stress_repair](stress_repair.py) | [JSON](stress_repair.json) | 比较两种局部应力修正。轴向输入用全部横向模，额外的随机对照用实际三轴格点矩阵。 |
| [coherent_window](coherent_window.py) | [JSON](coherent_window.json) | 在 64 和 216 维单轴有限集体模型中检验时间平均、相干回路和脉冲误差。 |
| [paired_tests](paired_tests.py) | [JSON](paired_tests.json) | 直接解正弦插值方程并组装三维实矩阵，检查两位移的最优宽度、牺牲另一项的单项下降、非均匀宽度及数态乘积的四阶矩下界。 |
| [joint_window](joint_window.py) | [JSON](joint_window.json) | 在同一自由谱上检查三类残差的时间分辨率。将两种局部应力响应分别与实空间矩阵比较，再用同一时间窗作全部频率求和。 |

## 重要的输入区别

第 05 节采用三点周期、单位辛权重。标量的输入总激发数至多为 3，任一目标乘积至多四个升降因子，因此每个模式保留八档已足够。对角引力对照保留十二档，每个模式上动能与体积项相乘时至多九个升降因子，输入总数至多 2。所有中间输出均可保留，未按最终输入空间再次截去误差。

第 12 节的中心位移与交错自由频率沿用前份动力学附录的符号。第 14 至 19 节另取经第一谐波标定的近邻边能量。三类单谐波检查的涂抹分别为两个位移（常量与余弦）、两个时距（常量与余弦）、正弦位移与余弦时距。位移沿第一轴，频率为 1。第 18 节只检验混合一项的有限自旋读出。其有限自旋基态并非理想高斯真空，保留了不为零的均值。

第 22 至 25 节沿用第 14 节自由谱。为分离混合项中最先失效的部分，这里的轴向测试改用正弦位移和常量时距。三维小矩阵使用复指数作为线性组合基，实空间坐标中的转置为普通转置。轴向求和以两个横向波数绝对值的置换与反射重数计入所有模式，再利用第一轴正负转移对称性。每轴 1,023 个频率的数值对应格点模式的求和。

## 运行

在本文目录上一级执行命令。原始记录的入口绑定到 Windows ACCEL，输出须为尚不存在的路径。脚本使用彼此的函数，保留相对目录和 Python 断言。数据字段中的计时不含启动、导入、传输和排版，资源计数会随运行不同。

~~~text
python -B verification/triple_cell.py triple.new.json
python -B verification/spin_fields.py fields.new.json
python -B verification/clock_path.py path.new.json
python -B verification/whole_path.py whole.new.json
python -B verification/vacuum_bracket.py vacuum.new.json
python -B verification/three_brackets.py three.new.json
python -B verification/stress_repair.py stress.new.json
python -B verification/coherent_window.py window.new.json
python -B verification/paired_tests.py pairs.new.json
python -B verification/joint_window.py joint.new.json
~~~

在其它电脑上可直接使用标准库离线检查程序，也可读取数值函数并单独移植。复算应比较物理量与容差，不覆盖原始输出。上述计算不构成独立证明审查。
