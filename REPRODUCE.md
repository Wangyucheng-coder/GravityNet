# 复现与核对

本仓库的 `studies/*/verification/` 同时保存脚本和参考结果。复算时把所需脚本复制到新的空目录，在那个目录中运行。原始脚本会保护同名结果。下面使用 Bash 举例，也可在 Windows 上复制后逐条运行相同的 Python 命令。

环境基准为 CPython 3.9.13、NumPy 2.0.2、SciPy 1.13.1、SymPy 1.13.1、psutil 7.2.2。版本列在 [requirements.txt](requirements.txt)。请保留 Python 断言。脚本中的计时和资源采样仅作运行记录，复验时应比较相应物理量及判据。

## 01 配对、几何与局部量子更新

从仓库根目录开始。

```bash
mkdir -p runs
work=$(mktemp -d runs/first.XXXXXXXX)
cp studies/01-network/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B check_v2.py &&
  python -B paths.py &&
  python -B geometry.py &&
  python -B wave.py &&
  python -B gap.py &&
  python -B stopped.py &&
  python -B centered.py &&
  python -B interaction.py
)
```

- `check_v2.py` 计算有限格点的约束、频谱、守恒源响应和静力积分。`paths.py` 使用它输出的 `checks.json`。
- `geometry.py`、`wave.py` 是非线性约束及有限波包算例。`gap.py`、`stopped.py` 检验能隙与边界能量。`interaction.py` 依赖 `centered.py` 和 `centered.json`。
- `check.py` 仅保留作数值失败对照。极大自变量上的特殊函数在原环境下出现非数值，第二版加入大参数展开和独立积分核验。

## 02 等效原理与引力波

前 3 个脚本不需要网络。随后 `lvk.py` 通过 HTTPS 分段选择 [LVK 公开数据](https://doi.org/10.5281/zenodo.21403342) 内的 249 份一维网格，查验长度和 CRC32。成功依赖服务器支持 Range 请求。软件不会执行外部压缩包中的代码。

```bash
mkdir -p runs
work=$(mktemp -d runs/second.XXXXXXXX)
cp studies/02-equivalence/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B equivalence.py &&
  python -B clock.py &&
  python -B radiation.py &&
  python -B lvk.py a4 a0 mg &&
  python -B dispersion.py &&
  python -B mass.py &&
  python -B gridcheck.py &&
  python -B tests.py
)
```

复核时将生成的三个 manifest 与参考清单逐项比较。原始网格由 LVK 提供，本仓库只保存文件清单和派生结果。A4、A0、mg 三条路线共享 83 个事件，不能将三个通道当独立实验。具体来源和授权见 [sources.md](studies/02-equivalence/sources.md)。

## 03 普适时间

只将 `studies/03-time-origin/verification/` 中的全部 Python 源文件复制到新的空目录。保留 `paths_core.py` 和 `relay_core.py`。`ports.py` 还会导入 `exchange.py`。进入该目录后运行以下命令。

```bash
python -B rigidity.py
python -B pencil.py
python -B recovery.py
python -B resonance.py
python -B history.py
python -B marked_fixed.py
python -B coupling.py
python -B rotor.py
python -B field.py
python -B krylov.py
python -B exchange.py
python -B unified.py
python -B ports.py
```

早期试算曾低估梯度恢复的时间尺度，正式入口为 `recovery.py`。标记递推的正式入口是 `marked_fixed.py`，已补全标准库导入。早期失败版本不作为公开复验入口。

末三项分别核验有限交换扇区、连续权重中继和双元胞。exchange 的 432 维小模型和 ports 的 1728 维模型求完整本征值，六色模型只核对逐通道作用与能隙下界。unified 的 768 维矩阵提取最低九个本征对，用来构造八维低能带和上方带间距。

## 04 非线性引力场

```bash
mkdir -p runs
work=$(mktemp -d runs/fourth.XXXXXXXX)
cp studies/04-field-dynamics/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B jets.py &&
  python -B closure.py &&
  python -B spatial.py &&
  python -B gowdy.py
)
```

四个入口共用 `fd.py`，可在同一个新目录独立运行。jets 对显式初值和多项式条件作符号核验。closure 取 16 组非解初值，输出相对二范数残差。spatial 直接变分三维离散哈密顿量，报告除以坐标体积的积分差绝对值。gowdy 从九张度规切片重建四维 Ricci 张量，报告最大分量绝对值。三种误差的定义不同。

## 05–06 动态链路与量子约束

在前述环境上另需安装 [PyTorch](https://pytorch.org/)。记录版本为 2.5.1+cu121，只使用 CPU，双精度且单线程，后缀不表示计算需要显卡。建议预留至少 6 GiB 可用内存。各项可独立运行，三个公共模块都应一起复制。

```bash
mkdir -p runs
work=$(mktemp -d runs/links.XXXXXXXX)
cp studies/05-quantum-links/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B plaquette.py &&
  python -B filtering.py &&
  python -B staggered.py &&
  python -B quantum.py &&
  python -B enclosure.py &&
  python -B mattercheck.py &&
  python -B packets.py
)
```

- `fd.py` 管理输出与基础环境，`link_core.py` 定义经典方环，`quantum_core.py` 定义有限算符。mattercheck 复用 enclosure 的定点运算。
- 严格证书实质是整数不等式。浮点伪逆只提供一个候选左逆。不同线性代数库可能给出不同的候选、误差分数和适用区间。请核对每个不等式实际通过的范围，不能只比较 JSON 字符串。
- 复核两份稿件共用的配图时保留 plaquette.json 和 packets.json。其他研究步骤不读取这些参考数据。

## 07 有限演化与切片

使用与第五稿相同的 CPU 版 PyTorch 运算。将第七稿的所有脚本复制到同一空目录。evolution_core 保留通量、两个有向旋转和标量的自动微分。wave_reference 使用独立的面积时间方程、谱导数与解析标量波。

```bash
mkdir -p runs
work=$(mktemp -d runs/evolution.XXXXXXXX)
cp studies/07-relational-evolution/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B evolve.py &&
  python -B ripple.py &&
  python -B slicing2.py
)
```

slicing2 是双极化读数的正式入口，保留单极化半对数比作为负对照。ripple 的逐列线性插值与 slicing2 的时间样条及交叉时刻求导不同。只在各自的定义下比较误差。

## 08 静态生成元与时间记录

```bash
mkdir -p runs
work=$(mktemp -d runs/clock.XXXXXXXX)
cp studies/08-autonomous-clock/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B autonomous.py &&
  python -B edgeclock.py
)
```

两份脚本不需 PyTorch。第一份枚举固定巡回的合法路径，求联合算符的低端本征对。第二份穷举平坦边记录和冻结反例，检查多种更新次序与一处累计记录。两份实验均保持三点量子几何的原始截断，不从输入文件导入任何预先算好的时间历史。

## 09 斜向谱与交错角点

本章使用与第五稿相同的 CPU 双精度 PyTorch 环境。复制依赖时保留 filtering、link_core、wave_reference 以及 corner。前两者与第五稿、参考波演化与第七稿保持字节一致。pole2 为正式符号入口，以逐项展开的矩阵递推取代超时的早期实现。regular2 已修复局部变量遮蔽位置掩码名称的问题。

```bash
mkdir -p runs
work=$(mktemp -d runs/modes.XXXXXXXX)
cp studies/09-wave-spectrum/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B modes.py &&
  python -B pole2.py &&
  python -B regular2.py &&
  python -B cornergowdy.py &&
  python -B quantwave.py
)
```

前两项检验原始方环。其后两项才是新模型。quantwave 中的量子化对象是约束约化后的独立物理振子。实验格距界的换算沿用第二稿记录，未执行另一轮应变拟合。

## 10 联合重构和束缚态

```bash
mkdir -p runs
work=$(mktemp -d runs/joint.XXXXXXXX)
cp studies/10-joint-reconstruction/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B joint.py &&
  python -B maxwell.py &&
  python -B dimer.py &&
  python -B soliton.py &&
  python -B fall.py &&
  python -B tidal.py
)
```

本节不需要 PyTorch。joint 和 maxwell 检查符号式，dimer 检查相对坐标谱和耦合修补，soliton 求三维径向定态。fall 与 tidal 直接演化一维场，后者复用前者的初始轮廓。给定外场与自洽引力演化分开解释。全部脚本保留断言。

## 11 完整 Ricci 张量与物质主部

```bash
mkdir -p runs
work=$(mktemp -d runs/ricci.XXXXXXXX)
cp studies/11-ricci-rigidity/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B cofactor.py &&
  python -B slab.py &&
  python -B shift.py &&
  python -B boost.py
)
```

其中 shift 需要 PyTorch，在 CPU 上用双精度对非对角三维格点求一阶与二阶变分。slab 使用三个仿射标量梯度和一个纯能量通道核对错误分支，数值初值与单标量局部存在性证明分开。cofactor 与 boost 分别用符号矩阵和带符号连通分量核查代数关系。它们不会自动验证所有函数空间或边界假设。

## 12 开放进度链和量子角点

```bash
mkdir -p runs
work=$(mktemp -d runs/record.XXXXXXXX)
cp studies/12-local-histories/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B transport.py &&
  python -B productcheck.py &&
  python -B localclock.py &&
  python -B cornerclock.py
)
```

前两项检查开放链的整数转移、比较界与传播间距。localclock 使用小型二态诊断及原始三点几何。cornerclock 在新角点的 27 个度规构型中构造真实有序旋转。最后一项需 CPU PyTorch 及至少 6 GiB 可用内存。该小截断没有模拟极大的联合半经典尺度。

## 13 共同涨落与整体周期初值

```bash
mkdir -p runs
work=$(mktemp -d runs/noise.XXXXXXXX)
cp studies/13-clock-noise/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B visibility.py &&
  python -B witness.py &&
  python -B rods.py &&
  python -B unknown.py &&
  python -B probegrid2.py &&
  python -B refine.py
)
```

最后两项按顺序运行。refine 复用前一项的实际输出，重复 16³ 并检验输入哈希。请预留 9 GiB 以上可用内存。脚本只使用 CPU，36³ 档按当时内存余量决定是否执行。probegrid2 的 satisfied 为 false 是保留的 24³ 精度诊断，不属于程序中断。三维数据只报告局部生成元的经典导数与线性波包界。真正的有限量子对脉冲另见 visibility。

## 14 静态移动标记

```bash
mkdir -p runs
work=$(mktemp -d runs/selection.XXXXXXXX)
cp studies/14-static-selection/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B walker.py &&
  python -B modesum.py &&
  python -B joined.py
)
```

walker 和 joined 使用有限复数矩阵。modesum 需要 PyTorch，在 CPU 上计算一个方向变化的周期背景和全部可分辨的实 Fourier 探针。等权与平滑权重是两组不同的测试。复验时不要把能量上界、直接求出的最低能量和半经典下确界混为同一组输出。

## 15 四个局部探针

```bash
mkdir -p runs
work=$(mktemp -d runs/local.XXXXXXXX)
cp studies/15-local-probes/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B prefix.py &&
  python -B front.py &&
  python -B boxes.py &&
  python -B curvedbox.py
)
```

前两项用整数检查记录转移，front 还校验自由图的低端谱。后两项使用 PyTorch 2.5.1 的 CPU 双精度自动微分，单线程运行，启动时需至少 6 GiB 可用内存。boxes 对三维活动区内的四组脉冲作变分，另用平直边公式核对。curvedbox 保留外部模板缓冲，20 点仅指每侧内部网格。输出中的半迹范数是单个小区未乘体积的读数。完整量子历史的极限依据解析估计。

## 16 局部推进的次序差

```bash
mkdir -p runs
work=$(mktemp -d runs/order.XXXXXXXX)
cp studies/16-local-order/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B bond.py &&
  python -B echo.py &&
  python -B ring.py
)
```

bond 使用 PyTorch 2.5.1 单线程 CPU 双精度。需至少 6 GiB 可用内存，脚本每个样本前检查累计运行时间。周期细分数为 512 时仅计算有限邻域，与完整 512³ 仿真有区别。echo 逐次执行量子门并在 64 档用稠密矩阵对照。ring 对四个检查对的联合谱作对称分块，并在 24 档另算完整异色空间。后两项只依赖常规数值包，均需至少 2 GiB 可用内存。较慢的电脑可在单独副本中调整时间保护阈值，改动会改变结果中的脚本哈希。

## 17 从物质到引力源

```bash
mkdir -p runs
work=$(mktemp -d runs/source.XXXXXXXX)
cp studies/17-matter-source/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B stress.py &&
  python -B vertex.py &&
  python -B staticpole.py &&
  python -B collide.py
)
```

stress 使用 PyTorch 双精度直接变分，启动时需至少 4 GiB 可用内存。其余三项需 2 GiB。vertex 保留半格分量的跨区相位，staticpole 导入其中的同一个应力式，并用两种数值积分检查裸格点核。collide 用 68 位十进制计算动量差，以双精度矩阵独立计算四个不同模式之间的一阶跃迁。四次势在 stress 中用 g/4，在 collide 中用 λ/4!，换算关系为 λ=6g。除预定的无量纲样例外，数值不得直接解释成天体观测。

## 18 由散射激发引力波

```bash
mkdir -p runs
work=$(mktemp -d runs/radiation.XXXXXXXX)
cp studies/18-radiating-matter/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B plateau.py &&
  python -B radiate.py &&
  python -B realwaves.py &&
  python -B softlimits.py
)
```

均为单线程 CPU 计算，最大可用内存门槛为 3 GiB。radiate 用两种时间容差求零初始修正下的受迫物质和张量响应。realwaves 计算全部活跃实场，四次势的力用去混叠变换直接求得，报告原差与两次细化后的差。softlimits 同时保留未缩放的 TT 相减误差、缩放误差以及对角差的高精度检查。原始报警的原因和验证见第 17 页。plateau 和 radiate 都是 realwaves 的代码依赖。

## 19 有限模板与约束误差阶数

```bash
mkdir -p runs
work=$(mktemp -d runs/band.XXXXXXXX)
cp studies/19-band-closure/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B stencil.py &&
  python -B calibrate.py &&
  python -B bracket.py &&
  python -B sharp.py &&
  python -B survive.py &&
  python -B oblique.py &&
  python -B jointwave.py
)
```

模板和首个失败系数采用 mpmath 1.3.0、150 位十进制。实际三维正则变分使用 PyTorch 2.5.1 的 CPU 双精度。逐项执行，最大可用内存门槛 8 GiB。pathmesh 定义作用，stencil 核验有限系数。bracket 记录全部左右端，不只保留通过的样例。oblique 先核对三维网格与精确平移约化，再推进斜向解。jointwave 在 40³ 上直接使用当地的四次势，没有滤掉未匹配的高谐波。各自的时间保护在脚本中给出。

## 20 闭弦的形状与重连

```bash
mkdir -p runs
work=$(mktemp -d runs/loops.XXXXXXXX)
cp studies/20-loop-geometry/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B ringbits.py &&
  python -B shape20.py &&
  python -B wallcode.py &&
  python -B tangent.py &&
  python -B localphase.py &&
  python -B guard20.py &&
  python -B stringcell.py
)
```

这些脚本使用 NumPy 和 SciPy，单 CPU 线程，启动时检查至少 3 GiB 可用内存。ringbits 从未约化的边矩阵开始。shape20 穷举每束两朵可重连环的六维占据。wallcode 核验另一种相邻更新的顺序编码。tangent 比较两种不同的迹读出。localphase 和 guard20 只测试单束的局域化与多余分支。stringcell 检查边空间嵌入，求合法低能扇区内的矩阵。它没有数值对角化 61,440 维全空间。

## 21 静止态里的物质时间

```bash
mkdir -p runs
work=$(mktemp -d runs/stationary.XXXXXXXX)
cp studies/21-stationary-time/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B equalchain.py &&
  python -B endgap.py &&
  python -B relfilter.py &&
  python -B timelike.py &&
  python -B clockpair.py
)
```

使用单线程 CPU，启动时检查 3 GiB 可用内存。请将 stencil、ringbits 和 stringcell 等依赖一起复制。endgap 的小端权重按 96 位十进制重算，不把双精度下分辨不了的本征值解释为新零模。relfilter 对小矩阵直接求谱，大矩阵使用推导出的离散逆核。timelike 的占据表涉及极大整数，波函数按逻辑坐标存储。clockpair 的稀疏边矩阵与另一组双钟试验是两个例子。

## 22 非均匀切片与引力波

```bash
mkdir -p runs
work=$(mktemp -d runs/causal.XXXXXXXX)
cp studies/22-causal-waves/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B diamond22.py &&
  python -B physicalcut.py &&
  python -B cutgraph.py &&
  python -B finitecut.py &&
  python -B polarq.py &&
  python -B pairnoise.py
)
```

使用单线程 CPU、NumPy 和 SciPy，至少 3 GiB 可用内存。diamond22 和 physicalcut 比较有限网格与解析时空。cutgraph 与 finitecut 分别核对记录切片和有限振子酉门。polarq 的正则对通过线性辛矩阵计算。pairnoise 构造一份达到正平方下界的协方差，不对无限维空间做直接对角化。

## 23 固有长度与量子几何读数

```bash
mkdir -p runs
work=$(mktemp -d runs/geometry.XXXXXXXX)
cp studies/23-smeared-geometry/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B movingvac.py &&
  python -B smearwave.py &&
  python -B chiralcurr.py &&
  python -B resolution.py &&
  python -B rodwindow.py &&
  python -B endpoint23.py &&
  python -B center23.py &&
  python -B volume23.py &&
  python -B positive23.py &&
  python -B majorant23.py &&
  python -B fockcheck.py
)
```

所有入口使用单线程 CPU。启动时检查至少 3 GiB 可用内存，依赖 NumPy、SciPy 和 psutil。movingvac 直接递推光锥场和独立的振子混合。smearwave 与 endpoint23 比较两类时间和空间端点补偿。chiralcurr 另用瞬时参考检验手征真空收缩。resolution、rodwindow、center23 分别处理坐标宽度、实际固有距离以及对测量窗口的几何一阶变分。volume23 使用连续 Hankel 模，按四粒子子空间区分三类观测。positive23、majorant23 和 fockcheck 的普通指数使用先平滑的基本场与指定参考态。直接的三模检查保留了两档时缺少同模双量子的方差。各小节取的归一化、真空与测量顺序有区别，请按稿内对应定义比较。

## 文件身份

在仓库根目录运行 `python -B verify.py`。该工具仅使用标准库。它读取 SHA-256 清单、结果文件的来源哈希和逐事件文件名，不执行科学计算。

为去掉机器标识，公开版 `lvk.py` 的模块说明删去了一句与计算无关的话。两份脚本的可执行语法树相同。参考结果保留原样，引用的是计算时的原始哈希。校验器仅对这一对已审查过的哈希例外作显式映射。数据、科学计算结果和其余程序无需这项映射。代码和输出中的版本、计时及数值残差保留用于复验。

## 研究稿

各目录已提供独立 PDF。重新排版需要 ReportLab、可用的中文字体和 XeLaTeX。图形脚本按原有 Windows 字体目录设置。其它平台可相应替换字体和 ctex 字体集。先在工作稿目录运行 `python -B figures.py`，再用 XeLaTeX 排版同目录的 TeX 源码两次。原始参考 JSON 应留在各自的 verification 目录。
