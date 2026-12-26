# GravityNet · 引力弦网研究

**本系列在第 23 稿结束。** [最后一稿](studies/23-smeared-geometry/smeared-geometry.pdf)第 30 页区分三种长度读数，第 31 页汇总全系列的结果、前提与未解问题。[复验说明](REPRODUCE.md)保留逐项命令和失败对照。

**能否从局部弦的配对与更新中，推出同一把物质钟和完整的引力场方程？** 这里收录中文研究稿、计算程序、原始输出和失败案例。工作稿尚未经过独立同行评审。

## 续研附录 · 工作稿 24

| 研究稿 | 已得到的结果与适用范围 | 复验资料 |
|---|---|---|
| [三维约束、物质钟与固有长度 · 26 页](followups/24-canonical-gowdy/canonical-gowdy.pdf) | 在给定波段上检验三维经典约束。给出双环关系钟的基态制备与涨落度规上的端点测量。非线性演化会离开该波段。 | [程序、数据与失败对照](followups/24-canonical-gowdy/) |
| [从双环关系钟到复合体的引力响应 · 20 页](followups/24-clock-network/clock-network.pdf) | 将六个配对环、四个中继和几何写入同一静态哈密顿量。第 11 至 15 页给出基态选择条件，第 16 至 19 页检验结合能漏耦合。 | [两种低能谱求法](followups/24-clock-network/verification/) |
| [越带演化、约束传播与张量波 · 27 页](followups/24-constraint-flow/constraint-flow.pdf) | 对空间解析初值给出短时逐点约束界及强剪切失稳的修正。第 25 至 26 页用 GW150914 双台数据检验额外传播相位，限定模板内未见稳定的非零色散证据。 | [数据来源与噪声对照](followups/24-constraint-flow/verification/) |
| [从交换单元到正则场与有限时间读数 · 27 页](followups/24-exchange-fields/exchange-fields.pdf) | 交换能量选出两态和单个进度标记。第 20、21 节给出两种瞬时位移的误差下界。第 22 至 25 节推导平直自由标量的三类括号能共用多短的时间窗口。 | [程序、原始输出与下界检验](followups/24-exchange-fields/verification/) |

四篇合计 100 页，共附 38 份成功的远程计算记录，含两份复算。微观接触方式、局部更新次序和部分引力作用仍需给定。

在仓库根目录运行 `python -B followups/verify.py`。[统一检查程序](followups/verify.py)会离线核对全仓库清单，分别运行四篇的证据检查，再比对第二篇与第四篇共用的谱数据。此命令只需 Python 标准库，不会重新运行科学计算。

## 目前能推出什么

目前得到的是一条**有条件的重构路线**。给定三维正则度规及其动量，允许引力能依赖完整空间 Ricci 张量。在指定的可行初值族上要求局部更新相容，可把连续引力项限制到爱因斯坦形式及正则等价变换。[第十一稿](studies/11-ricci-rigidity/)给出矩阵证明。[第十五稿](studies/15-local-probes/)给出一种局部检验，每个小区用同一组四个探针读取剩余流。[第十六稿](studies/16-local-order/)改用实际相交的更新次序，在全部时钟读数上检验相容性。

[第二十稿](studies/20-loop-geometry/)以两臂闭环、方向读出和重连构造了一种几何与共轭相位的微观实现。它仍指定了图的三维组织、读出规则和作用形式。普适物质耦合、低能初值的自然选择以及固定空间体积内的高频量子动力学仍未解决。**没有得到固定物理量子尺度下的完整量子引力。**

**有限网格的边界**　[第十九稿](studies/19-band-closure/)给出一族有限作用范围的规则。每轴匹配到 B、每个扰动和测试函数每轴只含零模与正负一次波数时，三个积分括号的振幅误差至少到 2B−1 阶为零。第 2B 阶存在明确非零反例。增加 B 需要加宽作用范围。这条结论只针对所列正则生成元及匹配范围。

## 从哪里开始

- 想看原始设想与失败案例，可先读 [01](studies/01-network/)、[03 的勘误](studies/03-time-origin/notes.md) 和 [09 的斜向失稳](studies/09-wave-spectrum/)。
- 想核对等效原理与观测，先看 [02 的数据来源](studies/02-equivalence/sources.md)，再看 [10 的束缚态反例](studies/10-joint-reconstruction/) 和 [17 的物质源](studies/17-matter-source/) 第 13 至 19 页。
- 想核对场方程，建议从 [11](studies/11-ricci-rigidity/) 第 2 至 5、10 至 16 页开始，配合 [13](studies/13-clock-noise/) 的周期标量初值与 [15](studies/15-local-probes/) 的第 2 至 7、16 至 21 页。
- 想核对局部量子模型，按 [03](studies/03-time-origin/) 的交换规则、[12](studies/12-local-histories/) 的开放记录、[14](studies/14-static-selection/) 的静态回路、[15](studies/15-local-probes/) 的两轨道开关和 [16](studies/16-local-order/) 的逐时检查阅读。

## 阅读路线

| 工作稿 | 主要问题 | 代码与数据 |
|---|---|---|
| [01 从弦的配对到空间几何 · 26 页](studies/01-network/gravity-net.pdf) | 配对能否产生吸引？能否从同一组路径读出钟速与空间度规？ | [格点、路径、波包与能隙](studies/01-network/verification/) |
| [02 固有长度、自由落体与引力波 · 18 页](studies/02-equivalence/equivalence-waves.pdf) | 固有尺度能否消去组成依赖？真实引力波事件对色散有哪些约束？ | [等效原理与观测核验](studies/02-equivalence/verification/) |
| [03 共同钟的局部量子构造 · 20 页](studies/03-time-origin/time-origin.pdf) | 交换、交替路径与共振能否产生相同钟速？量子跃迁是否也能共用时标？ | [谱检验与反例](studies/03-time-origin/verification/) |
| [04 从约束传播到非线性引力 · 18 页](studies/04-field-dynamics/field-dynamics.pdf) | 一支标量和局部约束的保持条件能在多大范围内确定引力动力学？ | [符号推导、三维括号与非线性波](studies/04-field-dynamics/verification/) |
| [05 交换单态与动态链路 · 22 页](studies/05-quantum-links/quantum-links.pdf) | 怎样让两次局部推进同时推动物质和几何？ | [方环、剪切与交错取样](studies/05-quantum-links/) |
| [06 局部时间推进何时成为约束 · 24 页](studies/05-quantum-links/constraint-states.pdf) | 多个局部约束是否存在共同量子态？ | [严格反例和半经典波包](studies/05-quantum-links/verification/) |
| [07 有限时间与关系钟 · 18 页](studies/07-relational-evolution/relational-evolution.pdf) | 不输入未来的波形，用局部方环能否独立演化？ | [双极化、内钟与切片检验](studies/07-relational-evolution/) |
| [08 局部更新与共同时间 · 18 页](studies/08-autonomous-clock/autonomous-clock.pdf) | 如何在同一局部哈密顿量中表示更新、相位检查与近似历史？ | [联合谱与三档边记录](studies/08-autonomous-clock/) |
| [09 斜向引力波暴露的高频失稳 · 24 页](studies/09-wave-spectrum/wave-spectrum.pdf) | 为什么沿轴成功的原始方环仍然失稳？交错角点能修复哪一阶？ | [极点、自由引力子与新演化](studies/09-wave-spectrum/) |
| [10 引力与物质的联合重构 · 30 页](studies/10-joint-reconstruction/joint-reconstruction.pdf) | 不预设自由标量时，哪些物质共用光锥？结合能何时也有惯性？ | [标量、电磁、束缚体与下落轨迹](studies/10-joint-reconstruction/) |
| [11 完整空间曲率的重构 · 27 页](studies/11-ricci-rigidity/ricci-rigidity.pdf) | 允许不共轴的 Ricci 与动量，还能推导二次动能吗？ | [余子式、退化分支与多场检验](studies/11-ricci-rigidity/) |
| [12 开放记录与角点演化 · 22 页](studies/12-local-histories/local-histories.pdf) | 不给全网预排更新次序，记录代价如何随规模变化？ | [传播能隙与修正后的几何联合计算](studies/12-local-histories/) |
| [13 共同钟的噪声判据 · 21 页](studies/13-clock-noise/clock-noise.pdf) | 能否用同一时刻的量子制备区分两个不相容的局部推进？ | [方差、泊松矩阵与周期参照](studies/13-clock-noise/) |
| [14 静态闭路与几何选择 · 24 页](studies/14-static-selection/static-selection.pdf) | 能否在同一个静态局部算符中选择初始涨落和实现条件历史？ | [移动标记、全标签变分与联合谱](studies/14-static-selection/) |
| [15 四个局部探针 · 26 页](studies/15-local-probes/local-probes.pdf) | 如何逐区读取约束流，让各区在同一段历史上检查初值？ | [三维直接变分、边公式与双轨道记录](studies/15-local-probes/) |
| [16 局部推进的次序差 · 26 页](studies/16-local-order/local-order.pdf) | 能否不用启动段，直接在每个位置和每一行历史上检查相容性？ | [局部能量流、重复相位与四位置联合谱](studies/16-local-order/) |
| [17 从物质到引力源 · 26 页](studies/17-matter-source/matter-source.pdf) | 如何从实际物质能量得到守恒应力？这种动量能否延伸到真实散射？ | [度规变分、静态引力、四波共振](studies/17-matter-source/) |
| [18 由散射激发引力波 · 22 页](studies/18-radiating-matter/radiating-matter.pdf) | 物质自相互作用如何激发两种张量波？不同物质的引力倍率如何联系？ | [全局平移、受迫波、实场演化与软极限](studies/18-radiating-matter/) |
| [19 有限模板的约束闭合 · 30 页](studies/19-band-closure/band-closure.pdf) | 能否保留有限个邻点，又把三类约束做到任意预定的低波数展开阶数？ | [谱因子、真实括号、首个失败系数与斜向演化](studies/19-band-closure/) |
| [20 闭弦的形状与重连 · 28 页](studies/20-loop-geometry/loop-geometry.pdf) | 能否只用闭弦选路和重连实现六个局部几何变量、传播系数与共同钟？ | [729 种几何、两种编码与联合谱](studies/20-loop-geometry/) |
| [21 静止态里的物质时间 · 24 页](studies/21-stationary-time/stationary-time.pdf) | 一个端点怎样校准均匀几何和物质链？严格零态怎样给出条件振荡？ | [端点间距、平滑核、剪切与双钟](studies/21-stationary-time/) |
| [22 非均匀切片与引力波 · 24 页](studies/22-causal-waves/causal-waves.pdf) | 有空间传播时，哪些局部推进可以严格交换？怎样重建纵向几何？ | [光锥更新、因果切片、双极化与量子代价](studies/22-causal-waves/) |
| [23 固有长度与量子几何读数 · 32 页](studies/23-smeared-geometry/smeared-geometry.pdf) | 哪些测量在固定量子尺度下有界？固有距离、中心定位和取指数分别有什么限制？ | [有限窗口、量子涨落、四粒子与正长度](studies/23-smeared-geometry/) |

## 关键证据与限制

**引力与惯性。** 临界三维路径和在规定的边界能量读法下产生远距核。单源可得到各向同性坐标下的 Schwarzschild 外部形式。两个有相同内部长度分布的复合体仍可能有不同的质心色散，固定固有长度与共同钟不足以证明普适自由落体。

**引力波。** [09](studies/09-wave-spectrum/) 找到原始方环的斜向高频增长极点，限制了 05 至 08 的光滑、短时间结论。新交错角点在自由阶得到两个稳定张量分支，一般有限格距上的非线性约束仍有失配。[02](studies/02-equivalence/) 重组了 [LVK 公开数据](https://doi.org/10.5281/zenodo.21403342) 的 83 个事件。四次色散项与零相容，格距推断依赖方向、物理定标和先验。数据没有确认弦网或单个引力子。

**物质源与引力交换。** [17](studies/17-matter-source/) 从角点变分找出缺失的对角修正，得到平直自由场上的守恒应力。共同耦合并按牛顿常数标定后，单次自旋二交换产生远距离吸引。加入同点四次势后，具体的低波数共振阻碍原有动量的可微延拓。高精度差分能减小这一偏差。

**相互作用与辐射。** [18](studies/18-radiating-matter/) 通过空间快速衰减的滤波，在内区间保留普通的连续平移和真实的四次散射。两个非零极化可由独立的受迫演化复算。低频规范条件只把能交换动量的物质通道联系起来。滤波不具有严格的有限支撑，过渡区还有洛伦兹变换反例。

**共同时间。** [03](studies/03-time-origin/) 在耦合到同一交换机制的物质项上得到共同倍率，量子跃迁仍会区分算符次序。[06](studies/05-quantum-links/constraint-states.pdf) 保留了一个精确无解反例。[12](studies/12-local-histories/) 给出控制条件历史的传播强度界。[14](studies/14-static-selection/) 和 [15](studies/15-local-probes/) 的正向结果限于有余量的解析初值和受控短时间。谱带中存在合适向量并不保证任意指定历史都有唯一静止本征态。

**严格零态。** [21](studies/21-stationary-time/) 只在齐次约化中给出两个不同的结果。匹配的开链和一个端点接触可选出唯一的静态关联。加入各向异性及周期物质钟后，简并的精确零态可以给出条件酉演化，正反时间方向仍然都允许。

**非均匀几何。** [22](studies/22-causal-waves/) 在 Gowdy 面积时间约化中给出单极化的正则传播、精确切片量子输运和概率界。双极化的新规则在经典层面满足路径一致性，但不属于一类常见的变分作用。固定量子尺度下，保留两种交错自由度的裸正平方有发散下界。

**有限几何读数。** [23](studies/23-smeared-geometry/)在单极化约化模型中给出有限光程和指定平滑权重的二阶矩控制，也展示锐定位中心及未经预平滑的等时二次长度展开会发散的例子。在先平滑场、选择高斯参考和满足半径条件时，可以构造有有限二阶矩的正指数。尚未建立随量子度规自身改变的通用固有长度算符。

**引力场重构。** [04](studies/04-field-dynamics/) 的谱函数假设在 [11](studies/11-ricci-rigidity/) 中放宽到不共轴的动量与 Ricci 矩阵。限制仍包括无独立动量和曲率导数、标准辛形式及足够丰富的可达初值。[10](studies/10-joint-reconstruction/) 的非线性物质说明，即使约束相容，各背景上的物质声锥仍须另行检验。

## 复现

[复现说明](REPRODUCE.md) 列出运行环境、输入依赖和逐项命令。[观测来源与致谢](studies/02-equivalence/sources.md) 说明公开数据的许可及处理。本仓库包含派生结果与数据清单，原始逐事件网格由 LVK 分发。

```bash
python -B verify.py
```

该命令只检查文件完整性、依赖哈希及数据清单的一致性。完整计算须按复现说明在新目录运行。数值检验的范围限于写明的输入。

## English overview

GravityNet explores a string-network ansatz for gravitational binding, redshift and low-energy tensor propagation. The Chinese manuscripts include derivations, numerical experiments and counterexamples. The identification of boundary counts with energy and the effective dynamical laws are model assumptions. The observational study recombines public one-dimensional likelihoods. It does not fit detector strain or claim a discovery. These are working papers.

## 权利说明

原始研究文字与代码没有另行指定开放许可。第三方资料适用其来源声明。引用数据时请标明 LVK 及对应版本。
