# GravityNet · 引力弦网研究

**一个可检验的候选模型**。如果只有通向远处的弦端贡献边界质量，两物体之间的配对会怎样改变结合能、钟速和物体的自由落体？

本仓库汇集中文研究工作稿、数值代码和可复核的结果。研究尚未经过独立同行评审。端点统计、连续几何和量子传播之间仍有额外假设，未从一个微观哈密顿量推出完整的量子引力。

**当前判断**　[第九稿](studies/09-wave-spectrum/)找到了原始方环的斜向高频增长极点。第五至八稿的光滑、短时间和限定谱带结论不能扩展为全谱稳定性。新交错角点模型修复自由传播与首阶括号，一般有限格距上的非线性约束仍未精确闭合。[第十稿](studies/10-joint-reconstruction/)给出固定固有尺度仍不足以保证复合体普适自由落体的反例。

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

**阅读建议**　关注微观机制可从第三稿第 5、6、14 至 18 页开始，并参看[勘误](studies/03-time-origin/notes.md)。关注引力场动力学可先读第四稿第 3 至 10 页，再看第十一稿第 2 至 5、10 至 16 页和第 25 页的独立初值证明。第一稿第 4、5、13、15 页介绍原始物理图像，第二稿第 7、8、11、13 页讨论等效原理与观测。

## 已得到的结果和边界

- 临界三维路径和给出远距离核。在规定的边界能量读法下，配对数的方差决定了两体结合能对距离的响应。单源时钟与导通率读出与各向同性坐标下的 Schwarzschild 外部形式相符。多源一般不能保持静止。
- 固定固有尺度能消除第二稿指定试探模型中内部权重的静态组成差异。第十稿的束缚态表明，即使内部长度分布相同且共同钟作用于全部结合能，仍需独立核查质心色散和内部应力。
- 在 [LVK 公开数据](https://doi.org/10.5281/zenodo.21403342) 的 83 个事件上，复核了四次色散与引力子静质量的单参数检验。四次项与零相容。格距界依赖物理格距、方向、时间步和先验。实验没有确认弦网或单引力子。
- [第三稿](studies/03-time-origin/) 在两个有限交换元胞上以归一化跃迁振幅实现连续权重。每个接入该机制的局部物质项在不变扇区内精确共享倍率。两个静态钟速相同的源构型，其量子跃迁仍可依赖算符次序。
- [第四稿](studies/04-field-dynamics/) 在正则空间度规、局部标量约束、光滑谱函数和一支最小耦合无质量标量的限制下，由局部初值的约束传播得到爱因斯坦形式。双源剪切、非对角三维括号和双极化波提供独立检验。微观模型尚未导出这些前提。
- 第五稿用交换单态控制四边环两个方向的标记，在已指定的正则、形状和标定条件下恢复第四稿的连续生成元。未修补的有限格点会给出假曲率。交错取样的二次式在第九稿推广到另一个非线性生成元。
- 第六稿发现一个严格的三元胞无解反例。用不同的截断和联合半经典极限，可构造约束残差趋零的低能方向。详见[两稿的检验范围](studies/05-quantum-links/)。
- 第七稿给出解析背景下的短时间条件估计，用独立的标量波参照和两种时间切片测试原始方环。离散几何的演化实验是经典计算，不能当作整个多点量子系统的模拟。
- 第八稿让每条邻边记录三档相对进度，构造一个没有预设全网操作次序的静态哈密顿量。给定轨道对应的低能带向量与严格静止的本征态分别讨论。零绕数、能量尺度、局部维数增长及交换规则尚是构造条件。

- 第九稿用精确多项式确认原始方环在特定斜向不稳定。新模型的两个自由张量分支与标量共用低能光锥。固定物理格距时仍有色散，单个引力子未被实验证实。
- 第十稿的未知标量可留下非共锥分支。两个独立相加的通道与单支的动量梯度可分条件合用时，才同时固定二次动能。连续自束缚场的内部应力抵消是试体极限的正向机制。

- 第十一稿允许引力能任意光滑地依赖空间 Ricci 张量和动量矩阵，不要求它们对易。限定为局部正则约束且所有指定初值都可传播时，只允许共同重参数化及正则动量平移后的爱因斯坦形式。运动学变量和局部初值的可实现性仍须从弦网解释。

- 第十二稿以开放近邻路径保存三档边差，取消对记录绕数扇区的选择。若只控制每个累计读数的条件向量，传播强度充分界相对顶点数和计数容量为多项式。空间量子化的开销仍可很大。

- 第十三稿把可见度的首阶共同压缩代价与泊松矩阵联系起来。以四支独立周期标量构造可行初值族，在规定的函数与制备类别下检验低噪声条件。

- 第十四稿将共同压缩条件写成带移动标记的局部正项。低能初值可用性是输入，平滑时距相容是必要条件。给定解析解和允许的联合尺度，修正的角点模型有条件历史的试探构造。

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
