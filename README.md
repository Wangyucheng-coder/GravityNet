# GravityNet · 引力弦网研究

**一个可检验的候选模型**。如果只有通向远处的弦端贡献边界质量，两物体之间的配对会怎样改变结合能、钟速和物体的自由落体？

本仓库汇集中文研究工作稿、数值代码和可复核的结果。研究尚未经过独立同行评审。端点统计、连续几何和量子传播之间仍有额外假设，未从一个微观哈密顿量推出完整的量子引力。

## 阅读路线

| 工作稿 | 主要问题 | 代码与数据 |
|---|---|---|
| [01 从弦的配对到空间几何 · 26 页](studies/01-network/gravity-net.pdf) | 配对能否产生吸引？能否从同一组路径读出钟速与空间度规？ | [格点、路径、波包与能隙](studies/01-network/verification/) |
| [02 固有长度、自由落体与引力波 · 18 页](studies/02-equivalence/equivalence-waves.pdf) | 固有尺度能否消去组成依赖？真实引力波事件对色散有哪些约束？ | [等效原理与观测核验](studies/02-equivalence/verification/) |
| 03 普适时间的微观起源 | 局部动作、交替路径和轮换路由能否产生统一时间？ | [时间起源核验](studies/03-time-origin/verification/) |

**建议先读**第一篇第 4、5、13、15 页以及第二篇第 2、7、8、11、13 页。第三部分先读 `README.md` 和 `notes.md`。各篇 PDF 同目录提供可编辑的 TeX 源文件。

## 已得到的结果和边界

- 临界三维路径和给出远距离核。在规定的边界能量读法下，配对数的方差决定了两体结合能对距离的响应。单源时钟与导通率读出与各向同性坐标下的 Schwarzschild 外部形式相符。多源一般不能保持静止。
- 固定固有尺度消去了试探体内部权重的静态组成差异。要得到普适自由落体，还需要说明为什么同一只钟会作用于包括重连能在内的全部内能，以及低能传播速度为什么相同。
- 在 [LVK 公开数据](https://doi.org/10.5281/zenodo.21403342) 的 83 个事件上，复核了四次色散与引力子静质量的单参数检验。四次项与零相容。格距界依赖物理格距、方向、时间步和先验。实验没有确认弦网或单引力子。
- 保留反例和敏感性检验。包括不相容的双源静态解、配对数慢模式、不同钟速的反例，以及有限格距的生成元代数偏差。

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
