# 由散射激发引力波

[研究稿 · 22 页](radiating-matter.pdf) · [TeX 源码](radiating-matter.tex) · [代码与结果](verification/) · [复验指南](../../REPRODUCE.md)

一组精确整数四动量使两个单位质量粒子能把能量为 2 的张量波送入在壳模式。先从物质散射计算两个偏振，再从受迫物质方程复核。另在 40³ 的周期模型中保留全部 13³ 个活跃波数，直接演化非线性实标量场。

| 保存的输出 | 研究范围 |
|---|---|
| [plateau.json](verification/plateau.json) | 光滑波数滤波后的总动量变化率、四格空间截断和洛伦兹变换对照 |
| [radiate.json](verification/radiate.json) | 一个复振幅组合的两种受迫极化、纵向收缩与独立解析解 |
| [realwaves.json](verification/realwaves.json) | 非线性实场、两种共轭组合的有限时间积分及误差外推 |
| [softlimits.json](verification/softlimits.json) | 两个不同质量通道的规范条件、接触耦合与低频数值消去误差 |

共振系数对应弱场展开中的一次物质相互作用和一次引力响应。未计算辐射反作用或天文应变。光滑谱权重只有快速衰减的空间尾，在过渡区不能维持所需的完整洛伦兹响应。
