# 闭弦的形状与重连

[研究稿 · 28 页](loop-geometry.pdf) · [TeX 源码](loop-geometry.tex) · [代码与数据](verification/) · [复验指南](../../REPRODUCE.md)

用闭环的两种等长选路表示轴向穿越和对角线符号。独立探针的短时相位响应给出 6 个正定形状坐标，双束、三束的叉积及三重积确定面积与体积。通过重连得到共轭相位。这个构造仍输入方向组织和能量读取方式。

| 页码 | 对照 | 结果 |
|---|---|---|
| 2 至 6 | 穿越矩阵、729 组度规与独立的最小支路代价 | [shape20.json](verification/shape20.json) |
| 7 至 10 | 从完整边态到对称重连，或用开链局部翻转代替 | [ringbits.json](verification/ringbits.json)、[wallcode.json](verification/wallcode.json) |
| 11 至 15 | 两种同能的迹权、内部旋转及三种物质的时间系数 | [tangent.json](verification/tangent.json) |
| 16 至 22 | 固定基本长度的长波解释、局部波包与反射角 | [localphase.json](verification/localphase.json)、[guard20.json](verification/guard20.json) |
| 23 至 26 | 一处可动剪切、物质振子、交换检查与进度记录 | [stringcell.json](verification/stringcell.json) |

最后一个算例完整空间 61,440 维，通过不变子空间及外部能隙精确约化后，直接求 720 维矩阵的谱。最低九个能级可用于构造有条件变化的谱带叠加。该小系统没有精确零能态。物理段长和普朗克常数可固定的极限是长波、大体积的联合极限。
