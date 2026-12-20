# 从物质到引力源

[研究稿 · 26 页](matter-source.pdf) · [TeX 源码](matter-source.tex) · [代码与结果](verification/) · [复验指南](../../REPRODUCE.md)

第九稿用已守恒的外源检查两个自由引力子偏振。本稿对交错角点上的实际物质能量作度规变分。最近邻标量的应力需要一个对角修正。它不改变平直自由能谱，却可恢复逐点守恒。对同点四次相互作用，低波数简并态又给出一个额外障碍。

## 如何核验

| 页码 | 对照 | 数据 |
|---|---|---|
| 2 至 7 | 三维度规变分、局域能流及定位波包的二阶矩 | [stress.json](verification/stress.json) |
| 8 至 13 | 一族有限支撑的改进差分。两条物质线在壳时的守恒和离壳时的恒等式 | [vertex.json](verification/vertex.json) |
| 14 至 19 | 两个质量的弹性极限、迹反转、无限格静态核和方向修正 | [staticpole.json](verification/staticpole.json) |
| 20 至 24 | 简并量子态、四次势的矩阵元和高精度动量差 | [collide.json](verification/collide.json) |

结论涉及平直自由物质与对度规一次的耦合。没有从弦网唯一确定牛顿常数，任意时距的有限格点约束仍有反例。改进色散的领先项可以由四次移到六次，不能直接套用第二稿的四次色散界。
