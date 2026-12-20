# 固有长度与量子几何读数

[研究稿 · 32 页](smeared-geometry.pdf) · [TeX 源码](smeared-geometry.tex) · [计算与数据](verification/) · [复验指南](../../REPRODUCE.md)

**这是本系列最后一稿。** 第 30 页列出三种不能互换的长度读数，第 31 页是全系列的简明索引与结论。单极化 Gowdy 几何已选取面积时间，所有固定量子尺度的结论均在规定的约化模型、参考态及观测定义内成立。

## 主要结果

- 沿有限光程，保留两个端点的修正后，指定光滑读数的二阶矩可受控。未经改写的瞬时斜率即使减去均值仍可能有发散的方差。
- 给定非均匀几何时，按固有长度取窗口需要计入窗口本身的移动。再令度规涨落改变权重，锐中心的一阶响应可能产生对数项。
- 在未预平滑的场上，固定时刻的相对长度展开有发散的四粒子分量。先对基本场作有限坐标宽度的平均，才得到本文给出的普通正指数充分条件。

## 复核路径

| 页码 | 保存的输出 |
|---|---|
| 2 至 12 | [resolution](verification/resolution.json) · [movingvac](verification/movingvac.json) · [smearwave](verification/smearwave.json) |
| 13 至 14 | [chiralcurr](verification/chiralcurr.json) |
| 15 至 22 | [rodwindow](verification/rodwindow.json) · [endpoint23](verification/endpoint23.json) · [center23](verification/center23.json) |
| 23 至 25 | [volume23](verification/volume23.json) |
| 26 至 29 | [positive23](verification/positive23.json) · [majorant23](verification/majorant23.json) · [fockcheck](verification/fockcheck.json) |

第 29 页的数值尾界按双精度代入解析式。两档 Fock 截断会漏掉同一个振子中的第二个量子，复算已把该差单独列出。每个模式保留 12 档的独立三模矩阵仅用于核验实现。

## 全系列边界

此前的微观编码、普适耦合条件、有限阶括号、齐次关系钟和非均匀波分别有各自前提。把它们并列起来仍不能证明一般的三维量子弦网必然满足全部非线性引力约束，或所有真实物质都已经满足等效原理。
