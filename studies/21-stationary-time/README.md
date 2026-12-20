# 静止态里的物质时间

[研究稿 · 24 页](stationary-time.pdf) · [TeX 源码](stationary-time.tex) · [计算与结果](verification/) · [复验指南](../../REPRODUCE.md)

在平直齐次约化中，把物质自身的读数与额外的更新记录区分开。这里有两组独立模型。

- 两条负次对角的实对称开链，加一个端点的单个位比较。存在非零共同零态当且仅当两条链相同。一个边界流条件给出有限宽度的关系态。唯一的实零态没有选出时间方向。
- 保留各向异性剪切和一个周期标量。精确简并的零空间支持有方向的条件变化，正频或负频都能选取。没有证明自然界偏好某一支。

| 保存的结果 | 检验 |
|---|---|
| [equalchain.json](verification/equalchain.json) | 全部占据联合谱、去相干和三种改动 |
| [endgap.json](verification/endgap.json) | 端点可见度、保守下界与高精度递推 |
| [relfilter.json](verification/relfilter.json) | 末端短程条件、平滑关联和梯度能量 |
| [timelike.json](verification/timelike.json) | 两种钟方向、低波数及对照、整数刻度成本 |
| [clockpair.json](verification/clockpair.json) | 稀疏边空间核对、双钟相干与失谐 |

对数形状的精确整数嵌入成本极大。这里对逻辑自由度逐一作用，没有存储所有微观闭弦。本文先作齐次约化，不涵盖全部非均匀引力约束。
