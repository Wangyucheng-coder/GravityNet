# 有限模板的约束闭合

[研究稿 · 30 页](band-closure.pdf) · [TeX 源码](band-closure.tex) · [模型实现](verification/pathmesh.py) · [复验指南](../../REPRODUCE.md)

固定三维周期盒，精确匹配每轴前 B 个非零波数及其反向，采用两路相关取样保留全谱二次型。若每个扰动、时距及位移的单轴最高波数都为一，三个积分括号的误差到振幅 2B−1 阶为零。第 16 至 18 页构造第 2B 阶严格非零的样例。这是可验证的有限阶结果。

| 研究问题 | 结果文件 |
|---|---|
| Hermite 插值、带外正性、真实作用半径 | [stencil.json](verification/stencil.json) |
| 动能校准与两种同能的内部读法 | [calibrate.json](verification/calibrate.json) |
| 三维直接正则变分，含错误关联和越带对照 | [bracket.json](verification/bracket.json) |
| 第一个未消去的精确系数及三维复核 | [sharp.json](verification/sharp.json) |
| 全谱二次型、区边剪切和真实 TT 源项 | [survive.json](verification/survive.json) |
| 斜向坐标波与偏振 Gowdy 波 | [oblique.json](verification/oblique.json) |
| 40³ 全部模式与非线性势的一阶辐射系数 | [jointwave.json](verification/jointwave.json) |

第 19 至 21 页把解析短时间的经典收敛与固定模板的量子论证分开。空间位置、正则结构、无挠条件及校准仍有外部输入。最高精度的一组斜向演化只依赖一个空间相位。
