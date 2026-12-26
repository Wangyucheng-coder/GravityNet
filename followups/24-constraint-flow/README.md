# 越带演化、约束传播与张量波

[阅读动力学附录](constraint-flow.pdf) · [计算记录](verification/README.md) · [第24稿正文](https://github.com/Wangyucheng-coder/GravityNet/tree/main/followups/24-canonical-gowdy) · [关系钟补篇](https://github.com/Wangyucheng-coder/GravityNet/tree/main/followups/24-clock-network)

本附录讨论一个明确的问题。如果满足三维引力约束的初值立刻产生带外波数，怎样在保留全部模式的条件下控制约束误差？本文给出了空间解析初值下的短时间估计、常背景线性约束的构造和实际失败对照。原系列仍以第 23 稿为终稿。

## 主要结论

1. 对指定多项式 ADM 生成元，经典空间半离散系统在一段与网格大小无关的正时间内保持统一的解析界。用每轴 $S$ 个位置和固定插值指标 $r$，逐点约束与一支时向标量钟的误差有 $O(S^{-2r})$ 上界。所用常数和时段依赖初值、解析宽度与外加时距。定理没有保证每个数值样例的终点都落在这个时段里。
2. 中心差分在区边有多余零点。直接抬高频率可能破坏坐标约束。将剪切放在面心，并成对变换位置和动量，可以在单位度规背景的每个非零波数上保留两种横向无迹偏振。固定正则搬移还使这组有限节点生成元的 Weyl 交换子没有额外高阶项。
3. 强剪切暴露了单位背景方案的失稳。本文给出常剪切角点加速度矩阵的解析反例。在不同的经典候选方案中，修正系数从各点实际度规取得，每个常正定度规背景都能线性化到所需约束。这个改动需要重新检查量子排序问题。
4. 不同版本的长波频散修正具有不同幂次。不能把第02稿的四次色散数据直接当成交错方案的六次色散限制。单引力子吸收、实际材料的普适耦合和完整量子引力仍无证明。

## 如何选读

| 问题 | 章节 | 关键证据 |
|---|---|---|
| 中心修正与坐标约束为什么冲突 | 01–04 | [全生成元的二阶变分](verification/tensor_modes.json) |
| 交错位置和正则搬移改变了什么 | 05–09 | [普通插值](verification/staggered.json)和[正则搬移](verification/symplectic_mesh.json) |
| 为什么允许任意高频继续参与 | 10–14 | 解析范数证明与[三维完整节点演化](verification/adm_flow.json) |
| 三轴解析解与强剪切反例 | 15–18 | [中心对照](verification/triaxial.json)、[失效扫描](verification/branch_sweep.json)和[固定标架](verification/frame_test.json) |
| 不提前选定常标架能否修正 | 19–22 | [四份常度规](verification/local_frames.json)、[单轴变化](verification/adaptive_line.json)和[三维变系数程序](verification/adaptive_box.py) |
| 新色散项能否被实测应变区分 | 23–25 | [双台剖面扫描](verification/gw150914.json)与[零时延真实噪声对照](verification/gw_controls.json) |

### GW150914 读数

第 24 至 25 节独立读取 GWOSC 的 Hanford 和 Livingston 各 32 秒应变。对交错 $r=1$ 的额外群时延，主频带为 40 至 260 Hz。在模型允许的非负范围，最佳额外时延为零。允许反方向时，加密网格给出 $-17.5$ 微秒，剖面对数似然仅比零点高 0.226。换频带后最优值可以变号。六组零延迟信号与事件外噪声的组合给出 $-20$ 至 $+20$ 微秒的最佳值。

在指定的红移、各向平均、单一数值波形家族及噪声估计下，40 微秒对应约 8.10 米。这只标出目标函数下降 2 的灵敏度尺度。没有得到可信的非零间距，也没有给出统计上限。代码使用的是[GWOSC 配套波形和应变](https://gwosc.org/events/GW150914/)，分析不代表合作组意见。

以上结论以已经给出的正则变量、三维组织和引力作用为起点。尚未由原始弦配对推出完整 Einstein 方程，未获独立同行评审。

## 离线校验

在本目录用 Python 3.9 或更新版本运行以下命令。只读取文件、摘要与保存的控制项，不启动科学计算。

~~~text
python -B verify.py
python -B make_tables.py --check
~~~

重排 PDF 时，请在单独工作副本中运行两遍 XeLaTeX。需要 CTeX、TikZ 和中文字体。发布日期、字体与发行版变化均可改变 PDF 字节。原文件摘要请以本目录清单和仓库总清单为准。
