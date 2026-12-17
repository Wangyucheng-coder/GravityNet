# 数据与文献说明

## 数据来源及方法

公开数据的创作者为 LIGO Scientific Collaboration、Virgo Collaboration 和 KAGRA Collaboration。使用 [Posterior sample release for GWTC-4.0, Tests of General Relativity II](https://doi.org/10.5281/zenodo.21403342) 的 MDR.zip，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本工作筛选、转换单位、插值、合并并映射公开的一维密度，未获合作组对本等效原理或弦网模型的背书。

- [GWTC-4.0 参数化检验，arXiv 2603.19020v2](https://arxiv.org/abs/2603.19020v2) 的第 3.1 节、式 (11) 至 (13) 和表 5 为合并口径。旧 43 个事件与本次新增 40 个事件共 83 个。剔除 GW231123 的候选波形。未按结果方向重新挑选事件。
- [LVK 分析包 LIGO-P2600129-v2](https://dcc.ligo.org/LIGO-P2600129/public) 中的 MDR/README.md 与 MDR/mdr_plots.ipynb 用来核对单位、通道选择、共同网格和分位算法。笔记本的 SHA-256 为 `ee151ecf13916a665613ad4dad92e5c5860470e14264f64869856785b9e2e076`。只读取文本，自行实现数值步骤，未在本机执行外部分析代码。
- [Baka 等的引力波色散方法](https://arxiv.org/abs/2511.00497) 解释群速度参数化、旧事件重分析和质量采样策略差异。每个事件本次取三份网格，均有 10000 个横坐标和相应概率密度。波形参数已经边缘化。A4 的横坐标为 peV⁻²，A0 为 peV²，质量为 peV/c²。
- [GWTC-5.0 引力检验](https://arxiv.org/abs/2607.19293) 的第 2 节没有纳入新版色散约束。第 5 节表 6 用于检验偏振。该表不能作为特定有质量标量的通用幅度界。[GWTC-5.0 宇宙学研究](https://arxiv.org/abs/2605.27227) 的传播阻尼检验和频散检验是两个问题。
- 数据传输限于专用计算目录，按归档成员作 HTTP Range 读取。下载器按照实际 ZIP 条目的末级文件名写入，拒绝未知路径。没有将压缩包内的上层路径写出。总共核对了 249 份网格文件，共 125307110 个解压字节。每个清单列出字节数、CRC32 和 SHA-256。压缩包总大小为 23989026245 字节，只读取所需范围，未声称校验过未取回的全部内容。
- [GWOSC 发布说明](https://gwosc.org/GWTC-4.0/) 包含参数估计版本与波形注意事项。这里严格复现上述引力检验配套发布集，未将它与其他版本的天体参数样本混用。原始数据和计算脚本均可经 DOI 和本目录的清单追溯。

## 致谢

本工作使用 LVK 公布的数据。按照发布页的致谢要求，感谢美国国家科学基金会支持的 LIGO 实验室、英国 STFC、Max Planck 学会、德国下萨克森州以及澳大利亚研究理事会对相关探测器建设与运行的支持。Virgo 通过欧洲引力天文台获法国 CNRS、意大利 INFN 与荷兰 Nikhef 及合作国家机构支持。KAGRA 获日本 MEXT 和 JSPS、韩国 NRF 和 MSIT，以及台湾中研院和科技主管机构的支持。各资助机构的完整官方表述见 [数据发布页](https://zenodo.org/records/21403342)。

## 观测基准

| 比较项目 | 原始来源与适用范围 |
|---|---|
| 不同成分物体的自由落体 | [MICROSCOPE](https://arxiv.org/abs/2209.15487)，采用原文统计与系统误差，未按端点算例反推钛、铂的材料参数。 |
| 钟的引力红移 | [Delva 等](https://arxiv.org/abs/1812.03711)，偏心 Galileo 卫星氢钟。 |
| 自引力很强的天体 | [Voisin 等](https://arxiv.org/abs/2005.01388)，PSR J0337+1715 的单独 95% 区间。 |
| 速度差 | [GW170817 和 GRB 170817A](https://dcc-llo.ligo.org/LIGO-P1700308/public)，使用文中距离下界和发射延迟假设。 |
| 辐射反作用 | [Kramer 等](https://arxiv.org/abs/2112.06795)，轨道参数、按 GR 计时推断的两质量、式 (44) 至 (48)。 |
| 额外标量的受力范围 | [短程力](https://arxiv.org/abs/2002.11761) 与 [Cassini](https://www.nature.com/articles/nature01997)。一个采用短程 Yukawa 模型，一个比较太阳系内长程极限。 |
| 光子是否共用同一晶格 | [LHAASO](https://www.nature.com/articles/s41586-021-03498-z)，仅在同一高能频带的附加假设下使用。 |
| 单引力子与经典信号 | [Carney 等](https://doi.org/10.1103/PhysRevD.109.044009) 以及 [单次吸收的解释](https://arxiv.org/abs/2408.00094)。 |
