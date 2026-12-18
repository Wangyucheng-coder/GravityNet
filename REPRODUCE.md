# 复现与核对

本仓库的 `studies/*/verification/` 同时保存脚本和参考结果。复算时把所需脚本复制到新的空目录，在那个目录中运行。原始脚本会保护同名结果。下面使用 Bash 举例，也可在 Windows 上复制后逐条运行相同的 Python 命令。

环境基准为 CPython 3.9.13、NumPy 2.0.2、SciPy 1.13.1、SymPy 1.13.1、psutil 7.2.2。版本列在 [requirements.txt](requirements.txt)。请保留 Python 断言。脚本中的计时和资源采样仅作运行记录，复验时应比较相应物理量及判据。

## 01 配对、几何与局部量子更新

从仓库根目录开始。

```bash
mkdir -p runs
work=$(mktemp -d runs/first.XXXXXXXX)
cp studies/01-network/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B check_v2.py &&
  python -B paths.py &&
  python -B geometry.py &&
  python -B wave.py &&
  python -B gap.py &&
  python -B stopped.py &&
  python -B centered.py &&
  python -B interaction.py
)
```

- `check_v2.py` 计算有限格点的约束、频谱、守恒源响应和静力积分。`paths.py` 使用它输出的 `checks.json`。
- `geometry.py`、`wave.py` 是非线性约束及有限波包算例。`gap.py`、`stopped.py` 检验能隙与边界能量。`interaction.py` 依赖 `centered.py` 和 `centered.json`。
- `check.py` 仅保留作数值失败对照。极大自变量上的特殊函数在原环境下出现非数值，第二版加入大参数展开和独立积分核验。

## 02 等效原理与引力波

前 3 个脚本不需要网络。随后 `lvk.py` 通过 HTTPS 分段选择 [LVK 公开数据](https://doi.org/10.5281/zenodo.21403342) 内的 249 份一维网格，查验长度和 CRC32。成功依赖服务器支持 Range 请求。软件不会执行外部压缩包中的代码。

```bash
mkdir -p runs
work=$(mktemp -d runs/second.XXXXXXXX)
cp studies/02-equivalence/verification/*.py "$work/"
(
  cd "$work" || exit 1
  python -B equivalence.py &&
  python -B clock.py &&
  python -B radiation.py &&
  python -B lvk.py a4 a0 mg &&
  python -B dispersion.py &&
  python -B mass.py &&
  python -B gridcheck.py &&
  python -B tests.py
)
```

## 03 普适时间

在新的空目录中复制 `studies/03-time-origin/verification/`。推荐先运行秩证书、交替路径和局部历史，再运行空间轮换。

```bash
python -B rigidity.py
python -B pencil.py
python -B recovery.py
python -B resonance.py
python -B history.py
python -B marked_fixed.py
python -B coupling.py
python -B rotor.py
python -B field.py
python -B krylov.py
```

`dynamics.py` 是一次固定恢复尺度未充分的失败尝试，未产生结果文件。`recovery.py` 根据实测最慢奇异值完成了补充。`marked.py` 是第一次漏导入 `functools` 的失败版本，`marked_fixed.py` 是修正版。

复核时将生成的三个 manifest 与参考清单逐项比较。原始网格由 LVK 提供，本仓库只保存文件清单和派生结果。A4、A0、mg 三条路线共享 83 个事件，不能将三个通道当独立实验。具体来源和授权见 [sources.md](studies/02-equivalence/sources.md)。

## 文件身份

在仓库根目录运行 `python -B verify.py`。该工具仅使用标准库。它读取 SHA-256 清单、结果文件的来源哈希和逐事件文件名，不执行科学计算。

为去掉机器标识，公开版 `lvk.py` 的模块说明删去了一句与计算无关的话。两份脚本的可执行语法树相同。参考结果保留原样，引用的是计算时的原始哈希。校验器仅对这一对已审查过的哈希例外作显式映射。数据、科学计算结果和其余程序无需这项映射。代码和输出中的版本、计时及数值残差保留用于复验。

## 研究稿

各目录已提供独立 PDF。重新排版需要 ReportLab、可用的中文字体和 XeLaTeX。图形脚本按原有 Windows 字体目录设置。其它平台可相应替换字体和 ctex 字体集。先在工作稿目录运行 `python -B figures.py`，再用 XeLaTeX 排版同目录的 TeX 源码两次。原始参考 JSON 应留在各自的 verification 目录。
