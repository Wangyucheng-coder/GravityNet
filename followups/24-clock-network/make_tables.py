"""Format measured values into LaTeX. No physics solvers are imported."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"


def read(name):
    return json.loads((ROOT / "verification" / (name+".json")).read_bytes())


def fmt(x):
    if isinstance(x, str):
        return x
    if isinstance(x, int) or x == 0:
        return f"${int(x)}$"
    if .999999 <= x < 1:
        return f"${x:.10f}$"
    if 0.001 <= abs(x) < 10000:
        return f"${x:.6g}$"
    a, b = f"{x:.3e}".split("e")
    return f"${a}\\times10^{{{int(b)}}}$"


def render(name, cols, titles, rows):
    out = [r"\begin{tabular}{@{}"+cols+r"@{}}", r"\toprule", " & ".join(titles)+r" \\", r"\midrule"]
    for row in rows:
        if len(row) != len(titles):
            raise ValueError(name)
        out.append(" & ".join(map(fmt, row))+r" \\")
    out.extend([r"\bottomrule", r"\end{tabular}"])
    return (name, ("\n".join(out)+"\n").encode("utf-8"))


def entries():
    ex = read("exchange_clock")
    yield render("open", "lrrrrr", ["制备时间"]+[str(r["time"]) for r in ex["geometry_and_preparation"]["samples"]],
                 [[s]+[r[k] for r in ex["geometry_and_preparation"]["samples"]]
                  for s,k in [(r"$C$", "block_cosine"), ("对称态权重","symmetric_weight")]])
    yield render("detune", "rrrr", [r"$N$", "图能隙", "解析系数", r"实算损失除以 $\epsilon^2$"],
                 [[r["n"],r["gap"],r["loss_coefficient"],r["samples"][-1]["loss_per_amplitude_squared"]]
                  for r in ex["cycle_response"]])
    av = read("averaged_rate")["results"]["samples"]
    yield render("average","rrrr", [r"$J$", "均值匹配", "均值改变", "匹配时的传播上界"],
                 [[a["J"],a["distance_to_common_state"],b["distance_to_common_state"],
                   a["state_bound"] if a["state_bound"] is not None else "条件不满足"]
                  for a,b in zip(av[:4],av[4:])])
    port = read("relay_port")
    yield render("ports","lrrr", ["条件",r"$\|[D,R]\|$",r"$\|\bar B-2\bar A\|$",r"$\mathcal V$"],
                 [[title,port[k]["work_operator_norm"],port[k]["mean_energy_defect"],
                   port[k]["results"][-1]["port_visibility"]] for title,k in
                  [("平衡","balanced"),("移位","shifted"),("次数失衡","unbalanced")]])
    first = read("integrated_cell")["results"]["cases"]
    second = read("schur_path")["results"]["cases"]
    yield render("gaps","rrrrrr", [r"$J$",r"$\Lambda$","最低能量","第二能级","第一能隙","隙下界"],
                 [[a["J"],a["relay_cost"],*b["end"]["levels"][:2],b["end"]["gap"],a["gap_lower_bound"]]
                  for a,b in zip(first,second)])
    yield render("residuals","rrr", [r"$J$","稀疏法的联合残差","消元法最大单列残差"],
                 [[a["J"],a["eigensolve_residual"],b["end"]["residual"]] for a,b in zip(first,second)])
    yield render("visibility","rrrrr", [r"$J$", "中继非空概率", "理想态距离", "距离上界", r"$\mathcal V_{\rm out}$"],
                 [[a["J"],a["relay_excitation_probability"],a["distance_to_ideal"],a["distance_upper_bound"],
                   a["unconditional_clock_visibility"]] for a in first])
    field = read("mobile_band")["results"]
    yield render("gravity","lrrr",["质量响应","正规残差","混合残差",r"$\eta$"],
                 [[title,field[key]["normal_normal"],field[key]["mixed"],
                   field["masses_and_force"]["responses"][i]["eta_light_first"]]
                  for i,(title,key) in enumerate([("全响应","continuum"),("转换能不参与","continuum_fixed_binding")])])
    yield render("ratios","rrrr",[r"$J$","轻态加速度倍率","重态加速度倍率",r"$\eta$"],
                 [[a["J"],*a["end"]["ratio_missing"],a["end"]["eta_missing"]] for a in second])
    yield render("stencil","rrrr",[r"$r$","正规残差","混合残差","漏耦合的混合残差"],
                 [[a["order"]]+[a["samples"][-1][k] for k in ("both","mixed","uncoupled_mixed")]
                  for a in field["lattice"]])


def main():
    check = sys.argv[1:] == ["--check"]
    if not check and len(sys.argv) != 1:
        raise SystemExit("Expected --check or no arguments.")
    if not check:
        TABLES.mkdir(exist_ok=True)
    for name, value in entries():
        p = TABLES / (name+".tex")
        if check:
            if not p.is_file() or p.read_bytes() != value:
                raise ValueError(f"Stale table {p}")
        else:
            p.write_bytes(value)
    print("Tables checked." if check else "Tables written.")


if __name__ == "__main__":
    main()
