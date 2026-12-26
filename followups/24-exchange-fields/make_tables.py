"""Format measured values into LaTeX. No physics solvers are imported."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"


def read(name):
    return json.loads((ROOT / "verification" / (name+".json")).read_bytes())["result"]


def fmt(x):
    if isinstance(x, str):
        return x
    if isinstance(x, int) or x == 0:
        return f"${int(x)}$"
    if .999999 <= x < 1:
        return f"${x:.10f}$"
    if 0.001 <= abs(x) < 10000:
        return f"${x:.5g}$"
    a, b = f"{x:.2e}".split("e")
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
    tri=read("triple_cell")
    yield render("triangle","rrrrrr",["总维数","零交换",r"$1/3$",r"$0.6$","计算隙","公式差"],
                 [[v["full_dimension"],*[u["ground_multiplicity"] for u in v["controls"]],
                   v["actual_gap"],abs(v["actual_gap"]-v["predicted_gap"])] for v in tri["tests"]])
    fields=read("spin_fields")
    yield render("field","rrrrrr",[r"$M$",r"$l$",r"$CC$",r"$DC$",r"$DD$",r"$[T,V]$"],
                 [[p["m"],p["correction"],*p["relative"][1:4],p["relative"][-1]]
                   for p in fields["values"] if p["m"] in (16,256) and p["correction"] in (0,2)])
    allcells=read("whole_path")["spectra"]
    yield render("whole","rrrrr",["每份能级数","矩阵维数","能隙","最低空间误差","本征残差"],
                 [[a["replica_levels"],a["hilbert_dimension"],a["gap"],a["subspace_error"],
                   a["eigensolve_residual"]] for a in allcells])
    path=read("clock_path")["path"]
    yield render("path","rrrrr",[r"$s$","单标记最低能量","双标记最低能量","隙","历史残差"],
                 [[p["s"],*p["sector_minima"][1:3],p["gap"],p["history_intertwining"]]
                  for p in path["control"]])
    yield render("cycle","rrrr",[r"$t$","无补偿","正确补偿","反号补偿"],
                 [[v["strength"],*[v[name]["positive_min"] for name in ("raw","matched","opposite")]]
                  for v in read("clock_path")["cycle"]])
    vacuum=read("vacuum_bracket")
    yield render("threshold","rrrrrr",[r"$r$",r"$S=63$",r"$255$",r"$1023$",
                 r"$\beta=0.4$ 末档",r"$\beta=0.85$ 末档"],
                 [[v["r"],*[v["values"][i]["critical_ratio"] for i in (2,4,6)],
                   v["values"][-1]["slow"],v["values"][-1]["fast"]] for v in vacuum["families"]])
    original=read("three_brackets")
    repaired=read("stress_repair")
    yield render("trace","rrrr",[r"$S$","原始混合均值","解析预测","相对差"],
                 [[t["n"],t["brackets"][2]["vacuum_mean"],t["central_prediction"],
                   t["central_relative_error"]] for t in original["rows"] if t["n"] in (7,31,127)])
    yield render("pair","rrrrr",[r"$S$",r"$DD$",r"$CC$",r"$DC$ 动量式",r"$DC$ 构型式"],
                 [[v["n"],v["brackets"][0]["time_filtered_pair"],v["brackets"][1]["time_filtered_pair"],
                   w["momentum"]["filtered_pair"],w["configuration"]["filtered_pair"]]
                  for v,w in zip(original["rows"],repaired["grid"])])
    rows=read("coherent_window")["measurements"][1]["pulse_tests"]
    yield render("pulses","rrrr",[r"$\epsilon$","算符误差","基态向量误差","酉性误差"],
                 [[t["strength"],t["operator_error"],t["state_error"],t["unitarity"]] for t in rows])
    yield render("paired","rrrrrrr",[r"$S$",r"$r$",r"$b_S$","余弦比","正弦比","数态下界","数态均方根"],
                 [[x["S"],x["r"],x["optimal_norm"],*x["cosine_descent_ratios"],
                   x["quadratic_witness_rms"],x["number_state_rms"]] for x in read("paired_tests")["cases"]])
    yield render("joint","rrrrr",[r"$S$",r"$DD$",r"$CC$",r"$DC^{(p)}$",r"$DC^{(q)}$"],
                 [[x["n"],*x["norms"][2]] for x in read("joint_window")["axial"] if x["n"]>=63])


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

