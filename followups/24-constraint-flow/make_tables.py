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
    gw=read("gw150914")
    scenario=[("主扫描",gw["main"]),("加密",gw["refinement"]),
              ("扩大频带",gw["variants"][0]),("收窄频带",gw["variants"][1]),
              ("均值噪声谱",gw["variants"][2])]
    def us(x):
        return f"${x:.1f}$"
    yield render("event","llrrr",["设置","频带（Hz）",r"最优 $\tau_{100}$",
                 r"$\ell_{\rm max}-\ell(0)$",r"正侧标尺"],
                 [[n,str(s["frequency_band_Hz"][0])+"--"+str(s["frequency_band_Hz"][1]),
                   us(s["profiled"]["best_us"]),s["profiled"]["improvement_over_zero"],
                   us(s["profiled"]["nonnegative_last_within_two_us"])] for n,s in scenario])
    points=gw["main"]["profile_delta_from_zero_us"]
    pts=[(x,y) for x,y in points if -120<=x<=100]
    graphic=[r"\begin{tikzpicture}[x=.052cm,y=.40cm,font=\small]",
             r"\fill[paper] (0,-8.8) rectangle (100,1.4);",
             r"\foreach \y in {-8,-6,-4,-2,0}{\draw[dim!20] (-120,\y)--(100,\y);"
             r"\node[left,dim] at (-120,\y) {$\y$};}",
             r"\foreach \x in {-120,-80,-40,0,40,80,100}{\draw[dim!15] (\x,-8.8)--(\x,.9);"
             r"\node[below,dim] at (\x,-8.8) {$\x$};}",
             r"\draw[dim] (-120,0)--(100,0); \draw[rust,dashed] (0,-2)--(100,-2);",
             r"\node[anchor=west,text=dim] at (-120,1.35) {$\ell(\tau)-\ell(0)$};",
             r"\node[anchor=east,text=sea] at (100,.84) {模型允许方向};",
             r"\draw[sea,very thick] plot coordinates {"+" ".join(f"({x},{y})" for x,y in pts)+"};"]
    graphic += [rf"\fill[sea] ({x},{y}) circle (1.5pt);" for x,y in pts]
    graphic += [r"\node[text=dim] at (-10,-10.9) {$\tau_{100}$（微秒）};",r"\end{tikzpicture}"]
    yield "eventcurve",("\n".join(graphic)+"\n").encode("utf8")
    modes=read("tensor_modes")
    yield render("center","lrrr",["模式",r"$\omega^2_+$",r"$\omega^2_\times$",r"矢量 $|\dot{\mathcal D}|$"],
                 [[label,*modes[k]['tensor_squared'],modes[k]['vector_momentum_drift']]
                  for label,k in [(r"$(1,2,1)$","low"),(r"$(5,3,1)$","oblique"),(r"$(6,0,0)$","corner")]])
    norm=read("staggered")
    sym=read("symplectic_mesh")
    lin=[["普通",t["n"],t["r"],t["full_hessian_error"],
          max(t["linear_C_propagation"],t["linear_D_propagation"])] for t in norm["linear_tests"][1:]]
    lin+=[["正则",t["n"],t["r"],t["hessian"],t["linear_propagation"]] for t in sym["transport"][1:]]
    yield render("linear","lrrrr",["交错方案",r"$S$",r"$r$","Hessian 误差","传播误差"],lin)
    c=read("adm_flow")["step_checks"][-1]["refined"]
    triples=[["中心修正",c["C_max"],c["D_max"],c["scalar_clock_error"],c["scalar_clock_density_bracket"]]]
    triples+=[[k,t["C"],t["D"],t["clock_error"],t["clock_bracket"]] for k,t in
              [("普通交错",norm["doubled_steps"]),("正则交错",sym["trajectories"][-1])]]
    yield render("evolution","lrrrr",["方案",r"$\mathcal C$ 残差",r"$\mathcal D$ 残差",
                 r"$p_\Phi-h_h$","钟自括号"],triples)
    frame=read("frame_test")
    yield render("propag","rr rrrr",[r"$S$",r"$r$","正规误差","切向误差","钟自括号","改物质后正规误差"],
                 [[t["n"],t["r"],t["C_error"],t["D_error"],t["clock_bracket"],t["wrong_C_error"]]
                  for t in frame["off_shell"]])
    yield render("brackets","lrrr",["交错方案",r"$CC$",r"$DC$",r"$DD$"],
                 [["普通",*norm["low_band"]["residual"]],["正则",*sym["band"]["residual"]]])
    a=read("triaxial")["cases"]
    yield render("exact","rrrrr",[r"$S$",r"$r$","度规误差","动量误差","标量误差"],
                 [[a[i]["n"],a[i]["radius"],*[a[i]["max_errors"][k] for k in ("metric","momentum","scalar")]]
                  for i in (0,2,5,7,8,9)])
    rows=[]
    for obj in frame["native"]:
        b=next(j for j in frame["fixed_frame"] if (j["n"],j["r"],j["steps"]) ==
               (obj["n"],obj["r"],obj["steps"]))
        if obj["n"]==21 and obj["steps"]==16:
            continue
        rows.append([b["n"],b["r"],obj.get("g_error","提前终止"),b["g_error"],b["C"]])
    yield render("frame","rrlrr",[r"$S$",r"$r$","原标架度规","适配标架度规","适配正规残差"],rows)
    yield render("background","rrrrr",["背景","约束秩","传播误差","物理列误差","形式符号误差"],
                 [[i+1,t["min_constraint_rank"],t["relative_constraint_propagation"],
                   t["physical_square_error"],t["formal_sign_defect"]]
                  for i,t in enumerate(read("local_frames")["cases"])])
    line=read("adaptive_line")["homogeneous_yz"]
    yield render("oneaxis","rrrrr",[r"$S$",r"$r$","参照度规误差","变系数度规误差","变系数动量误差"],
                 [[a["n"],a["r"],a["g_error"],b["g_error"],b["pi_error"]]
                  for a,b in zip(line[::2],line[1::2]) if (a["n"],a["steps"])!=(21,16)])
    series=read("adaptive_box")["samples"]
    if (ROOT/"verification"/"adaptive_refine.json").exists():
        series=series+read("adaptive_refine")["samples"]
    pairs=[(s["trajectories"][0],s["trajectories"][1]) for s in series]
    yield render("full","rrrrr",[r"$S$",r"$r$",r"张量初值的 $|\mathcal C|$",
                 r"剪切初值的 $|\mathcal C|$","剪切度规误差"],
                 [[a["n"],a["r"],b.get("C","提前终止"),a.get("C","提前终止"),a.get("g_error","---")]
                  for a,b in pairs])
    yield render("dispersion","lrr",["取向假设",r"$a$ 平坦",r"$a^2$ 平坦"],
                 [[label,*modes['continuous_time_R1_microns'][key]] for label,key in
                  [("快速方向平均","mean"),("沿轴","axis"),("体对角线","diag"),("逐事件独立取向","iid")]])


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

