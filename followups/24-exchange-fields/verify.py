"""Offline audit of files, input bindings, table sources and selected diagnostics.
No PyTorch, data retrieval, scientific calculation or remote login is needed.
"""
from pathlib import Path
import hashlib
import json
import math
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
VER=ROOT/"verification"
TASKS=("triple_cell","spin_fields","clock_path","whole_path","vacuum_bracket",
       "three_brackets","stress_repair","coherent_window","paired_tests","joint_window")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def raw(path):
    def finite(x):
        y=float(x)
        require(math.isfinite(y), "nonfinite JSON number")
        return y
    return json.loads(path.read_bytes(),parse_float=finite,parse_constant=finite)


def package():
    listed=set()
    for line in (ROOT/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        h,n=line.split("  ",1)
        p=ROOT/n
        require(n not in listed and p.is_file() and not p.is_symlink() and
                ROOT in p.resolve().parents and p.resolve().relative_to(ROOT).as_posix()==n,n)
        require(sha(p)==h,f"modified {n}")
        listed.add(n)
    def expand(name):
        require(name in listed,name)
        t=(ROOT/name).read_text(encoding="utf8")
        for table in re.findall(r"\\tbl\{([a-z]+)\}",t):
            require(f"tables/{table}.tex" in listed,table)
        return re.sub(r"\\input\{([a-z-]+\.tex)\}",lambda m:expand(m.group(1)),t)
    tex=expand("exchange-fields.tex")
    parts=list(map(int,re.findall(r"\\pg\{(\d+)\}",tex)))
    require(parts==list(range(1,27)),"sections")
    for name in ["exchange-fields.pdf","README.md","verify.py","make_tables.py",
                 "verification/README.md","verification/accel-runs.json","verification/research-task.md",
                 "verification/schur_path.json"]:
        require(name in listed, name)
    subprocess.run([sys.executable, "-B", str(ROOT/"make_tables.py"), "--check"],check=True)
    return listed


def records(listed):
    m=raw(VER/"accel-runs.json")
    require(m["host"]=="ACCEL" and m["computation_threads"]==1, "host settings")
    rows=m["completed"]
    require([a["name"] for a in rows]==list(TASKS),"case list")
    results={}
    for row in rows:
        k=row["name"]
        inp,out=VER/(k+".py"),VER/(k+".json")
        require("verification/"+inp.name in listed and "verification/"+out.name in listed,k)
        require(out.stat().st_size==row["bytes"] and sha(out)==row["sha256"],"result bytes "+k)
        o=raw(out)
        require(o["code_sha256"]==sha(inp)==row["code"] and o["host"].upper()=="ACCEL",k)
        require(o["resources"]["wall_seconds"]>0 and o["resources"]["peak_working_set_bytes"]>0,k)
        for src,h in o.get("dependencies",{}).items():
            require("verification/"+src in listed and sha(VER/src)==h,"dependency "+src)
        results[k]=o
    for a in m["additional_evidence"]:
        p=VER/a["path"]
        require("verification/"+a["path"] in listed and p.stat().st_size==a["bytes"] and
                sha(p)==a["sha256"],"additional evidence "+a["path"])
    return {k:v["result"] for k,v in results.items()}


def main():
    listed=package()
    data=records(listed)
    tri=data["triple_cell"]
    old=raw(VER/"schur_path.json")
    require(tri["input_levels"]==old["results"]["cases"][-1]["end"]["levels"],"input spectrum")
    require(tri["analytic_triple_dimension"]==32768**3 and
            [t["full_dimension"] for t in tri["tests"]]==[27,216],"triple coverage")
    for row in tri["tests"]:
        require(abs(row["actual_gap"]-row["predicted_gap"])<1e-10 and
                [v["ground_multiplicity"] for v in row["controls"]]==[1,2,1]
                and row["clock_projector_error"]<1e-10 and row["detuned_work"]>.05,"exchange checks")
    spin=data["spin_fields"]
    require([z["dimension"] for z in spin["qubit_controls"]]==[8,32,256],"spin spaces")
    require([(z["m"],z["correction"]) for z in spin["values"]]==
            [(m,k) for m in (16,32,64,128,256) for k in range(3)] and
            max(spin["values"][-1]["relative"])<1e-5,"low occupation")
    h=data["clock_path"]["path"]
    require(h["all_sectors"]==1024 and h["scalar_optimal_counts"]==[0,1,2]
            and h["wrong_order"]>.05 and h["conditional_path_error"]<1e-10,"path controls")
    for u in h["control"]:
        require(len(u["sector_minima"])==7 and u["ground_count"]==16 and
                abs(u["gap"]-h["mu"])<1e-9 and u["history_intertwining"]<1e-10,"clock sectors")
    for case in data["clock_path"]["cycle"]:
        require(case["matched"]["positive_min"]<case["raw"]["positive_min"]<
                case["opposite"]["positive_min"] and max(case[k]["spectral_error"]
                for k in ("raw","matched","opposite"))<1e-10,"loop sign")
    whole=data["whole_path"]["spectra"]
    require([x["hilbert_dimension"] for x in whole]==[4096,19683] and
            all(t["subspace_error"]<1e-8 and abs(t["gap"]-t["mu"])<1e-9 for t in whole),"all sectors")
    f=data["vacuum_bracket"]
    require([j["r"] for j in f["families"]]==[1,2] and
            all(j["direct_mode_error"]<1e-9 for j in f["real_space_cross_checks"]),"mode sums")
    for r in f["families"]:
        a=r["values"]
        require([x["S"] for x in a]==[15,31,63,127,255,511,1023] and
                all(x["raw"]>=x["raw_edge_floor"] for x in a) and
                abs(a[-1]["critical_ratio"]-1)<.02 and a[-1]["slow"]<a[-2]["slow"] and
                a[-1]["fast"]>a[-2]["fast"],"shrinking windows")
    before,after=data["three_brackets"],data["stress_repair"]
    require(before["random_spatial_probe"]["defect"]==after["random"]["old"] and
            max(map(abs,after["random"]["after"]))<1e-9,"random geometry response")
    require([a["n"] for a in before["rows"]]==[7,15,31,63,127]==[b["n"] for b in after["grid"]],
            "scalar grids")
    for a,b in zip(before["rows"],after["grid"]):
        require(a["central_relative_error"]<1e-10 and
                abs(a["central_prediction"]/b["old"]["vacuum_mean"]-1)<1e-10 and
                all(abs(b[k]["vacuum_mean"]/b["old"]["vacuum_mean"])<1e-12
                    for k in ("momentum","configuration")),"mixed residual")
    windows=data["coherent_window"]["measurements"]
    require([r["samples"] for r in windows]==[7,61,81] and
            all(abs(x["incoherent_rms"]-x["raw_ground_norm"])<1e-9 for x in windows)
            and windows[1]["quadrature_operator_error"]<1e-7,"finite time sequence")
    pulses=windows[1]["pulse_tests"]
    require(len(pulses)==5 and pulses[-1]["operator_error"]<pulses[0]["operator_error"]/6
            and max(row["unitarity"] for row in pulses)<1e-9,"pulses")
    paired=data["paired_tests"]["cases"]
    require([(x["S"],x["r"]) for x in paired]==[(5,1),(7,2),(9,3)],"test grids")
    for x in paired:
        a,b=x["cosine_descent_ratios"]
        ratios=x["random_width_mean_square_ratios"]
        require(x["dimension"]==x["S"]**3 and x["attainment_error"]<2e-14 and
                x["stationary_error"]<1e-10 and 0<a<1<b and a*a+b*b>2 and
                abs(ratios[2]-1)<1e-10 and min(ratios)>1-1e-10 and
                x["minimum_second_difference"]>0 and x["particles"]>0 and
                x["number_state_rms"]>=x["quadratic_witness_rms"]>=x["optimal_norm"]>0,
                "paired displacement bound")
    joint=data["joint_window"]
    require(joint["full_matrix_grid"]==5 and len(joint["full_matrix_controls"])==4
            and all(len(c["errors"])==6 and max(c["errors"].values())<1e-12
                    for c in joint["full_matrix_controls"]),"transfer identities")
    grids=joint["axial"]
    require(joint["columns"]==["DD","CC","DCp","DCq"] and
            joint["betas"]==[.4,4/9,.5,4/7,.65] and
            [v["n"] for v in grids]==[15,31,63,127,255,511,1023],"common windows")
    for row in grids:
        require(len(row["widths"])==5 and all(len(x)==4 for x in row["norms"]),"widths")
        for i,(j,k) in enumerate(((3,0),(3,1),(1,3))):
            require(abs(row["norms"][j][k]/joint["asymptotic_norms"][i]-
                        row["critical_ratios"][i])<1e-12,"critical ratio")
    require(max(abs(z-1.) for z in grids[-1]["critical_ratios"])<.025,"critical limits")
    for a,b in zip(grids[2:-1],grids[3:]):
        v,w=a["norms"][2],b["norms"][2]
        require(all(v[i]>w[i] for i in range(3)) and v[3]<w[3],"shared width test")
    print(f"OK: {len(listed)} files and {len(data)} ACCEL records. Exchange spectra, clock sectors,"
          " finite occupations, stress, paired displacements and joint time windows checked.")


if __name__=="__main__":
    main()
