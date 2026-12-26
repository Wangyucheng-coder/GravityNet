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
TASKS=("adm_flow","tensor_modes","triaxial","staggered","branch_sweep",
       "symplectic_mesh","frame_test","local_frames","adaptive_line","adaptive_box","adaptive_refine",
       "gw150914","gw_controls")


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
    tex=expand("constraint-flow.tex")
    parts=list(map(int,re.findall(r"\\pg\{(\d+)\}",tex)))
    require(parts==list(range(1,27)),"sections")
    for name in ["constraint-flow.pdf","README.md","verify.py","make_tables.py",
                 "verification/README.md","verification/accel-runs.json","verification/research-task.md",
                 "verification/gw-event-plan.md","verification/attempts/branch_probe.incomplete.txt"]:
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
    # Preserve the broken JSON as bytes and require the original failure point.
    t=(VER/"attempts/branch_probe.incomplete.txt").read_bytes()
    require(t.rstrip().endswith(b'"C":') and b'"exact_comparison"' in t,"partial run")
    return {k:v["result"] for k,v in results.items()}


def check_adm(r):
    a=r["adm_flow"]
    require(len(a["cases"])==9 and len(a["step_checks"])==2,"flow coverage")
    for s in a["cases"]:
        require(s["generated_metric_amplitude"]>1e-7 and s["min_discriminant"]>0 and
                s["initial_constraint_max"]<1e-10,"flow trajectory")
    h=a["step_checks"][-1]["refined"]
    require(h["steps"]==32 and h["C_max"]<1e-9 and h["D_max"]<1e-9 and
            h["matter_mismatch_C"]>1e-3 and h["scalar_clock_density_bracket"]<1e-5,"branch")
    wave=r["tensor_modes"]
    require(wave["oblique"]["vector_momentum_drift"]>1 and
            wave["positive_trace_control"]["trace_acceleration"]>1 and
            max(wave["corner_bare"]["tensor_squared"])<1e-8 and
            min(wave["corner"]["tensor_squared"])>1,"false high mode")
    require(wave["previous_event_count"]==83 and
            wave["A4_interval"]==raw(VER/"dispersion.json")["all"][:3],"A4 binding")
    tri=r["triaxial"]["doubled_steps"][-1]
    require(tri["refined"]["max_errors"]["metric"]<1e-8 and
            tri["refined"]["max_errors"]["momentum"]<1e-7,"triaxial comparison")
    st,sy=r["staggered"],r["symplectic_mesh"]
    for low in (st["low_band"],sy["band"]):
        require(max(map(abs,low["residual"]))<1e-10 and low["r"]==10,"low band")
    require(max(e["linear_propagation"] for e in sy["transport"])<1e-8 and
            max(e["momentum_roundtrip"] for e in sy["transport"])<1e-11,"paired transport")
    q=sy["naive_ordering"]
    require([e["n"] for e in q]==[11,23,41,65] and max(e["difference"] for e in q)<2e-13 and
            abs(q[2]["raw_over_hbar2_n6"])>1e-10,"Weyl control")
    sweep=r["branch_sweep"]["trajectories"]
    require([v["status"] for v in sweep[:3]]==["amplitude_guard","amplitude_guard","lost_positive_metric"],
            "lost failure evidence")
    frame=r["frame_test"]
    require(all(c["rate_over_delta"]>8 for c in frame["corners"] if c["t"]==1.) and
            frame["native"][-1]["g_error"]>.1 and frame["fixed_frame"][-1]["g_error"]<1e-7,
            "constant shear")
    require(frame["off_shell"][-1]["C_error"]<1e-10 and frame["off_shell"][-1]["wrong_C_error"]>.001,
            "pointwise test")
    local=r["local_frames"]["cases"]
    require(len(local)==4 and all(t["checked_nonzero_modes"]==511 and
            t["min_constraint_rank"]==4 and t["physical_square_error"]<1e-8 and
            t["relative_constraint_propagation"]<1e-9 for t in local),"constant backgrounds")
    direct=r["adaptive_line"]
    require(all(abs(t["scaled_trace"]+12)<1e-7 for t in direct["corners"]) and
            direct["homogeneous_yz"][-1]["g_error"]<1e-6,"nonlinear line")
    box=r["adaptive_box"]["samples"]+r["adaptive_refine"]["samples"]
    require([b["flat"]["n"] for b in box]==[4,6,7,8,10],"3D grids")
    for b in box:
        require(b["flat"]["largest"]<2e-6 and b["line"]["vector_field_difference"]<1e-7,"cross-check")
        require([t["source"] for t in b["trajectories"][:2]]==["shear","tensor"] and
                all(t["status"]=="finished" for t in b["trajectories"]),"3D control")


def check_wave(r):
    begin=raw(VER/"gwosc_inputs.json")
    fetch=raw(VER/"gwosc_verified.json")
    require(not begin["complete"] and fetch["complete"], "original and corrected receipts")
    for name,obj in [("gwosc_inputs",begin),("gwosc_verified",fetch)]:
        require(obj["code_sha256"]==sha(VER/(name+".py")), "retrieval "+name)
    require(fetch["dependencies"]["gwosc_inputs.py"]==begin["code_sha256"], "input list")
    require([x["rows"] for x in fetch["inputs"]]==[131072,131072,2769], "GWOSC row counts")
    require([x["md5"] for x in fetch["inputs"][:2]]==
            ["30a842c8a69f2bc757c8a62f30342cca","4637eb4db39a7fa7d2adc60338068560"],
            "GWOSC published checksums")
    evidence={x["file"]:x["sha256"] for x in fetch["inputs"]}
    a,b=r["gw150914"],r["gw_controls"]
    require(a["inputs"]==b["inputs"]==evidence,"strain and template inputs")
    require(a["main"]["bins"]==829 and a["main"]["frequency_band_Hz"]==[40,260] and
            len(a["variants"])==3 and all(not u["profiled"]["hits_boundary"]
            for u in [a["main"],a["refinement"],*a["variants"]]),"event scan coverage")
    require(a["main"]["profiled"]["nonnegative_improvement"]==0 and
            a["refinement"]["profiled"]["improvement_over_zero"]<.25 and
            a["variants"][1]["profiled"]["best_us"]>0, "frequency band sensitivity")
    require([v["injected_us"] for v in a["injection_controls"]]==[-200.,200.] and
            all(abs(v["profiled"]["best_us"]-v["injected_us"])<1e-6
                for v in a["injection_controls"]),"injection recovery")
    require(len(b["centroids"])==2 and all(0 < x["shift_seconds"] and
            abs(x["shift_seconds"]-x["expected"])<5e-12 for x in b["centroids"]),"delay sign")
    rows=b["samples"]
    require([s["time_s"] for s in rows]==[0,4,8,20,24,28,"event"] and
            all(s["injected_zero"] and not s["hits_boundary"] for s in rows[:-1]) and
            not rows[-1]["injected_zero"] and
            rows[-1]["best_us"]==a["main"]["profiled"]["best_us"], "event and noise controls")


def main():
    listed=package()
    models=records(listed)
    check_adm(models)
    check_wave(models)
    print(f"OK: {len(listed)} artifacts, {len(models)} ACCEL calculations, inputs, tables, "
          "strong-shear failures and full-grid controls checked.")


if __name__=="__main__":
    main()
