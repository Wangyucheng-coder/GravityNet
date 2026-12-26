"""Offline artifact and consistency audit, using only the standard library."""
from pathlib import Path
import hashlib
import json
import math
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
VER = ROOT / "verification"
PROGRAMS = ("exchange_clock", "averaged_rate", "relay_port",
            "integrated_cell", "schur_path", "mobile_band")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    def finite(x):
        v = float(x)
        require(math.isfinite(v), "nonfinite data")
        return v
    return json.loads(path.read_bytes(), parse_float=finite, parse_constant=finite)


def audit_files():
    seen = set()
    for row in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        h, name = row.split("  ", 1)
        p = ROOT / name
        require(p.is_file() and not p.is_symlink() and ROOT in p.resolve().parents and
                p.resolve().relative_to(ROOT).as_posix() == name and name not in seen, name)
        require(digest(p) == h, f"changed file {name}")
        seen.add(name)
    required = {"README.md", "clock-network.pdf", "make_tables.py", "verify.py",
                "verification/research-task.md", "verification/accel-runs.json",
                "verification/README.md"}
    for src in PROGRAMS:
        required.update([f"verification/{src}.py", f"verification/{src}.json"])
    def expand(file):
        required.add(file)
        t = (ROOT/file).read_text(encoding="utf8")
        for tbl in re.findall(r"\\tbl\{([a-z]+)\}", t):
            required.add("tables/"+tbl+".tex")
        return re.sub(r"\\input\{([a-z-]+\.tex)\}", lambda x: expand(x.group(1)), t)
    tex = expand("clock-network.tex")
    require(re.findall(r"\\pg\{(\d\d)\}", tex) == [f"{k:02}" for k in range(1,20)], "sections")
    require(seen == required, f"manifest coverage {seen ^ required}")
    subprocess.run([sys.executable, "-B", str(ROOT/"make_tables.py"), "--check"], check=True)
    return len(seen)


def audit_results():
    meta = read(VER/"accel-runs.json")
    require(tuple(r["name"] for r in meta["checks"]) == PROGRAMS, "result list")
    require(meta["host"] == "ACCEL" and meta["computation_threads"] == 1, "environment")
    objects = {}
    for r in meta["checks"]:
        n = r["name"]
        code, raw = VER/(n+".py"), VER/(n+".json")
        require(digest(raw) == r["output_sha256"] and raw.stat().st_size == r["bytes"], n)
        j = read(raw)
        require(j["host"].lower() == "accel" and j["python"] == meta["python"] and
                j["code_sha256"] == digest(code) == r["code_sha256"], f"source binding {n}")
        require(j["resources"]["peak_working_set_bytes"] > 0 and
                j["resources"]["wall_seconds"] > 0, f"resources {n}")
        objects[n] = j
    x = objects["exchange_clock"]
    rows = x["block_counts_and_quadrature"]
    require([a["r"] for a in rows] == [1,2,3,6,12,32,64], "phase blocks")
    for a in rows:
        require(int(a["exact_count_numerator"])*(a["r"]+1) ==
                int(a["exact_count_denominator"])*a["r"] and a["max_density_error"] < 1e-11,
                "phase check")
    t = x["geometry_and_preparation"]
    require(t["gap_lower"] <= t["complement_gap"] <= t["gap_upper"] and
            t["generator_identity_residual"] < 1e-11 and
            abs(t["disconnected"]["block_cosine"]) < 1e-10 and
            abs(t["unitary_only"]["symmetric_weight"]-t["samples"][0]["symmetric_weight"]) < 1e-10
            and t["samples"][-1]["symmetric_weight"] > .999999, "phase preparation")
    require([v["n"] for v in x["cycle_response"]] == [4,6,8,10] and all(
        abs(v["samples"][-1]["loss_per_amplitude_squared"]/v["loss_coefficient"]-1) < 3e-5
        for v in x["cycle_response"]), "cycle controls")
    a = objects["averaged_rate"]["results"]
    require(a["local_mismatch_min"] > .02 and a["compression_error"] < 1e-12 and
            a["leakage_formula_error"] < 1e-12 and len(a["samples"]) == 8, "rate averaging")
    for s in a["samples"]:
        require(s["readout_covariance_error"] < 1e-11 and s["phase_density_error"] < 1e-11,
                "phase covariance")
        if s["state_bound"] is not None:
            require(s["distance_to_own_effective_state"] <= s["restricted_propagator_error"]
                    <= s["state_bound"], "propagator comparison")
    require(a["samples"][3]["distance_to_common_state"] < .001 and
            a["samples"][-1]["distance_to_common_state"] > .6, "shift control")
    p = objects["relay_port"]
    require(p["balanced"]["mean_energy_defect"] < 1e-12 and
            p["unbalanced"]["work_operator_norm"] < 1e-12 and
            p["unbalanced"]["mean_energy_defect"] > .06 and
            p["shifted"]["work_operator_norm"] > .1, "conversion test")
    require(p["relay"]["reversed_end_disagreement"] > .5 and
            p["relay"]["second_order_error"] < 1e-12 and
            all(u["reduced_trace_distance"] <= u["reduced_bound"] and u["vacuum_error"] <= u["vacuum_bound"]
                for u in p["relay"]["samples"]), "relay estimates")
    raw = objects["integrated_cell"]["results"]
    alt = objects["schur_path"]["results"]
    require(sum(alt["charge_multiplicities"].values()) == raw["full_space"] == 32768 and
            alt["charge_multiplicities"]["2"] == raw["charge_two_space"] == 3108 and
            alt["charge_commutator"] == 0 and raw["exchange_gram_error"] < 1e-11, "charge sectors")
    require(len(raw["cases"]) == len(alt["cases"]) == 3, "cell coverage")
    for a,b in zip(raw["cases"],alt["cases"]):
        require(a["J"] == b["J"] and a["relay_cost"] == b["relay_cost"], "case identity")
        require(len(b["gap_along_path"]) == 9 and min(b["gap_along_path"]) >=
                a["gap_lower_bound"] > .54 and b["end"]["levels"][1] < alt["nonselected_energy_floor"],
                "control gap")
        require(a["distance_to_ideal"] <= a["distance_upper_bound"] and
                a["unconditional_clock_visibility"] > .998 and a["covariance_error"] < 1e-10,
                "clock readout")
        require(b["max_residual"] < 5e-9 and a["eigensolve_residual"] < 1e-5 and
                max(abs(u-v) for u,v in zip(a["eigenvalues"],b["end"]["levels"])) < 1e-6 and
                abs(a["eta_if_conversion_uncoupled"]-b["end"]["eta_missing"]) < 1e-6,
                "independent reconstruction")
    f = objects["mobile_band"]["results"]
    require(f["continuum"]["mixed"] < 1e-11 and f["continuum_fixed_binding"]["mixed"] > .1
            and f["continuum_fixed_binding"]["normal_normal"] < 1e-11, "mixed test")
    pair = f["masses_and_force"]["responses"]
    require(abs(pair[0]["eta_light_first"]) < 1e-7 and abs(pair[1]["eta_light_first"]-.4) < 1e-7,
            "weak force")
    require(len(f["lattice"]) == 3 and all(len(y["samples"]) == 4 and
            y["samples"][-1]["uncoupled_mixed"] > .1 for y in f["lattice"]), "stencils")
    return len(objects)


if __name__ == "__main__":
    print(f"OK: {audit_files()} files, {audit_results()} ACCEL results, tables, controls,"
          " 22 charge sectors and two spectral reconstructions checked.")
