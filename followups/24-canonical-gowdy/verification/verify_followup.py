"""Offline consistency checks for GravityNet follow-up 24. No solver imports."""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER = ROOT.parent
REQUIRED = {
    "canonical_checks": "canonical_checks",
    "canonical_gowdy": "canonical_gowdy",
    "canonical_gowdy.replay": "canonical_gowdy",
    "translation_quantum": "translation_quantum",
    "translation_quantum.replay": "translation_quantum",
    "polynomial_adm": "polynomial_adm",
    "proper_length": "proper_length_task",
    "matching_clocks": "matching_clocks",
    "ground_clock": "ground_clock",
}
DEPS = {"proper_length": "translation_quantum.py", "ground_clock": "matching_clocks.py"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    def reject(value):
        raise ValueError(f"Invalid number in {path.name}: {value}")
    def checked_float(value):
        f = float(value)
        return f if math.isfinite(f) else reject(value)
    return json.loads(path.read_bytes(), parse_constant=reject, parse_float=checked_float)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(path: Path, expected: str) -> None:
    if not path.is_file() or path.is_symlink() or ROOT not in path.resolve().parents:
        raise ValueError(f"invalid evidence path {path}")
    got = digest(path)
    if got != expected:
        raise ValueError(f"hash mismatch {path.name}: {got} != {expected}")


def verify_package():
    listing = PAPER / "SHA256SUMS"
    seen = set()
    for line in listing.read_text(encoding="utf8").splitlines():
        h, name = line.split("  ", 1)
        file = PAPER / name
        check(name not in seen and not file.is_symlink() and file.is_file()
              and PAPER in file.resolve().parents and file.resolve().relative_to(PAPER).as_posix() == name,
              f"duplicate or invalid path {name}")
        check(re.fullmatch("[a-f0-9]{64}", h) and digest(file) == h, f"package mismatch {name}")
        seen.add(name)
    required = {"README.md", "canonical-gowdy.pdf", "canonical-gowdy.tex", "make_tables.py",
                "verification/verify_followup.py", "verification/accel-runs.json",
                "verification/README.md", "verification/research-task.md", "verification/attempts/README.md",
                "verification/attempts/matching_clocks_phase_reference.py"}
    required.update(f"verification/{k}.json" for k in REQUIRED)
    required.update(f"verification/{v}.py" for v in REQUIRED.values())
    def expand(name):
        required.add(name)
        raw = (PAPER / name).read_text(encoding="utf8")
        return re.sub(r"\\input\{([a-z-]+\.tex)\}", lambda m: expand(m.group(1)), raw)
    tex = expand("canonical-gowdy.tex")
    check(re.findall(r"\\phead\{(\d+)\}", tex) == [f"{n:02}" for n in range(1, 26)],
          "paper sections out of order")
    check(required <= seen, f"missing coverage {sorted(required - seen)}")
    return len(seen)


def main() -> None:
    count = verify_package()
    manifest = load_json(ROOT / "accel-runs.json")
    if manifest["host"] != "ACCEL" or manifest["threads"] != 1:
        raise ValueError("manifest host or thread limit changed")
    data = {}
    for run in manifest["runs"]:
        k = Path(run["result"]).stem
        check(k in REQUIRED and k not in data and run["source"] == REQUIRED[k]+".py"
              and run["result"] == k+".json" and run.get("dependency") == DEPS.get(k),
              f"invalid result binding {k}")
        result = ROOT / run["result"]
        source = ROOT / run["source"]
        require(result, run["sha256"])
        require(source, run["source_sha256"])
        obj = data[k] = load_json(result)
        check(obj["python"] == manifest["python"] and obj["evidence"] ==
              ("exact-check" if k == "canonical_checks" else "numerical-evidence"), f"wrong metadata {k}")
        if obj.get("host", "").split(".")[0].casefold() != "accel":
            raise ValueError(f"{run['result']} was not produced on ACCEL")
        if obj.get("code_sha256") != run["source_sha256"]:
            raise ValueError(f"embedded source hash mismatch {run['result']}")
        if "dependency" in run:
            require(ROOT / run["dependency"], run["dependency_sha256"])
            if obj.get("source_sha256") != run["dependency_sha256"]:
                raise ValueError(f"embedded dependency hash mismatch {run['result']}")
        if obj.get("resources", {}).get("peak_working_set_bytes", 0) <= 0:
            raise ValueError(f"missing resources {run['result']}")
    check(set(data) == set(REQUIRED), "incomplete run list")
    check([f["path"] for f in manifest["failed_attempts"]] ==
          ["attempts/matching_clocks_phase_reference.py"], "incomplete failure list")
    for fail in manifest["failed_attempts"]:
        require(ROOT / fail["path"], fail["sha256"])

    for k in ("canonical_gowdy", "translation_quantum"):
        no_time = lambda d: {field: value for field, value in d.items() if field != "resources"}
        check(no_time(data[k]) == no_time(data[k + ".replay"]), f"physical fields differ for {k}")
    c = data["canonical_gowdy.replay"]
    check([row["K"] for row in c["values"]] == [4, 8, 12, 16, 24, 32], "classical bands")
    check(c["values"][-1]["lambda_error"] < 2e-8 and c["K12_max_change_in_reported_errors"] < 2e-9
          and abs(c["values"][0]["path_rectangle"]["bare"]) > 1e-6
          and all(abs(c["values"][i]["path_rectangle"]["corrected"]) < 2e-9 for i in (0, 2))
          and all(x["corrected_e_at_origin"] < 0 for x in c["negative_flux_control"]["rows"])
          and abs(c["nonzero_momentum_control"]["loop_integral_final"]) > .01, "classical controls")
    q = data["translation_quantum.replay"]
    check(q["basis_dimension"] == 15 and q["raw_path_matrix_max"] > .1
          and q["corrected_path_matrix_max"] < 1e-10 and q["heisenberg_balance_max"] < 1e-10
          and q["unitarity_error_terminal"] < 1e-9 and q["quadrature_change"] < 1e-5
          and q["clocked_null_min_eigenvalue"] > 0, "quantum controls")
    adm = data["polynomial_adm"]
    check([(t["points_per_axis"], t["seed"]) for t in adm["tests"]] ==
          [(23, 919117), (27, 919117), (27, 207725)], "ADM case coverage")
    for t in adm["tests"]:
        check(t["finite"]["stencil"]["radius_per_axis"] == 10
              and abs(t["nearest"]["residual"]["CC"]) > 1e-6
              and abs(t["project_gradients_back_to_B1"]["residual"]["CC"]) > 1e-4
              and abs(t["wrong_matter"]["residual"]["CC"]) > 1e-6
              and abs(t["wrong_matter"]["residual"]["CC"] -
                      t["wrong_matter_analytic_CC_residual"]) < 1e-13, "ADM controls")
    witness = adm["constrained_band_leak"]
    for k in ("normal_k7", "tangential_k4"):
        check(abs(witness[k+"_analytic"]) > 1e-8 and
              abs(witness[k+"_analytic"]-witness[k+"_cosine_coeff"]) < 1e-13, "band leakage")
    if max(abs(t["finite"]["residual"][b]) for t in adm["tests"] for b in ("CC", "DC", "DD")) > 2e-15:
        raise ValueError("finite ADM bracket residual is outside the recorded tolerance")
    loops = data["matching_clocks"]["matching_loops"]
    check(loops["relative_system_projector_max_error"] < 1e-12 and
          loops["detuned_material_offblock_norm"] > .05 and
          loops["lowest_dark_minus_full_ground"] > .01, "phase/detuning controls")
    if loops["dark_subspace_leakage_norm"] > 1e-12 or loops["mismatched_flip_offblock_norm"] < .05:
        raise ValueError("matching-clock control check failed")
    ground = data["ground_clock"]["results"]
    if not (ground["clock_sector_gap_lower_bound"] > 0 and ground["ground_state_residual"] < 1e-12):
        raise ValueError("ground-clock gap check failed")
    if ground["controls"]["no_exchange_dark_minus_ground"] < .01:
        raise ValueError("missing-exchange control failed")
    check(ground["controls"]["opposite_exchange_sign_dark_minus_ground"] > .01
          and ground["clock_sector_gap_actual"] >= ground["clock_sector_gap_lower_bound"]
          and len(ground["broken_matching"]) == 2
          and all(0 < b["ground_leakage_norm"] <= b["bound"] for b in ground["broken_matching"]),
          "gap and broken-matching controls")
    check([p["duration"] for p in ground["preparation"]] == [4, 12, 36]
          and all(abs(p["loss"]-p["rotating_frame_loss"]) < 2e-11 and
                  0 <= p["loss"] <= p["upper_bound"]+1e-12 for p in ground["preparation"]),
          "controlled preparation")
    length = data["proper_length"]
    key = "selected_naive_cumulative_difference_min_eigenvalue"
    check(abs(length["commuting_control"][key]) < 1e-12 and length["rotating_two_level"][key] < -.05
          and length["gowdy"][key] < -.001, "threshold controls")
    for k in ("commuting_control", "rotating_two_level", "gowdy"):
        ruler = length[k]
        check(max(ruler[field] for field in ("sharp_normalization_op_error", "sharp_idempotence_op_error",
                                             "sharp_orthogonality_op_error", "sharp_covariance_error",
                                             "smooth_covariance_error")) < 1e-7 and
              len(ruler["mollified"]) == 4 and all(m["frame_min_eigenvalue"] > 1e-4 and
              m["normalization_op_error"] < 1e-10 for m in ruler["mollified"]), f"ruler controls {k}")
    exact = data["canonical_checks"]
    check(exact["local_scalar_clock"]["density_bracket_coefficient"] == "0"
          and exact["proper_length_threshold_control"]["determinant_of_positive_arc_increment"] == "9/32"
          and exact["operator_ordering"]["negative_control_terms"] == 2, "exact controls")
    if any(exact["operator_ordering"]["differential_operator_nonzero_coefficients"][b] != 0
           for b in ("CC", "DC", "DD")):
        raise ValueError("exact Weyl check failed")
    print(f"OK: {count} files, {len(data)} ACCEL results, 2 matching replays, 1 preserved failure, "
          "section order, hashes and recorded controls verified.")


if __name__ == "__main__":
    main()
