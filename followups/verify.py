"""Check the published package and the four follow-up audits without solvers."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PAPERS = (
    ("24-canonical-gowdy", "verification/verify_followup.py", "runs", 9),
    ("24-clock-network", "verify.py", "checks", 6),
    ("24-constraint-flow", "verify.py", "completed", 13),
    ("24-exchange-fields", "verify.py", "completed", 10),
)


def run(script):
    subprocess.run([sys.executable, "-B", str(script)], cwd=script.parent, check=True)


def main():
    run(HERE.parent / "verify.py")
    counts = []
    for name, entry, field, expected in PAPERS:
        paper = HERE / name
        print(f"Checking {name}", flush=True)
        run(paper / entry)
        data = json.loads((paper / "verification" / "accel-runs.json").read_bytes())
        if data["host"].casefold() != "accel" or len(data[field]) != expected:
            raise ValueError(f"Unexpected host or evidence count for {name}")
        counts.append(len(data[field]))

    # This file is a shared input, not a second independent diagonalization.
    net = HERE / "24-clock-network" / "verification"
    fields = HERE / "24-exchange-fields" / "verification"
    source = (net / "schur_path.json").read_bytes()
    if source != (fields / "schur_path.json").read_bytes():
        raise ValueError("The cited six-loop spectrum differs from its source")
    print("Shared spectrum SHA-256", hashlib.sha256(source).hexdigest())
    print(f"OK: {len(counts)} papers and {sum(counts)} ACCEL records, including two replays.")


if __name__ == "__main__":
    main()
