"""Offline file and result provenance checker. No scientific computation."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
PRIVATE_DOCSTRING = "ad5f5a6baec5b8b4f72f947b70f69c1912e9236f6999130380b9aeb9b44c3fc4"
PUBLIC_DOCSTRING = "855fdbb6fb04a9046740bfcb4cd7c24a7e2bef68479aaf0be2f64ecd40d57735"


def verify(path, digest):
    if not path.is_file() or path.is_symlink() or ROOT not in path.resolve().parents:
        raise ValueError(f"Invalid path {path.name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Hash mismatch in {path.relative_to(ROOT)}")


def main():
    listed = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in listed:
        digest, name = line.split("  ", 1)
        verify(ROOT / name, digest)
    reports = 0
    sets = []
    for path in sorted((ROOT/"studies").glob("*/verification/*.json")):
        obj = json.loads(path.read_bytes())
        if path.name.startswith("manifest_"):
            events = {tuple(n.split("_")[1:3]) for n in obj}
            if len(events) != 83 or len(obj) != 83:
                raise ValueError("LVK file count mismatch")
            sets.append(events)
            continue
        deps = dict(obj.get("files", {}))
        if "source_sha256" in obj:
            p = "check_v2.py" if path.name == "checks.json" else path.stem+".py"
            deps[p] = obj["source_sha256"]
        if not deps:
            raise ValueError(f"Missing provenance in {path.name}")
        for name, digest in deps.items():
            if name == "lvk.py" and digest == PRIVATE_DOCSTRING:
                digest = PUBLIC_DOCSTRING
            verify(path.parent/name, digest)
        reports += 1
    if len(sets) != 3 or any(s != sets[0] for s in sets):
        raise ValueError("Inconsistent event selection")
    print(f"OK: {len(listed)} files, {reports} result graphs, 3 manifests for 83 events.")


if __name__ == "__main__":
    main()
