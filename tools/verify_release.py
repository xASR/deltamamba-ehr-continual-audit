"""Verify the public release allowlist, locked scores, and Git staging set."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import stat
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "protocols/ARTIFACT_CHECKSUMS.json"
MAX_BYTES = 10_000_000
BLOCK_SUFFIXES = {".npz", ".npy", ".pt", ".pth", ".psv", ".ckpt", ".safetensors", ".pkl", ".pickle",
                  ".zip", ".tar", ".gz", ".7z", ".sqlite", ".parquet", ".feather", ".pyc"}
BLOCK_DIRS = {"processed", "processed_test_labels", "raw", "training_seta", "training_setb", "runs", "sources",
              "__pycache__", ".cache", ".venv", ".pytest_cache", ".ipynb_checkpoints", "node_modules"}
RECORD_KEYS = {"record_id", "record_ids", "patient_id", "patient_ids", "stay_id", "stay_ids", "val_ids", "test_ids",
               "train_ids", "val_logits", "test_logits", "predictions", "outcome", "outcomes"}
SECRET = re.compile(rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{25,}|AKIA[0-9A-Z]{16}")


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def signature(raw):
    return sha256(raw).hexdigest()


def sha(path, lf=False):
    raw = path.read_bytes()
    return signature(raw.replace(b"\r\n", b"\n") if lf else raw)


def forbidden(path):
    parts = tuple(p.lower() for p in path.parts)
    return bool(path.suffix.lower() in BLOCK_SUFFIXES or any(
        "vault" in p or p in BLOCK_DIRS or p == ".env" or p.startswith(".env.") for p in parts
    ))


def regular(path):
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    return not path.is_symlink() and not (attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def check_json(value, path):
    if isinstance(value, dict):
        for key, val in value.items():
            require(key.casefold() not in RECORD_KEYS or not isinstance(val, (dict, list)), f"Record-level field in {path}: {key}")
            check_json(val, path)
    elif isinstance(value, list):
        for v in value:
            check_json(v, path)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def verification(dry_run=False):
    allow = json.loads((ROOT / MANIFEST).read_bytes())["files"]
    actual = set()
    largest = (0, "")
    csv_n = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        require(regular(path), f"Links and junctions are outside the public allowlist: {rel}")
        if rel.parts[0] == ".git":
            if path.is_file():
                require(path.stat().st_size <= MAX_BYTES, f"Oversize internal Git object: {rel}")
            continue
        require(not forbidden(rel), f"Private or cache path inside checkout: {rel}")
        if not path.is_file():
            continue
        key = rel.as_posix()
        raw = path.read_bytes()
        largest = max(largest, (len(raw), key))
        require(len(raw) <= MAX_BYTES, f"File exceeds 10 MB: {rel}")
        require(SECRET.search(raw) is None, f"Credential pattern in {rel}")
        actual.add(key)
        if key != MANIFEST:
            require(key in allow and allow[key] == {"bytes": len(raw), "sha256": signature(raw)}, f"Unlisted or changed file: {rel}")
        if path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                table = csv.reader(f)
                header = next(table)
                require(not RECORD_KEYS.intersection(h.casefold() for h in header), f"Record-level CSV: {rel}")
                require(all(len(r) == len(header) for r in table if r), f"Bad CSV shape: {rel}")
            csv_n += 1
        if path.suffix == ".json":
            check_json(json.loads(raw), rel)
        if path.suffix == ".ipynb":
            notebook = json.loads(raw)
            require(all(not c.get("outputs") and not c.get("attachments") and c.get("execution_count") is None
                        for c in notebook["cells"]), f"Notebook contains private output or executed cells: {rel}")
    require(actual == set(allow) | {MANIFEST}, "Release files are missing")
    verify_locks()

    summary = {"public_files": len(actual), "aggregate_csvs_checked": csv_n, "largest_bytes": largest[0],
               "largest_path": largest[1], "patient_level_files": 0, "label_vaults": 0, "files_over_10_mb": 0}
    if dry_run:
        require(git("rev-parse", "--show-prefix").strip() == b"", "Run in the standalone repository")
        present = {s.decode() for s in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split(b"\0") if s}
        require(present == actual, "Git staging set differs from verified allowlist")
        for name in ("a.npz", "a.pt", "a.pth", "icu.psv", "processed/a.txt", "processed_test_labels/a.txt",
                     "offline_vault_notes.txt", "__pycache__/cached.pyc", ".env"):
            require(git("check-ignore", "--no-index", name).strip(), f"Missing ignore rule for {name}")
        # A clean worktree alone cannot detect an earlier committed private blob.
        historical = git("rev-list", "--objects", "--all").decode().splitlines()
        for entry in historical:
            object_id, _, filename = entry.partition(" ")
            if filename:
                require(not forbidden(Path(filename)), f"Private file in commit history: {filename}")
                require(int(git("cat-file", "-s", object_id)) <= MAX_BYTES, f"Oversize Git history entry: {filename}")
        git("add", "--dry-run", "--all")
        summary["git_dry_run"] = "pass"
        summary["git_candidate_files"] = len(present)
    return summary


def verify_locks():
    lock = json.loads((ROOT / "protocols/DATA_LOCK.json").read_bytes())
    p1 = json.loads((ROOT / "results/phase1/score_audit.json").read_bytes())
    p2 = json.loads((ROOT / "results/phase2/phase2_score_audit.json").read_bytes())
    add = json.loads((ROOT / "results/stage1/upgrade_audit.json").read_bytes())
    require(lock["datasets"] == p1["datasets"] and p1["seeds"] == p2["seeds"] == lock["seeds"], "Cohort or seed lock")
    require(sha(ROOT / "protocols/lambda_lock.json") == p1["lambda_lock_sha256"], "Lambda receipt")
    require(sha(ROOT / "protocols/phase2_protocol.json") == p2["protocol_sha256"], "Phase 2 protocol receipt")
    require(sha(ROOT / "results/phase1/score_audit.json") == p2["phase1_audit_sha256"] == add["phase1_score_audit_sha256"], "Phase 1 score receipt")
    require(sha(ROOT / "results/phase2/phase2_score_audit.json") == add["phase2_score_audit_sha256"], "Phase 2 score receipt")
    reference_code = "".join(sha(ROOT / "src" / name, lf=True) for name in ("train_eval.py", "build_datasets.py", "models.py"))
    require(signature(reference_code.encode()) == p1["code_sha256"] == lock["phase1_code_sha256"], "Phase 1 code receipt")
    require(sha(ROOT / "src/score_results.py") == p1["scorer_sha256"], "Offline Phase 1 scorer receipt")
    require(sha(ROOT / "src/diagnostics/run_upgrades.py") == add["script_sha256"], "Stage 1 scorer receipt")
    p2_protocol = json.loads((ROOT / "protocols/phase2_protocol.json").read_bytes())
    require(sha(ROOT / "protocols/phase1_targets.json") == p2_protocol["phase1_targets_sha256"], "Phase 1 target receipt")
    for name, receipt_key, location in (("phase2", "implementation_lf_sha256", "phase2"),
                                        ("transplant", "code_lf_sha256", "transplant")):
        protocol = json.loads((ROOT / "protocols" / f"{name}_protocol.json").read_bytes())
        require(all(sha(ROOT / "src" / location / file, lf=True) == digest for file, digest in protocol[receipt_key].items()), f"{name} code hashes disagree")
    for a in (p1, p2, add):
        require(a["status"] == "complete", "Incomplete scoring audit")
    for folder, art, a in (("phase1", "outputs", p1), ("phase2", "outputs", p2), ("stage1", "outputs", add)):
        require(all(sha(ROOT / "results" / folder / file) == rec["sha256"] for file, rec in a[art].items()), f"Audited CSV/TeX mismatch: {folder}")
    for s in ("val", "test_descriptive"):
        path = ROOT / "results/stage2" / s
        tx = json.loads((path / "score_audit.json").read_bytes())
        require(tx["status"] == "complete" and tx["n_configurations"] == 90 and
                sha(ROOT / "protocols/transplant_protocol.json") == tx["protocol_sha256"], "Stage 2 lock or score")
        require(all(sha(path / file) == rec["sha256"] for file, rec in tx["artifacts"].items()), f"Transplant result mismatch: {s}")
    stage3c = ROOT / "results/stage3c"
    workload = json.loads((stage3c / "clinical_workload_val_tuned_audit.json").read_bytes())
    require(sha(stage3c / "clinical_workload_val_tuned.csv") == workload["output_sha256"], "VAL threshold result receipt")
    diagram = json.loads((ROOT / "results/figures/deltamamba_methodology_audit.json").read_bytes())
    require(sha(ROOT / "src/figures/deltamamba_methodology.drawio") == diagram["diagram_sha256"], "Methodology diagram receipt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-dry-run", action="store_true", help="Also check staging, ignore rules and history")
    print(json.dumps(verification(parser.parse_args().git_dry_run), indent=2))
