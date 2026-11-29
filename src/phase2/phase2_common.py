"""CPU-only protocol, archive receipts and scale-selection rules."""

import argparse
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (11, 23, 47)
ORDERS = {"p12": ("3", "2", "1", "4"), "p19_ab": ("A", "B"), "p19_ba": ("B", "A")}
ARMS = ("sgfc_matched", "paired", "shuffled")
BASES = ("adapter_naive", "ewc", "lwf", "sgfc", "seq_ft")
GRID = (100.0, 1000.0, 10000.0, 100000.0, 1000000.0)


def need(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        h = hashlib.sha256()
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def receipt(path):
    return {"sha256": digest(path), "bytes": Path(path).stat().st_size}


def read(path):
    return json.loads(Path(path).read_bytes())


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def json_bytes(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def save(path, obj):
    data = json_bytes(obj)
    atomic(path, lambda f: f.write(data))


def geo(xs):
    xs = list(xs)
    need(xs and all(math.isfinite(x) and x > 0 for x in xs), "Invalid geometric-mean input")
    return math.exp(statistics.mean(map(math.log, xs)))


def build_targets(project):
    """Extract only aggregate fit logs and hashes. No prediction arrays or labels."""
    audit = read(project / "scored/score_audit.json")
    need(
        audit["status"] == "complete"
        and audit["missing_prediction_rows"] == 0
        and audit["n_training_runs"] + audit["n_rate_swap_runs"] == 288,
        "Phase-1 audit",
    )
    data = {
        d: {k: a[k] for k in ("manifest_sha256", "artifact_sha256")} for d, a in audit["datasets"].items()
    }
    result = dict(
        schema=1,
        datasets=data,
        code_sha256=audit["code_sha256"],
        lambda_lock_sha256=audit["lambda_lock_sha256"],
        runs={},
    )
    for stream, order in ORDERS.items():
        ds = stream[:3]
        for seed in SEEDS:
            root = project / f"seed_{seed}"
            need(digest(root / "lambda_lock.json") == result["lambda_lock_sha256"], "Changed lambda lock")
            hashes, source, targets = {}, None, {}
            for arm in BASES:
                f = root / "runs" / stream / "decoupled" / arm / f"seed_{seed}" / "metrics.json"
                m = read(f)
                expected = dict(
                    schema_version=1,
                    **data[ds],
                    code_sha256=result["code_sha256"],
                    dataset=ds,
                    lambda_cl=100.0,
                    lambda_lock_sha256=result["lambda_lock_sha256"],
                    method=arm,
                    order=list(order),
                    pilot=False,
                    seed=seed,
                    stream=stream,
                    timing="decoupled",
                )
                need(m["identity"] == expected and m["status"] == "complete", f"Identity: {f}")
                source = source or m["source_sha256"]
                need(len(source) == 64 and m["source_sha256"] == source, f"Source disagreement: {f}")
                hashes[arm] = digest(f)
                if arm == "ewc":
                    for k, stage in enumerate(m["stages"][1:], 2):
                        fit = stage["fit"]
                        h = [e["val_penalty_to_bce"] for e in fit["history"]]
                        best = fit["best_epoch"]
                        need(
                            stage["stage"] == k
                            and stage["domain_id"] == order[k - 1]
                            and 5 <= len(h) <= 15
                            and 1 <= best <= len(h)
                            and fit["best_epoch_penalty_to_bce"] == h[best - 1],
                            f"History: {f}",
                        )
                        geo(h)
                        targets[str(k)] = dict(history=h, best_epoch=best)
            result["runs"][f"{stream}/{seed}"] = dict(
                source_sha256=source, metrics_sha256=hashes, ewc=targets
            )
    return result


def locks(directory=HERE, *, offline=False):
    p = directory / "phase2_protocol.json"
    obj = read(p)
    target = directory / "phase1_targets.json"
    need(digest(target) == obj["phase1_targets_sha256"], "Archived EWC target hash mismatch")
    required = {"phase2_run.py", "phase2_common.py", "score_phase2.py"}
    need(set(obj["implementation_lf_sha256"]) == required, "Incomplete protocol code lock")
    for fname, sha in obj["implementation_lf_sha256"].items():
        if fname == "score_phase2.py" and not offline:
            continue
        need(code_hash(directory / fname) == sha, f"Implementation differs from protocol: {fname}")
    return obj, read(target), digest(p)


def identity(stream, seed, arm, targets, lock_id):
    rec = targets["runs"][f"{stream}/{seed}"]
    return dict(
        stream=stream,
        seed=seed,
        method=arm,
        timing="decoupled",
        dataset=stream[:3],
        order=list(ORDERS[stream]),
        source_sha256=rec["source_sha256"],
        phase1_code_sha256=targets["code_sha256"],
        lambda_lock_sha256=targets["lambda_lock_sha256"],
        protocol_sha256=lock_id,
        **targets["datasets"][stream[:3]],
    )


def derange(indices, lengths, ids, seed, width=64):
    """Length-rank buckets; merge a singleton tail before cyclic permutation."""
    indices = np.asarray(indices, dtype=np.int64)
    need(
        len(indices) >= 2 and len(np.unique(indices)) == len(indices) and width >= 2,
        "Derangement needs distinct records and buckets of at least two",
    )
    sorted_ids = indices[np.lexsort((ids[indices], lengths))]
    buckets = [sorted_ids[i : i + width] for i in range(0, len(indices), width)]
    if len(buckets) > 1 and len(buckets[-1]) == 1:
        buckets[-2:] = [np.concatenate(buckets[-2:])]
    rng = np.random.default_rng(seed)
    donors = np.full(len(ids), -1, dtype=np.int64)
    for bucket in buckets:
        ring = rng.permutation(bucket)
        donors[ring] = np.roll(ring, 1)
    need(
        np.all(donors[indices] != indices) and np.array_equal(np.sort(donors[indices]), np.sort(indices)),
        "Invalid TRAIN/VAL-local permutation",
    )
    return donors


def schedule_seed(seed, stream, stage, split):
    payload = f"{seed}|{stream}|{stage}|{split}|schedule-permutation-v1"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") & ((1 << 63) - 1)


def probe_indices(names, indices, stream, seed, stage):
    def key(i):
        payload = f"phase2-probe-v1|{stream}|{seed}|{stage}|{names[i]}"
        return hashlib.sha256(payload.encode()).digest(), str(names[i])

    need(len(indices) >= 64, "Too few TRAIN records for the 64-record probe")
    return np.asarray(sorted(indices, key=key)[:64], dtype=np.int64)


def ids_digest(names, indices):
    return hashlib.sha256(("\n".join(map(str, names[indices])) + "\n").encode()).hexdigest()


def fit_scales(history, best):
    need(len(history) >= 5 and 1 <= best <= len(history), "Invalid full-horizon update history")
    return geo(history[:5]), history[best - 1]


def evaluate_candidate(coef, by_seed, targets, stream, stage):
    records, logs = {}, []
    for seed in SEEDS:
        f = by_seed[str(seed)]
        if not f["finite"]:
            return dict(coef=coef, valid=False, reason=f["reason"], seeds=by_seed)
        rec = targets["runs"][f"{stream}/{seed}"]["ewc"][str(stage)]
        baseline = fit_scales(rec["history"], rec["best_epoch"])
        if not all(math.isfinite(x) and x > 0 for x in f["history"]):
            return dict(
                coef=coef, valid=False, reason="nonpositive or nonfinite realized penalty", seeds=by_seed
            )
        scales = fit_scales(f["history"], f["best_epoch"])
        ratios = [a / b for a, b in zip(scales, baseline)]
        if not all(math.isfinite(x) and x > 0 for x in ratios):
            return dict(coef=coef, valid=False, reason="degenerate realized scale", seeds=by_seed)
        records[str(seed)] = dict(realized=scales, target=baseline, ratio=ratios)
        logs.append(ratios)
    g = [geo(x[i] for x in logs) for i in (0, 1)]
    ok = all(0.8 <= x <= 1.25 for x in g) and all(0.5 <= v <= 2 for pair in logs for v in pair)
    return dict(
        coef=coef,
        valid=True,
        eligible=ok,
        error=max(abs(math.log(x)) for x in g),
        group_ratios=g,
        comparisons=records,
        seeds=by_seed,
    )


def midpoint(rows):
    if any(r.get("eligible") for r in rows):
        return None
    grid = sorted(rows, key=lambda r: r["coef"])
    pairs = []
    for a, b in zip(grid, grid[1:]):
        if a["valid"] and b["valid"]:
            lo, hi = [math.log(r["group_ratios"][0]) for r in (a, b)]
            if lo * hi <= 0:
                pairs.append((max(abs(lo), abs(hi)), a["coef"], b["coef"]))
    if pairs:
        _, a, b = min(pairs)
        return math.sqrt(a * b)
    return None


def choose(rows):
    valid = [r for r in rows if r["valid"]]
    need(valid, "Every coefficient failed on at least one seed")
    row = min(valid, key=lambda r: (not r["eligible"], r["error"], r["coef"]))
    return row["coef"], row["eligible"]


def decision_path(root, stream, stage):
    return root / "decisions" / stream / f"stage_{stage}.json"


def run_dir(root, stream, seed, arm):
    return root / "runs" / stream / arm / f"seed_{seed}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce the archived TRAIN/VAL targets offline")
    parser.add_argument("--project_dir", type=Path, required=True)
    args = parser.parse_args()
    result = build_targets(args.project_dir)
    path = HERE / "phase1_targets.json"
    if path.exists():
        need(read(path) == result, "Existing locked targets differ")
    else:
        save(path, result)
    print(digest(path), path)
