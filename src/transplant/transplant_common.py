"""Frozen transplant design and artifact checks shared by the GPU runner and CPU scorer."""

from __future__ import annotations

from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import os
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
STREAMS = {
    "p12": ("p12", ("3", "2", "1", "4")),
    "p19_ab": ("p19", ("A", "B")),
    "p19_ba": ("p19", ("B", "A")),
}
SEEDS = (11, 23, 47)
LEVELS = ("ewc", "sgfc")
PAIRS = tuple(product(STREAMS, SEEDS))
FACTORIAL = tuple("".join(bits) for bits in product("01", repeat=3))
CONFIGS = (*FACTORIAL, "ewc_plus_sgfc_wo", "sgfc_plus_ewc_wo")
PROJECTIONS = ("w_b", "w_c", "w_q", "w_o")
EPS32 = float(np.finfo(np.float32).eps)
ATOL = 32 * EPS32
RTOL = 8 * EPS32
GPU_FILES = ("transplant_common.py", "run_transplant.py", "transplant_protocol.json", "logit_references.npz")
SPLITS = ("val", "test")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def locked_code_fingerprint(root):
    files = ("train_eval.py", "build_datasets.py", "models.py")
    return sha256("".join(code_digest(root / n) for n in files).encode("ascii")).hexdigest()


def byte_receipt(payload):
    return {"bytes": len(payload), "sha256": sha256(payload).hexdigest()}


def receipt(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def pair_name(stream, seed):
    return f"{stream}/seed_{seed}"


def prediction_name(stream, seed):
    return f"predictions/{pair_name(stream, seed)}.npz"


def archive_names():
    return {"manifest.json", "transplant_protocol.json", *(prediction_name(*p) for p in PAIRS)}


def original_run(stream, seed, method):
    root = "diagnostics" if method == "rate_swap" else "runs"
    return Path(root) / stream / "decoupled" / method / f"seed_{seed}"


def load_protocol(directory=HERE, expected_sha=None, offline=False):
    path = directory / "transplant_protocol.json"
    lock = digest(path)
    need(expected_sha is None or lock == expected_sha, "Transplant protocol differs from pinned SHA-256")
    p = read_json(path)
    need(
        p["schema"] == 1
        and p["configurations"] == list(CONFIGS)
        and p["seeds"] == list(SEEDS)
        and p["streams"] == {k: list(v[1]) for k, v in STREAMS.items()}
        and set(p["phase1_pairs"]) == {pair_name(*pair) for pair in PAIRS}
        and p["logit_tolerance"] == {"atol": ATOL, "rtol": RTOL}
        and p["bootstrap_replicates"] == 2000,
        "Unexpected locked design",
    )
    implementation = p["code_lf_sha256"]
    need(
        set(implementation) == {"transplant_common.py", "run_transplant.py", "score_transplant.py"},
        "Unexpected implementation inventory",
    )
    for name, sha in implementation.items():
        if offline or name != "score_transplant.py":
            need(code_digest(directory / name) == sha, f"Implementation hash mismatch: {name}")
    need(
        receipt(directory / "logit_references.npz") == p["reference_artifact"],
        "Phase-1 logit references differ from lock",
    )
    return p, lock


def indices_and_ids(ids, domains, splits, domain, split, *, sort=True):
    indices = np.flatnonzero((domains == domain) & (splits == split))
    need(indices.size > 0, f"Empty {split} cohort for {domain}")
    if sort:
        indices = indices[np.argsort(ids[indices], kind="stable")]
    return indices, ids[indices]


def require_close(got, expected, where):
    need(
        got.dtype == expected.dtype == np.float32
        and got.shape == expected.shape
        and got.size > 0
        and np.all(np.isfinite(got))
        and np.all(np.isfinite(expected)),
        f"Invalid FP32 logits: {where}",
    )
    error = np.abs(got.astype(np.float64) - expected)
    limit = ATOL + RTOL * np.abs(expected.astype(np.float64))
    scaled = float(np.max(error / limit))
    need(scaled <= 1.0, f"{where}: max absolute error {error.max():.7g}, {scaled:.3g}× the FP32 bound")
    return {
        "rows": int(got.size),
        "max_abs_error": float(error.max()),
        "max_error_over_tolerance": scaled,
        "bitwise_equal": bool(np.array_equal(got.view(np.uint32), expected.view(np.uint32))),
    }


def test_reference_checks(stream, seed, logits, offsets, refs):
    key = f"{stream}_{seed}"
    originals = refs[f"{key}_endpoints"]
    swaps = refs[f"{key}_rate_swaps"]
    first = offsets[1]
    return {
        label: require_close(observed, expected, f"{stream}/{seed}/{label}")
        for label, observed, expected in (
            ("000", logits[CONFIGS.index("000")], originals[0]),
            ("111", logits[CONFIGS.index("111")], originals[1]),
            ("001_source_rate_swap", logits[CONFIGS.index("001"), :first], swaps[0]),
            ("110_source_rate_swap", logits[CONFIGS.index("110"), :first], swaps[1]),
        )
    }
