r"""Score the locked DeltaMamba-EHR runs on CPU after results are finalized.

Python 3.10+ and NumPy 1.24+ are sufficient. The scorer does not import PyTorch.

    python score_results.py --data_dir processed \
        --labels_dir processed_test_labels --runs_dir results --out_dir scored

Pass the results root or its runs subdirectory. For three separate account
exports, repeat --runs_dir once per account. Include runs, diagnostics, and
the shared lambda_lock.json. At least one copy of the lock is required.
Keep each predictions.npz and metrics.json together. Checkpoint receipts in
metrics.json are required for lineage checks. The final.pt files can be omitted
from lightweight exports. Any included final.pt is checksum-verified.

All locked seeds, both hospital directions, the reverse P12 sensitivity runs,
and all scheduled rate swaps are required. AUPRC is non-interpolated average
precision using the logits. Retained metrics weight prior domains equally.
BWT is final retained AP minus acquisition AP, averaged over prior domains.
The paired bootstrap resamples released records within dataset, domain, and
binary outcome. It uses the same resample for all arms, stages, and seeds, and
averages the per-seed contrasts within each replicate.

The outputs are aggregate CSVs, booktabs table fragments, and a score audit.
Use \usepackage{booktabs} in the manuscript preamble.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np


SCHEMA_VERSION = 1
SEEDS = (11, 23, 47)
TIMINGS = ("vanilla", "time_embedding", "direct_dt", "decoupled")
METHODS = ("frozen", "seq_ft", "adapter_naive", "ewc", "lwf", "replay", "sgfc")
CONTRAST_ARMS = (("decoupled", "sgfc"), ("decoupled", "ewc"),
                 ("vanilla", "sgfc"), ("vanilla", "ewc"))
SWAPS = (("sgfc", "ewc"), ("ewc", "sgfc"))
LAMBDA_GRID = (10.0, 100.0, 500.0, 2000.0)
STREAMS = {
    "p12": ("p12", ("3", "2", "1", "4")),
    "p19_ab": ("p19", ("A", "B")),
    "p19_ba": ("p19", ("B", "A")),
    "reverse_p12": ("p12", ("4", "1", "2", "3")),
    "p12_pooled": ("p12", ("3", "2", "1", "4")),
    "p19_pooled": ("p19", ("A", "B")),
}
CL_STREAMS = ("p12", "p19_ab", "p19_ba", "reverse_p12")
PRIMARY_STREAMS = ("p12", "p19_ab", "p19_ba")
DECAY_GRID = {
    "p12": (0.0, 1 / 60, 0.25, 1.0, 4.0, 12.0, 24.0, 48.0),
    "p19": (0.0, 1.0, 2.0, 4.0, 8.0, 12.0),
}
LANDMARK_MINUTES = {"p12": 2880, "p19": 720}
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261127
BOOTSTRAP_BATCH = 48
METRICS = ("auprc", "auroc", "ece_10", "brier")
METADATA = ("schema_version", "dataset", "manifest_sha256", "stream", "timing", "method", "seed")
PREDICTION_STRINGS = ("record_id", "domain_id", "phase", "receiver_method", "theta_donor_method")
PREDICTION_INTS = ("stage", "model_stage", "domain_stage")
PREDICTION_FLOATS = ("logits", "probabilities", "measurements_per_hour")
LABEL_FIELDS = {"schema_version", "dataset", "manifest_sha256", "record_id", "domain_id", "outcome"}
SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ScoreError(ValueError):
    """An input or completion record violates the locked analysis contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ScoreError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_hash(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def json_object(raw: bytes, path: Path) -> dict:
    try:
        value = json.loads(raw)
    except (UnicodeError, ValueError) as error:
        raise ScoreError(f"Invalid JSON at {path}: {error}") from error
    require(isinstance(value, dict), f"Expected a JSON object at {path}")
    return value


def match_identity(actual: Any, expected: dict, path: Path) -> None:
    require(isinstance(actual, dict), f"Missing identity in {path}")
    for key, value in expected.items():
        if key not in actual or actual[key] != value:
            raise ScoreError(f"{path}: {key} differs (expected {value!r}, found {actual.get(key)!r})")


def scalar(archive: Any, name: str, path: Path) -> Any:
    value = archive[name]
    require(value.shape == (), f"{path}: field {name!r} must be scalar")
    return value.item()


def vector(archive: Any, name: str, kind: str, path: Path, n: int | None = None) -> np.ndarray:
    value = archive[name]
    require(value.ndim == 1 and value.dtype.kind in kind and (n is None or len(value) == n),
            f"{path}: field {name!r} has unexpected shape or dtype")
    return value


def number(value: Any, field: str, path: Path) -> float:
    require(
        not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
        f"{path}: field {field!r} must be a finite nonnegative number",
    )
    return float(value)


@dataclass(frozen=True)
class Domain:
    ids: np.ndarray
    labels: np.ndarray
    densities: np.ndarray
    train_cutpoints: np.ndarray


@dataclass(frozen=True)
class Dataset:
    name: str
    manifest_sha256: str
    artifact_sha256: str
    labels_sha256: str
    channel_count: int
    domains: dict[str, Domain]

    def identity(self) -> dict:
        return {"dataset": self.name, "manifest_sha256": self.manifest_sha256,
                "artifact_sha256": self.artifact_sha256}


def split_manifest(
    dataset: str, ids: np.ndarray, partitions: np.ndarray, domains: np.ndarray, splits: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    indices = np.argsort(ids, kind="stable")
    for record_id, part, domain, split in zip(ids[indices], partitions[indices], domains[indices], splits[indices]):
        digest.update(f"{dataset}|{record_id}|{part}|{domain}|{split}\n".encode("ascii"))
    return digest.hexdigest()


def measurement_density(values: np.ndarray, offsets: np.ndarray, landmark_minutes: int) -> np.ndarray:
    """Count finite dynamic-channel observations per patient per landmark hour."""
    count = np.zeros(len(values) + 1, dtype=np.int64)
    for start in range(0, len(values), 100_000):
        stop = min(start + 100_000, len(values))
        count[start + 1:stop + 1] = np.count_nonzero(np.isfinite(values[start:stop]), axis=1)
    np.cumsum(count, out=count)
    return (np.diff(count[offsets]) / (landmark_minutes / 60)).astype(np.float32)


def load_dataset(data_dir: Path, labels_dir: Path, name: str) -> Dataset:
    data_path = data_dir / f"{name}.npz"
    labels_path = labels_dir / f"{name}_test_labels.npz"
    with np.load(data_path, allow_pickle=False) as data:
        version = scalar(data, "schema_version", data_path)
        manifest = scalar(data, "manifest_sha256", data_path)
        landmark = scalar(data, "landmark_min", data_path)
        require(version == SCHEMA_VERSION and scalar(data, "dataset", data_path) == name
                and valid_hash(manifest) and landmark == LANDMARK_MINUTES[name],
                f"{data_path}: incompatible dataset metadata")
        ids = vector(data, "record_id", "U", data_path)
        n = len(ids)
        domains = vector(data, "domain_id", "U", data_path, n)
        partitions = vector(data, "release_partition", "U", data_path, n)
        splits = vector(data, "split", "U", data_path, n)
        outcomes = vector(data, "outcome", "i", data_path, n)
        names = vector(data, "dynamic_names", "U", data_path)
        test = splits == "test"
        order = STREAMS[f"{name}_pooled"][1]
        require(n > 0 and np.unique(ids).size == n and np.all(ids != "")
                and set(domains) == set(order) and set(splits) == {"train", "val", "test"}
                and np.all(outcomes[test] == -1) and np.isin(outcomes[~test], (0, 1)).all(),
                f"{data_path}: invalid cohort membership or sealed outcomes")
        require(manifest == split_manifest(name, ids, partitions, domains, splits),
                f"{data_path}: split manifest does not match its records")
        offsets = vector(data, "offsets", "iu", data_path, n + 1).astype(np.int64, copy=False)
        values = data["values"]
        require(values.ndim == 2 and values.dtype.kind == "f" and values.shape[1] == len(names)
                and len(names) > 0 and offsets[0] == 0 and offsets[-1] == len(values)
                and np.all(np.diff(offsets) >= 0),
                f"{data_path}: invalid ragged feature values")
        density = measurement_density(values, offsets, landmark)
        del values

    artifact_hash = sha256_file(data_path)
    audit_path = data_dir / f"{name}_audit.json"
    audit = None
    if audit_path.is_file():
        audit = json_object(audit_path.read_bytes(), audit_path)
        match_identity(audit, {"schema_version": SCHEMA_VERSION, "dataset": name,
                              "manifest_sha256": manifest, "artifact_sha256": artifact_hash}, audit_path)
    with np.load(labels_path, allow_pickle=False) as sealed:
        require(set(sealed.files) == LABEL_FIELDS, f"{labels_path}: incompatible sealed-label fields")
        require(scalar(sealed, "schema_version", labels_path) == SCHEMA_VERSION
                and scalar(sealed, "dataset", labels_path) == name
                and scalar(sealed, "manifest_sha256", labels_path) == manifest,
                f"{labels_path}: sealed labels disagree with the cohort manifest")
        count = int(test.sum())
        label_ids = vector(sealed, "record_id", "U", labels_path, count)
        label_domains = vector(sealed, "domain_id", "U", labels_path, count)
        labels = vector(sealed, "outcome", "iu", labels_path, count)
        by_id = np.argsort(label_ids, kind="stable")
        test_indices = np.flatnonzero(test)
        test_indices = test_indices[np.argsort(ids[test_indices], kind="stable")]
        require(np.array_equal(label_ids[by_id], ids[test_indices])
                and np.array_equal(label_domains[by_id], domains[test_indices])
                and np.isin(labels, (0, 1)).all(),
                f"{labels_path}: label IDs, domains, or outcomes disagree with the sealed test split")
        labels = labels[by_id].astype(np.uint8, copy=False)

    domain_data = {}
    for domain in order:
        member = domains[test_indices] == domain
        y = labels[member]
        train_density = density[(splits == "train") & (domains == domain)]
        require(0 < int(y.sum()) < len(y) and bool(len(train_density)),
                f"{data_path}: domain {domain} needs TRAIN records and both test outcomes")
        if audit is not None and "domains" in audit:
            counts = audit["domains"][domain]["splits"]["test"]
            match_identity(counts, {"n": len(y), "positive": int(y.sum())}, audit_path)
        member_indices = test_indices[member]
        domain_data[domain] = Domain(
            ids[member_indices], y, density[member_indices], np.quantile(train_density, (0.25, 0.5, 0.75)),
        )
    return Dataset(name, manifest, artifact_hash, sha256_file(labels_path), len(names), domain_data)


@dataclass(frozen=True)
class Calibration:
    lambda_cl: float
    lock_sha256: str
    code_sha256: str


def load_lock(roots: Sequence[Path], p12: Dataset) -> Calibration:
    paths = [root / "lambda_lock.json" for root in roots if (root / "lambda_lock.json").is_file()]
    require(bool(paths), "Missing lambda_lock.json beside the scored runs and diagnostics")
    raw = paths[0].read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(all(sha256_file(path) == digest for path in paths[1:]),
            "The result roots carry different lambda_lock.json contents")
    lock = json_object(raw, paths[0])
    identity = lock.get("identity")
    match_identity(identity, {"schema_version": SCHEMA_VERSION, **p12.identity(), "stream": "p12",
                              "timing": "decoupled", "order": list(STREAMS["p12"][1]), "pilot": False}, paths[0])
    require(lock.get("schema_version") == SCHEMA_VERSION and lock.get("kind") == "validation_lambda_calibration"
            and identity["pilot"] is False and valid_hash(identity.get("code_sha256"))
            and lock.get("lambda_cl") in LAMBDA_GRID,
            f"{paths[0]}: invalid full-horizon calibration lock")
    fit = lock.get("source_fit")
    trials = lock.get("trials")
    require(isinstance(fit, dict) and fit.get("max_epochs") == 25
            and isinstance(trials, list) and len(trials) == 8
            and all(isinstance(row, dict) and isinstance(row.get("fit"), dict)
                    and row["fit"].get("max_epochs") == 15 for row in trials),
            f"{paths[0]}: calibration must use the 25/15 source/update epoch caps")
    require({(row.get("lambda_cl"), row.get("method")) for row in trials}
            == {(value, method) for value in LAMBDA_GRID for method in ("sgfc", "ewc")},
            f"{paths[0]}: incomplete paired calibration trials")
    return Calibration(float(lock["lambda_cl"]), digest, identity["code_sha256"])


@dataclass(frozen=True)
class RunKey:
    stream: str
    timing: str
    method: str
    seed: int

    @property
    def order(self) -> tuple[str, ...]:
        return STREAMS[self.stream][1]

    @property
    def dataset(self) -> str:
        return STREAMS[self.stream][0]

    def directory(self) -> Path:
        root = "diagnostics" if self.method == "rate_swap" else "runs"
        return Path(root) / self.stream / self.timing / self.method / f"seed_{self.seed}"

    def columns(self) -> dict:
        return {"dataset": self.dataset, "stream": self.stream, "timing": self.timing,
                "method": self.method, "seed": self.seed}


def expected_runs() -> tuple[RunKey, ...]:
    all_runs = []
    for seed in SEEDS:
        for stream in PRIMARY_STREAMS:
            all_runs.extend(RunKey(stream, t, m, seed) for t in TIMINGS for m in METHODS)
            all_runs.append(RunKey(stream, "grud", "grud", seed))
        all_runs.extend(RunKey("reverse_p12", t, m, seed) for t, m in CONTRAST_ARMS)
        all_runs.extend(RunKey(f"{name}_pooled", "decoupled", "pooled", seed) for name in ("p12", "p19"))
        all_runs.extend(RunKey(stream, "decoupled", "rate_swap", seed) for stream in PRIMARY_STREAMS)
    return tuple(all_runs)


def locate_runs(roots: Sequence[Path]) -> dict[RunKey, tuple[Path, Path]]:
    found = {}
    missing = []
    for key in expected_runs():
        relative = key.directory()
        hits = [(root, root / relative) for root in roots if (root / relative / "metrics.json").is_file()]
        require(len(hits) <= 1, f"Duplicate committed run {relative} in the supplied result roots")
        if hits:
            found[key] = hits[0]
        else:
            missing.append(str(relative / "metrics.json"))
    if missing:
        shown = "\n  ".join(missing[:12])
        rest = f"\n  ({len(missing) - 12} more)" if len(missing) > 12 else ""
        raise ScoreError(f"{len(missing)} scheduled runs are missing a completion record:\n  {shown}{rest}")
    return found


@dataclass(frozen=True)
class BlockKey:
    phase: str
    stage: int
    domain_stage: int
    receiver: str = ""
    donor: str = ""


@dataclass(frozen=True)
class Block:
    logits: np.ndarray
    probabilities: np.ndarray
    densities: np.ndarray


@dataclass(frozen=True)
class Run:
    key: RunKey
    root: Path
    path: Path
    record: dict
    blocks: dict[BlockKey, Block]
    cutpoints: np.ndarray | None
    decay: dict[int, np.ndarray]
    checkpoint_verified_on_disk: bool = False

    def post(self, stage: int, domain_stage: int) -> Block:
        return self.blocks[BlockKey("post", stage, domain_stage)]


def expected_blocks(key: RunKey) -> Iterator[tuple[BlockKey, int]]:
    length = len(key.order)
    if key.method == "rate_swap":
        for receiver, donor in SWAPS:
            yield BlockKey("rate_swap", length, 1, receiver, donor), length
    elif key.method == "pooled":
        for j in range(1, length + 1):
            yield BlockKey("pooled", length, j), length
    else:
        for stage in range(1, length + 1):
            frozen = key.method == "frozen"
            if stage > 1:
                yield BlockKey("pre", stage, stage), 1 if frozen else stage - 1
            for j in range(1, stage + 1):
                yield BlockKey("post", stage, j), 1 if frozen else stage


def load_blocks(path: Path, key: RunKey, data: Dataset) -> dict[BlockKey, Block]:
    with np.load(path, allow_pickle=False) as payload:
        expected = set(METADATA + PREDICTION_STRINGS + PREDICTION_INTS + PREDICTION_FLOATS)
        require(set(payload.files) == expected, f"{path}: incompatible prediction fields")
        meta = {name: scalar(payload, name, path) for name in METADATA}
        match_identity(meta, {"schema_version": SCHEMA_VERSION, "manifest_sha256": data.manifest_sha256,
                              **key.columns()}, path)
        ids = vector(payload, "record_id", "U", path)
        n = len(ids)
        cols = {"record_id": ids}
        cols.update({name: vector(payload, name, "U", path, n) for name in PREDICTION_STRINGS[1:]})
        cols.update({name: vector(payload, name, "iu", path, n) for name in PREDICTION_INTS})
        cols.update({name: vector(payload, name, "f", path, n) for name in PREDICTION_FLOATS})
    for name in PREDICTION_FLOATS:
        require(np.isfinite(cols[name]).all(), f"{path}: nonfinite {name}")
    p = cols["probabilities"]
    require(np.all((p >= 0) & (p <= 1)), f"{path}: probabilities outside [0, 1]")
    sigmoid = np.exp(-np.logaddexp(0, -cols["logits"].astype(np.float64)))
    require(np.allclose(p, sigmoid, rtol=1e-6, atol=1e-7), f"{path}: probabilities disagree with logits")

    n_used = 0
    blocks = {}
    for block, model_stage in expected_blocks(key):
        domain_id = key.order[block.domain_stage - 1]
        domain = data.domains[domain_id]
        selected = np.flatnonzero(
            (cols["phase"] == block.phase) & (cols["stage"] == block.stage)
            & (cols["domain_stage"] == block.domain_stage) & (cols["receiver_method"] == block.receiver)
            & (cols["theta_donor_method"] == block.donor)
        )
        selected = selected[np.argsort(ids[selected], kind="stable")]
        where = f"{path}: {block.phase} stage {block.stage}, domain {domain_id}, receiver {block.receiver or '-'}"
        require(np.array_equal(ids[selected], domain.ids),
                f"{where}: expected {len(domain.ids)} distinct sealed records, received {len(selected)}")
        require(np.all(cols["domain_id"][selected] == domain_id)
                and np.all(cols["model_stage"][selected] == model_stage)
                and np.array_equal(cols["measurements_per_hour"][selected], domain.densities),
                f"{where}: domain, model stage, or observation density differs")
        blocks[block] = Block(cols["logits"][selected], p[selected], cols["measurements_per_hour"][selected])
        n_used += len(selected)
    require(n_used == n, f"{path}: {n - n_used} prediction rows lie outside the scheduled blocks")
    return blocks


def load_decay(path: Path, key: RunKey, data: Dataset, record: dict) -> dict[int, np.ndarray]:
    snapshots = record.get("decay_curves")
    if key.method == "rate_swap":
        return {}
    if key.timing == "grud":
        require(snapshots == [], f"{path}: GRU-D should have an empty SSM decay record")
        return {}
    stages = [len(key.order)] if key.method == "pooled" else list(range(1, len(key.order) + 1))
    require(isinstance(snapshots, list) and all(isinstance(s, dict) for s in snapshots)
            and [s.get("stage") for s in snapshots] == stages,
            f"{path}: missing or duplicate decay snapshots")
    grid = np.asarray(DECAY_GRID[data.name], dtype=np.float64)
    units = "hours" if key.timing == "decoupled" else "reference step"
    curves = {}
    for snapshot in snapshots:
        require(snapshot.get("units") == units and snapshot.get("formula") == "exp(-rate * step)"
                and np.array_equal(snapshot.get("grid"), grid), f"{path}: incompatible decay grid or units")
        rates = np.asarray(snapshot["rates"], dtype=np.float64)
        require(rates.shape == (2 * data.channel_count, 8) and np.isfinite(rates).all() and np.all(rates > 0),
                f"{path}: invalid effective decay rates")
        curve = np.exp(-grid[:, None, None] * rates)
        checks = {"mean": curve.mean(axis=(1, 2)), "p10": np.quantile(curve, 0.1, axis=(1, 2)),
                  "p90": np.quantile(curve, 0.9, axis=(1, 2))}
        require(all(np.asarray(snapshot.get(name)).shape == grid.shape
                    and np.allclose(snapshot[name], values, rtol=1e-9, atol=1e-12)
                    for name, values in checks.items()), f"{path}: decay summaries disagree with rates")
        curves[snapshot["stage"]] = curve
    return curves


def load_run(key: RunKey, root: Path, directory: Path, data: Dataset, lock: Calibration) -> Run:
    path = directory / "metrics.json"
    record = json_object(path.read_bytes(), path)
    require(record.get("schema_version") == SCHEMA_VERSION and record.get("status") == "complete",
            f"{path}: invalid completion record")
    identity = record.get("identity")
    match_identity(identity, {"schema_version": SCHEMA_VERSION, **data.identity(), **key.columns(),
                              "order": list(key.order), "pilot": False, "code_sha256": lock.code_sha256,
                              "lambda_cl": lock.lambda_cl, "lambda_lock_sha256": lock.lock_sha256}, path)
    require(identity["pilot"] is False, f"{path}: pilot output found in the scored tree")
    receipts = record.get("artifacts")
    names = {"predictions.npz"} if key.method == "rate_swap" else {"predictions.npz", "final.pt"}
    require(isinstance(receipts, dict) and set(receipts) == names, f"{path}: wrong committed artifact set")
    checkpoint_verified = False
    for name in sorted(names):
        artifact = directory / name
        if name == "final.pt":
            checkpoint = receipts[name]
            require(isinstance(checkpoint, dict) and set(checkpoint) == {"bytes", "sha256"}
                    and type(checkpoint["bytes"]) is int and checkpoint["bytes"] > 0
                    and valid_hash(checkpoint["sha256"]), f"{path}: invalid final.pt receipt")
            try:
                artifact.lstat()
            except FileNotFoundError:
                continue
        actual = {"bytes": artifact.stat().st_size, "sha256": sha256_file(artifact)}
        require(receipts[name] == actual, f"{artifact}: checksum or size disagrees with the completion record")
        if name == "final.pt":
            checkpoint_verified = True

    cutpoints = None
    if key.method in ("pooled", "rate_swap"):
        if key.method == "pooled":
            require(record.get("source_sha256") is None, f"{path}: a pooled run reports a source checkpoint")
    else:
        require(valid_hash(record.get("source_sha256")), f"{path}: missing source checkpoint hash")
        cutpoints = np.asarray(record.get("density_cutpoints"), dtype=np.float64)
        expected = data.domains[key.order[0]].train_cutpoints
        require(cutpoints.shape == (3,) and np.all(np.diff(cutpoints) >= 0)
                and np.allclose(cutpoints, expected, rtol=1e-7, atol=1e-8),
                f"{path}: density cutpoints disagree with the source-domain TRAIN records")
        require(record.get("density_reference") == "Source training records", f"{path}: wrong density reference")
    blocks = load_blocks(directory / "predictions.npz", key, data)
    return Run(key, root, path, record, blocks, cutpoints, load_decay(path, key, data, record),
               checkpoint_verified_on_disk=checkpoint_verified)


def verify_sources_and_swaps(runs: dict[RunKey, Run]) -> None:
    source_hashes = {}
    verified_source_files = set()
    for key, run in runs.items():
        if key.method in ("rate_swap", "pooled"):
            continue
        source = run.record["source_sha256"]
        group = (key.stream, key.timing, key.seed)
        require(source_hashes.setdefault(group, source) == source,
                f"{run.path}: same-stream/timing/seed methods did not share the source checkpoint")
        source_path = run.root / "sources" / key.stream / key.timing / f"seed_{key.seed}.pt"
        if source_path.is_file() and source_path not in verified_source_files:
            require(sha256_file(source_path) == source, f"{source_path}: source checkpoint digest differs")
            verified_source_files.add(source_path)

    for key, run in runs.items():
        if key.method != "rate_swap":
            continue
        parents = {method: runs[RunKey(key.stream, key.timing, method, key.seed)].record
                   for method in ("sgfc", "ewc")}
        source = parents["sgfc"]["source_sha256"]
        digests = {method: parent["artifacts"]["final.pt"]["sha256"] for method, parent in parents.items()}
        match_identity(run.record["identity"], {"source_sha256": source, "final_sha256": digests}, run.path)
        match_identity(run.record, {"stage": len(key.order), "domain_id": key.order[0],
                                    "source_sha256": source, "comparison_phase": "post",
                                    "comparison_stage": len(key.order)}, run.path)


@dataclass(frozen=True)
class Ranking:
    order: np.ndarray
    ends: np.ndarray
    positive: np.ndarray

    @classmethod
    def from_logits(cls, labels: np.ndarray, logits: np.ndarray) -> Ranking:
        order = np.argsort(-logits, kind="stable")
        sorted_logits = logits[order]
        ends = np.r_[np.flatnonzero(sorted_logits[:-1] != sorted_logits[1:]), len(labels) - 1]
        return cls(order, ends, labels[order])

    def unweighted(self) -> tuple[float, float]:
        positives = np.cumsum(self.positive, dtype=np.int64)[self.ends]
        totals = self.ends + 1
        negatives = totals - positives
        new_positives = np.diff(positives, prepend=0)
        ap = np.dot(new_positives, positives / totals) / positives[-1]
        widths = np.diff(negatives, prepend=0)
        heights = (positives + np.r_[0, positives[:-1]]) / 2
        auc = np.dot(widths, heights) / (positives[-1] * negatives[-1])
        return float(ap), float(auc)

    def bootstrap_ap(self, weights: np.ndarray) -> np.ndarray:
        ordered = np.take(weights, self.order, axis=1)
        positives = np.cumsum(ordered * self.positive, axis=1, dtype=np.int32)[:, self.ends]
        totals = np.cumsum(ordered, axis=1, dtype=np.int32)[:, self.ends]
        starts = np.zeros((len(weights), 1), dtype=np.int32)
        new_positives = np.diff(positives, axis=1, prepend=starts)
        precision = np.divide(positives, totals, out=np.zeros_like(positives, dtype=np.float64),
                              where=totals > 0)
        return np.sum(new_positives * precision, axis=1) / positives[:, -1]


def metrics(labels: np.ndarray, block: Block) -> dict:
    n = len(labels)
    positives = int(labels.sum())
    p = block.probabilities.astype(np.float64)
    bins = np.minimum((p * 10).astype(np.int64), 9)
    observed = np.bincount(bins, weights=labels, minlength=10)
    predicted = np.bincount(bins, weights=p, minlength=10)
    ap, auc = Ranking.from_logits(labels, block.logits).unweighted()
    return {"n_records": n, "n_positive": positives, "n_domains": 1, "auprc": ap, "auroc": auc,
            "ece_10": float(np.abs(observed - predicted).sum() / n),
            "brier": float(np.mean((p - labels) ** 2))}


def macro_metrics(rows: Sequence[dict]) -> dict:
    return {
        **{name: sum(row[name] for row in rows) for name in ("n_records", "n_positive", "n_domains")},
        **{name: float(np.mean([row[name] for row in rows])) for name in METRICS},
    }


def score_run(run: Run, data: Dataset) -> list[dict]:
    key = run.key
    base = key.columns()
    scores = {b: metrics(data.domains[key.order[b.domain_stage - 1]].labels, prediction)
              for b, prediction in run.blocks.items()}
    rows = []
    for block, score in scores.items():
        domain_id = key.order[block.domain_stage - 1]
        arrival = key.order[block.stage - 1]
        bwt = None
        if block.phase == "pooled":
            scope, arrival = "pooled_domain", ""
        elif block.phase == "pre":
            scope = "incoming"
        elif block.stage == block.domain_stage:
            scope = "post_update"
        else:
            scope = "retained_domain"
            initial = scores[BlockKey("post", block.domain_stage, block.domain_stage)]
            bwt = score["auprc"] - initial["auprc"]
        rows.append(dict(base, scope=scope, stage=block.stage, domain_id=domain_id,
                         arrival_domain_id=arrival, bwt=bwt, **score))
    if key.method == "pooled":
        rows.append(dict(base, scope="pooled_macro", stage=len(key.order), domain_id="",
                         arrival_domain_id="", bwt=None, **macro_metrics(list(scores.values()))))
    else:
        for stage in range(2, len(key.order) + 1):
            prior = [scores[BlockKey("post", stage, j)] for j in range(1, stage)]
            initial = [scores[BlockKey("post", j, j)] for j in range(1, stage)]
            change = float(np.mean([last["auprc"] - first["auprc"] for last, first in zip(prior, initial)]))
            rows.append(dict(base, scope="retained_macro", stage=stage, domain_id="",
                             arrival_domain_id=key.order[stage - 1], bwt=change, **macro_metrics(prior)))
    return rows


def compute_row(run: Run) -> dict:
    key, record, path = run.key, run.record, run.path
    peak = number(record.get("peak_vram_bytes"), "peak_vram_bytes", path)
    update = number(record.get("update_wall_seconds"), "update_wall_seconds", path)
    wall = number(record.get("wall_seconds"), "wall_seconds", path)
    source_fit = None
    pooled_fit = None
    stages = record.get("stages")
    if key.method == "pooled":
        require(isinstance(stages, list) and len(stages) == 1 and isinstance(stages[0], dict),
                f"{path}: missing pooled stage")
        match_identity(stages[0], {"stage": len(key.order), "kind": "pooled"}, path)
        pooled_fit = number(stages[0].get("fit_wall_seconds"), "fit_wall_seconds", path)
    elif key.method != "rate_swap":
        require(isinstance(stages, list) and len(stages) == len(key.order)
                and all(isinstance(stage, dict) for stage in stages), f"{path}: missing stage reports")
        for j, (domain, stage) in enumerate(zip(key.order, stages), 1):
            kind = "source" if j == 1 else "frozen" if key.method == "frozen" else "update"
            match_identity(stage, {"stage": j, "domain_id": domain, "kind": kind}, path)
        stage_time = sum(number(stage.get("update_wall_seconds"), "update_wall_seconds", path)
                         for stage in stages[1:])
        require(math.isclose(update, stage_time, rel_tol=1e-9, abs_tol=1e-9),
                f"{path}: run update time differs from the stage sum")
        source_fit = number(record.get("source_fit_wall_seconds"), "source_fit_wall_seconds", path)
    if key.method in ("frozen", "rate_swap", "pooled"):
        require(update == 0, f"{path}: unexpected continual update time")
    return dict(key.columns(), peak_vram_mib=peak / (1 << 20), update_seconds=update, wall_seconds=wall,
                source_fit_seconds=source_fit, pooled_fit_seconds=pooled_fit)


def density_rows(run: Run, data: Dataset) -> list[dict]:
    key = run.key
    if run.cutpoints is None:
        return []
    length = len(key.order)
    cutpoints = run.cutpoints
    base = dict(key.columns(), final_stage=length, source_domain_id=key.order[0],
                density_q25=float(cutpoints[0]), density_q50=float(cutpoints[1]), density_q75=float(cutpoints[2]))
    groups = []
    for j, domain_id in enumerate(key.order[:-1], 1):
        labels = data.domains[domain_id].labels
        first = run.post(j, j)
        last = run.post(length, j)
        quartiles = np.searchsorted(cutpoints, first.densities, side="left") + 1
        for quartile in range(1, 5):
            member = quartiles == quartile
            y = labels[member]
            n, positives = len(y), int(y.sum())
            defined = 0 < positives < n
            initial_ap = final_ap = forgetting = None
            if defined:
                initial_ap = Ranking.from_logits(y, first.logits[member]).unweighted()[0]
                final_ap = Ranking.from_logits(y, last.logits[member]).unweighted()[0]
                forgetting = initial_ap - final_ap
            groups.append(dict(base, scope="domain", domain_id=domain_id, domain_stage=j, quartile=quartile,
                               n_records=n, n_positive=positives, n_domains=1, n_domains_defined=int(defined),
                               acquisition_auprc=initial_ap, final_auprc=final_ap, forgetting=forgetting))
    macro = []
    for quartile in range(1, 5):
        cells = [row for row in groups if row["quartile"] == quartile]
        supported = [row for row in cells if row["forgetting"] is not None]
        macro.append(dict(
            base, scope="prior_macro", domain_id="", domain_stage=0, quartile=quartile,
            n_domains=len(cells), n_domains_defined=len(supported),
            n_records=sum(row["n_records"] for row in cells), n_positive=sum(row["n_positive"] for row in cells),
            **{key: float(np.mean([row[key] for row in supported])) if supported else None
               for key in ("acquisition_auprc", "final_auprc", "forgetting")},
        ))
    return groups + macro


def decay_rows(run: Run) -> list[dict]:
    if not run.decay or run.key.method == "pooled":
        return []
    units = "hours" if run.key.timing == "decoupled" else "reference_step"
    rows = []
    for stage in range(2, len(run.key.order) + 1):
        curve = run.decay[stage]
        for ref, earlier in (("source", 1), ("previous", stage - 1)):
            difference = (curve - run.decay[earlier]).ravel()
            l1 = float(np.sum(np.abs(difference)))
            l2 = float(np.linalg.norm(difference))
            rows.append(dict(
                run.key.columns(), stage=stage, reference=ref, reference_stage=earlier, units=units,
                n_grid=len(curve), n_coordinates=curve.shape[1] * curve.shape[2],
                l1=l1, l2=l2, mean_abs_drift=l1 / len(difference), rms_drift=l2 / math.sqrt(len(difference)),
            ))
    return rows


def swap_rows(run: Run, runs: dict[RunKey, Run], data: Dataset) -> list[dict]:
    key = run.key
    length = len(key.order)
    domain_id = key.order[0]
    labels = data.domains[domain_id].labels
    rows = []
    for block, intervened in run.blocks.items():
        receiver = runs[RunKey(key.stream, key.timing, block.receiver, key.seed)]
        original = receiver.post(length, 1)
        before = metrics(labels, original)
        after = metrics(labels, intervened)
        changes = intervened.logits.astype(np.float64) - original.logits
        rows.append(dict(
            key.columns(), domain_id=domain_id, stage=length, receiver=block.receiver, theta_donor=block.donor,
            n_records=len(labels), n_positive=int(labels.sum()), mean_logit_change=float(changes.mean()),
            mean_abs_logit_change=float(np.abs(changes).mean()),
            mean_probability_change=float(np.mean(intervened.probabilities.astype(np.float64)
                                                   - original.probabilities)),
            **{f"original_{metric}": before[metric] for metric in METRICS},
            **{f"swapped_{metric}": after[metric] for metric in METRICS},
            **{f"delta_{metric}": after[metric] - before[metric] for metric in METRICS},
        ))
    return rows


def resamples(dataset: str, domain_id: str, labels: np.ndarray) -> Iterator[tuple[slice, np.ndarray]]:
    """One deterministic stream per stratum group, independent of method, seed, and stream order."""
    tag = f"{BOOTSTRAP_SEED}|{dataset}|{domain_id}".encode("ascii")
    seed = int.from_bytes(hashlib.sha256(tag).digest()[:8], byteorder="little")
    rng = np.random.Generator(np.random.PCG64(seed))
    strata = [np.flatnonzero(labels == y) for y in (0, 1)]
    for start in range(0, BOOTSTRAP_REPLICATES, BOOTSTRAP_BATCH):
        stop = min(start + BOOTSTRAP_BATCH, BOOTSTRAP_REPLICATES)
        count = stop - start
        weights = np.zeros((count, len(labels)), dtype=np.int32)
        for members in strata:
            n = len(members)
            draws = rng.integers(0, n, size=(count, n), dtype=np.int64)
            draws += np.arange(count, dtype=np.int64)[:, None] * n
            weights[:, members] = np.bincount(draws.ravel(), minlength=count * n).reshape(count, n)
        yield slice(start, stop), weights


def paired_contrasts(stream: str, data: Dataset, runs: dict[RunKey, Run]) -> list[dict]:
    order = STREAMS[stream][1]
    end_stage = len(order)
    shape = (len(CONTRAST_ARMS), len(SEEDS))
    original = np.zeros(shape, dtype=np.float64)
    boot = np.zeros((*shape, BOOTSTRAP_REPLICATES), dtype=np.float64)
    for j, domain_id in enumerate(order[:-1], 1):
        labels = data.domains[domain_id].labels
        plans = []
        for arm, (timing, method) in enumerate(CONTRAST_ARMS):
            for index, seed in enumerate(SEEDS):
                run = runs[RunKey(stream, timing, method, seed)]
                first = Ranking.from_logits(labels, run.post(j, j).logits)
                last = Ranking.from_logits(labels, run.post(end_stage, j).logits)
                plans.append((arm, index, first, last))
                original[arm, index] += last.unweighted()[0] - first.unweighted()[0]
        for positions, weights in resamples(data.name, domain_id, labels):
            for arm, index, first, last in plans:
                boot[arm, index, positions] += last.bootstrap_ap(weights) - first.bootstrap_ap(weights)
    original /= end_stage - 1
    boot /= end_stage - 1

    summaries = []
    tests = (
        ("sgfc_minus_ewc", "Decoupled SGFC - Decoupled EWC", (1, -1, 0, 0)),
        ("timing_by_update", "(Decoupled SGFC - EWC) - (Vanilla SGFC - EWC)", (1, -1, -1, 1)),
    )
    for contrast, label, coefficients in tests:
        coefficient = np.asarray(coefficients, dtype=np.float64)
        scores = coefficient @ original
        draws = np.einsum("a,asb->b", coefficient, boot) / len(SEEDS)
        lo, hi = np.quantile(draws, (0.025, 0.975))
        summaries.append({
            "dataset": data.name, "stream": stream, "final_stage": end_stage,
            "contrast": contrast, "definition": label, "effect_metric": "final_bwt",
            "estimate": float(scores.mean()), "seed_std": float(scores.std(ddof=1)),
            **{f"seed_{seed}": float(value) for seed, value in zip(SEEDS, scores)},
            "ci_low": float(lo), "ci_high": float(hi), "confidence_level": 0.95,
            "replicates": BOOTSTRAP_REPLICATES, "n_prior_domains": end_stage - 1,
            "n_prior_records": sum(len(data.domains[d].ids) for d in order[:-1]),
            "n_prior_positive": sum(int(data.domains[d].labels.sum()) for d in order[:-1]),
        })
    return summaries


BASE_GROUP = ("dataset", "stream", "timing", "method")
PERFORMANCE_GROUP = (*BASE_GROUP, "scope", "stage", "domain_id", "arrival_domain_id")
DENSITY_GROUP = (*BASE_GROUP, "scope", "final_stage", "source_domain_id", "domain_id", "domain_stage", "quartile")
DECAY_GROUP = (*BASE_GROUP, "stage", "reference", "reference_stage", "units")
SWAP_GROUP = (*BASE_GROUP, "domain_id", "stage", "receiver", "theta_donor")
METRIC_COUNTS = ("n_records", "n_positive", "n_domains")
COMPUTE_FIELDS = ("peak_vram_mib", "update_seconds", "wall_seconds", "source_fit_seconds", "pooled_fit_seconds")
DENSITY_VALUES = ("acquisition_auprc", "final_auprc", "forgetting")
DENSITY_METADATA = (*METRIC_COUNTS, "n_domains_defined", "density_q25", "density_q50", "density_q75")
DRIFT_VALUES = ("l1", "l2", "mean_abs_drift", "rms_drift")
SWAP_VALUES = (
    *(f"{prefix}_{metric}" for prefix in ("original", "swapped", "delta") for metric in METRICS),
    "mean_logit_change", "mean_abs_logit_change", "mean_probability_change",
)


def seed_summary(rows: Iterable[dict], groups: tuple[str, ...], values: tuple[str, ...],
                 constants: tuple[str, ...] = ()) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[name] for name in groups)].append(row)

    output = []
    for index, records in sorted(grouped.items()):
        ordered = sorted(records, key=lambda row: row["seed"])
        require(tuple(record["seed"] for record in ordered) == SEEDS,
                f"Missing or duplicate seed when aggregating {index}")
        aggregate = dict(zip(groups, index))
        aggregate["n_seeds"] = len(SEEDS)
        for name in constants:
            value = ordered[0][name]
            require(all(row[name] == value for row in ordered), f"Seed mismatch in {name} for {index}")
            aggregate[name] = value
        for name in values:
            measures = [row[name] for row in ordered if row[name] is not None]
            require(len(measures) in (0, len(SEEDS)), f"Uneven seed coverage in {name} for {index}")
            aggregate[f"{name}_mean"] = float(np.mean(measures)) if measures else None
            aggregate[f"{name}_std"] = float(np.std(measures, ddof=1)) if measures else None
        output.append(aggregate)
    return output


STREAM_LABELS = {
    "p12": "P12", "p19_ab": r"P19 $A\to B$", "p19_ba": r"P19 $B\to A$",
    "reverse_p12": "P12 reverse", "p12_pooled": "P12 pooled", "p19_pooled": "P19 pooled",
}
TIMING_LABELS = {
    "vanilla": "Vanilla", "time_embedding": "Time embedding", "direct_dt": r"Direct $\Delta t$",
    "decoupled": "Decoupled", "grud": "GRU-D",
}
METHOD_LABELS = {
    "frozen": "Frozen", "seq_ft": "Seq-FT", "adapter_naive": "Adapter naive", "ewc": "EWC",
    "lwf": "LwF", "replay": "Replay", "sgfc": "SGFC", "grud": "Sequential", "pooled": "Pooled",
}
CONTRAST_LABELS = {
    "sgfc_minus_ewc": "SGFC minus EWC (Decoupled)", "timing_by_update": r"Timing $\times$ update",
}


def arms_for(stream: str) -> tuple[tuple[str, str], ...]:
    if stream == "reverse_p12":
        return (("vanilla", "ewc"), ("vanilla", "sgfc"), ("decoupled", "ewc"), ("decoupled", "sgfc"))
    return tuple((t, m) for t in TIMINGS for m in METHODS) + (("grud", "grud"),)


def format_decimal(value: float, digits: int) -> str:
    value = 0.0 if round(value, digits) == 0 else value
    return f"{value:.{digits}f}"


def format_pm(mean: float | None, std: float | None, digits: int = 3) -> str:
    if mean is None or std is None:
        return "--"
    return "$" + f"{format_decimal(mean, digits)} \\pm {format_decimal(std, digits)}" + "$"


def pm(row: dict, field: str, digits: int = 3) -> str:
    return format_pm(row[f"{field}_mean"], row[f"{field}_std"], digits)


def table(caption: str, label: str, alignment: str, headings: Sequence[str],
          rows: Iterable[Sequence[str]]) -> str:
    end = r" \\"
    lines = [
        r"\begin{table*}[t]", r"\centering", fr"\caption{{{caption}}}", fr"\label{{tab:deltamamba-{label}}}",
        r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", fr"\begin{{tabular}}{{{alignment}}}", r"\toprule",
        " & ".join(headings) + end, r"\midrule",
    ]
    for row in rows:
        require(len(row) == len(headings), f"Wrong table row width in {label}")
        lines.append(" & ".join(row) + end)
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""))
    return "\n".join(lines)


def performance_tables(summary: list[dict], contrasts: list[dict]) -> str:
    lookup = {(row["stream"], row["timing"], row["method"], row["scope"], row["stage"]): row
              for row in summary if row["scope"] in ("incoming", "post_update", "retained_macro", "pooled_macro")}
    tables = ["% Requires \\usepackage{booktabs}\n"]
    for stream in CL_STREAMS:
        end = len(STREAMS[stream][1])
        rows = []
        for timing, method in arms_for(stream):
            incoming = lookup[stream, timing, method, "incoming", end]
            diagonal = lookup[stream, timing, method, "post_update", end]
            retained = lookup[stream, timing, method, "retained_macro", end]
            rows.append((
                TIMING_LABELS[timing], METHOD_LABELS[method], pm(incoming, "auprc"), pm(diagonal, "auprc"),
                pm(retained, "auprc"), pm(retained, "bwt"), pm(diagonal, "auroc"),
                pm(diagonal, "ece_10"), pm(diagonal, "brier"),
            ))
        tables.append(table(
            f"{STREAM_LABELS[stream]} final-stage test results (mean and SD across three seeds). "
            "Retained AP and BWT weight prior domains equally. "
            "AUROC, ECE, and Brier refer to the arriving domain after the update. "
            "ECE uses ten fixed probability bins.",
            f"final-{stream.replace('_', '-')}", "llrrrrrrr",
            ("Timing", "Update", "Incoming AP", "Post AP", "Retained AP", "BWT",
             "AUROC", r"ECE$_{10}$", "Brier"), rows,
        ))

    pooled_rows = []
    for stream in ("p12_pooled", "p19_pooled"):
        end = len(STREAMS[stream][1])
        row = lookup[stream, "decoupled", "pooled", "pooled_macro", end]
        pooled_rows.append((STREAM_LABELS[stream], *(pm(row, metric) for metric in METRICS)))
    tables.append(table(
        "Offline pooled anchors. Each metric is averaged equally across test domains before aggregation over seeds.",
        "pooled", "lrrrr", ("Benchmark", "AP", "AUROC", r"ECE$_{10}$", "Brier"), pooled_rows,
    ))
    contrast_rows = []
    for row in contrasts:
        interval = f"$[{format_decimal(row['ci_low'], 3)},\\ {format_decimal(row['ci_high'], 3)}]$"
        contrast_rows.append((STREAM_LABELS[row["stream"]], CONTRAST_LABELS[row["contrast"]],
                              format_pm(row["estimate"], row["seed_std"]), interval))
    tables.append(table(
        "Paired differences in final BWT. The interaction subtracts the Vanilla SGFC--EWC difference "
        "from the Decoupled SGFC--EWC difference. The percentile intervals use 2,000 paired "
        "record-level resamples, stratified within each domain by outcome. "
        "Predictions of all arms and seeds share each draw.",
        "contrasts", "llrr", ("Stream", "Contrast", "Estimate and seed SD", r"95\% CI"), contrast_rows,
    ))
    return "\n".join(tables)


def compute_tables(summary: list[dict]) -> str:
    lookup = {(row["stream"], row["timing"], row["method"]): row for row in summary}
    tables = ["% Requires \\usepackage{booktabs}\n"]
    for stream in (*CL_STREAMS, "pooled"):
        keys = (
            [(stream, *arm) for arm in arms_for(stream)] if stream != "pooled"
            else [(name, "decoupled", "pooled") for name in ("p12_pooled", "p19_pooled")]
        )
        rows = [
            ((TIMING_LABELS[t] if stream != "pooled" else STREAM_LABELS[s]), METHOD_LABELS[m],
             pm(lookup[s, t, m], "peak_vram_mib", 1), pm(lookup[s, t, m], "update_seconds", 1),
             pm(lookup[s, t, m], "wall_seconds", 1))
            for s, t, m in keys
        ]
        title = STREAM_LABELS[stream] if stream != "pooled" else "Offline pooled anchors"
        tables.append(table(
            f"{title} compute costs (mean and SD across seeds). Peak memory is the worker's peak allocated "
            "PyTorch VRAM. Update time sums continual updates. "
            "Run time is the elapsed time recorded by the worker.",
            f"compute-{stream.replace('_', '-')}", "llrrr",
            ("Benchmark" if stream == "pooled" else "Timing", "Update", "Peak VRAM (MiB)",
             "Update time (s)", "Run time (s)"), rows,
        ))
    return "\n".join(tables)


def diagnostic_tables(density_summary: list[dict], decay_summary: list[dict], swap_summary: list[dict]) -> str:
    tables = ["% Requires \\usepackage{booktabs}\n"]
    density = {(row["stream"], row["method"], row["quartile"]): row for row in density_summary
               if row["scope"] == "prior_macro" and row["timing"] == "decoupled"}
    density_entries = [
        (STREAM_LABELS[stream], METHOD_LABELS[method],
         *(pm(density[stream, method, quartile], "forgetting") for quartile in range(1, 5)))
        for stream in CL_STREAMS for method in ("ewc", "sgfc")
    ]
    tables.append(table(
        "Decoupled model forgetting by observation-density quartile. The quartile cutpoints come from "
        "source-domain training records. Forgetting is acquisition AP minus final AP. "
        "Each quartile averages prior domains with both test outcomes.",
        "density", "llrrrr", ("Stream", "Update", "Q1", "Q2", "Q3", "Q4"), density_entries,
    ))
    drift_lookup = {(row["stream"], row["method"], row["stage"]): row for row in decay_summary
                    if row["timing"] == "decoupled" and row["reference"] == "source"}
    drift_entries = [
        (STREAM_LABELS[stream], str(stage), METHOD_LABELS[method],
         pm(drift_lookup[stream, method, stage], "mean_abs_drift", 6),
         pm(drift_lookup[stream, method, stage], "rms_drift", 6))
        for stream in CL_STREAMS for stage in range(2, len(STREAMS[stream][1]) + 1)
        for method in ("ewc", "sgfc")
    ]
    tables.append(table(
        "Decoupled decay-curve drift relative to the source checkpoint. "
        "Mean absolute and RMS changes normalize the L1 and L2 distances over the grid and state coordinates.",
        "decay", "lllrr", ("Stream", "Stage", "Update", "Mean absolute drift", "RMS drift"), drift_entries,
    ))
    swap_lookup = {(row["stream"], row["receiver"], row["theta_donor"]): row for row in swap_summary}
    swap_entries = []
    for stream in PRIMARY_STREAMS:
        for receiver, donor in SWAPS:
            row = swap_lookup[stream, receiver, donor]
            swap_entries.append((
                STREAM_LABELS[stream], METHOD_LABELS[receiver], METHOD_LABELS[donor],
                pm(row, "original_auprc"), pm(row, "swapped_auprc"), pm(row, "delta_auprc"),
                pm(row, "delta_auroc"),
            ))
    tables.append(table(
        r"Paired Domain-1 test results under reciprocal effective-$\theta$ replacement. "
        "The intervention holds the remaining receiving checkpoint fixed. "
        "Changes are swapped minus original, averaged over seeds.",
        "rate-swap", "lllrrrr", ("Stream", "Receiver", "Donor", "Original AP", "Swapped AP",
                                 r"$\Delta$AP", r"$\Delta$AUROC"), swap_entries,
    ))
    return "\n".join(tables)


def atomic_text(path: Path, write: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_csv(path: Path, rows: list[dict]) -> None:
    def write(stream: Any) -> None:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    require(bool(rows), f"Cannot export an empty table to {path}")
    atomic_text(path, write)


def result_roots(paths: Sequence[Path]) -> tuple[Path, ...]:
    roots = []
    for path in paths:
        path = path.resolve()
        if path.name == "runs" and not (path / "runs").is_dir():
            path = path.parent
        require((path / "runs").is_dir() or (path / "diagnostics").is_dir(),
                f"{path}: expected a result root containing runs/ or diagnostics/")
        roots.append(path)
    return tuple(dict.fromkeys(roots))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", type=Path, required=True, help="Pinned processed artifacts")
    parser.add_argument("--labels_dir", type=Path, required=True, help="Offline processed_test_labels directory")
    parser.add_argument("--runs_dir", type=Path, action="append", required=True,
                        help="Results root (or its runs/ child). Repeat for separate accounts.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Destination for aggregate outputs")
    args = parser.parse_args(argv)

    started = time.monotonic()
    roots = result_roots(args.runs_dir)
    locations = locate_runs(roots)
    data = {name: load_dataset(args.data_dir, args.labels_dir, name) for name in ("p12", "p19")}
    lock = load_lock(roots, data["p12"])
    print(f"Verifying {len(locations)} committed runs and diagnostics for seeds {SEEDS}", flush=True)
    runs = {key: load_run(key, root, path, data[key.dataset], lock)
            for key, (root, path) in locations.items()}
    verify_sources_and_swaps(runs)
    expected_predictions = sum(
        len(data[key.dataset].domains[key.order[block.domain_stage - 1]].ids)
        for key in runs for block, _ in expected_blocks(key)
    )
    verified_predictions = sum(len(block.logits) for run in runs.values() for block in run.blocks.values())
    require(verified_predictions == expected_predictions, "Verified prediction count differs from the schedule")

    performance = []
    compute = []
    density = []
    decay = []
    swaps = []
    for key, run in runs.items():
        compute.append(compute_row(run))
        dataset = data[key.dataset]
        if key.method == "rate_swap":
            swaps.extend(swap_rows(run, runs, dataset))
        else:
            performance.extend(score_run(run, dataset))
            density.extend(density_rows(run, dataset))
            decay.extend(decay_rows(run))

    contrasts = []
    for stream in CL_STREAMS:
        print(f"Bootstrapping {stream}: {BOOTSTRAP_REPLICATES} shared stratified draws", flush=True)
        contrasts.extend(paired_contrasts(stream, data[STREAMS[stream][0]], runs))
    performance_summary = seed_summary(performance, PERFORMANCE_GROUP, (*METRICS, "bwt"), METRIC_COUNTS)
    compute_summary = seed_summary(compute, BASE_GROUP, COMPUTE_FIELDS)
    density_summary = seed_summary(density, DENSITY_GROUP, DENSITY_VALUES, DENSITY_METADATA)
    decay_summary = seed_summary(decay, DECAY_GROUP, DRIFT_VALUES, ("n_grid", "n_coordinates"))
    swaps_summary = seed_summary(swaps, SWAP_GROUP, SWAP_VALUES, ("n_records", "n_positive"))
    tables = {
        "results_tables.tex": performance_tables(performance_summary, contrasts),
        "compute_tables.tex": compute_tables(compute_summary),
        "diagnostics_tables.tex": diagnostic_tables(density_summary, decay_summary, swaps_summary),
    }
    csv_tables = {
        "metrics_by_seed.csv": performance, "metrics_summary.csv": performance_summary,
        "compute_by_seed.csv": compute, "compute_summary.csv": compute_summary,
        "bootstrap_contrasts.csv": contrasts, "density_by_seed.csv": density, "density_summary.csv": density_summary,
        "decay_drift_by_seed.csv": decay, "decay_drift_summary.csv": decay_summary,
        "rate_swap_by_seed.csv": swaps, "rate_swap_summary.csv": swaps_summary,
    }

    outputs = {}
    for name, rows in csv_tables.items():
        path = args.out_dir / name
        save_csv(path, rows)
        outputs[name] = {"rows": len(rows), "sha256": sha256_file(path)}
    for name, content in tables.items():
        path = args.out_dir / name
        atomic_text(path, lambda stream: stream.write(content))
        outputs[name] = {"sha256": sha256_file(path)}

    audit = {
        "schema_version": SCHEMA_VERSION, "status": "complete", "seeds": list(SEEDS),
        "numpy_version": np.__version__, "code_sha256": lock.code_sha256,
        "scorer_sha256": sha256_file(Path(__file__)),
        "lambda_cl": lock.lambda_cl, "lambda_lock_sha256": lock.lock_sha256,
        "n_training_runs": sum(key.method != "rate_swap" for key in runs),
        "n_rate_swap_runs": sum(key.method == "rate_swap" for key in runs),
        "checkpoints_verified_on_disk": sum(run.checkpoint_verified_on_disk for run in runs.values()),
        "checkpoints_omitted": sum(run.key.method != "rate_swap" and not run.checkpoint_verified_on_disk
                                   for run in runs.values()),
        "expected_prediction_rows": expected_predictions, "verified_prediction_rows": verified_predictions,
        "missing_prediction_rows": 0, "extra_prediction_rows": 0,
        "datasets": {
            name: {
                **dataset.identity(), "test_labels_sha256": dataset.labels_sha256,
                "bootstrap_unit": "released ICU stay" if name == "p12" else "released patient record",
                "test_records_by_domain": {domain: len(d.ids) for domain, d in dataset.domains.items()},
            } for name, dataset in data.items()
        },
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED, "generator": "PCG64",
            "replicates_per_batch": BOOTSTRAP_BATCH,
            "strata": ["dataset", "domain_id", "outcome"], "confidence_interval": "percentile, 2.5 and 97.5",
            "seed_combination": "mean per-seed contrast within each common record resample",
        },
        "metrics": {
            "auprc": "Non-interpolated AP ranked by logits, grouping score ties",
            "retained": "Equal-weight macro mean over prior domains at the evaluation stage",
            "bwt": "Mean over prior domains of evaluation-stage AP minus acquisition-stage AP",
            "ece": "Ten equal-width probability bins, with 1 included in the last bin",
            "compute": "Peak PyTorch allocated MiB and sum of reported continual-update seconds",
            "seed_sd": "Sample standard deviation with ddof=1",
        },
        "diagnostics": {
            "density_bins": "Source TRAIN quantiles with upper-inclusive bins: <=q25, (q25,q50], (q50,q75], >q75",
            "undefined_density_ap": "Blank for quartile-domain cells without both outcomes",
            "decay_distances": "L1 and L2 norms over the serialized grid, channels, and state coordinates",
            "rate_swap": "Swapped minus original for the same recipient and same Domain-1 records",
        },
        "outputs": outputs,
    }
    atomic_text(args.out_dir / "score_audit.json",
                lambda stream: json.dump(audit, stream, indent=2, sort_keys=True, allow_nan=False))
    print(f"Scored {len(runs)} verified runs in {time.monotonic() - started:.1f}s. Outputs: {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        print(f"score_results: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
