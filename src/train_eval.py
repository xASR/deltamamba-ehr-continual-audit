r"""Train DeltaMamba-EHR and export unscored, sealed-split predictions.

Python 3.10+, NumPy, and PyTorch 2.1+ are required. Keep this file beside
build_datasets.py and models.py. Isolate each Kaggle worker with
CUDA_VISIBLE_DEVICES, then use its logical device cuda:0.

Full fits use an effective batch of 64 with up to 25 source, 15 update, or
25 pooled epochs. VAL average precision selects the checkpoint, with a
patience of five epochs. The source scaler is held fixed during the stream.
LwF and replay train the shared adapter and readout head. Replay keeps up to
256 prior training records and reserves eight of every 64 training slots.
The small pilot fits at most 1,024 training records per stage for up to
three source and two update epochs, with the entire VAL split for selection.

Calibrate once on P12. Copy lambda_lock.json unchanged to other accounts:
    python train_eval.py --data_dir processed --out_dir results --stream p12 \
        --timing decoupled --seed 11 --pilot --calibrate_lambda

An ordinary run and a matched rate-swap run:
    python train_eval.py --data_dir processed --out_dir results --stream p12 \
        --timing decoupled --method sgfc --seed 11
    python train_eval.py --data_dir processed --out_dir results --stream p12 \
        --timing decoupled --seed 11 --rate_swap

Run roots are runs/<stream>/<timing>/<method>/seed_<n>, with separate pilot and
diagnostic roots. A committed metrics.json names and hashes its companion
files. A failed Fisher step can be retried in place with --fisher_microbatch 1.
Predictions contain one row per record per evaluation block: stage
is the arrival/evaluation stage, model_stage is the latest trained stage
of the checkpoint, and domain_stage is the position of that domain in the
stream. Phases are pre, post, pooled, and rate_swap. Logits and probabilities
are aligned with released record_id and domain_id. Test outcomes stay with
the offline scorer. All checkpoint loads use weights_only=True.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# Set this before initializing CUDA, including on a one-device worker.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import Tensor, nn
from torch.nn import functional as F

import build_datasets
import models
from build_datasets import Cohort, TrainScaler
from models import (
    TIMINGS,
    ConsolidationState,
    DeltaMamba,
    FisherEstimate,
    GRUD,
    TemporalBatch,
    configure_strict_fp32,
    exact_diagonal_fisher,
    update_consolidation,
)


RESULT_SCHEMA = 1
STREAMS = {
    "p12": ("p12", ("3", "2", "1", "4")),
    "p19_ab": ("p19", ("A", "B")),
    "p19_ba": ("p19", ("B", "A")),
    "reverse_p12": ("p12", ("4", "1", "2", "3")),
}
STREAM_ALIASES = {
    "p12_forward": "p12",
    "p12_reverse": "reverse_p12",
    "p19_a_to_b": "p19_ab",
    "p19_b_to_a": "p19_ba",
}
METHODS = ("frozen", "seq_ft", "adapter_naive", "ewc", "lwf", "replay", "sgfc", "grud", "pooled")
CONSOLIDATION_METHODS = ("sgfc", "ewc")
ADAPTER_METHODS = ("adapter_naive", "ewc", "lwf", "replay", "sgfc")
LAMBDA_GRID = (10.0, 100.0, 500.0, 2000.0)
BATCH_SIZE = 64
TOKEN_LIMIT = 8192
SOURCE_EPOCHS = 25
UPDATE_EPOCHS = 15
POOLED_EPOCHS = 25
PATIENCE = 5
BASE_LR = 1e-3
FULL_UPDATE_LR = 2e-4
WEIGHT_DECAY = 1e-4
CUTOFF_GRAD_NORM = 1.0
FISHER_SAMPLE = 256
REPLAY_CAPACITY = 256
REPLAY_SLOTS = 8
LWF_TEMPERATURE = 2.0
PILOT_TRAIN_LIMIT = 1024
PILOT_SOURCE_EPOCHS = 3
PILOT_UPDATE_EPOCHS = 2
DECAY_GRID = {
    "p12": (0.0, 1 / 60, 0.25, 1.0, 4.0, 12.0, 24.0, 48.0),
    "p19": (0.0, 1.0, 2.0, 4.0, 8.0, 12.0),
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_fingerprint() -> str:
    files = (Path(__file__), Path(build_datasets.__file__), Path(models.__file__))
    digests = "".join(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                      for path in files)
    return hashlib.sha256(digests.encode("ascii")).hexdigest()


def derived_seed(seed: int, *parts: object) -> int:
    message = "|".join(map(str, (seed, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "little") & ((1 << 63) - 1)


def seed_fit(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_json(path: Path, data: dict) -> None:
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(payload + b"\n"))


def atomic_torch(path: Path, data: dict) -> None:
    _atomic_write(path, lambda stream: torch.save(data, stream))


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def read_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


@contextmanager
def exclusive_lock(path: Path):
    """The OS releases the lock if the notebook worker is killed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (13, 36):
                        raise
                    time.sleep(0.15)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


@dataclass
class Section:
    wall_seconds: float = 0.0
    peak_vram_bytes: int = 0


@contextmanager
def measure(device: torch.device) -> Iterator[Section]:
    result = Section()
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    try:
        yield result
    finally:
        if cuda:
            torch.cuda.synchronize(device)
            result.peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
        result.wall_seconds = time.perf_counter() - started


def validate_identity(found: dict, expected: dict, path: Path) -> None:
    if found.get("identity") != expected:
        raise ValueError(f"Configuration differs from the saved artifact at {path}. Use another --out_dir.")


def artifact_receipt(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": file_sha256(path)}


def completed_result(directory: Path, expected: dict | None = None) -> dict | None:
    marker = directory / "metrics.json"
    if not marker.is_file():
        return None
    result = read_json(marker)
    if expected is not None:
        validate_identity(result, expected, marker)
    if result.get("schema_version") != RESULT_SCHEMA or result.get("status") != "complete":
        raise ValueError(f"Invalid completion record at {marker}")
    identity = result["identity"]
    required = {"predictions.npz"} if identity["method"] == "rate_swap" else {"final.pt"}
    if not identity["pilot"]:
        required.add("predictions.npz")
    if set(result["artifacts"]) != required:
        raise ValueError(f"Incorrect set of committed artifacts at {marker}")
    for name, receipt in result["artifacts"].items():
        path = directory / name
        if not path.is_file() or artifact_receipt(path) != receipt:
            raise ValueError(f"Committed artifact is missing or differs: {path}")
    return result


def scaler_state(scaler: TrainScaler) -> dict:
    return {
        "dynamic_median": torch.from_numpy(scaler.dynamic_median.copy()),
        "dynamic_iqr": torch.from_numpy(scaler.dynamic_iqr.copy()),
        "dynamic_mean_scaled": torch.from_numpy(scaler.dynamic_mean_scaled.copy()),
        "age_median": float(scaler.age_median),
        "age_iqr": float(scaler.age_iqr),
    }


def restore_scaler(state: dict) -> TrainScaler:
    return TrainScaler(
        state["dynamic_median"].cpu().numpy(),
        state["dynamic_iqr"].cpu().numpy(),
        state["dynamic_mean_scaled"].cpu().numpy(),
        np.float32(state["age_median"]),
        np.float32(state["age_iqr"]),
    )


def cpu_state(model: nn.Module) -> dict:
    return {
        name: value.detach().cpu().clone() if isinstance(value, Tensor) else copy.deepcopy(value)
        for name, value in model.state_dict().items()
    }


def make_model(n_features: int, timing: str, scaler: TrainScaler, device: torch.device) -> nn.Module:
    if timing == "grud":
        model = GRUD(n_features, torch.from_numpy(scaler.dynamic_mean_scaled.copy()))
    else:
        model = DeltaMamba(n_features, timing)
    return model.to(device=device, dtype=torch.float32)


def restore_model(
    context: RunContext, state: dict, scaler: TrainScaler, timing: str | None = None,
) -> nn.Module:
    model = make_model(len(context.cohort.dynamic_names), timing or context.timing, scaler, context.device)
    model.load_state_dict(state, strict=True)
    return model


@dataclass(frozen=True)
class RunContext:
    cohort: Cohort
    artifact_sha256: str
    code_sha256: str
    stream: str
    order: tuple[str, ...]
    timing: str
    seed: int
    device: torch.device
    pilot: bool
    out_dir: Path
    fisher_microbatch: int

    @property
    def root(self) -> Path:
        return self.out_dir / "pilot" if self.pilot else self.out_dir

    def generator(self, *parts: object) -> np.random.Generator:
        return np.random.default_rng(derived_seed(self.seed, self.stream, *parts))

    def source_identity(self) -> dict:
        return {
            "schema_version": RESULT_SCHEMA, "code_sha256": self.code_sha256,
            "manifest_sha256": self.cohort.manifest_sha256, "artifact_sha256": self.artifact_sha256,
            "dataset": self.cohort.dataset, "stream": self.stream, "order": list(self.order),
            "timing": self.timing, "seed": self.seed, "pilot": self.pilot,
        }

    def source_path(self) -> Path:
        return self.root / "sources" / self.stream / self.timing / f"seed_{self.seed}.pt"

    def batch(self, indices: Sequence[int], scaler: TrainScaler) -> TemporalBatch:
        return TemporalBatch.from_numpy(self.cohort.batch(indices, scaler), self.device)

    def indices(self, domain: str, split: str) -> np.ndarray:
        result = self.cohort.indices(domain, split)
        if not result.size:
            raise ValueError(f"Empty {split} split for domain {domain}")
        return result

    def labels(self, indices: np.ndarray, split: str) -> np.ndarray:
        if split not in ("train", "val") or not np.all(self.cohort.split[indices] == split):
            raise ValueError(f"Supervised path received records outside the requested {split} split")
        labels = self.cohort.outcome[indices]
        if not np.isin(labels, (0, 1)).all():
            raise ValueError(f"Missing or nonbinary {split} outcomes")
        return labels


def run_path(root: Path, stream: str, timing: str, method: str, seed: int) -> Path:
    return root / "runs" / stream / timing / method / f"seed_{seed}"


def diagnostic_path(root: Path, stream: str, seed: int) -> Path:
    return root / "diagnostics" / stream / "decoupled" / "rate_swap" / f"seed_{seed}"


def microbatches(cohort: Cohort, indices: Sequence[int]) -> Iterator[np.ndarray]:
    """Keep one optimizer group intact while bounding each padded forward."""
    indices = np.asarray(indices, dtype=np.int64)
    lengths = cohort.lengths(indices) + 1  # Include the read-only query in the cap.
    start = 0
    longest = 0
    for i, length in enumerate(lengths):
        length = int(length)
        if length > TOKEN_LIMIT:
            raise ValueError(f"Record {cohort.record_id[indices[i]]} exceeds the {TOKEN_LIMIT}-token budget")
        if i > start and (i - start + 1) * max(longest, length) > TOKEN_LIMIT:
            yield indices[start:i]
            start = i
            longest = 0
        longest = max(longest, length)
    if start < len(indices):
        yield indices[start:]


def length_bucket_order(cohort: Cohort, indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    order = rng.permutation(indices)
    # Bucket within shuffled windows so a batch rarely pads short records to long ones.
    for start in range(0, len(order), 20 * BATCH_SIZE):
        window = order[start:start + 20 * BATCH_SIZE]
        window[:] = window[np.argsort(cohort.lengths(window), kind="stable")]
    return order


def optimizer_groups(
    context: RunContext, current: np.ndarray, rng: np.random.Generator, epoch: int,
    replay_ids: Sequence[int] = (),
) -> list[np.ndarray]:
    sizes = [min(BATCH_SIZE, len(current) - i) for i in range(0, len(current), BATCH_SIZE)]
    if not replay_ids:
        order = length_bucket_order(context.cohort, current, rng)
        groups = [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
    else:
        replay_sizes = [min(REPLAY_SLOTS, size * REPLAY_SLOTS // BATCH_SIZE) for size in sizes]
        n_current = len(current) - sum(replay_sizes)
        # The rotation covers all current patients by the second epoch.
        offset = (epoch * n_current) % len(current)
        selected = current[(offset + np.arange(n_current)) % len(current)]
        order = length_bucket_order(context.cohort, selected, rng)
        groups = []
        cursor = 0
        for size, n_replay in zip(sizes, replay_sizes):
            n_live = size - n_replay
            live = order[cursor:cursor + n_live]
            cursor += n_live
            replay = rng.choice(replay_ids, size=n_replay, replace=n_replay > len(replay_ids))
            group = np.concatenate((live, replay.astype(np.int64)))
            groups.append(group[np.argsort(context.cohort.lengths(group), kind="stable")])
    n_full = len(current) // BATCH_SIZE
    return [groups[i] for i in rng.permutation(n_full)] + groups[n_full:]


@dataclass
class Reservoir:
    indices: list[int]
    seen: int = 0

    def add(self, indices: np.ndarray, rng: np.random.Generator) -> None:
        for index in indices:
            self.seen += 1
            if len(self.indices) < REPLAY_CAPACITY:
                self.indices.append(int(index))
            else:
                slot = int(rng.integers(self.seen))
                if slot < REPLAY_CAPACITY:
                    self.indices[slot] = int(index)

    def state(self) -> dict:
        return {"indices": self.indices, "seen": self.seen}


def pilot_subset(context: RunContext, indices: np.ndarray, stage: int) -> np.ndarray:
    if not context.pilot or len(indices) <= PILOT_TRAIN_LIMIT:
        return indices
    rng = context.generator("pilot_subset", stage)
    selected = []
    labels = context.labels(indices, "train")
    for cls in (0, 1):
        members = indices[labels == cls]
        if not len(members):
            raise ValueError(f"Pilot training split has no class {cls}")
        quota = int(round(PILOT_TRAIN_LIMIT * len(members) / len(indices)))
        quota = max(1, min(quota, PILOT_TRAIN_LIMIT - 1))
        # Include the longest record of each class to exercise padding.
        longest = int(np.argmax(context.cohort.lengths(members)))
        other = np.delete(members, longest)
        selected.extend([int(members[longest]), *rng.permutation(other)[:quota - 1].tolist()])
    return np.asarray(sorted(selected), dtype=np.int64)


def predict(
    context: RunContext, model: nn.Module, indices: np.ndarray, scaler: TrainScaler,
    *, theta_override: Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if indices.ndim != 1 or not len(indices):
        raise ValueError("Prediction requires a nonempty vector of record indices")
    logits = np.empty(len(indices), dtype=np.float32)
    probabilities = np.empty_like(logits)
    position = np.argsort(context.cohort.lengths(indices), kind="stable")
    sorted_ids = indices[position]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), BATCH_SIZE):
            offset = start
            for ids in microbatches(context.cohort, sorted_ids[start:start + BATCH_SIZE]):
                batch = context.batch(ids.tolist(), scaler)
                if theta_override is None:
                    raw = model(batch)
                else:
                    raw = model(batch, theta_override=theta_override)
                if raw.dtype != torch.float32 or raw.shape != (len(ids),):
                    raise RuntimeError("Expected one FP32 logit per record")
                destination = position[offset:offset + len(ids)]
                logits[destination] = raw.detach().cpu().numpy()
                probabilities[destination] = raw.sigmoid().cpu().numpy()
                offset += len(ids)
    if not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
        raise FloatingPointError("Nonfinite predictions")
    return logits, probabilities


def validation_metrics(labels: np.ndarray, logits: np.ndarray, probabilities: np.ndarray) -> dict:
    """AP is the step integral of the PR curve with tied scores grouped."""
    if (labels.ndim != 1 or labels.shape != logits.shape or labels.shape != probabilities.shape
            or not np.isin(labels, (0, 1)).all() or not np.isfinite(logits).all()
            or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Invalid labeled predictions for validation")
    n = len(labels)
    n_positive = int(labels.sum())
    if not 0 < n_positive < n:
        raise ValueError("Validation AP and AUROC require both classes")
    order = np.argsort(-logits, kind="stable")
    scores = logits[order]
    end = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), n - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[end]
    fp = end + 1 - tp
    precision = tp / (end + 1)
    positive_steps = np.diff(np.r_[0, tp])
    ap = float(np.dot(precision, positive_steps) / n_positive)
    areas = np.diff(np.r_[0, fp]) * (tp + np.r_[0, tp[:-1]]) / 2
    auroc = float(areas.sum() / (n_positive * (n - n_positive)))
    p = probabilities.astype(np.float64)
    f = logits.astype(np.float64)
    bins = np.minimum((p * 10).astype(np.int64), 9)
    counts = np.bincount(bins, minlength=10)
    observed = np.bincount(bins, weights=labels, minlength=10)
    predicted = np.bincount(bins, weights=p, minlength=10)
    return {
        "n": n, "positive": n_positive, "prevalence": n_positive / n,
        "auprc": ap, "auroc": auroc, "brier": float(np.mean((p - labels) ** 2)),
        "ece_10": float(np.abs(observed - predicted)[counts > 0].sum() / n),
        "bce": float(np.mean(np.logaddexp(0.0, f) - labels * f)),
    }


def evaluate_val(context: RunContext, model: nn.Module, indices: np.ndarray, scaler: TrainScaler) -> dict:
    labels = context.labels(indices, "val")
    return validation_metrics(labels, *predict(context, model, indices, scaler))


def fit(
    context: RunContext, model: nn.Module, scaler: TrainScaler, current_train: np.ndarray,
    val: np.ndarray, *, stage: int, epochs: int, learning_rate: float,
    consolidation: ConsolidationState | None = None, lambda_cl: float = 0.0,
    teacher_logits: np.ndarray | None = None, replay_ids: Sequence[int] = (),
) -> dict:
    context.labels(current_train, "train")
    context.labels(val, "val")
    if replay_ids:
        context.labels(np.asarray(replay_ids), "train")
        if set(replay_ids).intersection(current_train.tolist()):
            raise ValueError("Replay reservoir overlaps the incoming domain")
        order = context.generator("replay_patient_rotation", stage).permutation(current_train)
    else:
        order = current_train
    seed_fit(derived_seed(context.seed, context.stream, "fit", stage))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    best_score = -math.inf
    best_state = None
    best_metrics = None
    stale = 0
    history = []

    for epoch in range(epochs):
        started = time.perf_counter()
        model.train()
        groups = optimizer_groups(context, order, context.generator("epochs", stage, epoch),
                                  epoch, replay_ids)
        train_total = torch.zeros((), dtype=torch.float32, device=context.device)
        penalty_total = torch.zeros_like(train_total)
        n_examples = 0
        for group in groups:
            optimizer.zero_grad(set_to_none=True)
            for ids in microbatches(context.cohort, group):
                logits = model(context.batch(ids.tolist(), scaler))
                labels = torch.as_tensor(context.labels(ids, "train"), dtype=torch.float32,
                                         device=context.device)
                ce = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
                loss = ce
                if teacher_logits is not None:
                    old = torch.as_tensor(teacher_logits[ids], dtype=torch.float32,
                                          device=context.device) / LWF_TEMPERATURE
                    target = old.sigmoid()
                    teacher_entropy = F.binary_cross_entropy_with_logits(old, target, reduction="sum")
                    kl = F.binary_cross_entropy_with_logits(
                        logits / LWF_TEMPERATURE, target, reduction="sum",
                    ) - teacher_entropy
                    loss = loss + LWF_TEMPERATURE ** 2 * kl
                (loss / len(group)).backward()
                train_total += ce.detach()
            if consolidation is not None:
                penalty = consolidation.penalty(model, lambda_cl)
                penalty.backward()
                penalty_total += penalty.detach()
            torch.nn.utils.clip_grad_norm_(parameters, CUTOFF_GRAD_NORM, error_if_nonfinite=True)
            optimizer.step()
            n_examples += len(group)

        metrics = evaluate_val(context, model, val, scaler)
        penalty_mean = float(penalty_total.item()) / len(groups)
        train_bce = float(train_total.item()) / n_examples
        with torch.inference_mode():
            val_penalty = float(consolidation.penalty(model, lambda_cl).item()) if consolidation else 0.0
        entry = {
            "epoch": epoch + 1, "train_bce": train_bce, "optimizer_steps": len(groups),
            "train_samples": n_examples, "mean_train_penalty": penalty_mean,
            "train_penalty_to_bce": penalty_mean / max(train_bce, 1e-12),
            "val_penalty": val_penalty, "val_penalty_to_bce": val_penalty / max(metrics["bce"], 1e-12),
            "val": metrics, "wall_seconds": time.perf_counter() - started,
        }
        if not all(math.isfinite(entry[key]) for key in (
            "train_bce", "mean_train_penalty", "train_penalty_to_bce", "val_penalty", "val_penalty_to_bce",
        )):
            raise FloatingPointError("Nonfinite fit loss or penalty ratio")
        history.append(entry)
        if metrics["auprc"] > best_score:
            best_score = metrics["auprc"]
            best_state = cpu_state(model)
            best_metrics = entry
            stale = 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break

    model.load_state_dict(best_state, strict=True)
    model.eval()
    return {
        "best_epoch": best_metrics["epoch"], "best_val": best_metrics["val"],
        "best_epoch_penalty_to_bce": best_metrics["val_penalty_to_bce"],
        "epochs_ran": len(history), "max_epochs": epochs, "patience": PATIENCE,
        "lr": learning_rate, "history": history, "n_fit_train": len(current_train),
        "trainable_parameters": sum(p.numel() for p in parameters),
    }


def source_checkpoint(context: RunContext) -> tuple[dict, str, bool]:
    path = context.source_path()
    identity = context.source_identity()
    with exclusive_lock(path.with_suffix(".lock")):
        if path.is_file():
            payload = read_checkpoint(path)
            validate_identity(payload, identity, path)
            return payload, file_sha256(path), True
        domain = context.order[0]
        train = context.indices(domain, "train")
        val = context.indices(domain, "val")
        selected = pilot_subset(context, train, 1)
        scaler = context.cohort.fit_scaler(train)
        seed_fit(derived_seed(context.seed, context.stream, "source_init"))
        model = make_model(len(context.cohort.dynamic_names), context.timing, scaler, context.device)
        with measure(context.device) as time_used:
            stats = fit(
                context, model, scaler, selected, val, stage=1,
                epochs=PILOT_SOURCE_EPOCHS if context.pilot else SOURCE_EPOCHS,
                learning_rate=BASE_LR,
            )
        payload = {
            "identity": identity, "model": cpu_state(model), "scaler": scaler_state(scaler),
            "fit": stats, "wall_seconds": time_used.wall_seconds, "peak_vram_bytes": time_used.peak_vram_bytes,
        }
        atomic_torch(path, payload)
        print(f"source {context.stream}/{context.timing} seed={context.seed} "
              f"VAL AP={stats['best_val']['auprc']:.5f} ({time_used.wall_seconds:.1f}s)", flush=True)
        return payload, file_sha256(path), False


def estimate_fisher(
    context: RunContext, model: DeltaMamba, scaler: TrainScaler, train: np.ndarray, stage: int,
) -> FisherEstimate:
    context.labels(train, "train")
    return exact_diagonal_fisher(
        model, train.tolist(), lambda ids: context.batch(ids, scaler),
        seed=derived_seed(context.seed, context.stream, "fisher", stage),
        sample_size=FISHER_SAMPLE, microbatch=context.fisher_microbatch,
    )


def source_fisher(
    context: RunContext, model: DeltaMamba, scaler: TrainScaler, source_sha256: str,
) -> tuple[FisherEstimate, dict]:
    path = context.source_path().with_suffix(f".fisher_mb{context.fisher_microbatch}.pt")
    identity = {**context.source_identity(), "source_sha256": source_sha256,
                "fisher_microbatch": context.fisher_microbatch, "fisher_sample": FISHER_SAMPLE}
    with exclusive_lock(path.with_suffix(".lock")):
        reused = path.is_file()
        if reused:
            payload = read_checkpoint(path)
            validate_identity(payload, identity, path)
        else:
            with measure(context.device) as time_used:
                outcome = estimate_fisher(context, model, scaler, context.indices(context.order[0], "train"), 1)
            payload = {
                "identity": identity, "diagonal": {k: v.cpu() for k, v in outcome.diagonal.items()},
                "anchor": {k: v.cpu() for k, v in outcome.anchor.items()},
                "sampled_indices": list(outcome.sampled_indices),
                "wall_seconds": time_used.wall_seconds, "peak_vram_bytes": time_used.peak_vram_bytes,
            }
            atomic_torch(path, payload)
        estimate = FisherEstimate(
            {k: v.to(context.device) for k, v in payload["diagonal"].items()},
            {k: v.to(context.device) for k, v in payload["anchor"].items()},
            tuple(payload["sampled_indices"]),
        )
        summary = {
            "reused": reused, "wall_seconds": payload["wall_seconds"],
            "peak_vram_bytes": payload["peak_vram_bytes"], "sample_size": len(estimate.sampled_indices),
            "microbatch": context.fisher_microbatch,
        }
        return estimate, summary


def consolidation_payload(state: ConsolidationState | None) -> dict | None:
    if state is None:
        return None
    return {"diagonal": {k: v.detach().cpu() for k, v in state.diagonal.items()},
            "anchor": {k: v.detach().cpu() for k, v in state.anchor.items()}}


def restore_consolidation(state: dict | None, device: torch.device) -> ConsolidationState | None:
    if state is None:
        return None
    return ConsolidationState(
        {k: v.to(device) for k, v in state["diagonal"].items()},
        {k: v.to(device) for k, v in state["anchor"].items()},
    )


def snapshot(context: RunContext, model: nn.Module, stage: int) -> dict | None:
    if not isinstance(model, DeltaMamba):
        return None
    with torch.inference_mode():
        rates = model.rates(model.effective_projections()["theta"]).cpu().numpy()
    grid = np.asarray(DECAY_GRID[context.cohort.dataset], dtype=np.float64)
    curve = np.exp(-grid[:, None, None] * rates.astype(np.float64))
    return {
        "stage": stage,
        "units": "hours" if context.timing == "decoupled" else "reference step",
        "formula": "exp(-rate * step)", "grid": grid.tolist(),
        "rates": rates.tolist(), "mean": curve.mean(axis=(1, 2)).tolist(),
        "p10": np.quantile(curve, 0.1, axis=(1, 2)).tolist(),
        "p90": np.quantile(curve, 0.9, axis=(1, 2)).tolist(),
    }


def observation_density(context: RunContext, indices: np.ndarray) -> np.ndarray:
    cohort = context.cohort
    hours = cohort.landmark_min / 60.0
    counts = [np.count_nonzero(np.isfinite(cohort.values[cohort.offsets[i]:cohort.offsets[i + 1]]))
              for i in indices]
    return (np.asarray(counts, dtype=np.float64) / hours).astype(np.float32)


def sealed_prediction(
    context: RunContext, model: nn.Module, scaler: TrainScaler, *, domain: str,
    stage: int, model_stage: int, phase: str, theta_override: Tensor | None = None,
    receiver_method: str = "", donor_method: str = "",
) -> dict:
    if context.pilot:
        raise RuntimeError("Pilot contexts cannot generate sealed-split predictions")
    indices = context.indices(domain, "test")
    logits, probabilities = predict(context, model, indices, scaler, theta_override=theta_override)
    return {
        "indices": torch.from_numpy(indices.copy()), "logits": torch.from_numpy(logits),
        "probabilities": torch.from_numpy(probabilities),
        "measurements_per_hour": torch.from_numpy(observation_density(context, indices)),
        "domain_id": domain, "stage": stage, "model_stage": model_stage,
        "domain_stage": context.order.index(domain) + 1, "phase": phase,
        "receiver_method": receiver_method, "theta_donor_method": donor_method,
    }


def write_predictions(
    path: Path, context: RunContext, identity: dict, blocks: list[dict],
) -> None:
    if not blocks or context.pilot:
        raise ValueError("A final prediction file requires sealed-split prediction blocks")
    indices = np.concatenate([b["indices"].numpy() for b in blocks])
    if not np.all(context.cohort.split[indices] == "test"):
        raise RuntimeError("Prediction file includes rows outside the sealed split")
    repeated = {}
    for key in ("stage", "model_stage", "domain_stage", "phase", "receiver_method", "theta_donor_method"):
        dtype = np.int16 if key in ("stage", "model_stage", "domain_stage") else None
        repeated[key] = np.concatenate([np.full(len(b["indices"]), b[key], dtype=dtype) for b in blocks])
    predicted = {
        key: np.concatenate([b[key].numpy() for b in blocks])
        for key in ("logits", "probabilities", "measurements_per_hour")
    }
    columns = dict(
        schema_version=np.int32(RESULT_SCHEMA), dataset=context.cohort.dataset,
        manifest_sha256=context.cohort.manifest_sha256, stream=identity["stream"],
        timing=context.timing, method=identity["method"], seed=np.int64(context.seed),
        record_id=context.cohort.record_id[indices], domain_id=context.cohort.domain_id[indices],
        **repeated, **predicted,
    )
    _atomic_write(path, lambda stream: np.savez_compressed(stream, **columns))


def commit_run(
    directory: Path, context: RunContext, identity: dict, summary: dict,
    blocks: list[dict], final: dict | None,
) -> None:
    artifacts = {}
    if final is not None:
        path = directory / "final.pt"
        atomic_torch(path, final)
        artifacts[path.name] = artifact_receipt(path)
    if blocks:
        path = directory / "predictions.npz"
        write_predictions(path, context, identity, blocks)
        artifacts[path.name] = artifact_receipt(path)
    atomic_json(directory / "metrics.json", {
        "schema_version": RESULT_SCHEMA, "status": "complete", "identity": identity,
        "artifacts": artifacts, "peak_vram_measure": "peak PyTorch allocated bytes on the worker device",
        **summary,
    })


def read_lambda_lock(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    result = json.loads(raw)
    if (not isinstance(result, dict) or result.get("schema_version") != RESULT_SCHEMA
            or result.get("kind") != "validation_lambda_calibration"
            or result.get("lambda_cl") not in LAMBDA_GRID):
        raise ValueError(f"Invalid lambda calibration at {path}")
    return result, hashlib.sha256(raw).hexdigest()


def resolve_lambda(
    context: RunContext, path: Path, requested: float | None,
) -> tuple[float, str | None]:
    if context.pilot and not path.is_file():
        # This provisional value is confined to the validation-only pilot root.
        return (0.0 if requested is None else requested), None
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run --calibrate_lambda before the test export waves.")
    lock, digest = read_lambda_lock(path)
    identity = lock["identity"]
    if identity["code_sha256"] != context.code_sha256:
        raise ValueError(f"Calibration in {path} was produced with different code")
    if identity["dataset"] == context.cohort.dataset:
        if (identity["artifact_sha256"] != context.artifact_sha256
                or identity["manifest_sha256"] != context.cohort.manifest_sha256):
            raise ValueError(f"Calibration in {path} used a different cohort artifact")
    selected = float(lock["lambda_cl"])
    if requested is not None and requested != selected:
        if context.pilot:
            return requested, None
        raise ValueError(f"--lambda_cl={requested:g} differs from locked lambda {selected:g} in {path}")
    return selected, digest


def calibrate_lambda(context: RunContext, path: Path) -> None:
    context = replace(context, pilot=False)
    identity = {**context.source_identity(), "fisher_microbatch": context.fisher_microbatch}
    with exclusive_lock(path.with_name(f"{path.name}.lock")):
        if path.is_file():
            lock, _ = read_lambda_lock(path)
            validate_identity(lock, identity, path)
            print(f"lambda={lock['lambda_cl']:g} already locked in {path}", flush=True)
            return

        started = time.perf_counter()
        source, source_hash, source_reused = source_checkpoint(context)
        scaler = restore_scaler(source["scaler"])
        model = restore_model(context, source["model"], scaler)
        model.set_update_mode("adapter")
        source_val = context.indices(context.order[0], "val")
        incoming = context.order[1]
        incoming_val = context.indices(incoming, "val")
        before = evaluate_val(context, model, incoming_val, scaler)
        train = pilot_subset(context, context.indices(incoming, "train"), 2)
        estimate, fisher_summary = source_fisher(context, model, scaler, source_hash)

        rows = []
        for candidate in LAMBDA_GRID:
            for method in CONSOLIDATION_METHODS:
                model.load_state_dict(source["model"], strict=True)
                model.set_update_mode("adapter")
                state = update_consolidation(estimate, method)
                with measure(context.device) as elapsed:
                    fitted = fit(context, model, scaler, train, incoming_val, stage=2,
                                 epochs=UPDATE_EPOCHS, learning_rate=BASE_LR,
                                 consolidation=state, lambda_cl=candidate)
                    retained = evaluate_val(context, model, source_val, scaler)
                row = {
                    "lambda_cl": candidate, "method": method, "fit": fitted,
                    "incoming_val": fitted["best_val"], "source_val": retained,
                    "penalty_to_bce": fitted["best_epoch_penalty_to_bce"],
                    "wall_seconds": elapsed.wall_seconds, "peak_vram_bytes": elapsed.peak_vram_bytes,
                }
                rows.append(row)
                print(f"lambda={candidate:g} {method:<4} incoming VAL AP={row['incoming_val']['auprc']:.5f} "
                      f"source VAL AP={retained['auprc']:.5f} penalty/BCE={row['penalty_to_bce']:.5g}",
                      flush=True)
        ranking = {
            candidate: float(np.mean([
                row[split]["auprc"] for row in rows if row["lambda_cl"] == candidate
                for split in ("source_val", "incoming_val")
            ])) for candidate in LAMBDA_GRID
        }
        selected = max(LAMBDA_GRID, key=lambda candidate: (ranking[candidate], -candidate))
        atomic_json(path, {
            "schema_version": RESULT_SCHEMA, "kind": "validation_lambda_calibration",
            "identity": identity, "lambda_cl": selected,
            "selection": "Maximize mean AP across source VAL and incoming VAL for both methods; tie: lower lambda",
            "source_domain": context.order[0], "incoming_domain": incoming,
            "incoming_val_before": before, "source_sha256": source_hash,
            "source_reused": source_reused, "source_fit": source["fit"], "source_fisher": fisher_summary,
            "mean_val_auprc": {str(k): v for k, v in ranking.items()}, "trials": rows,
            "wall_seconds": time.perf_counter() - started,
        })
        print(f"shared lambda={selected:g} locked in {path}", flush=True)


def run_identity(context: RunContext, method: str, lambda_cl: float, lock_hash: str | None) -> dict:
    # Fisher microbatching groups the same exact VJPs. Record it per estimate
    # so a memory-constrained worker can retry an interrupted stage in place.
    return {**context.source_identity(), "method": method, "lambda_cl": lambda_cl,
            "lambda_lock_sha256": lock_hash}


def source_stage(
    context: RunContext, model: nn.Module, scaler: TrainScaler, source: dict, source_hash: str,
    source_reused: bool, identity: dict,
) -> dict:
    domain = context.order[0]
    train = context.indices(domain, "train")
    reservoir = Reservoir([])
    blocks = []
    with measure(context.device) as evaluation:
        curve = snapshot(context, model, 1)
        if not context.pilot:
            blocks.append(sealed_prediction(context, model, scaler, domain=domain, stage=1,
                                             model_stage=1, phase="post"))

    method = identity["method"]
    if method in ADAPTER_METHODS:
        model.set_update_mode("adapter")
    consolidation = None
    fisher_summary = None
    if method in CONSOLIDATION_METHODS:
        estimate, fisher_summary = source_fisher(context, model, scaler, source_hash)
        consolidation = update_consolidation(estimate, method)
    if method == "replay":
        reservoir.add(train, context.generator("reservoir", 1))
    return {
        "identity": identity, "source_sha256": source_hash, "source_reused": source_reused,
        "completed_stage": 1, "model_stage": 1, "model": cpu_state(model),
        "stages": [{
            "stage": 1, "domain_id": domain, "kind": "source", "fit": source["fit"],
            "val_after": source["fit"]["best_val"], "source_wall_seconds": source["wall_seconds"],
            "source_peak_vram_bytes": source["peak_vram_bytes"],
            "prediction_wall_seconds": evaluation.wall_seconds,
            "prediction_peak_vram_bytes": evaluation.peak_vram_bytes,
            "fisher": fisher_summary,
            "fisher_state_bytes": consolidation.persistent_bytes if consolidation else 0,
        }],
        "decay_curves": [curve] if curve is not None else [], "predictions": blocks,
        "consolidation": consolidation_payload(consolidation), "reservoir": reservoir.state(),
        "density_cutpoints": np.quantile(observation_density(context, train), [.25, .5, .75]).tolist(),
        "pending": None, "committed_wall_seconds": 0.0,
    }


def stage_update(
    context: RunContext, model: nn.Module, scaler: TrainScaler, identity: dict,
    progress: dict, path: Path, stage: int,
) -> None:
    domain = context.order[stage - 1]
    pending = progress["pending"]
    if pending is None:
        with measure(context.device) as incoming:
            pre = None if context.pilot else sealed_prediction(
                context, model, scaler, domain=domain, stage=stage,
                model_stage=progress["model_stage"], phase="pre",
            )
        pending = {"stage": stage, "pre": pre, "wall_seconds": incoming.wall_seconds,
                   "peak_vram_bytes": incoming.peak_vram_bytes}
        progress["pending"] = pending
        # Commit zero-shot logits before using labels from this domain.
        atomic_torch(path, progress)
    elif pending["stage"] != stage:
        raise ValueError(f"Pending arrival does not match stage {stage} in {path}")

    method = identity["method"]
    with measure(context.device) as val_time:
        val = context.indices(domain, "val")
        before = evaluate_val(context, model, val, scaler)

    fit_result = None
    after = before
    fisher_summary = None
    update_time = Section()
    state = restore_consolidation(progress["consolidation"], context.device)
    reservoir = Reservoir(**progress["reservoir"])
    if method != "frozen":
        with measure(context.device) as update_time:
            train = context.indices(domain, "train")
            selected = pilot_subset(context, train, stage)
            teacher = None
            if method == "lwf":
                teacher = np.full(len(context.cohort.record_id), np.nan, dtype=np.float32)
                teacher[selected], _ = predict(context, model, selected, scaler)
            fit_result = fit(
                context, model, scaler, selected, val, stage=stage,
                epochs=PILOT_UPDATE_EPOCHS if context.pilot else UPDATE_EPOCHS,
                learning_rate=BASE_LR if method in ADAPTER_METHODS else FULL_UPDATE_LR,
                consolidation=state, lambda_cl=identity["lambda_cl"], teacher_logits=teacher,
                replay_ids=reservoir.indices,
            )
            after = fit_result["best_val"]
            progress["model_stage"] = stage
            # Only construct a new anchor if another update will use it.
            if method in CONSOLIDATION_METHODS and stage < len(context.order):
                started = time.perf_counter()
                estimate = estimate_fisher(context, model, scaler, train, stage)
                state = update_consolidation(estimate, method, state)
                fisher_summary = {"sample_size": len(estimate.sampled_indices),
                                  "wall_seconds": time.perf_counter() - started,
                                  "microbatch": context.fisher_microbatch}
            if method == "replay":
                reservoir.add(train, context.generator("reservoir", stage))

    with measure(context.device) as evaluation:
        curve = snapshot(context, model, stage)
        if not context.pilot:
            progress["predictions"].append(pending["pre"])
            for seen in context.order[:stage]:
                progress["predictions"].append(sealed_prediction(
                    context, model, scaler, domain=seen, stage=stage,
                    model_stage=progress["model_stage"], phase="post",
                ))
    if curve is not None:
        progress["decay_curves"].append(curve)
    progress["stages"].append({
        "stage": stage, "domain_id": domain, "kind": "frozen" if method == "frozen" else "update",
        "model_stage": progress["model_stage"], "val_before": before, "val_after": after,
        "fit": fit_result, "update_wall_seconds": update_time.wall_seconds,
        "update_peak_vram_bytes": update_time.peak_vram_bytes,
        "pre_val_wall_seconds": val_time.wall_seconds, "pre_val_peak_vram_bytes": val_time.peak_vram_bytes,
        "prediction_wall_seconds": pending["wall_seconds"] + evaluation.wall_seconds,
        "prediction_peak_vram_bytes": max(pending["peak_vram_bytes"], evaluation.peak_vram_bytes),
        "fisher": fisher_summary, "fisher_state_bytes": state.persistent_bytes if state else 0,
        "replay_records": len(reservoir.indices),
    })
    progress.update(completed_stage=stage, model=cpu_state(model), pending=None,
                    reservoir=reservoir.state(), consolidation=consolidation_payload(state))
    print(f"stage {stage}/{len(context.order)} domain={domain} VAL AP "
          f"{before['auprc']:.5f} -> {after['auprc']:.5f} update={update_time.wall_seconds:.1f}s",
          flush=True)


def run_stream(context: RunContext, method: str, lambda_cl: float, lock_hash: str | None) -> None:
    identity = run_identity(context, method, lambda_cl, lock_hash)
    directory = run_path(context.root, context.stream, context.timing, method, context.seed)
    progress_path = directory / "progress.pt"
    with exclusive_lock(directory / ".run.lock"):
        if completed_result(directory, identity):
            progress_path.unlink(missing_ok=True)
            print(f"complete {directory}", flush=True)
            return
        started = time.perf_counter()
        source, source_hash, source_reused = source_checkpoint(context)
        scaler = restore_scaler(source["scaler"])
        if progress_path.is_file():
            progress = read_checkpoint(progress_path)
            validate_identity(progress, identity, progress_path)
            if progress["source_sha256"] != source_hash:
                raise ValueError(f"Source checkpoint changed since {progress_path} was written")
            model = restore_model(context, progress["model"], scaler)
            print(f"resume {directory} after stage {progress['completed_stage']}", flush=True)
        else:
            model = restore_model(context, source["model"], scaler)
            progress = source_stage(context, model, scaler, source, source_hash, source_reused, identity)
            progress["committed_wall_seconds"] = time.perf_counter() - started
            atomic_torch(progress_path, progress)
            started = time.perf_counter()

        for stage in range(progress["completed_stage"] + 1, len(context.order) + 1):
            stage_update(context, model, scaler, identity, progress, progress_path, stage)
            progress["committed_wall_seconds"] += time.perf_counter() - started
            atomic_torch(progress_path, progress)
            started = time.perf_counter()

        stages = progress["stages"]
        fisher_peak = (stages[0]["fisher"] or {}).get("peak_vram_bytes", 0)
        peak = max(fisher_peak, *(value for record in stages for key, value in record.items()
                                  if key.endswith("_peak_vram_bytes")))
        summary = {
            "source_sha256": source_hash, "source_reused": progress["source_reused"],
            "source_fit_wall_seconds": source["wall_seconds"], "stages": stages,
            "density_definition": "Number of observed dynamic channel values per landmark hour",
            "density_reference": "Source training records", "density_cutpoints": progress["density_cutpoints"],
            "decay_curves": progress["decay_curves"], "peak_vram_bytes": peak,
            "update_wall_seconds": sum(s.get("update_wall_seconds", 0.0) for s in stages),
            "wall_seconds": progress["committed_wall_seconds"],
            "wall_scope": "Committed computation, source lookup, and evaluation; interrupted work excluded",
        }
        final = {
            "identity": identity, "model": progress["model"], "scaler": source["scaler"],
            "source_sha256": source_hash, "completed_stage": progress["completed_stage"],
            "model_stage": progress["model_stage"],
        }
        commit_run(directory, context, identity, summary, progress["predictions"], final)
        progress_path.unlink(missing_ok=True)
        print(f"complete {directory} ({summary['wall_seconds']:.1f}s)", flush=True)


def pooled_context(context: RunContext) -> RunContext:
    dataset = context.cohort.dataset
    _, order = STREAMS["p12" if dataset == "p12" else "p19_ab"]
    return replace(context, stream=f"{dataset}_pooled", order=order, timing="decoupled")


def run_pooled(context: RunContext, lambda_cl: float, lock_hash: str | None) -> None:
    context = pooled_context(context)
    identity = run_identity(context, "pooled", lambda_cl, lock_hash)
    directory = run_path(context.root, context.stream, context.timing, "pooled", context.seed)
    with exclusive_lock(directory / ".run.lock"):
        if completed_result(directory, identity):
            print(f"complete {directory}", flush=True)
            return
        started = time.perf_counter()
        train = np.concatenate([context.indices(domain, "train") for domain in context.order])
        val = np.concatenate([context.indices(domain, "val") for domain in context.order])
        scaler = context.cohort.fit_scaler(train)
        seed_fit(derived_seed(context.seed, context.stream, "pooled_init"))
        model = make_model(len(context.cohort.dynamic_names), context.timing, scaler, context.device)
        stage = len(context.order)
        with measure(context.device) as fitted:
            stats = fit(context, model, scaler, pilot_subset(context, train, stage), val, stage=stage,
                        epochs=PILOT_SOURCE_EPOCHS if context.pilot else POOLED_EPOCHS,
                        learning_rate=BASE_LR)
        blocks = []
        with measure(context.device) as evaluation:
            by_domain = {}
            for domain in context.order:
                by_domain[domain] = evaluate_val(context, model, context.indices(domain, "val"), scaler)
                if not context.pilot:
                    blocks.append(sealed_prediction(context, model, scaler, domain=domain, stage=stage,
                                                     model_stage=stage, phase="pooled"))
            curve = snapshot(context, model, stage)
        summary = {
            "source_sha256": None, "source_reused": False, "source_fit_wall_seconds": None,
            "stages": [{"stage": stage, "kind": "pooled", "fit": stats, "val_after": stats["best_val"],
                        "val_by_domain": by_domain, "fit_wall_seconds": fitted.wall_seconds,
                        "fit_peak_vram_bytes": fitted.peak_vram_bytes,
                        "prediction_wall_seconds": evaluation.wall_seconds,
                        "prediction_peak_vram_bytes": evaluation.peak_vram_bytes}],
            "decay_curves": [curve], "peak_vram_bytes": max(fitted.peak_vram_bytes, evaluation.peak_vram_bytes),
            "update_wall_seconds": 0.0, "wall_seconds": time.perf_counter() - started,
            "wall_scope": "Pooled scaling, training, and evaluation",
        }
        final = {"identity": identity, "model": cpu_state(model), "scaler": scaler_state(scaler),
                 "source_sha256": None, "completed_stage": stage, "model_stage": stage}
        commit_run(directory, context, identity, summary, blocks, final)
        print(f"complete {directory} VAL AP={stats['best_val']['auprc']:.5f} "
              f"({summary['wall_seconds']:.1f}s)", flush=True)


def run_rate_swap(context: RunContext, lambda_cl: float, lock_hash: str) -> None:
    directory = diagnostic_path(context.root, context.stream, context.seed)
    with exclusive_lock(directory / ".run.lock"):
        start = time.perf_counter()
        checkpoints = {}
        digests = {}
        stage = len(context.order)
        for method in CONSOLIDATION_METHODS:
            source_dir = run_path(context.root, context.stream, context.timing, method, context.seed)
            expected = run_identity(context, method, lambda_cl, lock_hash)
            result = completed_result(source_dir, expected)
            if result is None:
                raise FileNotFoundError(f"Rate swap requires a completed {method} run in {source_dir}")
            path = source_dir / "final.pt"
            endpoint = read_checkpoint(path)
            validate_identity(endpoint, expected, path)
            if endpoint["completed_stage"] != stage or endpoint["model_stage"] != stage:
                raise ValueError(f"Expected the selected final-stage checkpoint at {path}")
            checkpoints[method] = endpoint
            digests[method] = result["artifacts"]["final.pt"]["sha256"]

        source_hash = checkpoints["sgfc"]["source_sha256"]
        if not source_hash or source_hash != checkpoints["ewc"]["source_sha256"]:
            raise ValueError("Rate swap requires checkpoints initialized from the same source")
        adapter_scaler = checkpoints["sgfc"]["scaler"]
        ewc_scaler = checkpoints["ewc"]["scaler"]
        same_scaler = all(torch.equal(value, ewc_scaler[key]) if isinstance(value, Tensor)
                          else value == ewc_scaler[key] for key, value in adapter_scaler.items())
        if not same_scaler:
            raise ValueError("Rate swap requires the same source scaler for both checkpoints")

        identity = {**run_identity(context, "rate_swap", lambda_cl, lock_hash),
                    "source_sha256": source_hash, "final_sha256": digests}
        if completed_result(directory, identity):
            print(f"complete {directory}", flush=True)
            return
        scaler = restore_scaler(adapter_scaler)
        blocks = []
        with measure(context.device) as evaluation:
            receivers = {name: restore_model(context, endpoint["model"], scaler)
                         for name, endpoint in checkpoints.items()}
            with torch.inference_mode():
                donor_theta = {name: model.effective_projections()["theta"].detach().clone()
                               for name, model in receivers.items()}
            for receiver, donor in (("sgfc", "ewc"), ("ewc", "sgfc")):
                blocks.append(sealed_prediction(
                    context, receivers[receiver], scaler, domain=context.order[0], stage=stage,
                    model_stage=stage, phase="rate_swap", theta_override=donor_theta[donor],
                    receiver_method=receiver, donor_method=donor,
                ))
        summary = {
            "source_sha256": source_hash, "domain_id": context.order[0], "stage": stage,
            "intervention": "Reciprocal replacement of effective theta with all other receiving parameters fixed",
            "comparison_phase": "post", "comparison_stage": stage,
            "peak_vram_bytes": evaluation.peak_vram_bytes, "update_wall_seconds": 0.0,
            "prediction_wall_seconds": evaluation.wall_seconds,
            "wall_seconds": time.perf_counter() - start, "wall_scope": "Checkpoint loading and intervention",
        }
        commit_run(directory, context, identity, summary, blocks, None)
        print(f"complete {directory} ({summary['wall_seconds']:.1f}s)", flush=True)


def choose_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this worker")
        index = 0 if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"Logical CUDA device {index} is not visible to this worker")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    elif device.type != "cpu" or device.index is not None:
        raise ValueError("--device accepts auto, cpu, or a visible CUDA device")
    return device


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True, type=Path, help="Directory containing p12.npz and/or p19.npz")
    parser.add_argument("--stream", default="p12", choices=tuple(STREAMS) + tuple(STREAM_ALIASES))
    parser.add_argument("--timing", default="decoupled", choices=TIMINGS)
    parser.add_argument("--method", default="sgfc", choices=METHODS)
    parser.add_argument("--seed", default=11, type=int)
    parser.add_argument("--lambda_cl", type=float, help="Must match the locked value for a full run")
    parser.add_argument("--lambda_lock", type=Path, help="Default: <out_dir>/lambda_lock.json")
    parser.add_argument("--fisher_microbatch", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--pilot", action="store_true", help="Small train-only fit and VAL metrics; no test export")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate_lambda", action="store_true", help="Paired VAL-only pilot calibration")
    mode.add_argument("--rate_swap", action="store_true", help="Exchange matched final SGFC/EWC effective theta")
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a logical CUDA device such as cuda:0")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 1 << 63:
        parser.error("--seed must be a nonnegative signed 64-bit integer")
    if args.lambda_cl is not None and (not math.isfinite(args.lambda_cl) or args.lambda_cl < 0.0):
        parser.error("--lambda_cl must be finite and nonnegative")
    if args.calibrate_lambda and args.lambda_cl is not None:
        parser.error("--calibrate_lambda determines lambda without --lambda_cl")
    if args.rate_swap and (args.pilot or args.timing != "decoupled" or args.method not in CONSOLIDATION_METHODS):
        parser.error("--rate_swap requires final decoupled SGFC/EWC runs and no --pilot")
    if args.calibrate_lambda and args.method not in CONSOLIDATION_METHODS:
        parser.error("--calibrate_lambda tests both SGFC and EWC")

    stream = STREAM_ALIASES.get(args.stream, args.stream)
    dataset, order = STREAMS[stream]
    path = args.data_dir / f"{dataset}.npz"
    cohort = Cohort(path)
    artifact_hash = file_sha256(path)
    if cohort.dataset != dataset or set(cohort.domain_id.tolist()) != set(order):
        raise ValueError(f"{path} does not match the domains for {stream}")
    audit_path = args.data_dir / f"{dataset}_audit.json"
    if audit_path.is_file():
        audit = read_json(audit_path)
        if audit["artifact_sha256"] != artifact_hash or audit["manifest_sha256"] != cohort.manifest_sha256:
            raise ValueError(f"Pinned artifact checksum disagrees with {audit_path}")

    device = choose_device(args.device)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    configure_strict_fp32()
    context = RunContext(cohort, artifact_hash, code_fingerprint(), stream, order,
                         "grud" if args.method == "grud" else args.timing, args.seed, device,
                         args.pilot, args.out_dir, args.fisher_microbatch)
    lock_path = args.lambda_lock if args.lambda_lock else args.out_dir / "lambda_lock.json"
    print(f"{stream} {context.timing} {args.method} seed={args.seed} device={device} "
          f"mode={'validation pilot' if (args.pilot or args.calibrate_lambda) else 'full'}", flush=True)
    if args.calibrate_lambda:
        calibrate_lambda(context, lock_path)
    else:
        lambda_cl, lock_hash = resolve_lambda(context, lock_path, args.lambda_cl)
        if args.rate_swap:
            run_rate_swap(context, lambda_cl, lock_hash)
        elif args.method == "pooled":
            run_pooled(context, lambda_cl, lock_hash)
        else:
            run_stream(context, args.method, lambda_cl, lock_hash)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"train_eval: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
