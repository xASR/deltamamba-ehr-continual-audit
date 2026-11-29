r"""Run one seed and one DeltaMamba-EHR wave on a Kaggle T4 x2 notebook.

Place this script next to the patched train_eval.py, models.py, and
build_datasets.py. It uses only the Python standard library. Example:

    python kaggle_launcher.py --data_dir processed --seed 11 --wave pilot \
        --out_dir results --lambda_lock results/lambda_lock.json
    python kaggle_launcher.py --data_dir processed --seed 11 --wave p12 \
        --out_dir results --lambda_lock results/lambda_lock.json

The seed-11 pilot calls --calibrate_lambda for the full 25/15 epoch horizons
using TRAIN and VAL only. Copy the resulting lock unchanged for seeds 23 and 47.
Short profile jobs use --pilot and keep their outputs under results/pilot.
Retain the same output tree when restarting a notebook so the runner can resume
partial jobs and this launcher can verify completed ones.

Wave          T4-0                            T4-1
pilot         P12 Vanilla/EWC profile          P12 Decoupled calibration (11)
                                               or Decoupled/SGFC profile (23, 47)
p12           Vanilla/Time-Embedding grid      Decoupled/Direct-dt grid
              plus P12 GRU-D and pooled
p19           Vanilla/Time-Embedding grid      Decoupled/Direct-dt grid
              in both directions               in both directions, plus both
                                               directional GRU-D and one pooled
diagnostics   P12 reciprocal rate swap         P19 reciprocal rate swaps
reverse_p12   Vanilla EWC and SGFC             Decoupled EWC and SGFC

The grids run each of the seven update methods for every listed timing.
The diagnostics wave uses the final decoupled EWC and SGFC checkpoints.
Per-attempt worker logs are stored under results/launcher_logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
CALIBRATION_SEED = 11
LAMBDA_GRID = (10.0, 100.0, 500.0, 2000.0)
TIMING_LANES = (("vanilla", "time_embedding"), ("decoupled", "direct_dt"))
METHODS = ("frozen", "seq_ft", "adapter_naive", "ewc", "lwf", "replay", "sgfc")
PAIRED_METHODS = ("ewc", "sgfc")
WAVES = ("pilot", "p12", "p19", "diagnostics", "reverse_p12")
STREAMS = {
    "p12": ("p12", ("3", "2", "1", "4")),
    "p19_ab": ("p19", ("A", "B")),
    "p19_ba": ("p19", ("B", "A")),
    "reverse_p12": ("p12", ("4", "1", "2", "3")),
}
P19_STREAMS = ("p19_ab", "p19_ba")
POLL_SECONDS = 0.25
STOP_GRACE_SECONDS = 8.0


@dataclass(frozen=True)
class Job:
    stream: str
    timing: str
    method: str
    mode: str = "train"

    @property
    def name(self) -> str:
        label = self.mode if self.mode in ("calibrate", "rate_swap") else self.method
        return f"{self.stream}/{self.timing}/{label}"

    @property
    def dataset(self) -> str:
        return STREAMS[self.stream][0]

    def result_path(self, out_dir: Path, seed: int) -> Path:
        if self.mode == "rate_swap":
            return out_dir / "diagnostics" / self.stream / "decoupled" / "rate_swap" / f"seed_{seed}"
        root = out_dir / "pilot" if self.mode == "profile" else out_dir
        stream = f"{self.dataset}_pooled" if self.method == "pooled" else self.stream
        timing = "grud" if self.method == "grud" else self.timing
        return root / "runs" / stream / timing / self.method / f"seed_{seed}"

    def result_identity(self) -> dict[str, Any]:
        order = STREAMS[self.stream][1]
        stream = self.stream
        if self.method == "pooled":
            stream = f"{self.dataset}_pooled"
            forward = "p12" if self.dataset == "p12" else "p19_ab"
            order = STREAMS[forward][1]
        return {
            "stream": stream,
            "dataset": self.dataset,
            "order": list(order),
            "timing": "grud" if self.method == "grud" else self.timing,
            "method": self.method,
            "pilot": self.mode == "profile",
        }


def make_plan(wave: str, seed: int) -> tuple[tuple[Job, ...], tuple[Job, ...]]:
    if wave == "pilot":
        profile = Job("p12", "vanilla", "ewc", "profile")
        mode = "calibrate" if seed == CALIBRATION_SEED else "profile"
        return (profile,), (Job("p12", "decoupled", "sgfc", mode),)
    if wave == "diagnostics":
        primary = Job("p12", "decoupled", "rate_swap", "rate_swap")
        transfer = tuple(Job(stream, "decoupled", "rate_swap", "rate_swap") for stream in P19_STREAMS)
        return (primary,), transfer
    if wave == "reverse_p12":
        return (
            tuple(Job(wave, "vanilla", method) for method in PAIRED_METHODS),
            tuple(Job(wave, "decoupled", method) for method in PAIRED_METHODS),
        )
    if wave in ("p12", "p19"):
        streams = ("p12",) if wave == "p12" else P19_STREAMS
        left, right = (
            tuple(Job(stream, timing, method) for stream in streams for timing in timings for method in METHODS)
            for timings in TIMING_LANES
        )
        if wave == "p12":
            left += (Job("p12", "decoupled", "grud"), Job("p12", "decoupled", "pooled"))
        else:
            right += tuple(Job(stream, "decoupled", "grud") for stream in P19_STREAMS)
            right += (Job("p19_ab", "decoupled", "pooled"),)
        return left, right
    raise ValueError(f"Unknown wave {wave!r}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_fingerprint(runner: Path) -> str:
    # Match the runner's newline-independent source fingerprint.
    paths = (runner, runner.with_name("build_datasets.py"), runner.with_name("models.py"))
    hashes = "".join(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                     for path in paths)
    return hashlib.sha256(hashes.encode("ascii")).hexdigest()


def json_object(raw: bytes, path: Path) -> dict[str, Any]:
    try:
        result = json.loads(raw)
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"Unreadable JSON in {path}: {error}") from error
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def identity_matches(identity: Any, expected: dict[str, Any], path: Path) -> None:
    if not isinstance(identity, dict):
        raise ValueError(f"Missing run identity in {path}")
    for key, value in expected.items():
        if key not in identity or identity[key] != value:
            raise ValueError(f"{path} disagrees on {key}: expected {value!r}, found {identity.get(key)!r}")


def dataset_identity(data_dir: Path, dataset: str) -> dict[str, str]:
    path = data_dir / f"{dataset}.npz"
    digest = sha256_file(path)
    identity = {"artifact_sha256": digest}
    audit_path = data_dir / f"{dataset}_audit.json"
    if audit_path.is_file():
        audit = json_object(audit_path.read_bytes(), audit_path)
        manifest = audit.get("manifest_sha256")
        if audit.get("artifact_sha256") != digest or not isinstance(manifest, str) or not manifest:
            raise ValueError(f"Pinned artifact checksum or manifest disagrees with {audit_path}")
        identity["manifest_sha256"] = manifest
    return identity


@dataclass(frozen=True)
class Calibration:
    value: float
    digest: str
    record: dict[str, Any]


def read_calibration(path: Path, code_hash: str, p12: dict[str, str] | None) -> Calibration:
    raw = path.read_bytes()
    record = json_object(raw, path)
    if (record.get("schema_version") != SCHEMA_VERSION
            or record.get("kind") != "validation_lambda_calibration"
            or record.get("lambda_cl") not in LAMBDA_GRID):
        raise ValueError(f"Invalid shared lambda lock {path}")
    identity = record.get("identity")
    identity_matches(identity, {
        "schema_version": SCHEMA_VERSION, "code_sha256": code_hash, "dataset": "p12", "stream": "p12",
        "order": list(STREAMS["p12"][1]), "timing": "decoupled", **(p12 or {}),
    }, path)
    source = record.get("source_fit")
    trials = record.get("trials")
    if (
        identity.get("pilot") is not False
        or not isinstance(source, dict)
        or source.get("max_epochs") != 25
        or not isinstance(trials, list)
        or len(trials) != len(LAMBDA_GRID) * len(PAIRED_METHODS)
        or any(not isinstance(row, dict) or not isinstance(row.get("fit"), dict)
               or row["fit"].get("max_epochs") != 15 for row in trials)
    ):
        raise ValueError(
            f"{path} must record full VAL-only calibration (25 source and 15 update epoch caps). "
            "Use the patched calibrate_lambda and a fresh --lambda_lock path."
        )
    if {(row.get("lambda_cl"), row.get("method")) for row in trials} != {
        (value, method) for value in LAMBDA_GRID for method in PAIRED_METHODS
    }:
        raise ValueError(f"Incomplete calibration grid in {path}")
    return Calibration(float(record["lambda_cl"]), hashlib.sha256(raw).hexdigest(), record)


def completed_result(directory: Path, expected: dict[str, Any]) -> dict[str, Any] | None:
    marker = directory / "metrics.json"
    if not marker.is_file():
        return None
    record = json_object(marker.read_bytes(), marker)
    if record.get("schema_version") != SCHEMA_VERSION or record.get("status") != "complete":
        raise ValueError(f"Invalid completion marker {marker}")
    identity_matches(record.get("identity"), expected, marker)
    required = {"predictions.npz"} if expected["method"] == "rate_swap" else {"final.pt"}
    if not expected["pilot"]:
        required.add("predictions.npz")
    receipts = record.get("artifacts")
    if not isinstance(receipts, dict) or set(receipts) != required:
        raise ValueError(f"Wrong artifact receipt set in {marker}")
    for name in sorted(required):
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Committed run is missing {path}. Restore the saved output tree.")
        actual = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        if receipts[name] != actual:
            raise ValueError(f"Committed artifact checksum differs: {path}")
    return record


@dataclass(frozen=True)
class Launch:
    data_dir: Path
    out_dir: Path
    lambda_lock: Path
    fisher_microbatch: int
    seed: int
    wave: str
    runner: Path
    code_hash: str
    datasets: dict[str, dict[str, str]]
    calibration: Calibration | None

    def command(self, job: Job) -> list[str]:
        argv = [
            sys.executable, "-u", str(self.runner),
            "--data_dir", str(self.data_dir),
            "--out_dir", str(self.out_dir),
            "--lambda_lock", str(self.lambda_lock),
            "--seed", str(self.seed),
            "--stream", job.stream,
            "--timing", job.timing,
            "--device", "cuda:0",
            "--fisher_microbatch", str(self.fisher_microbatch),
        ]
        if job.mode == "rate_swap":
            return [*argv, "--rate_swap"]
        if job.mode == "calibrate":
            return [*argv, "--calibrate_lambda"]
        argv.extend(("--method", job.method))
        if job.mode == "profile":
            # Keep profile identities stable whether the shared lock already exists or is being written.
            argv.extend(("--pilot", "--lambda_cl", "0"))
        return argv

    def expected_result(self, job: Job) -> dict[str, Any]:
        value, digest = 0.0, None
        if job.mode != "profile":
            if self.calibration is None:
                raise ValueError(f"Missing the full calibration lock {self.lambda_lock}")
            value, digest = self.calibration.value, self.calibration.digest
        return {
            **job.result_identity(), **self.datasets[job.dataset],
            "schema_version": SCHEMA_VERSION, "seed": self.seed, "code_sha256": self.code_hash,
            "lambda_cl": value, "lambda_lock_sha256": digest,
        }

    def completion(self, job: Job) -> dict[str, Any] | None:
        if job.mode == "calibrate":
            if not self.lambda_lock.is_file():
                return None
            calibration = read_calibration(self.lambda_lock, self.code_hash, self.datasets.get("p12"))
            return calibration.record
        expected = self.expected_result(job)
        if job.mode == "rate_swap":
            endpoints = {}
            for method in PAIRED_METHODS:
                parent = Job(job.stream, "decoupled", method)
                path = parent.result_path(self.out_dir, self.seed)
                record = completed_result(path, self.expected_result(parent))
                if record is None:
                    wave = "p12" if job.dataset == "p12" else "p19"
                    raise FileNotFoundError(f"Rate swap needs {path}/metrics.json. Complete --wave {wave} first.")
                endpoints[method] = record
            source = endpoints["ewc"].get("source_sha256")
            if not source or source != endpoints["sgfc"].get("source_sha256"):
                raise ValueError(f"Rate swap requires a shared source checkpoint for {job.stream} seed {self.seed}")
            expected["source_sha256"] = source
            expected["final_sha256"] = {
                method: record["artifacts"]["final.pt"]["sha256"] for method, record in endpoints.items()
            }
        return completed_result(job.result_path(self.out_dir, self.seed), expected)


@dataclass
class Running:
    job: Job
    process: subprocess.Popen
    label: str
    log_path: Path
    started: float


def elapsed(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    hours, remainder = divmod(round(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def start_job(config: Launch, gpu: int, number: int, count: int, job: Job) -> Running:
    label = f"[T4-{gpu} {number:02d}/{count:02d}]"
    log_dir = config.out_dir / "launcher_logs" / config.wave / f"seed_{config.seed}" / f"t4_{gpu}"
    log_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{number:02d}-{job.name.replace('/', '-')}-"
    argv = config.command(job)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    started = time.monotonic()
    with tempfile.NamedTemporaryFile(mode="wb", prefix=prefix, suffix=".log",
                                     dir=log_dir, delete=False) as log:
        path = Path(log.name)
        log.write(("# " + json.dumps(argv) + "\n").encode("utf-8"))
        log.flush()
        child = subprocess.Popen(
            argv, cwd=config.runner.parent, env=environment, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=(os.name == "posix"),
        )
    return Running(job, child, label, path, started)


def log_tail(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - (16 << 10)))
        lines = stream.read().decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-12:])


def finish_job(config: Launch, worker: Running, exit_code: int) -> bool:
    duration = elapsed(time.monotonic() - worker.started)
    if exit_code != 0:
        print(f"{worker.label} FAIL {worker.job.name} ({duration}, exit {exit_code})", flush=True)
        print(f"  {worker.log_path}\n{log_tail(worker.log_path)}", flush=True)
        return False
    try:
        record = config.completion(worker.job)
        if record is None:
            raise ValueError("worker exited successfully without committing its expected result")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"{worker.label} FAIL {worker.job.name} ({duration}): {error}", flush=True)
        print(f"  {worker.log_path}", flush=True)
        return False
    suffix = f", locked lambda={record['lambda_cl']:g}" if worker.job.mode == "calibrate" else ""
    print(f"{worker.label} DONE {worker.job.name} ({duration}{suffix})", flush=True)
    return True


def stop_child(worker: Running, *, force: bool) -> None:
    if worker.process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(worker.process.pid, signal.SIGKILL if force else signal.SIGTERM)
        elif force:
            worker.process.kill()
        else:
            worker.process.terminate()
    except ProcessLookupError:
        return


def stop_workers(workers: dict[int, Running]) -> None:
    for worker in workers.values():
        stop_child(worker, force=False)
    deadline = time.monotonic() + STOP_GRACE_SECONDS
    while any(worker.process.poll() is None for worker in workers.values()) and time.monotonic() < deadline:
        time.sleep(POLL_SECONDS)
    for worker in workers.values():
        stop_child(worker, force=True)
        worker.process.wait(timeout=5.0)


def execute(
    config: Launch, plan: tuple[tuple[Job, ...], tuple[Job, ...]],
    stop_request: list[int],
) -> int:
    pending = [deque(enumerate(jobs, 1)) for jobs in plan]
    workers: dict[int, Running] = {}
    totals: Counter[str] = Counter()
    started = time.monotonic()
    try:
        while any(pending) or workers:
            if stop_request:
                return 128 + stop_request[0]
            for gpu, worker in list(workers.items()):
                exit_code = worker.process.poll()
                if exit_code is not None:
                    totals["done" if finish_job(config, worker, exit_code) else "failed"] += 1
                    del workers[gpu]
            for gpu, queue in enumerate(pending):
                if stop_request:
                    break
                if gpu in workers or not queue:
                    continue
                number, job = queue.popleft()
                label = f"[T4-{gpu} {number:02d}/{len(plan[gpu]):02d}]"
                try:
                    record = config.completion(job)
                    if record is not None:
                        totals["skipped"] += 1
                        prior_time = record.get("wall_seconds")
                        suffix = f" (recorded {elapsed(prior_time)})" if isinstance(prior_time, (int, float)) else ""
                        print(f"{label} SKIP {job.name}{suffix}", flush=True)
                        continue
                    if config.calibration is not None and sha256_file(config.lambda_lock) != config.calibration.digest:
                        raise ValueError(f"Shared lambda lock changed while the wave was running: {config.lambda_lock}")
                    resume = (
                        job.mode in ("train", "profile")
                        and (job.result_path(config.out_dir, config.seed) / "progress.pt").is_file()
                    )
                    worker = start_job(config, gpu, number, len(plan[gpu]), job)
                    workers[gpu] = worker
                    action = "RESUME" if resume else "START"
                    print(f"{label} {action} {job.name}\n  {worker.log_path}", flush=True)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    totals["failed"] += 1
                    print(f"{label} FAIL {job.name}: {error}", flush=True)
            if workers:
                time.sleep(POLL_SECONDS)
    finally:
        stop_workers(workers)
    duration = elapsed(time.monotonic() - started)
    print(f"{config.wave} seed={config.seed} | done={totals['done']} skipped={totals['skipped']} "
          f"failed={totals['failed']} wall={duration}", flush=True)
    return 1 if totals["failed"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", type=Path, required=True, help="Pinned processed/ directory")
    parser.add_argument("--seed", type=int, default=11, help="One notebook seed (protocol: 11, 23, or 47)")
    parser.add_argument("--wave", choices=WAVES, required=True)
    parser.add_argument("--out_dir", type=Path, required=True, help="Writable results tree, retained on restart")
    parser.add_argument("--lambda_lock", type=Path, help="Default: <out_dir>/lambda_lock.json")
    parser.add_argument("--fisher_microbatch", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 1 << 63:
        parser.error("--seed must be a nonnegative signed 64-bit integer")

    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    lambda_lock = args.lambda_lock.resolve() if args.lambda_lock else out_dir / "lambda_lock.json"
    runner = Path(__file__).resolve().with_name("train_eval.py")
    plan = make_plan(args.wave, args.seed)
    code_hash = code_fingerprint(runner)
    required = {job.dataset for lane in plan for job in lane}
    if (data_dir / "p12.npz").is_file():
        required.add("p12")
    datasets = {key: dataset_identity(data_dir, key) for key in sorted(required)}
    if lambda_lock.is_file():
        calibration = read_calibration(lambda_lock, code_hash, datasets.get("p12"))
    elif args.wave == "pilot":
        calibration = None
    else:
        raise FileNotFoundError(f"Missing {lambda_lock}. Run the seed-11 pilot and copy its shared lock.")
    config = Launch(data_dir, out_dir, lambda_lock, args.fisher_microbatch, args.seed, args.wave,
                    runner, code_hash, datasets, calibration)

    requested: list[int] = []

    def request_stop(signum: int, _frame: Any) -> None:
        if not requested:
            requested.append(signum)

    previous_int = signal.signal(signal.SIGINT, request_stop)
    previous_term = signal.signal(signal.SIGTERM, request_stop)
    try:
        lock_text = f", lambda={calibration.value:g}" if calibration else ""
        print(f"{config.wave} seed={config.seed}{lock_text} | T4-0: {len(plan[0])} jobs | "
              f"T4-1: {len(plan[1])} jobs", flush=True)
        result = execute(config, plan, requested)
        if requested:
            print(f"Stopped {config.wave} seed={config.seed} on signal {requested[0]}. "
                  "Run the same wave to resume saved stages.", flush=True)
        return result
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"kaggle_launcher: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
