"""Rebuild the private Stage 2 reference NPZ from archived Phase 1 predictions."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np

import transplant_common as c


def select(archive, mask, expected):
    ids = archive["record_id"][mask]
    order = np.argsort(ids, kind="stable")
    logits = archive["logits"][mask][order]
    c.need(np.array_equal(ids[order], expected) and logits.dtype == np.float32 and np.isfinite(logits).all(),
           "Unexpected archived prediction coverage or dtype")
    return logits


def load_cohorts(project, lock):
    cohorts = {}
    for dataset, identity in lock["phase1_datasets"].items():
        path = project / "processed" / f"{dataset}.npz"
        c.need(c.digest(path) == identity["artifact_sha256"], f"Unexpected data bytes: {dataset}")
        with np.load(path, allow_pickle=False) as a:
            c.need(str(a["manifest_sha256"]) == identity["manifest_sha256"], "Data manifest mismatch")
            cohort = tuple(a[key] for key in ("record_id", "domain_id", "split"))
            c.need(np.all(a["outcome"][cohort[2] == "test"] == -1), "Found unsealed outcomes")
            cohorts[dataset] = cohort
    return cohorts


def references(project, lock):
    cohorts = load_cohorts(project, lock)
    arrays = {}
    for stream, seed in c.PAIRS:
        dataset, domains = c.STREAMS[stream]
        pair = lock["phase1_pairs"][c.pair_name(stream, seed)]
        seed_root = project / f"seed_{seed}"
        c.need(c.digest(seed_root / "lambda_lock.json") == lock["lambda_lock_sha256"], "Lambda lock mismatch")
        expected = [c.indices_and_ids(*cohorts[dataset], d, "test")[1] for d in domains[:-1]]
        endpoints = []
        swaps = []
        for method in (*c.LEVELS, "rate_swap"):
            root = seed_root / c.original_run(stream, seed, method)
            metric = root / "metrics.json"
            prediction = root / "predictions.npz"
            stamp = pair[method]
            c.need(c.digest(metric) == stamp["metrics_sha256"], f"Wrong metrics receipt: {root}")
            c.need(c.receipt(prediction) == stamp["prediction_receipt"], f"Wrong prediction receipt: {root}")
            with np.load(prediction, allow_pickle=False) as archive:
                final = (archive["stage"] == len(domains)) & (archive["model_stage"] == len(domains))
                if method == "rate_swap":
                    base = (final & (archive["phase"] == "rate_swap") & (archive["domain_stage"] == 1)
                            & (archive["domain_id"] == domains[0]))
                    for receiver, donor in (("ewc", "sgfc"), ("sgfc", "ewc")):
                        mask = base & (archive["receiver_method"] == receiver) & (archive["theta_donor_method"] == donor)
                        swaps.append(select(archive, mask, expected[0]))
                else:
                    blocks = []
                    for stage, domain in enumerate(domains[:-1], 1):
                        mask = (final & (archive["phase"] == "post") & (archive["domain_stage"] == stage)
                                & (archive["domain_id"] == domain))
                        blocks.append(select(archive, mask, expected[stage - 1]))
                    endpoints.append(np.concatenate(blocks))
        arrays[f"{stream}_{seed}_rate_swaps"] = np.stack(swaps)
        arrays[f"{stream}_{seed}_endpoints"] = np.stack(endpoints)
    return arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    lock_path = args.project_dir / "transplant/transplant_protocol.json"
    c.need(c.digest(lock_path) == "1259ed80e25e0dbe375e4f4e66321d412c88478e3ffddd9b8ee9c32b5c738b92", "Unlockable protocol")
    lock = c.read_json(lock_path)
    with BytesIO() as buffer:
        np.savez_compressed(buffer, **references(args.project_dir, lock))
        content = buffer.getvalue()
    c.need(c.byte_receipt(content) == lock["reference_artifact"],
           "Reference archive bytes differ from the lock. Match NumPy and zlib versions or use the original private file.")
    c.need(not args.out.exists() or c.receipt(args.out) == lock["reference_artifact"], "Refusing to replace a different file")
    if not args.out.exists():
        c.atomic_write(args.out, lambda fh: fh.write(content))
    print(f"Verified private reference artifact: {args.out}")


if __name__ == "__main__":
    main()
