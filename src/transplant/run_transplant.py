"""Run the locked component transplants with eval-mode FP32 forward calls."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import sys
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

import transplant_common as c


def tensor_partition(model):
    c.need(
        model.timing == "decoupled" and model.update_mode == "adapter",
        "Expected a Decoupled adapter checkpoint",
    )
    head = tuple(model.readout_parameters())
    by_projection = {name: (f"bank.left.{name}", f"bank.right.{name}") for name in (*c.PROJECTIONS, "theta")}
    groups = {
        "H": head,
        "P": tuple(key for name in c.PROJECTIONS for key in by_projection[name]),
        "T": by_projection["theta"],
    }
    keys = (*groups["H"], *groups["P"], *groups["T"])
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    c.need(
        len(head) == 6 and len(keys) == len(set(keys)) and set(keys) == trainable,
        "H, P and T must partition all adapter-mode trainable tensors",
    )
    return groups, by_projection["w_o"]


def require_same(torch, left, right, name):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        same = left.shape == right.shape and left.dtype == right.dtype and torch.equal(left, right)
    else:
        same = type(left) is type(right) and left == right
    c.need(same, f"Checkpoints disagree on the shared {name}")


def verify_pair(torch, model, ewc, sgfc):
    groups, wo = tensor_partition(model)
    lhs, rhs = ewc["model"], sgfc["model"]
    base = model.state_dict()
    c.need(lhs.keys() == rhs.keys() == base.keys(), "Checkpoint state inventories disagree")
    trainable = set(groups["H"] + groups["P"] + groups["T"])
    for key, value in lhs.items():
        if key in trainable:
            c.need(
                all(
                    isinstance(x, torch.Tensor)
                    and x.shape == base[key].shape
                    and x.dtype == torch.float32
                    and bool(torch.isfinite(x).all())
                    for x in (value, rhs[key])
                ),
                f"Incompatible trainable tensor: {key}",
            )
        else:
            require_same(torch, value, rhs[key], key)
    require_same(torch, ewc["source_sha256"], sgfc["source_sha256"], "source checkpoint hash")
    c.need(ewc["scaler"].keys() == sgfc["scaler"].keys(), "Checkpoint scaler inventories disagree")
    for key, value in ewc["scaler"].items():
        require_same(torch, value, sgfc["scaler"][key], f"source scaler {key}")
    return groups, wo


def install_configuration(torch, model, states, groups, wo, config):
    c.need(config in c.CONFIGS, f"Unknown transplant configuration: {config}")
    if config in c.FACTORIAL:
        owners = tuple(map(int, config))
        wo_owner = owners[1]
    else:
        receiver = int(config == "sgfc_plus_ewc_wo")
        owners, wo_owner = (receiver,) * 3, 1 - receiver
    parameters = dict(model.named_parameters())
    with torch.inference_mode():
        for group, owner in zip(("H", "P", "T"), owners, strict=True):
            for key in groups[group]:
                donor = wo_owner if key in wo else owner
                parameters[key].copy_(states[donor][key])


def discover_checkpoints(roots, protocol):
    candidates = {}
    for root in roots:
        c.need(root.is_dir(), f"Checkpoint input is unavailable: {root}")
        for path in root.rglob("final.pt"):
            candidates.setdefault(path.parts[-6:], []).append(path)
    selected, errors = {}, []
    for stream, seed in c.PAIRS:
        pair = protocol["phase1_pairs"][c.pair_name(stream, seed)]
        for method in c.LEVELS:
            suffix = c.original_run(stream, seed, method) / "final.pt"
            found = sorted(candidates.get(suffix.parts, ()))
            valid = [
                path for path in found if path.is_file() and c.receipt(path) == pair[method]["checkpoint"]
            ]
            if valid:
                selected[stream, seed, method] = valid[0]
            else:
                problem = "byte size or SHA-256 mismatch" if found else "missing"
                errors.append(f"{problem}: {suffix.as_posix()}")
    c.need(not errors, "Required original final checkpoints failed preflight:\n" + "\n".join(errors))
    return selected


@dataclass
class Pair:
    context: object
    scaler: object
    model: object
    states: tuple[dict, dict]
    groups: dict
    wo: tuple[str, ...]


def load_models(t, torch, data_dir, checkpoints, protocol, out_dir):
    cohorts = {}
    for dataset, archive in protocol["phase1_datasets"].items():
        path = data_dir / f"{dataset}.npz"
        c.need(c.digest(path) == archive["artifact_sha256"], f"Wrong processed artifact: {path}")
        cohort = t.Cohort(path)
        c.need(
            cohort.dataset == dataset and cohort.manifest_sha256 == archive["manifest_sha256"],
            f"Wrong cohort or split: {path}",
        )
        c.need(np.all(cohort.outcome[cohort.split == "test"] == -1), f"Unsealed outcomes: {path}")
        cohorts[dataset] = cohort
    output = {}
    for stream, seed in c.PAIRS:
        dataset, order = c.STREAMS[stream]
        ctx = t.RunContext(
            cohorts[dataset],
            protocol["phase1_datasets"][dataset]["artifact_sha256"],
            protocol["phase1_code_sha256"],
            stream,
            order,
            "decoupled",
            seed,
            torch.device("cuda:0"),
            False,
            out_dir,
            4,
        )
        pinned = protocol["phase1_pairs"][c.pair_name(stream, seed)]
        endpoints = []
        for method in c.LEVELS:
            path = checkpoints[stream, seed, method]
            c.need(
                c.receipt(path) == pinned[method]["checkpoint"],
                f"Checkpoint changed during preflight: {path}",
            )
            endpoint = t.read_checkpoint(path)
            expected = t.run_identity(ctx, method, protocol["lambda_cl"], protocol["lambda_lock_sha256"])
            c.need(
                expected == pinned[method]["identity"]
                and endpoint["identity"] == expected
                and endpoint["source_sha256"] == pinned["source_sha256"]
                and endpoint["model_stage"] == endpoint["completed_stage"] == len(order),
                f"Unexpected final checkpoint identity: {path}",
            )
            endpoints.append(endpoint)
        ewc, sgfc = endpoints
        scaler = t.restore_scaler(ewc["scaler"])
        model = t.restore_model(ctx, ewc["model"], scaler).eval()
        groups, wo = verify_pair(torch, model, ewc, sgfc)
        model.requires_grad_(False)
        output[stream, seed] = Pair(ctx, scaler, model, (ewc["model"], sgfc["model"]), groups, wo)
    return output


def predict_split(t, torch, pair, split):
    ctx = pair.context
    cohort = ctx.cohort
    batches, ids, offsets = [], [], [0]
    for domain in ctx.order[:-1]:
        # Keep the Phase-1 cohort row order through the locked predictor's stable length sort.
        idx, names = c.indices_and_ids(
            cohort.record_id, cohort.domain_id, cohort.split, domain, split, sort=False
        )
        order = np.argsort(names, kind="stable")
        batches.append((idx, order))
        ids.append(names[order])
        offsets.append(offsets[-1] + len(idx))
    logits = np.empty((len(c.CONFIGS), offsets[-1]), dtype=np.float32)
    for row, config in enumerate(c.CONFIGS):
        install_configuration(torch, pair.model, pair.states, pair.groups, pair.wo, config)
        columns = []
        for idx, order in batches:
            f, _ = t.predict(ctx, pair.model, idx, pair.scaler)
            columns.append(f[order])
        logits[row] = np.concatenate(columns)
    return {
        f"{split}_logits": logits,
        f"{split}_ids": np.concatenate(ids),
        f"{split}_offsets": np.asarray(offsets, dtype=np.int32),
    }


def write_bundle(path, lock, protocol, predictions, checks, timing, device):
    members = {}
    records = {}
    for stream, seed in c.PAIRS:
        key = c.pair_name(stream, seed)
        with BytesIO() as buffer:
            np.savez_compressed(buffer, **predictions[stream, seed])
            members[c.prediction_name(stream, seed)] = buffer.getvalue()
        sources = protocol["phase1_pairs"][key]
        records[key] = {
            "checkpoint_receipts": {method: sources[method]["checkpoint"] for method in c.LEVELS},
            "source_sha256": sources["source_sha256"],
            "logit_reference_checks": checks[key],
        }
    locked_bytes = (c.HERE / "transplant_protocol.json").read_bytes()
    c.need(c.byte_receipt(locked_bytes)["sha256"] == lock, "Protocol changed during inference")
    members["transplant_protocol.json"] = locked_bytes
    manifest = {
        "schema": 1,
        "status": "complete",
        "protocol_sha256": lock,
        "configurations": list(c.CONFIGS),
        "phase_order": list(c.SPLITS),
        "n_pairs": len(c.PAIRS),
        "n_checkpoints": 2 * len(c.PAIRS),
        "n_configurations_total": len(c.CONFIGS) * len(c.PAIRS),
        "sealed_test_labels_read": False,
        "device": device,
        "wall_seconds": timing,
        "pairs": records,
        "artifacts": {name: c.byte_receipt(value) for name, value in members.items()},
    }
    members["manifest.json"] = c.json_bytes(manifest)

    def write(handle):
        with ZipFile(handle, "w") as archive:
            for name, value in sorted(members.items()):
                compress = ZIP_STORED if name.endswith(".npz") else ZIP_DEFLATED
                archive.writestr(name, value, compress_type=compress)

    c.atomic_write(path, write)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--code_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_root", type=Path, action="append", required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--expect_protocol_sha256", required=True)
    args = parser.parse_args(argv)
    data_dir, code_dir, out_dir = (p.resolve() for p in (args.data_dir, args.code_dir, args.out_dir))
    roots = [p.resolve() for p in args.checkpoint_root]
    c.need(
        out_dir.name == "transplant_results"
        and not any(out_dir.is_relative_to(p) for p in (data_dir, code_dir, c.HERE, *roots)),
        "Use a separate writable transplant_results directory",
    )
    output = out_dir / "transplant_scored_inputs.zip"
    c.need(not output.exists(), f"An export already exists: {output}")
    protocol, lock = c.load_protocol(expected_sha=args.expect_protocol_sha256)
    c.need(c.locked_code_fingerprint(code_dir) == protocol["phase1_code_sha256"], "Wrong Phase-1 trainer")
    started = time.perf_counter()
    checkpoints = discover_checkpoints(roots, protocol)
    print(f"Verified byte size and SHA-256 for all {len(checkpoints)} originals", flush=True)

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code_dir))
    import torch
    import train_eval as t

    c.need(t.code_fingerprint() == protocol["phase1_code_sha256"], "Imported the wrong Phase-1 code")
    c.need(torch.cuda.device_count() == 1, "Select a single Kaggle GPU")
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    t.configure_strict_fp32()
    name = torch.cuda.get_device_name(0)
    c.need("T4" in name, f"Expected a T4 for Phase-1 logit reproduction; found {name}")
    pairs = load_models(t, torch, data_dir, checkpoints, protocol, out_dir)
    predictions = {(s, z): {"domains": np.asarray(c.STREAMS[s][1][:-1])} for s, z in c.PAIRS}
    timing, checks = {}, {}
    for split in c.SPLITS:
        start = time.perf_counter()
        for s, z in c.PAIRS:
            predictions[s, z].update(predict_split(t, torch, pairs[s, z], split))
            print(f"{split}: {s} seed {z}, {len(c.CONFIGS)} configurations", flush=True)
        timing[split] = time.perf_counter() - start
    with np.load(c.HERE / "logit_references.npz", allow_pickle=False) as refs:
        for s, z in c.PAIRS:
            record = predictions[s, z]
            checks[c.pair_name(s, z)] = c.test_reference_checks(
                s, z, record["test_logits"], record["test_offsets"], refs
            )
    timing["through_reference_check"] = time.perf_counter() - started
    write_bundle(output, lock, protocol, predictions, checks, timing, name)
    print(
        f"Verified all final endpoints and reciprocal source-domain rate swaps. Export: {output}", flush=True
    )


if __name__ == "__main__":
    main()
