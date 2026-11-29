"""Locked two-worker Kaggle runner. No label-vault argument or scorer import."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import math
import multiprocessing as mp
import os
import sys
import time
import zipfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import phase2_common as c

T = 2.0


def backend(code, gpu=None):
    global torch, F, t, models
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(Path(code).resolve()))
    import torch
    import torch.nn.functional as F
    import train_eval as t
    import models

    for module in (t, models, t.build_datasets):
        c.need(Path(module.__file__).resolve().parent == Path(code).resolve(), "Mixed locked code roots")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    models.configure_strict_fp32()


def init_worker(args, gpu):
    global A, TARGET, LOCK
    A = args
    _, TARGET, LOCK = c.locks()
    backend(args.locked_code_dir, gpu)
    c.need(t.code_fingerprint() == TARGET["code_sha256"], "Use the exact patched Kaggle Phase-1 code")
    c.need(torch.cuda.device_count() == 1, "Each worker requires exactly one isolated CUDA device")
    torch.cuda.set_device(0)


@lru_cache(maxsize=2)
def data(name):
    path = A.data_dir / f"{name}.npz"
    cohort = t.Cohort(path)
    ref = TARGET["datasets"][name]
    c.need(
        c.digest(path) == ref["artifact_sha256"]
        and cohort.manifest_sha256 == ref["manifest_sha256"]
        and cohort.dataset == name
        and np.all(cohort.outcome[cohort.split == "test"] == -1),
        f"Dataset identity or sealed split differs: {path}",
    )
    return cohort


def context(stream, seed):
    ds = stream[:3]
    return t.RunContext(
        data(ds),
        TARGET["datasets"][ds]["artifact_sha256"],
        TARGET["code_sha256"],
        stream,
        c.ORDERS[stream],
        "decoupled",
        seed,
        torch.device("cuda:0"),
        False,
        A.out_dir / "work" / "regenerated",
        4,
    )


def checked_source(ctx, expected, paths):
    """Check bytes before deserialization. Never regenerate over a supplied mismatch."""
    if paths:
        good = [p for p in paths if c.digest(p) == expected]
        c.need(good, f"All mounted sources for {ctx.stream}/{ctx.seed} disagree with {expected}")
        payload = t.read_checkpoint(good[0])
        origin = "mounted"
    else:
        regenerated = ctx.source_path()
        if regenerated.is_file():
            c.need(
                c.digest(regenerated) == expected,
                f"Previously regenerated source failed its hash: {regenerated}",
            )
        payload, result, _ = t.source_checkpoint(ctx)
        c.need(
            result == expected and regenerated.is_file() and c.digest(regenerated) == expected,
            f"Regenerated source differs byte-for-byte for {ctx.stream}/{ctx.seed}; "
            "attach the original notebook output (source files include elapsed times)",
        )
        origin = "regenerated"
    t.validate_identity(payload, ctx.source_identity(), Path(f"{ctx.stream}/seed_{ctx.seed}.pt"))
    return payload, origin


@lru_cache(maxsize=12)
def source(stream, seed):
    ctx = context(stream, seed)
    expected = TARGET["runs"][f"{stream}/{seed}"]["source_sha256"]
    paths = A.sources[f"{stream}/{seed}"]
    return checked_source(ctx, expected, paths)


@lru_cache(maxsize=6)
def source_medians(cohort, domain):
    # The locked fitter drops nonfinite raw observations per channel and uses zero for an unseen channel.
    return cohort.fit_scaler(cohort.indices(domain, "train")).dynamic_median


def verified_medians(ctx, scaler):
    raw = source_medians(ctx.cohort, ctx.order[0])
    c.need(
        np.array_equal(raw, scaler.dynamic_median) and np.all(scaler.dynamic_iqr > 0),
        "Source-TRAIN medians or frozen scaling invalid",
    )
    return torch.as_tensor(
        (raw - scaler.dynamic_median) / scaler.dynamic_iqr, dtype=torch.float32, device=ctx.device
    )


def reference(batch, median, donor=None):
    if donor is None:
        observed = batch.observed & batch.valid.unsqueeze(-1)
        return replace(batch, values=torch.where(observed, median, batch.values))
    schedule = donor
    valid = schedule.valid & (schedule.times_h >= 0) & (schedule.times_h <= batch.landmark_h[:, None])
    observed = schedule.observed & valid.unsqueeze(-1)
    return replace(
        batch,
        values=torch.where(observed, median, schedule.values),
        observed=observed,
        times_h=schedule.times_h.masked_fill(~valid, 0.0),
        valid=valid,
    )


def views(ctx, ids, scaler, median, donors=None):
    batch = ctx.batch(ids.tolist(), scaler)
    other = None
    if donors is not None:
        d = donors[ids]
        c.need(np.all(d >= 0) and np.all(d != ids), "Out-of-bucket or self donor")
        other = ctx.batch(d.tolist(), scaler)
    return batch, reference(batch, median, other)


def chunks(ctx, ids, donors=None):
    """Respect the token limit for both views, including longer donor schedules."""
    if donors is None:
        yield from t.microbatches(ctx.cohort, ids)
        return
    sizes = np.maximum(ctx.cohort.lengths(ids), ctx.cohort.lengths(donors[ids])) + 1
    start, longest = 0, 0
    for i, length in enumerate(sizes):
        c.need(length <= t.TOKEN_LIMIT, "Single record exceeds the locked token cap")
        if i > start and max(longest, length) * (i - start + 1) > t.TOKEN_LIMIT:
            yield ids[start:i]
            start, longest = i, 0
        longest = max(longest, int(length))
    if start < len(ids):
        yield ids[start:]


def components(model, x, x0):
    if model.training:
        devices = [x.values.device.index] if x.values.is_cuda else []
        # Restore pre-factual RNG before the reference. The pair consumes exactly one draw.
        with torch.random.fork_rng(devices=devices):
            factual = model(x)
    else:
        factual = model(x)
    base = model(x0)
    return factual, base, factual - base


def probe_ids(ctx, indices, stage):
    return c.probe_indices(ctx.cohort.record_id, indices, ctx.stream, ctx.seed, stage)


def id_hash(ctx, ids):
    return c.ids_digest(ctx.cohort.record_id, ids)


def trainables(model):
    return [p for p in model.parameters() if p.requires_grad]


def norm2(grads):
    return sum(g.detach().double().square().sum() for g in grads if g is not None)


def curvature(ctx, model, scaler, median, donors, ids):
    model.eval()
    ps = trainables(model)
    totals = [0.0, 0.0]
    for idx in ids:
        x, ref = views(ctx, np.asarray([idx]), scaler, median, donors)
        f, _, v = components(model, x, ref)
        for j, logit in enumerate((f, v)):
            grads = torch.autograd.grad(logit.sum(), ps, retain_graph=(j == 0), allow_unused=True)
            prob = (logit.detach().double() / T).sigmoid()
            totals[j] += float((prob * (1 - prob) * norm2(grads)).item())
    a, b = [x / len(ids) for x in totals]
    c.need(min(a, b) > 1e-12 and all(map(math.isfinite, (a, b, a / b))), "Degenerate curvature probe")
    return dict(C_f=a, C_q=b, coefficient=a / b, n=len(ids), ids_sha256=id_hash(ctx, ids))


def distill(v, target):
    # Exact Bernoulli KL(teacher || student); target is the cached teacher contrast/logit.
    teacher = target / T
    soft = teacher.sigmoid()
    return (
        T
        * T
        * (
            F.binary_cross_entropy_with_logits(v / T, soft, reduction="none")
            - F.binary_cross_entropy_with_logits(teacher, soft, reduction="none")
        )
    )


def read_components(ctx, model, scaler, median, indices, donors=None):
    model.eval()
    outputs = np.zeros((len(indices), 2), dtype=np.float32)
    order = np.argsort(ctx.cohort.lengths(indices), kind="stable")
    with torch.inference_mode():
        for offset in range(0, len(indices), t.BATCH_SIZE):
            pos = order[offset : offset + t.BATCH_SIZE]
            at = 0
            for group in chunks(ctx, indices[pos], donors):
                x, ref = views(ctx, group, scaler, median, donors)
                _, b, v = components(model, x, ref)
                outputs[pos[at : at + len(group)]] = torch.stack((b, v), dim=1).cpu().numpy()
                at += len(group)
    c.need(np.isfinite(outputs).all(), "Nonfinite reference or value contrast")
    return outputs


def map_donors(ctx, ids, stage, split, arm):
    if arm == "paired":
        return None
    return c.derange(
        ids,
        ctx.cohort.lengths(ids),
        ctx.cohort.record_id,
        c.schedule_seed(ctx.seed, ctx.stream, stage, split),
    )


def id_teacher(ctx, model, scaler, median, ids, donors):
    out = np.full(len(ctx.cohort.record_id), np.nan, np.float32)
    out[ids] = read_components(ctx, model, scaler, median, ids, donors)[:, 1]
    return out


def grad_probe(ctx, model, scaler, indices, reg=None, value_args=None):
    """Norm of gradients of MEAN losses on fixed TRAIN patients, dropout off. Unused coordinates are zero."""
    ps = trainables(model)
    bce_grad = [torch.zeros_like(p) for p in ps]
    reg_grad = [torch.zeros_like(p) for p in ps]
    model.eval()
    donors = value_args[1] if value_args is not None else None
    for ids in chunks(ctx, indices, donors):
        y = torch.as_tensor(ctx.labels(ids, "train"), dtype=torch.float32, device=ctx.device)
        if value_args is None:
            logits = model(ctx.batch(ids.tolist(), scaler))
        else:
            median, donors, teacher, coefficient = value_args
            logits, _, v = components(model, *views(ctx, ids, scaler, median, donors))
            loss = (
                coefficient
                * distill(v, torch.as_tensor(teacher[ids], device=ctx.device)).sum()
                / len(indices)
            )
            gradients = torch.autograd.grad(loss, ps, allow_unused=True, retain_graph=True)
            for acc, g in zip(reg_grad, gradients):
                if g is not None:
                    acc.add_(g.detach())
        ce = F.binary_cross_entropy_with_logits(logits, y, reduction="sum") / len(indices)
        for acc, g in zip(bce_grad, torch.autograd.grad(ce, ps, allow_unused=True)):
            if g is not None:
                acc.add_(g.detach())
    if reg is not None:
        reg_grad = torch.autograd.grad(reg(), ps, allow_unused=True)
    a = math.sqrt(float(norm2(reg_grad)))
    b = math.sqrt(float(norm2(bce_grad)))
    c.need(math.isfinite(a) and math.isfinite(b) and b > 1e-12, "Degenerate TRAIN gradient probe")
    return dict(regularizer_norm=a, bce_norm=b, ratio=a / b, n=len(indices), ids_sha256=id_hash(ctx, indices))


def value_fit(ctx, model, scaler, median, stage, arm, dry=False):
    domain = ctx.order[stage - 1]
    train, val = (ctx.indices(domain, split) for split in ("train", "val"))
    td, vd = (map_donors(ctx, ids, stage, split, arm) for ids, split in ((train, "train"), (val, "val")))
    teacher = id_teacher(ctx, model, scaler, median, train, td)
    val_teacher = id_teacher(ctx, model, scaler, median, val, vd)
    probe = probe_ids(ctx, train, stage)
    curv = curvature(ctx, model, scaler, median, td, probe)
    coef = curv["coefficient"]
    t.seed_fit(t.derived_seed(ctx.seed, ctx.stream, "fit", stage))
    params = trainables(model)
    opt = torch.optim.AdamW(params, lr=t.BASE_LR, weight_decay=t.WEIGHT_DECAY)
    history, best, stale = [], None, 0
    for epoch in range(1 if dry else t.UPDATE_EPOCHS):
        model.train()
        groups = t.optimizer_groups(ctx, train, ctx.generator("epochs", stage, epoch), epoch)
        totals = torch.zeros(2, device=ctx.device)
        started = time.perf_counter()
        for group in groups:
            opt.zero_grad(set_to_none=True)
            for ids in chunks(ctx, group, td):
                x, ref = views(ctx, ids, scaler, median, td)
                f, _, v = components(model, x, ref)
                y = torch.as_tensor(ctx.labels(ids, "train"), dtype=torch.float32, device=ctx.device)
                ce = F.binary_cross_entropy_with_logits(f, y, reduction="sum")
                penalty = coef * distill(v, torch.as_tensor(teacher[ids], device=ctx.device)).sum()
                ((ce + penalty) / len(group)).backward()
                totals += torch.stack((ce.detach(), penalty.detach()))
            torch.nn.utils.clip_grad_norm_(params, t.CUTOFF_GRAD_NORM, error_if_nonfinite=True)
            opt.step()
        m = t.evaluate_val(ctx, model, val, scaler)
        observed = torch.from_numpy(read_components(ctx, model, scaler, median, val, vd)[:, 1].copy())
        cost = coef * distill(observed, torch.from_numpy(val_teacher[val])).mean().item()
        ce_sum, reg_sum = totals.tolist()
        row = dict(
            epoch=epoch + 1,
            val=m,
            train_bce=ce_sum / len(train),
            mean_train_penalty=reg_sum / len(train),
            train_penalty_to_bce=reg_sum / ce_sum,
            val_penalty=cost,
            val_penalty_to_bce=cost / m["bce"],
            wall_seconds=time.perf_counter() - started,
        )
        c.need(
            all(math.isfinite(row[k]) for k in ("val_penalty_to_bce", "train_penalty_to_bce")),
            "Nonfinite fit",
        )
        history.append(row)
        if best is None or m["auprc"] > history[best - 1]["val"]["auprc"]:
            best, state, stale = epoch + 1, t.cpu_state(model), 0
        else:
            stale += 1
        if stale == t.PATIENCE:
            break
    model.load_state_dict(state)
    model.eval()
    result = dict(
        history=history,
        best_epoch=best,
        curvature=curv,
        epochs_ran=len(history),
        best_val=history[best - 1]["val"],
        best_epoch_penalty_to_bce=history[best - 1]["val_penalty_to_bce"],
    )
    if not dry:
        result["gradient_probe"] = grad_probe(
            ctx, model, scaler, probe, value_args=(median, td, teacher, coef)
        )
    if td is not None:
        result["train_donors_sha256"] = id_hash(ctx, td[train])
        result["val_donors_sha256"] = id_hash(ctx, vd[val])
    return result


def base_id(ctx, arm):
    return c.identity(ctx.stream, ctx.seed, arm, TARGET, LOCK)


def stage_dir(root, stream, seed, arm, stage):
    return root / "work" / stream / arm / f"seed_{seed}" / f"stage_{stage}"


def candidate_dir(ctx, stage, coef):
    return stage_dir(A.out_dir, ctx.stream, ctx.seed, "candidates", stage) / float(coef).hex().replace(
        "+", ""
    )


def stored(path, identity, parent):
    marker = path / "fit.json"
    if not marker.is_file():
        return None
    record = c.read(marker)
    c.need(record["identity"] == identity and record["parent_sha256"] == parent, f"Resume lineage: {marker}")
    if record["finite"]:
        c.need(c.receipt(path / "state.pt") == record["state_receipt"], f"Resume checkpoint: {path}")
    return record


def commit(path, identity, parent, payload, info):
    if payload is not None:
        t.atomic_torch(path / "state.pt", payload)
        info["state_receipt"] = c.receipt(path / "state.pt")
    record = dict(identity=identity, parent_sha256=parent, **info)
    c.save(path / "fit.json", record)
    return record


def candidate_summary(record):
    if not record["finite"]:
        return dict(finite=False, reason=record["reason"])
    fit = record["fit"]
    return dict(
        finite=True,
        history=[x["val_penalty_to_bce"] for x in fit["history"]],
        best_epoch=fit["best_epoch"],
        gradient_probe=fit["gradient_probe"],
        parent_sha256=record["parent_sha256"],
        state_sha256=record["state_receipt"]["sha256"],
    )


def load_stage(ctx, arm, stage):
    src, origin = source(ctx.stream, ctx.seed)
    scaler = t.restore_scaler(src["scaler"])
    if stage == 1:
        model = t.restore_model(ctx, src["model"], scaler)
        model.set_update_mode("adapter")
        return model, scaler, TARGET["runs"][f"{ctx.stream}/{ctx.seed}"]["source_sha256"], origin
    path = stage_dir(A.out_dir, ctx.stream, ctx.seed, arm, stage)
    if arm == "sgfc_matched":
        decision = c.read(c.decision_path(A.out_dir, ctx.stream, stage))
        path = candidate_dir(ctx, stage, decision["selected_lambda"])
    rec = c.read(path / "fit.json")
    expected = dict(**base_id(ctx, arm), stage=stage)
    if arm == "sgfc_matched":
        expected["lambda_cl"] = decision["selected_lambda"]
    c.need(
        rec["identity"] == expected
        and rec["finite"]
        and rec["state_receipt"] == c.receipt(path / "state.pt"),
        f"Bad stage receipt: {path}",
    )
    state = t.read_checkpoint(path / "state.pt")
    model = t.restore_model(ctx, state["model"], scaler)
    c.need(model.update_mode == "adapter", "Wrong update mode")
    return model, scaler, rec["state_receipt"]["sha256"], origin


def anchor(ctx, stage):
    # stage is the acquisition stage. Compute once per seed and selected incoming checkpoint.
    p = stage_dir(A.out_dir, ctx.stream, ctx.seed, "anchors", stage)
    model, scaler, parent, _ = load_stage(ctx, "sgfc_matched", stage)
    ident = dict(**base_id(ctx, "sgfc_matched"), anchor_stage=stage)
    with t.exclusive_lock(p / "lock"):
        if not stored(p, ident, parent):
            prior = None if stage == 1 else anchor(ctx, stage - 1)
            estimate = t.estimate_fisher(
                ctx, model, scaler, ctx.indices(ctx.order[stage - 1], "train"), stage
            )
            state = models.update_consolidation(estimate, "sgfc", prior)
            commit(p, ident, parent, t.consolidation_payload(state), dict(finite=True))
        return t.restore_consolidation(t.read_checkpoint(p / "state.pt"), ctx.device)


def fit_candidate(ctx, stage, coef):
    model, scaler, parent, _ = load_stage(ctx, "sgfc_matched", stage - 1)
    path = candidate_dir(ctx, stage, coef)
    ident = dict(**base_id(ctx, "sgfc_matched"), stage=stage, lambda_cl=coef)
    prior = stored(path, ident, parent)
    if prior:
        return candidate_summary(prior)
    state = anchor(ctx, stage - 1)
    domain = ctx.order[stage - 1]
    train, val = ctx.indices(domain, "train"), ctx.indices(domain, "val")
    try:
        with t.measure(ctx.device) as cost:
            fit = t.fit(
                ctx,
                model,
                scaler,
                train,
                val,
                stage=stage,
                epochs=t.UPDATE_EPOCHS,
                learning_rate=t.BASE_LR,
                consolidation=state,
                lambda_cl=coef,
            )
            fit["gradient_probe"] = grad_probe(
                ctx, model, scaler, probe_ids(ctx, train, stage), reg=lambda: state.penalty(model, coef)
            )
    except (FloatingPointError, RuntimeError) as exc:
        if not isinstance(exc, FloatingPointError) and "non-finite" not in str(exc).lower():
            raise
        return candidate_summary(commit(path, ident, parent, None, dict(finite=False, reason=str(exc))))
    record = commit(
        path,
        ident,
        parent,
        {"model": t.cpu_state(model)},
        dict(finite=True, fit=fit, seconds=cost.wall_seconds, peak_bytes=cost.peak_vram_bytes),
    )
    return candidate_summary(record)


def fit_value(ctx, arm, stage, dry=False):
    model, scaler, parent, _ = load_stage(ctx, arm, stage - 1)
    path = stage_dir(A.out_dir, ctx.stream, ctx.seed, arm, stage)
    ident = dict(**base_id(ctx, arm), stage=stage)
    if not dry and stored(path, ident, parent):
        return
    median = verified_medians(ctx, scaler)
    with t.measure(ctx.device) as cost:
        fit = value_fit(ctx, model, scaler, median, stage, arm, dry)
    if dry:
        return dict(
            stream=ctx.stream,
            seed=ctx.seed,
            method=arm,
            per_epoch_seconds=fit["history"][0]["wall_seconds"],
            initialization_and_epoch_seconds=cost.wall_seconds,
            peak_bytes=cost.peak_vram_bytes,
            curvature=fit["curvature"],
        )
    # Always measure both arms at each patient's own schedule; compare to the acquisition checkpoint.
    drift = []
    for j, domain in enumerate(ctx.order[: stage - 1], 1):
        ids = ctx.indices(domain, "val")
        acquired, _, _, _ = load_stage(ctx, arm, j)
        old = read_components(ctx, acquired, scaler, median, ids)
        new = read_components(ctx, model, scaler, median, ids)
        rms = np.sqrt(np.mean((new.astype(np.float64) - old) ** 2, axis=0))
        drift.append(
            dict(domain=domain, acquisition_stage=j, n=len(ids), b_rms=float(rms[0]), v_rms=float(rms[1]))
        )
    commit(
        path,
        ident,
        parent,
        {"model": t.cpu_state(model)},
        dict(finite=True, fit=fit, drift=drift, seconds=cost.wall_seconds, peak_bytes=cost.peak_vram_bytes),
    )


def export(ctx, arm):
    folder = c.run_dir(A.out_dir, ctx.stream, ctx.seed, arm)
    ident = base_id(ctx, arm)
    marker = folder / "metrics.json"
    if marker.is_file():
        old = c.read(marker)
        c.need(
            old["identity"] == ident
            and old["status"] == "complete"
            and old["artifacts"]["predictions.npz"] == c.receipt(folder / "predictions.npz"),
            f"Export changed: {folder}",
        )
        return
    blocks, stages = [], []
    for k, domain in enumerate(ctx.order, 1):
        model, scaler, state_hash, origin = load_stage(ctx, arm, k)
        for seen in ctx.order[:k]:
            blocks.append(
                t.sealed_prediction(ctx, model, scaler, domain=seen, stage=k, model_stage=k, phase="post")
            )
        if k < len(ctx.order):
            blocks.append(
                t.sealed_prediction(
                    ctx, model, scaler, domain=ctx.order[k], stage=k + 1, model_stage=k, phase="pre"
                )
            )
        stage = dict(stage=k, domain=domain, checkpoint_sha256=state_hash)
        if k > 1:
            if arm == "sgfc_matched":
                dec = c.decision_path(A.out_dir, ctx.stream, k)
                coef = c.read(dec)["selected_lambda"]
                path = candidate_dir(ctx, k, coef)
                stage.update(lambda_cl=coef, decision_sha256=c.digest(dec))
            else:
                path = stage_dir(A.out_dir, ctx.stream, ctx.seed, arm, k)
            rec = c.read(path / "fit.json")
            stage.update(
                parent_sha256=rec["parent_sha256"],
                fit=rec["fit"],
                val_drift=rec.get("drift", []),
                update_seconds=rec["seconds"],
                peak_bytes=rec["peak_bytes"],
            )
        stages.append(stage)
    t.write_predictions(folder / "predictions.npz", ctx, ident, blocks)
    c.save(
        marker,
        dict(
            schema=1,
            status="complete",
            identity=ident,
            source_origin=origin,
            stages=stages,
            artifacts={"predictions.npz": c.receipt(folder / "predictions.npz")},
        ),
    )


def worker_job(job):
    kind, stream, seed, *rest = job
    ctx = context(stream, seed)
    if kind == "candidate":
        return fit_candidate(ctx, *rest)
    if kind == "value":
        for stage in range(2, len(ctx.order) + 1):
            fit_value(ctx, rest[0], stage)
    elif kind == "dry":
        return fit_value(ctx, rest[0], 2, True)
    elif kind == "export":
        export(ctx, rest[0])
    elif kind == "source":
        source(stream, seed)
    else:
        raise ValueError(kind)


class Workers:
    def __init__(self, args):
        self.pools = [
            futures.ProcessPoolExecutor(
                max_workers=1,
                mp_context=mp.get_context("spawn"),
                initializer=init_worker,
                initargs=(args, gpu),
            )
            for gpu in (0, 1)
        ]
        self.cursor = 0

    def submit(self, jobs):
        result = []
        for job in jobs:
            pool = self.pools[self.cursor % 2]
            self.cursor += 1
            result.append((job, pool.submit(worker_job, job)))
        return result

    def wait(self, todo):
        start = time.perf_counter()
        result = [f.result() for _, f in todo]
        if todo:
            print(f"{todo[0][0][0]}: {len(todo)} jobs, {time.perf_counter() - start:.1f}s", flush=True)
        return result

    def close(self):
        for pool in self.pools:
            pool.shutdown(wait=True, cancel_futures=True)


def scale_stage(args, pools, targets, lock_id, stream, stage):
    def run(coefs):
        jobs = [("candidate", stream, s, stage, lam) for lam in coefs for s in c.SEEDS]
        outs = pools.wait(pools.submit(jobs))
        return [
            c.evaluate_candidate(
                lam, {str(s): v for (_, _, s, _, l), v in zip(jobs, outs) if l == lam}, targets, stream, stage
            )
            for lam in coefs
        ]

    rows = run(c.GRID)
    middle = c.midpoint(rows)
    if middle is not None:
        rows += run([middle])
    selected, matched = c.choose(rows)
    decision = dict(
        protocol_sha256=lock_id,
        stream=stream,
        stage=stage,
        candidates=rows,
        selected_lambda=selected,
        matched=matched,
    )
    path = c.decision_path(args.out_dir, stream, stage)
    if path.exists():
        c.need(c.json_bytes(decision) == path.read_bytes(), f"Resume decision changed: {path}")
    else:
        c.save(path, decision)
    print(f"{stream} stage {stage} selected {selected:g}, matched={matched}", flush=True)


def bundle(root, lock_id):
    files = [
        p
        for s in c.ORDERS
        for stage in range(2, len(c.ORDERS[s]) + 1)
        for p in [c.decision_path(root, s, stage)]
    ]
    for s in c.ORDERS:
        for seed in c.SEEDS:
            for arm in c.ARMS:
                d = c.run_dir(root, s, seed, arm)
                files.extend([d / "metrics.json", d / "predictions.npz"])
    files.extend([root / "phase2_protocol.json", root / "phase1_targets.json"])
    reg = {p.relative_to(root).as_posix(): c.receipt(p) for p in files}
    c.save(
        root / "bundle_manifest.json", dict(status="complete", protocol_sha256=lock_id, n_runs=27, files=reg)
    )

    def write(f):
        with zipfile.ZipFile(f, "w", allowZip64=True) as z:
            for p in files + [root / "bundle_manifest.json"]:
                mode = zipfile.ZIP_STORED if p.suffix == ".npz" else zipfile.ZIP_DEFLATED
                z.write(p, p.relative_to(root).as_posix(), compress_type=mode)

    path = root / "phase2_scored_inputs.zip"
    c.atomic(path, write)
    print(f"Ready: {path} ({path.stat().st_size:,} bytes)", flush=True)


def discover(roots):
    found = {}
    for stream in c.ORDERS:
        for seed in c.SEEDS:
            tail = Path(stream) / "decoupled" / f"seed_{seed}.pt"
            paths = set()
            for root in roots:
                if root.name == "sources" and (root / tail).is_file():
                    paths.add((root / tail).resolve())
                else:
                    paths.update(
                        p.resolve() for p in root.glob("**/sources/" + tail.as_posix()) if p.is_file()
                    )
            found[f"{stream}/{seed}"] = sorted(paths)
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--locked_code_dir", type=Path, required=True)
    parser.add_argument("--sources_root", action="append", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("phase2_results"))
    parser.add_argument("--dry_run_epoch", action="store_true")
    parser.add_argument("--expect_protocol_sha256")
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir.resolve()
    c.need(args.out_dir.name == "phase2_results", "Use a dedicated phase2_results/ root")
    protected = {"processed", "processed_test_labels", "scored", *(f"seed_{z}" for z in c.SEEDS)}
    c.need(
        not protected.intersection(p.name for p in args.out_dir.parents),
        "Output is inside a Phase-1 directory",
    )
    for p in [args.data_dir, args.locked_code_dir, c.HERE, *args.sources_root]:
        c.need(p.is_dir(), f"Missing input directory: {p}")
        c.need(not args.out_dir.is_relative_to(p.resolve()), f"Output overlaps an input: {p}")
    _, targets, lock_id = c.locks()
    if args.expect_protocol_sha256:
        c.need(args.expect_protocol_sha256 == lock_id, "Wrong protocol digest")
    args.sources = discover(args.sources_root)
    # Lock before creating any experiment markers. A killed kernel releases this OS lock.
    sys.path.insert(0, str(args.locked_code_dir.resolve()))
    import train_eval as locked

    c.need(locked.code_fingerprint() == targets["code_sha256"], "Wrong Phase-1 code snapshot")
    with locked.exclusive_lock(args.out_dir / "orchestrator.lock"):
        for name in ("phase2_protocol.json", "phase1_targets.json"):
            dst, src = args.out_dir / name, c.HERE / name
            if dst.exists():
                c.need(c.digest(dst) == c.digest(src), f"Existing experiment has different lock: {dst}")
            else:
                c.atomic(dst, lambda f: f.write(src.read_bytes()))
        started = time.monotonic()
        pools = Workers(args)
        try:
            if args.dry_run_epoch:
                jobs = [("dry", "p19_ba", 11, a) for a in ("paired", "shuffled")]
                stats = pools.wait(pools.submit(jobs))
                c.save(args.out_dir / "timing_probe.json", dict(protocol_sha256=lock_id, jobs=stats))
                print(stats, flush=True)
                return
            pairs = [(s, z) for s in c.ORDERS for z in c.SEEDS]
            pools.wait(pools.submit([("source", s, z) for s, z in pairs]))
            for s in c.ORDERS:
                for k in range(2, len(c.ORDERS[s]) + 1):
                    scale_stage(args, pools, targets, lock_id, s, k)
            pools.wait(
                pools.submit([("value", s, z, arm) for s, z in pairs for arm in ("paired", "shuffled")])
            )
            # All decisions are fixed before generating any sealed predictions.
            pools.wait(pools.submit([("export", s, z, arm) for s, z in pairs for arm in c.ARMS]))
            bundle(args.out_dir, lock_id)
            print(
                f"This full invocation took {(time.monotonic() - started) / 60:.2f} wall minutes.", flush=True
            )
        finally:
            pools.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
