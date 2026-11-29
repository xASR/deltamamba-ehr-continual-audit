"""Read-only diagnostics for locked DeltaMamba-EHR predictions and training receipts."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import statistics as stats
import sys
import tempfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PROTOCOL_SHA = "4d330ff7978f4e3c6ae88b45401240b740e690604f8b627d47ffe46c6203d7d8"
SEEDS = (11, 23, 47)
STREAMS = ("p12", "p19_ab", "p19_ba")
ARMS = (
    ("decoupled", "seq_ft"),
    ("decoupled", "ewc"),
    ("decoupled", "lwf"),
    ("decoupled", "sgfc"),
    ("decoupled", "paired"),
    ("decoupled", "shuffled"),
    ("time_embedding", "seq_ft"),
    ("grud", "grud"),
)
PREDICTIVE = ("auprc", "auroc", "brier", "ece_10")
ALERT = ("alerts_per_100", "ppv", "achieved_recall")
PHASE2 = {"paired", "shuffled"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def json_read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def csv_read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_outputs(root, audit):
    for name, receipt in audit["outputs"].items():
        path = root / name
        require(
            path.parent == root and digest(path) == receipt["sha256"],
            f"Archived output failed its receipt: {path}",
        )
        if "bytes" in receipt:
            require(path.stat().st_size == receipt["bytes"], f"Wrong output byte count: {path}")
        if "rows" in receipt:
            require(len(csv_read(path)) == receipt["rows"], f"Wrong output row count: {path}")


def verify(project):
    p1 = project / "scored"
    p2 = project / "phase2_results/phase2_scored"
    protocol_path = project / "phase2/phase2_protocol.json"
    require(digest(protocol_path) == PROTOCOL_SHA, "Wrong Phase-2 protocol")
    protocol = json_read(protocol_path)
    first = json_read(p1 / "score_audit.json")
    second = json_read(p2 / "phase2_score_audit.json")
    require(
        digest(p1 / "score_audit.json") == protocol["offline_phase1_audit_sha256"], "Changed Phase-1 audit"
    )
    require(
        digest(project / "score_results.py") == protocol["offline_phase1_scorer_sha256"],
        "Changed Phase-1 scorer",
    )
    require(
        first["n_training_runs"] + first["n_rate_swap_runs"] == 288
        and second["n_phase2_runs"] == 27
        and second["n_locked_baselines"] == 45
        and second["protocol_sha256"] == PROTOCOL_SHA
        and second["phase1_audit_sha256"] == digest(p1 / "score_audit.json"),
        "Phase audit coverage or lock differs",
    )
    for root, receipt in ((p1, first), (p2, second)):
        require(
            receipt["status"] == "complete"
            and receipt["missing_prediction_rows"] == 0
            and receipt["extra_prediction_rows"] == 0,
            f"Incomplete archive: {root}",
        )
        check_outputs(root, receipt)
    sys.path.insert(0, str(project))
    scorer = importlib.import_module("score_results")
    sys.path.insert(0, str(project / "phase2"))
    common = importlib.import_module("phase2_common")
    extension = importlib.import_module("score_phase2")
    _, targets, protocol_digest = common.locks(offline=True)
    require(protocol_digest == PROTOCOL_SHA, "Wrong Phase-2 receipt")
    data = {
        ds: scorer.load_dataset(project / "processed", project / "processed_test_labels", ds)
        for ds in ("p12", "p19")
    }
    for name, cohort in data.items():
        old = first["datasets"][name]
        require(
            cohort.manifest_sha256 == old["manifest_sha256"]
            and cohort.artifact_sha256 == old["artifact_sha256"]
            and cohort.labels_sha256 == old["test_labels_sha256"],
            "Data or label receipt mismatch",
        )
    roots = [project / f"seed_{z}" for z in SEEDS]
    lock = scorer.load_lock(roots, data["p12"])
    require(
        lock.lock_sha256 == first["lambda_lock_sha256"] and lock.code_sha256 == first["code_sha256"],
        "Wrong Phase-1 code or lambda lock",
    )
    return scorer, common, extension, data, lock, first, second, targets


def lookup_predictions(project, score, common, extension, data, lock, audit, targets):
    runs = {}
    local_archive = project / "phase2_results/phase2_scored_inputs.zip"
    keys = {
        score.RunKey(stream, timing, method, seed)
        for stream in STREAMS
        for timing, method in ARMS
        for seed in SEEDS
    }
    keys |= {
        score.RunKey("reverse_p12", "decoupled", method, seed) for method in ("sgfc", "ewc") for seed in SEEDS
    }
    with extension.inputs(local_archive) as extracted:
        extension.check_bundle(extracted, PROTOCOL_SHA)
        require(
            digest(extracted / "bundle_manifest.json") == audit["bundle_manifest_sha256"],
            "Phase-2 archive differs from the scored input",
        )
        for key in sorted(keys, key=lambda k: (k.stream, k.timing, k.method, k.seed)):
            cohort = data[key.dataset]
            if key.method in PHASE2:
                folder = common.run_dir(extracted, key.stream, key.seed, key.method)
                record = json_read(folder / "metrics.json")
                require(
                    record["identity"]
                    == common.identity(key.stream, key.seed, key.method, targets, PROTOCOL_SHA)
                    and record["status"] == "complete",
                    f"Wrong Phase-2 run identity: {key}",
                )
                blocks = score.load_blocks(folder / "predictions.npz", key, cohort)
                runs[key] = score.Run(key, extracted, folder / "metrics.json", record, blocks, None, {})
            else:
                root = project / f"seed_{key.seed}"
                runs[key] = score.load_run(key, root, root / key.directory(), cohort, lock)
    return runs


def mean_sd(values, name):
    return {name + "_mean": stats.mean(values), name + "_sd": stats.stdev(values)}


def summaries(rows, dimensions, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in dimensions)].append(row)
    output = []
    for key, items in groups.items():
        require({r["seed"] for r in items} == set(SEEDS) and len(items) == 3, f"Unexpected seeds for {key}")
        row = dict(zip(dimensions, key))
        row.update(n_seeds=len(items))
        for field in fields:
            row.update(mean_sd([r[field] for r in items], field))
        output.append(row)
    return output


def alert_point(score, labels, probability, percent):
    # Highest stored probability threshold that achieves the requested recall, including whole ties.
    positives = int(labels.sum())
    require(0 < positives < len(labels), "Threshold selection needs both outcomes")
    rank = score.Ranking.from_logits(labels, probability)
    tp = np.cumsum(rank.positive, dtype=np.int64)[rank.ends]
    required_tp = (percent * positives + 99) // 100
    group = int(np.searchsorted(tp, required_tp))
    end = rank.ends[group]
    n_alerts, true = int(end + 1), int(tp[group])
    return dict(
        threshold_probability=float(probability[rank.order[end]]),
        alerts=n_alerts,
        true_positives=true,
        alerts_per_100=100 * n_alerts / len(labels),
        ppv=true / n_alerts,
        achieved_recall=true / positives,
    )


def read_metric_index(project):
    index = {}
    for path in (
        project / "scored/metrics_by_seed.csv",
        project / "phase2_results/phase2_scored/metrics_by_seed.csv",
    ):
        for row in csv_read(path):
            key = (
                row["stream"],
                row["timing"],
                row["method"],
                int(row["seed"]),
                row["scope"],
                int(row["stage"]),
                row["domain_id"],
            )
            if key in index:
                require(
                    all(math.isclose(float(row[m]), float(index[key][m]), abs_tol=1e-12) for m in PREDICTIVE),
                    f"Conflicting scored values for {key}",
                )
            index[key] = row
    return index


def workload(score, data, runs, archived):
    rows, macros = [], []
    for stream in STREAMS:
        ds, order = score.STREAMS[stream]
        final = len(order)
        for timing, method in ARMS:
            for seed in SEEDS:
                run = runs[score.RunKey(stream, timing, method, seed)]
                by_recall = defaultdict(list)
                for j, domain in enumerate(order, 1):
                    labels = data[ds].domains[domain].labels
                    block = run.post(final, j)
                    metrics = score.metrics(labels, block)
                    scope = "retained_domain" if j < final else "post_update"
                    prior = archived[stream, timing, method, seed, scope, final, domain]
                    require(
                        all(math.isclose(metrics[m], float(prior[m]), abs_tol=1e-12) for m in PREDICTIVE),
                        f"Workload predictions did not reproduce the scored metrics: {run.key} {domain}",
                    )
                    for percent in (50, 80):
                        row = dict(
                            dataset=ds,
                            stream=stream,
                            timing=timing,
                            method=method,
                            seed=seed,
                            stage=final,
                            domain=domain,
                            scope=scope,
                            target_recall=percent / 100,
                            **metrics,
                            **alert_point(score, labels, block.probabilities, percent),
                        )
                        rows.append(row)
                        by_recall[percent].append(row)
                for percent, items in by_recall.items():
                    macros.append(
                        dict(
                            dataset=ds,
                            stream=stream,
                            timing=timing,
                            method=method,
                            seed=seed,
                            stage=final,
                            target_recall=percent / 100,
                            **{k: sum(r[k] for r in items) for k in ("n_records", "n_positive", "n_domains")},
                            **{k: stats.mean(r[k] for r in items) for k in (*PREDICTIVE, *ALERT)},
                        )
                    )
    fields = ("n_records", "n_positive", *PREDICTIVE, *ALERT)
    return {
        "clinical_workload_by_seed.csv": rows,
        "clinical_workload_by_domain.csv": summaries(
            rows,
            ("dataset", "stream", "timing", "method", "stage", "domain", "scope", "target_recall"),
            fields,
        ),
        "clinical_workload_stream_macro.csv": summaries(
            macros, ("dataset", "stream", "timing", "method", "stage", "target_recall"), fields
        ),
    }


def event_start(project, data):
    with np.load(project / "processed/p19.npz", allow_pickle=False) as p:
        ids, domain, split, times, offsets = (
            p[k] for k in ("record_id", "domain_id", "split", "times_min", "offsets")
        )
        require("first_iculos" not in p.files and "raw_first_hour" not in p.files, "Recheck raw-hour fields")
    observed = np.diff(offsets) > 0
    hour = np.full(len(ids), -1, dtype=np.int16)
    hour[observed] = times[offsets[:-1][observed]] // 60
    require(np.all(hour[observed] >= 2), "Unexpected first usable hour in locked cohort")
    rows, keep = [], {}
    for hospital, cohort in data.domains.items():
        for subset in ("all", "test"):
            member = (domain == hospital) & ((split == "test") if subset == "test" else True)
            n = int(member.sum())
            empty = int((member & ~observed).sum())
            after1 = int((member & (hour > 1)).sum())
            by2 = int((member & (hour == 2)).sum())
            rows.append(
                dict(
                    hospital=hospital,
                    subset=subset,
                    n=n,
                    no_events=empty,
                    first_usable_gt1_count=after1,
                    first_usable_gt1_fraction_all=after1 / n,
                    first_usable_gt1_fraction_nonempty=after1 / (n - empty),
                    first_usable_at2_count=by2,
                    first_usable_gt2_count=after1 - by2,
                    raw_first_iculos_gt1_count=None,
                    raw_first_iculos_status="not stored",
                )
            )
        member = (domain == hospital) & (split == "test")
        ordering = np.argsort(ids[member])
        require(np.array_equal(ids[member][ordering], cohort.ids), "P19 split IDs do not align")
        keep[hospital] = hour[member][ordering] == 2
    return rows, keep


def restrict(score, block, keep):
    return score.Block(block.logits[keep], block.probabilities[keep], block.densities[keep])


def p19_hour2(score, data, runs, keep):
    rows = []
    rankings = defaultdict(list)
    subset = {d: data.domains[d].labels[indices] for d, indices in keep.items()}
    for stream in ("p19_ab", "p19_ba"):
        order = score.STREAMS[stream][1]
        for timing, method in ARMS:
            for seed in SEEDS:
                run = runs[score.RunKey(stream, timing, method, seed)]
                for j, domain in enumerate(order, 1):
                    labels = data.domains[domain].labels
                    use = keep[domain]
                    final = run.post(2, j)
                    small = restrict(score, final, use)
                    full_m = score.metrics(labels, final)
                    restricted_m = score.metrics(subset[domain], small)
                    full_bwt = hour2_bwt = None
                    if j == 1:
                        acquire = run.post(j, j)
                        full_bwt = full_m["auprc"] - score.metrics(labels, acquire)["auprc"]
                        hour2_bwt = (
                            restricted_m["auprc"]
                            - score.metrics(subset[domain], restrict(score, acquire, use))["auprc"]
                        )
                    rows.append(
                        dict(
                            stream=stream,
                            timing=timing,
                            method=method,
                            seed=seed,
                            domain=domain,
                            scope="retained_domain" if j == 1 else "post_update",
                            n_full=full_m["n_records"],
                            n_hour2=restricted_m["n_records"],
                            positives_full=full_m["n_positive"],
                            positives_hour2=restricted_m["n_positive"],
                            **{f"full_{k}": full_m[k] for k in PREDICTIVE},
                            full_bwt=full_bwt,
                            **{f"hour2_{k}": restricted_m[k] for k in PREDICTIVE},
                            hour2_bwt=hour2_bwt,
                        )
                    )
                    if timing == "decoupled" and method in ("paired", "shuffled", "lwf"):
                        rankings[domain].append(
                            (method, score.Ranking.from_logits(subset[domain], small.logits))
                        )
    fields = (
        "n_full",
        "n_hour2",
        "positives_full",
        "positives_hour2",
        *(f"{s}_{m}" for s in ("full", "hour2") for m in PREDICTIVE),
    )
    group = ("stream", "timing", "method", "domain", "scope")
    summary = []
    for scope in ("retained_domain", "post_update"):
        use = [r for r in rows if r["scope"] == scope]
        summary.extend(
            summaries(use, group, fields + (("full_bwt", "hour2_bwt") if scope == "retained_domain" else ()))
        )
    observed = defaultdict(float)
    draws = defaultdict(lambda: np.zeros(score.BOOTSTRAP_REPLICATES))
    for domain, labels in subset.items():
        for method, rank in rankings[domain]:
            observed[method] += rank.unweighted()[0] / 12
        for sl, weights in score.resamples("p19", domain, labels):
            for method, rank in rankings[domain]:
                draws[method][sl] += rank.bootstrap_ap(weights) / 12
    contrasts = []
    for comparator in ("lwf", "shuffled"):
        lo, hi = np.quantile(draws["paired"] - draws[comparator], (0.025, 0.975))
        contrasts.append(
            dict(
                cohort="first_usable_hour_equals_2",
                method="paired",
                reference=comparator,
                estimate=observed["paired"] - observed[comparator],
                paired_ap=observed["paired"],
                reference_ap=observed[comparator],
                ci_low=lo,
                ci_high=hi,
                replicates=score.BOOTSTRAP_REPLICATES,
                analysis="descriptive sensitivity",
                status="inconclusive" if lo <= 0 <= hi else ("positive" if lo > 0 else "negative"),
            )
        )
    return rows, summary, contrasts


def holm(values):
    ordered = sorted(values, key=values.__getitem__)
    adjusted, previous = {}, 0.0
    for i, key in enumerate(ordered):
        previous = max(previous, min(1.0, (len(ordered) - i) * values[key]))
        adjusted[key] = previous
    return adjusted


def holm_bwt(project, score, data, runs):
    locked = {
        r["stream"]: r
        for r in csv_read(project / "scored/bootstrap_contrasts.csv")
        if r["contrast"] == "sgfc_minus_ewc"
    }
    rows = []
    for stream in (*STREAMS, "reverse_p12"):
        ds, order = score.STREAMS[stream]
        f = len(order)
        observed = np.zeros(len(SEEDS))
        draws = np.zeros(score.BOOTSTRAP_REPLICATES)
        for j, domain in enumerate(order[:-1], 1):
            labels = data[ds].domains[domain].labels
            plans = []
            for i, seed in enumerate(SEEDS):
                for method, sign in (("sgfc", 1), ("ewc", -1)):
                    run = runs[score.RunKey(stream, "decoupled", method, seed)]
                    first = score.Ranking.from_logits(labels, run.post(j, j).logits)
                    final = score.Ranking.from_logits(labels, run.post(f, j).logits)
                    observed[i] += sign * (final.unweighted()[0] - first.unweighted()[0]) / (f - 1)
                    plans.append((sign, first, final))
            for sl, weights in score.resamples(ds, domain, labels):
                for sign, first, final in plans:
                    draws[sl] += (
                        sign
                        * (final.bootstrap_ap(weights) - first.bootstrap_ap(weights))
                        / ((f - 1) * len(SEEDS))
                    )
        estimate = float(observed.mean())
        ci_low, ci_high = np.quantile(draws, (0.025, 0.975))
        fields = dict(
            estimate=estimate,
            seed_11=observed[0],
            seed_23=observed[1],
            seed_47=observed[2],
            ci_low=ci_low,
            ci_high=ci_high,
        )
        for field, x in fields.items():
            require(
                math.isclose(float(locked[stream][field]), x, abs_tol=1e-12),
                f"Bootstrap integrity check: {stream}/{field}",
            )
        tails = int(np.count_nonzero(np.abs(draws - estimate) >= abs(estimate)))
        rows.append(
            dict(
                stream=stream,
                contrast="decoupled_sgfc_minus_ewc_final_bwt",
                **fields,
                seed_sd=float(observed.std(ddof=1)),
                tail_draws=tails,
                replicates=len(draws),
                p_two_sided_centered_bootstrap=(tails + 1) / (len(draws) + 1),
            )
        )
    adjusted = holm({r["stream"]: r["p_two_sided_centered_bootstrap"] for r in rows})
    for row in rows:
        row["p_holm"] = adjusted[row["stream"]]
        row["reject_at_0_05"] = row["p_holm"] <= 0.05
    return rows


def seq_forgetting(score, archived):
    rows = []
    for stream in STREAMS:
        _, order = score.STREAMS[stream]
        for k in range(2, len(order) + 1):
            for seed in SEEDS:
                by_prior = []
                for j, domain in enumerate(order[: k - 1], 1):
                    acquire = archived[stream, "decoupled", "seq_ft", seed, "post_update", j, domain]
                    now = archived[stream, "decoupled", "seq_ft", seed, "retained_domain", k, domain]
                    a, b = float(acquire["auprc"]), float(now["auprc"])
                    require(
                        math.isclose(a - b, -float(now["bwt"]), abs_tol=1e-12),
                        "Seq-FT forgetting differs from the checked BWT",
                    )
                    row = dict(
                        stream=stream,
                        seed=seed,
                        evaluated_stage=k,
                        scope="prior_domain",
                        prior_domain=domain,
                        acquisition_stage=j,
                        is_final=k == len(order),
                        acquisition_ap=a,
                        evaluated_ap=b,
                        signed_ap_loss=a - b,
                        abs_ap_change=abs(a - b),
                    )
                    rows.append(row)
                    by_prior.append(row)
                rows.append(
                    dict(
                        stream=stream,
                        seed=seed,
                        evaluated_stage=k,
                        scope="prior_macro",
                        prior_domain="",
                        acquisition_stage="",
                        is_final=k == len(order),
                        **{
                            x: stats.mean(r[x] for r in by_prior)
                            for x in ("acquisition_ap", "evaluated_ap", "signed_ap_loss")
                        },
                        abs_ap_change=abs(stats.mean(r["signed_ap_loss"] for r in by_prior)),
                    )
                )
    summary = summaries(
        rows,
        ("stream", "evaluated_stage", "scope", "prior_domain", "acquisition_stage", "is_final"),
        ("acquisition_ap", "evaluated_ap", "signed_ap_loss", "abs_ap_change"),
    )
    for r in summary:
        r["abs_mean_ap_loss"] = abs(r["signed_ap_loss_mean"])
        noise = r["signed_ap_loss_sd"]
        r["abs_mean_vs_paired_seed_sd"] = r["abs_mean_ap_loss"] / noise if noise > 0 else None
        r["loss_mean_exceeds_one_paired_seed_sd"] = r["signed_ap_loss_mean"] > noise
    return rows, summary


def sgfc_high_lambda(project):
    root = project / "phase2_results/phase2_scored"
    matches = csv_read(root / "scale_matching.csv")
    updates = {
        (r["stream"], r["stage"], r["seed"]): r
        for r in csv_read(root / "updates.csv")
        if r["method"] == "sgfc_matched"
    }
    groups = defaultdict(list)
    for row in matches:
        if row["selected"] == "True":
            key = tuple(row[k] for k in ("stream", "stage", "seed"))
            update = updates[key]
            require(
                math.isclose(float(update["ratio"]), float(row["sgfc_train_gradient_ratio"]), abs_tol=1e-12)
                and math.isclose(float(update["penalty_to_bce"]), float(row["best_realized"]), abs_tol=1e-12),
                "SGFC selected checkpoint differs from its matched-grid receipt",
            )
        if float(row["lambda_cl"]) in (1e4, 1e5, 1e6):
            groups[row["stream"], int(row["stage"]), int(float(row["lambda_cl"]))].append(row)
    output = []
    for key, items in sorted(groups.items()):
        finite = [r for r in items if r["seed_finite"] == "True" and r["sgfc_train_gradient_ratio"]]
        grad = [float(r["sgfc_train_gradient_ratio"]) for r in finite]
        g = dict(zip(("stream", "stage", "lambda"), key))
        g.update(
            n_finite_probes=len(grad),
            selected_trajectories=sum(r["selected"] == "True" for r in items),
            early_ratio_to_ewc_geo=stats.geometric_mean([float(r["early_relative"]) for r in items]),
            best_ratio_to_ewc_geo=stats.geometric_mean([float(r["best_relative"]) for r in items]),
            min_normalized_probe_residual_bound=min(abs(1 - x) for x in grad) if grad else None,
            val_incoming_ap=None,
            val_retained_ap=None,
            parameter_drift=None,
            val_ap_and_drift_status="not exported for these candidates",
        )
        if grad:
            g.update(
                mean_sd(grad, "sgfc_train_reg_to_bce_grad"),
                sgfc_train_reg_to_bce_grad_min=min(grad),
                sgfc_train_reg_to_bce_grad_max=max(grad),
            )
        output.append(g)
    require(len(output) == 15, "Incomplete high-lambda grid")
    return output


def schedule_value(project, score, archived):
    root = project / "phase2_results/phase2_scored"
    alpha = defaultdict(list)
    drift = defaultdict(list)
    for r in csv_read(root / "curvature.csv"):
        f, v, a = map(float, (r["C_f"], r["C_q"], r["coefficient"]))
        require(int(r["n"]) == 64 and min(f, v) > 1e-12 and math.isclose(a, f / v), "Invalid stage curvature")
        alpha[r["stream"], int(r["stage"]), r["method"]].append(a)
    for r in csv_read(root / "val_drift_summary.csv"):
        require(int(r["n_seeds"]) == 3, "Incomplete VAL drift summary")
        drift[r["stream"], int(r["stage"]), r["method"]].append(r)
    result = []
    for (stream, stage, method), values in sorted(alpha.items()):
        order = score.STREAMS[stream][1]
        reports = drift[stream, stage, method]
        require(
            len(values) == 3 and {r["domain"] for r in reports} == set(order[: stage - 1]),
            "Incomplete stage coverage for curvature or VAL drift",
        )
        result.append(
            dict(
                stream=stream,
                stage=stage,
                method=method,
                is_final=stage == len(order),
                **mean_sd(values, "alpha"),
                alpha_min=min(values),
                alpha_max=max(values),
                prior_val_value_rms_mean=stats.mean(float(r["v_rms_mean"]) for r in reports),
                prior_val_baseline_rms_mean=stats.mean(float(r["b_rms_mean"]) for r in reports),
                post_update_ap_mean=stats.mean(
                    float(
                        archived[stream, "decoupled", method, seed, "post_update", stage, order[stage - 1]][
                            "auprc"
                        ]
                    )
                    for seed in SEEDS
                ),
                retained_ap_mean=stats.mean(
                    float(archived[stream, "decoupled", method, seed, "retained_macro", stage, ""]["auprc"])
                    for seed in SEEDS
                ),
                prior_domains=len(reports),
            )
        )
    return result


def audited_code(project, code_dir, data, runs, lock):
    sys.path.insert(0, str(code_dir))
    trainer = importlib.import_module("train_eval")
    models = importlib.import_module("models")
    build = importlib.import_module("build_datasets")
    require(
        all(Path(m.__file__).resolve().parent == code_dir for m in (trainer, models, build))
        and trainer.code_fingerprint() == lock.code_sha256,
        "Pass the exact Phase-1 Kaggle code",
    )
    torch = trainer.torch
    torch.manual_seed(11)
    result = []
    for ds, cohort in data.items():
        with np.load(project / "processed" / f"{ds}.npz", allow_pickle=False) as stored:
            n = len(stored["dynamic_names"])
        require(
            n == cohort.channel_count and n == len(getattr(build, f"{ds.upper()}_NAMES")), "Feature count"
        )
        for timing in (*models.TIMINGS, "grud"):
            if timing == "grud":
                model = models.GRUD(n, torch.zeros(n, dtype=torch.float32))
            else:
                model = models.DeltaMamba(n, timing)
            total = sum(x.numel() for x in model.parameters())
            head = sum(x.numel() for x in model.head.parameters())
            full = sum(x.numel() for x in model.parameters() if x.requires_grad)
            adapted = ewc = sgfc = None
            if timing != "grud":
                model.set_update_mode("adapter")
                adapted = sum(x.numel() for x in model.parameters() if x.requires_grad)
                effective = {k: x.numel() for k, x in model.effective_projections().items()}
                ewc = sum(effective.values()) + head
                sgfc = sum(effective[k] for k in models.SELECTIVE_PROJECTIONS)
            checked = [
                run
                for k, run in runs.items()
                if k.dataset == ds and k.timing == timing and k.method not in PHASE2
            ]
            records = [run.record for run in checked]
            if not records:
                for stream in STREAMS:
                    if stream[:3] != ds:
                        continue
                    for seed in SEEDS:
                        path = project / f"seed_{seed}/runs/{stream}/{timing}/seq_ft/seed_{seed}/metrics.json"
                        item = json_read(path)
                        require(
                            item["status"] == "complete"
                            and item["identity"]["code_sha256"] == lock.code_sha256
                            and item["identity"]["timing"] == timing,
                            f"Parameter-count identity: {path}",
                        )
                        records.append(item)
            for record in records:
                stages = record["stages"]
                identity = record["identity"]
                require(
                    stages[0]["fit"]["trainable_parameters"] == full,
                    f"Source model parameter count: {identity}",
                )
                expected = adapted if identity["method"] in trainer.ADAPTER_METHODS else full
                for g in stages[1:]:
                    require(
                        g["fit"]["trainable_parameters"] == expected, f"Update parameter count: {identity}"
                    )
            result.append(
                dict(
                    dataset=ds,
                    timing=timing,
                    dynamic_features=n,
                    allocated_parameters=total,
                    full_trainable=full,
                    adapter_update_trainable=adapted,
                    readout_parameters=head,
                    ewc_effective_and_head_coordinates=ewc,
                    sgfc_effective_coordinates=sgfc,
                    receipt_runs_checked=len(records),
                )
            )
    require(
        models.SELECTIVE_PROJECTIONS == {"theta", "w_b", "w_c", "w_q"}
        and set(models.PROJECTIONS) - models.SELECTIVE_PROJECTIONS == {"w_o"},
        "Penalty target changed",
    )
    return result, dict(
        phase1_code_sha256=trainer.code_fingerprint(),
        frozen_nonadapter_backbone=True,
        fisher_estimator="exact Bernoulli model-label expectation per sampled input, averaged on current TRAIN",
        fisher_sample=trainer.FISHER_SAMPLE,
        fisher_online_discount=0.9,
        fisher_accumulation="F_t + 0.9 * F_previous at selected checkpoint; reset anchor to latest",
        fisher_penalized_sgfc=sorted(models.SELECTIVE_PROJECTIONS),
        fisher_penalized_ewc=[*models.PROJECTIONS, "all head parameters"],
        fisher_loss="lambda/2 times the importance-weighted squared displacement divided by (trace+1e-12)",
        unconsolidated_sgfc=[
            "w_o effective projection",
            "all head parameters",
            "zero-importance coordinates",
        ],
        grud_implementation="manual sequential PyTorch step loop in GRUD.forward",
        p19_eligible_endpoint="first positive challenge label hour + 6 > 12 and <= last observed raw ICULOS;"
        " discard first-row positives and require contiguous raw hours through hour 12",
    )


def transplant_receipts(project, score, runs, data, lock):
    rows, timing = [], []
    for stream in ("p12", "p19_ba"):
        ds, order = score.STREAMS[stream]
        with np.load(project / "processed" / f"{ds}.npz", allow_pickle=False) as stored:
            split = stored["split"]
            val_test_ratio = int(np.count_nonzero(split == "val")) / int(np.count_nonzero(split == "test"))
        for seed in SEEDS:
            root = project / f"seed_{seed}"
            swap_key = score.RunKey(stream, "decoupled", "rate_swap", seed)
            swap = score.load_run(swap_key, root, root / swap_key.directory(), data[ds], lock)
            orig = {}
            for method in ("ewc", "sgfc"):
                run = runs[score.RunKey(stream, "decoupled", method, seed)]
                digest = run.record["artifacts"]["final.pt"]
                require(
                    run.record["source_sha256"] == swap.record["identity"]["source_sha256"]
                    and digest["sha256"] == swap.record["identity"]["final_sha256"][method],
                    "Prior swap lineage",
                )
                path = run.key.directory() / "final.pt"
                rows.append(
                    dict(
                        stream=stream,
                        seed=seed,
                        method=method,
                        relative_output_path=path.as_posix(),
                        checkpoint_bytes=digest["bytes"],
                        checkpoint_sha256=digest["sha256"],
                        local_checkpoint_verified=run.checkpoint_verified_on_disk,
                        present_when_phase1_rate_swap_ran=True,
                    )
                )
                orig[method] = float(run.record["stages"][-1]["prediction_wall_seconds"])
            timing.append(
                dict(
                    stream=stream,
                    seed=seed,
                    archived_two_theta_swaps_sec=swap.record["prediction_wall_seconds"],
                    archived_sgfc_final_stage_prediction_sec=orig["sgfc"],
                    archived_ewc_final_stage_prediction_sec=orig["ewc"],
                    approximate_eight_factorial_val_test_gpu_sec=8
                    * max(orig.values())
                    * (1 + val_test_ratio),
                )
            )
    return rows, timing


def protected(project, code_dir):
    groups = (
        "processed",
        "processed_test_labels",
        "scored",
        "seed_11",
        "seed_23",
        "seed_47",
        "phase2",
        "phase2_results",
    )
    files = {p for name in groups for p in (project / name).rglob("*") if p.is_file()}
    files.update(p for p in (project / "score_results.py", *(project.parent.glob("*.py"))) if p.is_file())
    files.update(code_dir / name for name in ("train_eval.py", "models.py", "build_datasets.py"))
    return {p: digest(p) for p in sorted(files)}


def csv_write(p, rows):
    with p.open("w", encoding="utf-8", newline="") as f:
        names = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--code-dir",
        type=Path,
        default=PROJECT.parent / "work/phase2_locked_imports",
        help="Folder with the original trainer, models and data builder used on Kaggle",
    )
    options = parser.parse_args()
    sys.dont_write_bytecode = True
    code_dir = options.code_dir.resolve()
    print("Hashing read-only inputs", flush=True)
    before = protected(PROJECT, code_dir)
    score, common, extension, data, lock, p1, p2, targets = verify(PROJECT)
    runs = lookup_predictions(PROJECT, score, common, extension, data, lock, p2, targets)
    archived = read_metric_index(PROJECT)
    print("Scoring workload and the P19 observed-hour sensitivity", flush=True)
    outputs = workload(score, data, runs, archived)
    start, keep = event_start(PROJECT, data["p19"])
    outputs["p19_first_usable_hour_counts.csv"] = start
    sensitivity, sensitivity_summary, sensitivity_contrasts = p19_hour2(score, data["p19"], runs, keep)
    outputs.update(
        {
            "p19_hour2_by_seed.csv": sensitivity,
            "p19_hour2_summary.csv": sensitivity_summary,
            "p19_hour2_composite_contrasts.csv": sensitivity_contrasts,
        }
    )
    print("Reproducing 2,000-draw Phase-1 BWT contrasts and applying Holm", flush=True)
    outputs["holm_phase1_bwt.csv"] = holm_bwt(PROJECT, score, data, runs)
    loss, loss_summary = seq_forgetting(score, archived)
    outputs.update({"seq_ft_forgetting_by_seed.csv": loss, "seq_ft_forgetting_summary.csv": loss_summary})
    outputs["sgfc_high_lambda.csv"] = sgfc_high_lambda(PROJECT)
    outputs["schedule_value_summary.csv"] = schedule_value(PROJECT, score, archived)
    outputs["parameter_counts.csv"], exact = audited_code(PROJECT, code_dir, data, runs, lock)
    checkpoint, timing = transplant_receipts(PROJECT, score, runs, data, lock)
    outputs.update(
        {"transplant_checkpoint_receipts.csv": checkpoint, "transplant_timing_reference.csv": timing}
    )
    comp = [
        r
        for r in csv_read(PROJECT / "phase2_results/phase2_scored/bootstrap_contrasts.csv")
        if r["stream"] == "p19_both" and r["method"] == "paired" and r["reference"] == "lwf"
    ]
    require(len(comp) == 1, "Primary contrast")
    lo, hi = float(comp[0]["ci_low"]), float(comp[0]["ci_high"])
    require(p2["primary_positive_lower_bound"] == (lo > 0), "Primary rule and archive disagree")
    audit = dict(
        status="complete",
        protocol_sha256=PROTOCOL_SHA,
        locked_primary_status="inconclusive" if lo <= 0 <= hi else ("positive" if lo > 0 else "negative"),
        locked_primary_interval=[lo, hi],
        n_prediction_runs=len(runs),
        protected_file_count=len(before),
        workload_scope="Descriptive final-stage, per-domain test ROC operating points; one alert per patient",
        late_start_raw_status="unidentifiable; original first ICULOS dropped by event compression",
        late_start_literal_test_kept=sum(
            r["n"] - r["first_usable_gt1_count"] for r in start if r["subset"] == "test"
        ),
        hour2_sensitivity="first usable time equals hour 2; this is a different cohort definition",
        high_lambda_plateau_status="unverifiable; candidate incoming/retained VAL AP and drift absent",
        gradient_check="reverse triangle bound for the archived score's 64-record eval-mode TRAIN probe",
        tests_holm="Four centered two-sided patient-bootstrap p values; Holm familywise adjustment",
        phase1_score_audit_sha256=digest(PROJECT / "scored/score_audit.json"),
        phase2_score_audit_sha256=digest(PROJECT / "phase2_results/phase2_scored/phase2_score_audit.json"),
        script_sha256=digest(Path(__file__).resolve()),
        numpy_version=np.__version__,
        code_audit=exact,
    )
    require(protected(PROJECT, code_dir) == before, "Protected files changed during analysis")
    audit["protected_inputs_after_match"] = True
    with tempfile.TemporaryDirectory(dir=HERE, prefix=".upgrades-") as tmp:
        work = Path(tmp)
        for name, rows in outputs.items():
            csv_write(work / name, rows)
        audit["outputs"] = {
            name: dict(rows=len(rows), sha256=digest(work / name)) for name, rows in outputs.items()
        }
        (work / "upgrade_audit.json").write_text(
            json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for name in (*outputs, "upgrade_audit.json"):
            os.replace(work / name, HERE / name)
    print(f"Verified {len(runs)} runs and {len(before)} protected files. Results in {HERE}", flush=True)


if __name__ == "__main__":
    main()
