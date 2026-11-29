"""Offline-only reader for the locked Phase-2 export. Depends on NumPy and the local Phase-1 scorer."""

import argparse
import collections
import contextlib
import math
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import phase2_common as c


def inventory():
    names = {"phase2_protocol.json", "phase1_targets.json"}
    for stream, order in c.ORDERS.items():
        for stage in range(2, len(order) + 1):
            names.add(f"decisions/{stream}/stage_{stage}.json")
        for seed in c.SEEDS:
            for arm in c.ARMS:
                for f in ("metrics.json", "predictions.npz"):
                    names.add(f"runs/{stream}/{arm}/seed_{seed}/{f}")
    return names


@contextlib.contextmanager
def inputs(path):
    if path.is_dir():
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="phase2-offline-") as tmp, zipfile.ZipFile(path) as z:
        names = z.namelist()
        c.need(
            len(names) == len(set(names)) and set(names) == inventory() | {"bundle_manifest.json"},
            "Missing, duplicate or unexpected bundle entries",
        )
        root = Path(tmp)
        for name in sorted(names):
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as f, dest.open("wb") as out:
                shutil.copyfileobj(f, out)
        yield root


def check_bundle(root, lock):
    manifest = c.read(root / "bundle_manifest.json")
    c.need(
        manifest["status"] == "complete"
        and manifest["n_runs"] == 27
        and manifest["protocol_sha256"] == lock
        and set(manifest["files"]) == inventory(),
        "Bundle manifest",
    )
    for name, expected in manifest["files"].items():
        c.need(c.receipt(root / name) == expected, f"Bundle receipt mismatch: {name}")
    for name in ("phase2_protocol.json", "phase1_targets.json"):
        c.need(c.digest(root / name) == c.digest(c.HERE / name), f"Different experiment: {name}")
    actual = {
        p.relative_to(root).as_posix()
        for d in ("runs", "decisions")
        for p in (root / d).rglob("*")
        if p.is_file()
    }
    wanted = {n for n in inventory() if n.startswith(("runs/", "decisions/"))}
    c.need(actual == wanted, "Unexpected or missing decision/run files")
    return manifest


def split_receipts(data_dir):
    """Reproduce probe IDs, donor IDs and prior-VAL counts without relying on GPU receipts."""
    result = {}
    for dataset in ("p12", "p19"):
        with np.load(data_dir / f"{dataset}.npz", allow_pickle=False) as a:
            ids, domain, split = (a[k] for k in ("record_id", "domain_id", "split"))
            lengths = np.diff(a["offsets"])
        for stream, order in c.ORDERS.items():
            if dataset != stream[:3]:
                continue
            for z in c.SEEDS:
                for k, d in enumerate(order, 1):
                    train = np.flatnonzero((domain == d) & (split == "train"))
                    val = np.flatnonzero((domain == d) & (split == "val"))
                    info = {"n_val": len(val)}
                    if k > 1:
                        info["probe"] = c.ids_digest(ids, c.probe_indices(ids, train, stream, z, k))
                        for name, rows in (("train", train), ("val", val)):
                            donors = c.derange(rows, lengths[rows], ids, c.schedule_seed(z, stream, k, name))
                            info[name + "_donors_sha256"] = c.ids_digest(ids, donors[rows])
                    result[stream, z, k] = info
    return result


def check_decisions(root, targets, lock, splits):
    out, rows = {}, []
    for stream, order in c.ORDERS.items():
        for k in range(2, len(order) + 1):
            decision = c.read(c.decision_path(root, stream, k))
            c.need(
                (decision["protocol_sha256"], decision["stream"], decision["stage"]) == (lock, stream, k),
                "Decision identity",
            )
            observed = decision["candidates"]
            calc = [c.evaluate_candidate(x["coef"], x["seeds"], targets, stream, k) for x in observed]
            c.need(c.json_bytes(calc) == c.json_bytes(observed), "Candidate summary differs from raw targets")
            mid = c.midpoint(calc[: len(c.GRID)])
            grid = list(c.GRID) + ([] if mid is None else [mid])
            c.need([x["coef"] for x in calc] == grid, "Wrong scale-search candidate set/order")
            selected, matched = c.choose(calc)
            c.need(
                (selected, matched) == (decision["selected_lambda"], decision["matched"]),
                "Selection mismatch",
            )
            for trial in calc:
                for seed in c.SEEDS:
                    s = str(seed)
                    src = targets["runs"][f"{stream}/{seed}"]["source_sha256"]
                    if k > 2:
                        last = out[stream, k - 1]
                        src = next(x for x in last["candidates"] if x["coef"] == last["selected_lambda"])[
                            "seeds"
                        ][s]["state_sha256"]
                    rec = trial["seeds"][s]
                    if rec["finite"]:
                        c.need(rec["parent_sha256"] == src, "Candidate started from wrong incoming state")
                        c.need(
                            rec["gradient_probe"]["ids_sha256"] == splits[stream, seed, k]["probe"],
                            "Candidate gradient probe used different TRAIN records",
                        )
                    row = dict(
                        stream=stream,
                        stage=k,
                        seed=seed,
                        lambda_cl=trial["coef"],
                        selected=trial["coef"] == selected,
                        stage_matched=matched,
                        candidate_valid=trial["valid"],
                        seed_finite=rec["finite"],
                        reason=rec.get("reason", trial.get("reason", "")),
                        early_realized=None,
                        best_realized=None,
                        early_ewc=None,
                        best_ewc=None,
                        early_relative=None,
                        best_relative=None,
                        sgfc_train_gradient_ratio=None,
                    )
                    if trial["valid"]:
                        a = trial["comparisons"][s]
                        (row["early_realized"], row["best_realized"]) = a["realized"]
                        (row["early_ewc"], row["best_ewc"]) = a["target"]
                        (row["early_relative"], row["best_relative"]) = a["ratio"]
                    if rec["finite"]:
                        row["sgfc_train_gradient_ratio"] = rec["gradient_probe"]["ratio"]
                    rows.append(row)
            out[stream, k] = decision
    return out, rows


def check_fit(fit):
    h = fit["history"]
    scores = [e["val"]["auprc"] for e in h]
    c.need(
        6 <= len(h) == fit["epochs_ran"] <= 15
        and np.isfinite(scores).all()
        and all(0 <= ap <= 1 for ap in scores)
        and all(math.isfinite(e["val_penalty_to_bce"]) for e in h)
        and [e["epoch"] for e in h] == list(range(1, len(h) + 1))
        and fit["best_epoch"] == 1 + int(np.argmax(scores))
        and fit["best_epoch_penalty_to_bce"] == h[fit["best_epoch"] - 1]["val_penalty_to_bce"],
        "Best-checkpoint receipt is inconsistent",
    )
    best, stale = -math.inf, 0
    for e in scores:
        c.need(stale < 5, "Fit continued past patience")
        if e > best:
            best, stale = e, 0
        else:
            stale += 1
    c.need(len(h) == 15 or stale == 5, "Fit stopped early without reaching patience")
    p = fit["gradient_probe"]
    c.need(
        p["n"] == 64
        and p["bce_norm"] > 1e-12
        and p["regularizer_norm"] >= 0
        and math.isfinite(p["ratio"])
        and math.isclose(p["ratio"], p["regularizer_norm"] / p["bce_norm"]),
        "Invalid gradient probe",
    )


def new_run(s, root, key, ds, targets, lock, decisions, baseline, splits):
    arm, stream, seed = key.method, key.stream, key.seed
    folder = c.run_dir(root, stream, seed, arm)
    m = c.read(folder / "metrics.json")
    ident = c.identity(stream, seed, arm, targets, lock)
    c.need(
        m["identity"] == ident
        and m["status"] == "complete"
        and m["schema"] == 1
        and m["source_origin"] in ("mounted", "regenerated")
        and m["artifacts"] == {"predictions.npz": c.receipt(folder / "predictions.npz")},
        "Run identity or artifact",
    )
    parent = ident["source_sha256"]
    c.need(len(m["stages"]) == len(key.order), "Stage count")
    for k, stage in enumerate(m["stages"], 1):
        sha = stage["checkpoint_sha256"]
        c.need(
            stage["stage"] == k and stage["domain"] == key.order[k - 1] and s.valid_hash(sha),
            "Stage identity",
        )
        if k == 1:
            c.need(sha == parent, "Source hash mismatch")
        else:
            c.need(
                stage["parent_sha256"] == parent
                and stage["update_seconds"] >= 0
                and stage["peak_bytes"] >= 0,
                "Broken update lineage",
            )
            check_fit(stage["fit"])
            c.need(
                stage["fit"]["gradient_probe"]["ids_sha256"] == splits[stream, seed, k]["probe"],
                "Probe does not match current-domain TRAIN IDs",
            )
            if arm == "sgfc_matched":
                d = decisions[stream, k]
                candidate = next(x for x in d["candidates"] if x["coef"] == d["selected_lambda"])
                ref = candidate["seeds"][str(seed)]
                fit = stage["fit"]
                c.need(
                    stage["lambda_cl"] == d["selected_lambda"]
                    and sha == ref["state_sha256"]
                    and stage["decision_sha256"] == c.digest(c.decision_path(root, stream, k))
                    and ref["best_epoch"] == fit["best_epoch"]
                    and ref["gradient_probe"] == fit["gradient_probe"]
                    and ref["history"] == [e["val_penalty_to_bce"] for e in fit["history"]],
                    "Winning fit mismatch",
                )
            else:
                fit = stage["fit"]
                q = fit["curvature"]
                c.need(
                    q["n"] == 64
                    and all(math.isfinite(q[a]) and q[a] > 1e-12 for a in ("C_f", "C_q"))
                    and math.isfinite(q["coefficient"])
                    and math.isclose(q["coefficient"], q["C_f"] / q["C_q"])
                    and s.valid_hash(q["ids_sha256"])
                    and q["ids_sha256"] == fit["gradient_probe"]["ids_sha256"],
                    "Curvature receipt",
                )
                c.need(
                    ("train_donors_sha256" in fit) == (arm == "shuffled")
                    and ("val_donors_sha256" in fit) == (arm == "shuffled"),
                    "Pairing receipt",
                )
                if arm == "shuffled":
                    c.need(
                        all(
                            fit[a] == splits[stream, seed, k][a]
                            for a in ("train_donors_sha256", "val_donors_sha256")
                        ),
                        "Donor hash",
                    )
                drift = stage["val_drift"]
                c.need(
                    [r["domain"] for r in drift] == list(key.order[: k - 1])
                    and all(
                        r["acquisition_stage"] == i
                        and r["n"] == splits[stream, seed, i]["n_val"]
                        and all(math.isfinite(r[x]) and r[x] >= 0 for x in ("v_rms", "b_rms"))
                        for i, r in enumerate(drift, 1)
                    ),
                    "Invalid own-schedule VAL drift",
                )
        parent = sha
    blocks = s.load_blocks(folder / "predictions.npz", key, ds)
    for block in (s.BlockKey("post", 1, 1), s.BlockKey("pre", 2, 2)):
        c.need(
            np.allclose(blocks[block].logits, baseline.blocks[block].logits, rtol=1e-5, atol=1e-6),
            f"Source logits differ from locked baseline: {key}",
        )
    return s.Run(key, root, folder / "metrics.json", m, blocks, None, {})


def bootstrap(s, data, runs):
    """One weights matrix per dataset/domain/batch, shared physically by all ranks and directions."""
    specs = []

    def add(label, measure, a, b, cells):
        specs.append((label, measure, a, b, cells))

    def final(stream):
        n = len(c.ORDERS[stream])
        return [(stream, n, j, 1 / n) for j in range(1, n + 1)]

    common = [(stream, k, j, w / 2) for stream in ("p19_ab", "p19_ba") for _, k, j, w in final(stream)]
    for ref in ("lwf", "shuffled", "ewc", "seq_ft", "adapter_naive", "sgfc"):
        add("p19_both", "four_component_final_ap", "paired", ref, common)
    for ref in ("lwf", "shuffled"):
        add("p12", "final_all_domain_ap", "paired", ref, final("p12"))
        for stream in ("p19_ab", "p19_ba"):
            for j, measure in ((1, "retained_ap"), (2, "post_update_ap")):
                add(stream, measure, "paired", ref, [(stream, 2, j, 1.0)])
    for stream, order in c.ORDERS.items():
        n = len(order)
        terms = [(stream, k, j, w / (n - 1)) for j in range(1, n) for k, w in ((n, 1.0), (j, -1.0))]
        for ref in ("ewc", "sgfc", "adapter_naive"):
            add(stream, "final_bwt", "sgfc_matched", ref, terms)
    # Inverted index lets every unique ranked vector consume the shared resamples once.
    demand = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, (_, _, a, b, cells) in enumerate(specs):
        for stream, k, j, w in cells:
            for arm, sign in ((a, 1), (b, -1)):
                for zi, z in enumerate(c.SEEDS):
                    dom = c.ORDERS[stream][j - 1]
                    demand[stream[:3], dom][stream, arm, z, k, j].append((i, zi, w * sign))
    draws = np.zeros((len(specs), s.BOOTSTRAP_REPLICATES))
    observed = np.zeros((len(specs), len(c.SEEDS)))
    for (ds, dom), groups in demand.items():
        domain = data[ds].domains[dom]
        ranks = []
        for (stream, arm, z, k, j), links in groups.items():
            run = runs[s.RunKey(stream, "decoupled", arm, z)]
            rank = s.Ranking.from_logits(domain.labels, run.post(k, j).logits)
            ap = rank.unweighted()[0]
            for i, zi, w in links:
                observed[i, zi] += w * ap
            ranks.append((rank, links))
        for sl, weights in s.resamples(ds, dom, domain.labels):
            for rank, links in ranks:
                ap = rank.bootstrap_ap(weights)
                for i, _, w in links:
                    draws[i, sl] += w * ap / len(c.SEEDS)
    out = []
    for i, (where, measure, a, b, _) in enumerate(specs):
        lo, hi = np.quantile(draws[i], [0.025, 0.975])
        out.append(
            dict(
                stream=where,
                metric=measure,
                method=a,
                reference=b,
                estimate=float(observed[i].mean()),
                seed_std=float(observed[i].std(ddof=1)),
                **{f"seed_{z}": float(v) for z, v in zip(c.SEEDS, observed[i])},
                ci_low=float(lo),
                ci_high=float(hi),
                replicates=s.BOOTSTRAP_REPLICATES,
            )
        )
    return out


def calculations(s, root, project, data_dir, labels_dir, out, protocol, targets, lock):
    check_bundle(root, lock)
    c.need(
        c.digest(project / "scored/score_audit.json") == protocol["offline_phase1_audit_sha256"],
        "Original Phase-1 audit receipt differs",
    )
    c.need(c.build_targets(project) == targets, "Local Phase-1 receipts/target curves differ from prelock")
    audit = c.read(project / "scored/score_audit.json")
    data = {d: s.load_dataset(data_dir, labels_dir, d) for d in targets["datasets"]}
    for ds, d in data.items():
        c.need(
            d.labels_sha256 == audit["datasets"][ds]["test_labels_sha256"]
            and d.identity() == dict(dataset=ds, **targets["datasets"][ds]),
            "Dataset, label vault or split manifest differs",
        )
    roots = [project / f"seed_{z}" for z in c.SEEDS]
    calibration = s.load_lock(roots, data["p12"])
    c.need(
        calibration.lock_sha256 == targets["lambda_lock_sha256"] and calibration.lambda_cl == 100,
        "Phase-1 lock",
    )
    splits = split_receipts(data_dir)
    decisions, scale = check_decisions(root, targets, lock, splits)
    runs, drifts, updates, curvatures, counts = {}, [], [], [], collections.Counter()
    for stream, order in c.ORDERS.items():
        for z in c.SEEDS:
            for method in c.BASES + c.ARMS:
                key = s.RunKey(stream, "decoupled", method, z)
                ds = data[key.dataset]
                if method in c.BASES:
                    base = project / f"seed_{z}"
                    run = s.load_run(key, base, base / key.directory(), ds, calibration)
                    c.need(
                        run.record["source_sha256"] == targets["runs"][f"{stream}/{z}"]["source_sha256"],
                        "Baseline source",
                    )
                else:
                    run = new_run(
                        s,
                        root,
                        key,
                        ds,
                        targets,
                        lock,
                        decisions,
                        runs[s.RunKey(stream, "decoupled", "lwf", z)],
                        splits,
                    )
                    count = sum(len(b.logits) for b in run.blocks.values())
                    expected = sum(
                        len(ds.domains[order[b.domain_stage - 1]].ids) for b, _ in s.expected_blocks(key)
                    )
                    c.need(count == expected, "Sealed row coverage")
                    counts["expected"] += expected
                    counts["verified"] += count
                    for g in run.record["stages"][1:]:
                        fields = dict(stream=stream, seed=z, method=method, stage=g["stage"])
                        fit = g["fit"]
                        updates.append(
                            dict(
                                **fields,
                                update_seconds=g["update_seconds"],
                                peak_vram_mib=g["peak_bytes"] / 2**20,
                                best_epoch=fit["best_epoch"],
                                epochs_ran=fit["epochs_ran"],
                                penalty_to_bce=fit["best_epoch_penalty_to_bce"],
                                **fit["gradient_probe"],
                            )
                        )
                        if "curvature" in fit:
                            curvatures.append(dict(**fields, **fit["curvature"]))
                        for d in g["val_drift"]:
                            drifts.append(dict(**fields, **d))
                runs[key] = run
    # Paired/shuffled must use identical recipients for each curvature probe.
    for stream in c.ORDERS:
        for z in c.SEEDS:
            a, b = (runs[s.RunKey(stream, "decoupled", m, z)].record for m in ("paired", "shuffled"))
            for x, y in zip(a["stages"][1:], b["stages"][1:]):
                c.need(
                    x["fit"]["curvature"]["ids_sha256"] == y["fit"]["curvature"]["ids_sha256"],
                    "Probe pairing differs",
                )
    rows = [r for k, run in runs.items() for r in s.score_run(run, data[k.dataset])]
    stats = s.seed_summary(rows, s.PERFORMANCE_GROUP, (*s.METRICS, "bwt"), s.METRIC_COUNTS)
    contrasts = bootstrap(s, data, runs)
    endpoints = []
    for arm in c.BASES + c.ARMS:
        for seed in c.SEEDS:
            for dataset, streams in (("p12", ("p12",)), ("p19", ("p19_ab", "p19_ba"))):
                terms = []
                for stream in streams:
                    for j, domain_name in enumerate(c.ORDERS[stream], 1):
                        block = runs[s.RunKey(stream, "decoupled", arm, seed)].post(len(c.ORDERS[stream]), j)
                        terms.append(
                            s.Ranking.from_logits(
                                data[dataset].domains[domain_name].labels, block.logits
                            ).unweighted()[0]
                        )
                endpoints.append(
                    dict(dataset=dataset, method=arm, seed=seed, final_macro_ap=float(np.mean(terms)))
                )
    endpoint_summary = s.seed_summary(endpoints, ("dataset", "method"), ("final_macro_ap",))
    drift_stats = s.seed_summary(
        drifts, ("stream", "method", "stage", "domain", "acquisition_stage"), ("v_rms", "b_rms"), ("n",)
    )
    update_stats = s.seed_summary(
        updates, ("stream", "method", "stage"), ("update_seconds", "peak_vram_mib", "penalty_to_bce", "ratio")
    )
    for name, records in (
        ("metrics_by_seed", rows),
        ("metrics_summary", stats),
        ("bootstrap_contrasts", contrasts),
        ("scale_matching", scale),
        ("updates", updates),
        ("updates_summary", update_stats),
        ("curvature", curvatures),
        ("val_drift_by_seed", drifts),
        ("val_drift_summary", drift_stats),
        ("endpoints_by_seed", endpoints),
        ("endpoints_summary", endpoint_summary),
    ):
        s.save_csv(out / (name + ".csv"), records)

    def latex(text):
        return str(text).replace("_", r"\_")

    table = s.table(
        "Post-diagnostic paired contrasts in average precision.",
        "phase2-contrasts",
        "llllrrr",
        ["Stream", "Measure", "Method", "Reference", "Effect", "Lower 95\\%", "Upper 95\\%"],
        [
            [latex(r[k]) for k in ("stream", "metric", "method", "reference")]
            + [f"{r[k]:.5f}" for k in ("estimate", "ci_low", "ci_high")]
            for r in contrasts
        ],
    )
    (out / "contrasts.tex").write_text(table, encoding="utf-8")
    perf = s.table(
        "Final-stage performance across three seeds.",
        "phase2-final",
        "lllrrrr",
        ["Stream", "Method", "Scope", "AP", "AUROC", "ECE", "Brier"],
        [
            [latex(r[k]) for k in ("stream", "method", "scope")]
            + [s.format_pm(r[k + "_mean"], r[k + "_std"]) for k in s.METRICS]
            for r in stats
            if r["stage"] == len(c.ORDERS[r["stream"]]) and r["scope"] in ("retained_macro", "post_update")
        ],
    )
    (out / "performance.tex").write_text(perf, encoding="utf-8")
    main, mechanism = contrasts[:2]

    def drift(arm):
        return float(
            np.mean([r["v_rms"] for r in drifts if r["stream"].startswith("p19") and r["method"] == arm])
        )

    favorable = drift("paired") < drift("shuffled")
    c.save(
        out / "phase2_score_audit.json",
        dict(
            status="complete",
            protocol_sha256=lock,
            bundle_manifest_sha256=c.digest(root / "bundle_manifest.json"),
            phase1_audit_sha256=c.digest(project / "scored/score_audit.json"),
            n_phase2_runs=27,
            n_locked_baselines=len(runs) - 27,
            missing_prediction_rows=counts["expected"] - counts["verified"],
            extra_prediction_rows=0,
            verified_prediction_rows=counts["verified"],
            expected_prediction_rows=counts["expected"],
            seeds=list(c.SEEDS),
            replicates=s.BOOTSTRAP_REPLICATES,
            resampling="common within dataset, domain and outcome",
            scale_matched_stages=sum(d["matched"] for d in decisions.values()),
            scale_total_stages=len(decisions),
            primary_positive_lower_bound=main["ci_low"] > 0,
            paired_beats_shuffle_lower_bound=mechanism["ci_low"] > 0,
            smaller_prior_val_value_drift=favorable,
            mechanism_criteria_met=bool(main["ci_low"] > 0 and mechanism["ci_low"] > 0 and favorable),
            outputs={f.name: c.receipt(f) for f in sorted(out.iterdir()) if f.is_file()},
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project_dir", type=Path, default=c.HERE.parent)
    p.add_argument(
        "--inputs", type=Path, required=True, help="phase2_scored_inputs.zip or its extracted root"
    )
    p.add_argument("--data_dir", type=Path)
    p.add_argument("--labels_dir", type=Path)
    p.add_argument("--out_dir", type=Path)
    a = p.parse_args(argv)
    project = a.project_dir.resolve()
    out = (a.out_dir or project / "phase2_results/phase2_scored").resolve()
    c.need(out.name == "phase2_scored", "Use a separate phase2_scored directory")
    for locked in ("scored", "processed", "processed_test_labels", *(f"seed_{s}" for s in c.SEEDS)):
        c.need(not out.is_relative_to((project / locked).resolve()), "Output overlaps a locked directory")
    protocol, targets, lock = c.locks(offline=True)
    sys.path.insert(0, str(project))
    import score_results as s

    c.need(
        Path(s.__file__).resolve() == project / "score_results.py"
        and c.digest(s.__file__) == protocol["offline_phase1_scorer_sha256"],
        "Wrong lightweight Phase-1 scorer",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        inputs(a.inputs.resolve()) as root,
        tempfile.TemporaryDirectory(dir=out.parent, prefix=".phase2-score-") as tmp,
    ):
        staged = Path(tmp) / "phase2_scored"
        staged.mkdir()
        calculations(
            s,
            root,
            project,
            a.data_dir or project / "processed",
            a.labels_dir or project / "processed_test_labels",
            staged,
            protocol,
            targets,
            lock,
        )
        if out.exists():
            c.need(
                {p.name: c.digest(p) for p in out.iterdir() if p.is_file()}
                == {p.name: c.digest(p) for p in staged.iterdir()},
                "Existing scores differ; refusing to replace them",
            )
        else:
            os.rename(staged, out)
    print(out / "phase2_score_audit.json")


if __name__ == "__main__":
    main()
