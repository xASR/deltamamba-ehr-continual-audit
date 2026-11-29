"""Score verified transplant logits on VAL, then optionally on the offline sealed test labels."""

from __future__ import annotations

import argparse
import csv
from io import BytesIO, StringIO
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

import transplant_common as c


def contrast_terms():
    """Linear maps from the eight factorial cells and two w_o controls to AP contrasts."""
    n = len(c.CONFIGS)
    basis = dict(zip(c.CONFIGS, np.eye(n), strict=True))
    terms = {("endpoint", "sgfc_minus_ewc"): basis["111"] - basis["000"]}
    coded = 2 * np.asarray([list(map(int, row)) for row in c.FACTORIAL], dtype=np.float64) - 1
    factors = "HPT"
    for degree in (1, 2, 3):
        for block in combinations(range(3), degree):
            term = "".join(factors[i] for i in block)
            terms["main_effect" if degree == 1 else "interaction", term] = np.r_[
                2 * coded[:, block].prod(axis=1) / len(c.FACTORIAL), 0.0, 0.0
            ]
    for i, factor in enumerate(factors):
        weights = np.zeros(n)
        for config in c.FACTORIAL:
            if config[i] == "0":
                size = config.count("1")
                weight = math.factorial(size) * math.factorial(2 - size) / math.factorial(3)
                donor = config[:i] + "1" + config[i + 1 :]
                weights += weight * (basis[donor] - basis[config])
        terms["shapley", factor] = weights
    e, s = "ewc_plus_sgfc_wo", "sgfc_plus_ewc_wo"
    terms.update(
        {
            ("w_o_control", "w_o_sgfc_in_ewc_context"): basis[e] - basis["000"],
            ("w_o_control", "w_o_sgfc_in_sgfc_context"): basis["111"] - basis[s],
            ("w_o_control", "other_P_sgfc_at_ewc_H_T"): basis["010"] - basis[e],
            ("w_o_control", "other_P_sgfc_at_sgfc_H_T"): basis[s] - basis["101"],
        }
    )
    return terms


def cohort_metadata(p, project, score):
    cohorts = {}
    for dataset, expected in p["phase1_datasets"].items():
        path = project / "processed" / f"{dataset}.npz"
        c.need(c.digest(path) == expected["artifact_sha256"], f"Wrong input artifact: {path}")
        with np.load(path, allow_pickle=False) as f:
            ids, domains, splits, outcome = (f[k] for k in ("record_id", "domain_id", "split", "outcome"))
            c.need(
                str(f["dataset"]) == dataset
                and score.split_manifest(dataset, ids, f["release_partition"], domains, splits)
                == expected["manifest_sha256"],
                "Cohort manifest mismatch",
            )
        c.need(np.all(outcome[splits == "test"] == -1), "Test outcome sentinel changed")
        cohorts[dataset] = (ids, domains, splits, outcome)
    return cohorts


def read_bundle(path, protocol, lock, cohorts):
    records = {}
    with ZipFile(path) as zipfile, np.load(c.HERE / "logit_references.npz", allow_pickle=False) as references:
        names = zipfile.namelist()
        c.need(
            len(names) == len(set(names)) and set(names) == c.archive_names(), "Wrong output ZIP inventory"
        )
        raw_manifest = zipfile.read("manifest.json")
        manifest = json.loads(raw_manifest)
        expected = {
            "schema": 1,
            "status": "complete",
            "protocol_sha256": lock,
            "configurations": list(c.CONFIGS),
            "phase_order": list(c.SPLITS),
            "n_pairs": 9,
            "n_checkpoints": 18,
            "n_configurations_total": 90,
            "sealed_test_labels_read": False,
        }
        c.need(all(manifest.get(key) == value for key, value in expected.items()), "Wrong GPU manifest")
        c.need(
            set(manifest["pairs"]) == set(protocol["phase1_pairs"])
            and set(manifest["artifacts"]) == set(names) - {"manifest.json"},
            "Incomplete manifest",
        )
        p = zipfile.read("transplant_protocol.json")
        c.need(
            c.byte_receipt(p) == manifest["artifacts"]["transplant_protocol.json"]
            and c.byte_receipt(p)["sha256"] == lock,
            "GPU protocol differs from local lock",
        )
        for stream, seed in c.PAIRS:
            pair = c.pair_name(stream, seed)
            info = manifest["pairs"][pair]
            locked = protocol["phase1_pairs"][pair]
            c.need(
                info["source_sha256"] == locked["source_sha256"]
                and info["checkpoint_receipts"] == {m: locked[m]["checkpoint"] for m in c.LEVELS},
                f"{pair}: wrong checkpoint lineage",
            )
            name = c.prediction_name(stream, seed)
            raw = zipfile.read(name)
            c.need(c.byte_receipt(raw) == manifest["artifacts"][name], f"Prediction receipt differs: {name}")
            dataset, order = c.STREAMS[stream]
            ids, dom, cohort_split, _ = cohorts[dataset]
            with np.load(BytesIO(raw), allow_pickle=False) as data:
                required = {
                    "domains",
                    *(f"{split}_{field}" for split in c.SPLITS for field in ("logits", "ids", "offsets")),
                }
                c.need(
                    set(data.files) == required and np.array_equal(data["domains"], order[:-1]),
                    f"{pair}: prediction schema or domains",
                )
                record = {field: data[field] for field in required - {"domains"}}
            for split in c.SPLITS:
                blocks = [
                    c.indices_and_ids(ids, dom, cohort_split, domain, split)[1] for domain in order[:-1]
                ]
                offsets = np.cumsum([0, *map(len, blocks)])
                logits = record[f"{split}_logits"]
                c.need(
                    np.array_equal(record[f"{split}_offsets"], offsets)
                    and np.array_equal(record[f"{split}_ids"], np.concatenate(blocks))
                    and logits.shape == (len(c.CONFIGS), offsets[-1])
                    and logits.dtype == np.float32
                    and np.isfinite(logits).all(),
                    f"{pair}: missing, extra, invalid or misordered {split} predictions",
                )
            rerun = c.test_reference_checks(
                stream, seed, record["test_logits"], record["test_offsets"], references
            )
            for label, r in rerun.items():
                saved = info["logit_reference_checks"][label]
                c.need(
                    r["rows"] == saved["rows"]
                    and r["bitwise_equal"] == saved["bitwise_equal"]
                    and all(
                        math.isclose(r[k], saved[k], rel_tol=1e-12)
                        for k in ("max_abs_error", "max_error_over_tolerance")
                    ),
                    f"{pair}: logit proof differs from independent verification ({label})",
                )
            records[stream, seed] = record
    return records, manifest


def archived_receipts(protocol, project):
    records = {}
    for stream, seed in c.PAIRS:
        root = project / f"seed_{seed}"
        expected = protocol["phase1_pairs"][c.pair_name(stream, seed)]
        c.need(
            c.digest(root / "lambda_lock.json") == protocol["lambda_lock_sha256"],
            "Phase-1 lambda lock changed",
        )
        for method in (*c.LEVELS, "rate_swap"):
            folder = root / c.original_run(stream, seed, method)
            path = folder / "metrics.json"
            pinned = expected[method]
            c.need(c.digest(path) == pinned["metrics_sha256"], f"Phase-1 receipt changed: {path}")
            record = c.read_json(path)
            c.need(
                record["status"] == "complete"
                and record["identity"] == pinned["identity"]
                and record["source_sha256"] == expected["source_sha256"]
                and record["artifacts"]["predictions.npz"] == pinned["prediction_receipt"],
                f"Phase-1 lineage or status changed: {path}",
            )
            records[stream, seed, method] = record
    return records


def acquisition_val(receipts, stream, seed, j, domain):
    acquired = []
    for method in c.LEVELS:
        row = receipts[stream, seed, method]["stages"][j - 1]
        value = row["val_after"]["auprc"]
        c.need(row["stage"] == j and row["domain_id"] == domain and 0 <= value <= 1, "Wrong archived VAL AP")
        acquired.append(value)
    if j == 1:
        c.need(acquired[0] == acquired[1], "Acquisition checkpoints disagree at the common source")
    return acquired


def test_runs(score, project, protocol, audit, receipts):
    data = {}
    for ds, spec in protocol["phase1_datasets"].items():
        data[ds] = score.load_dataset(project / "processed", project / "processed_test_labels", ds)
        c.need(
            data[ds].identity() == dict(dataset=ds, **spec)
            and data[ds].labels_sha256 == audit["datasets"][ds]["test_labels_sha256"],
            f"Sealed scoring data differs: {ds}",
        )
    lock = score.load_lock([project / f"seed_{z}" for z in c.SEEDS], data["p12"])
    c.need(
        lock.lock_sha256 == protocol["lambda_lock_sha256"]
        and lock.code_sha256 == protocol["phase1_code_sha256"],
        "Wrong Phase-1 archive",
    )
    runs = {}
    for stream, seed in c.PAIRS:
        dataset = c.STREAMS[stream][0]
        root = project / f"seed_{seed}"
        for method in c.LEVELS:
            key = score.RunKey(stream, "decoupled", method, seed)
            run = score.load_run(key, root, root / key.directory(), data[dataset], lock)
            c.need(run.record == receipts[stream, seed, method], "Phase-1 archive changed during scoring")
            runs[stream, seed, method] = run
    return data, runs


def ap_grid(score, dataset, domain, labels, logits, acquisition_logits=None):
    """Return seed-by-cell AP and 2,000 paired draws of the seed-mean AP."""
    c.need(
        labels.ndim == 1 and np.isin(labels, (0, 1)).all() and 0 < labels.sum() < len(labels),
        "Each evaluated cohort needs both outcomes",
    )
    if acquisition_logits is not None:
        logits = np.concatenate((logits, acquisition_logits), axis=1)
    observed = np.zeros(logits.shape[:2])
    draws = np.zeros((logits.shape[1], score.BOOTSTRAP_REPLICATES))
    ranks = []
    for seed_i, seed_logits in enumerate(logits):
        for cell_i, values in enumerate(seed_logits):
            rank = score.Ranking.from_logits(labels, values)
            observed[seed_i, cell_i] = rank.unweighted()[0]
            ranks.append((cell_i, rank))
    for sl, weights in score.resamples(dataset, domain, labels):
        for cell_i, rank in ranks:
            draws[cell_i, sl] += rank.bootstrap_ap(weights) / logits.shape[0]
    return observed, draws


def statistic(values, draws):
    lo, hi = np.quantile(draws, (0.025, 0.975))
    return {
        "estimate": float(np.mean(values)),
        "seed_sd": float(np.std(values, ddof=1)),
        **{f"seed_{z}": float(v) for z, v in zip(c.SEEDS, values, strict=True)},
        "ci_low": float(lo),
        "ci_high": float(hi),
        "replicates": int(draws.size),
    }


def effects(rows, cells, terms, location, observed, draws):
    design = contrast_terms()
    endpoint = design["endpoint", "sgfc_minus_ewc"]
    shapley_sum = sum(design["shapley", name] for name in "HPT")
    odd_sum = sum(design["main_effect", name] for name in "HPT") + design["interaction", "HPT"]
    np.testing.assert_allclose(endpoint, shapley_sum, rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(endpoint, odd_sum)
    mean_cells = observed[:, : len(c.FACTORIAL)].mean(axis=0)
    total_ss = float(np.square(mean_cells - mean_cells.mean()).sum())
    for i, name in enumerate(c.CONFIGS):
        payload = statistic(observed[:, i], draws[i])
        cells.append(dict(location, configuration=name, **payload))
    for (kind, term), weights in design.items():
        payload = statistic(observed @ weights, weights @ draws)
        ss = (
            len(c.FACTORIAL) * (payload["estimate"] / 2) ** 2
            if kind in ("main_effect", "interaction")
            else None
        )
        row = dict(
            location,
            kind=kind,
            term=term,
            **payload,
            factorial_ss=ss,
            factorial_variation_fraction=ss / total_ss if ss is not None and total_ss > 0 else None,
        )
        rows.append(row)
    terms.append(dict(location, factorial_total_ss=total_ss, grand_mean_ap=float(mean_cells.mean())))


def bridge(rows, loc, observed, draws, acquisition, archived=None, acquisition_draws=None):
    gap = observed[:, c.CONFIGS.index("111")] - observed[:, c.CONFIGS.index("000")]
    old_gap = acquisition[:, 1] - acquisition[:, 0]
    bwt = gap - old_gap
    draw_gap = draws[c.CONFIGS.index("111")] - draws[c.CONFIGS.index("000")]
    bwt_ci = (
        (None, None)
        if acquisition_draws is None
        else np.quantile(draw_gap - (acquisition_draws[1] - acquisition_draws[0]), (0.025, 0.975))
    )
    for i, seed in enumerate(c.SEEDS):
        rows.append(
            dict(
                loc,
                row_type="seed",
                seed=seed,
                acquisition_ewc_ap=acquisition[i, 0],
                acquisition_sgfc_ap=acquisition[i, 1],
                acquisition_gap=old_gap[i],
                final_hybrid_gap=gap[i],
                bwt_gap_using_hybrid_final=bwt[i],
                archived_final_gap=None if archived is None else archived[i],
                archived_bwt_gap=None if archived is None else archived[i] - old_gap[i],
                bwt_gap_ci_low=None,
                bwt_gap_ci_high=None,
            )
        )
    rows.append(
        dict(
            loc,
            row_type="seed_mean",
            seed=None,
            acquisition_ewc_ap=float(acquisition[:, 0].mean()),
            acquisition_sgfc_ap=float(acquisition[:, 1].mean()),
            acquisition_gap=float(old_gap.mean()),
            final_hybrid_gap=float(gap.mean()),
            bwt_gap_using_hybrid_final=float(bwt.mean()),
            archived_final_gap=None if archived is None else float(archived.mean()),
            archived_bwt_gap=None if archived is None else float((archived - old_gap).mean()),
            bwt_gap_ci_low=bwt_ci[0],
            bwt_gap_ci_high=bwt_ci[1],
        )
    )


def score_split(score, split, predictions, cohorts, receipts, original_data=None, original_runs=None):
    effect_rows, cell_rows, anova_totals, bridge_rows = [], [], [], []
    for stream, (dataset, order) in c.STREAMS.items():
        ids, domains, split_names, outcomes = cohorts[dataset]
        loc = dict(
            stream=stream,
            dataset=dataset,
            split="val" if split == "val" else "test_descriptive",
            final_stage=len(order),
        )
        panels = []
        for j, domain in enumerate(order[:-1], 1):
            idx, found = c.indices_and_ids(ids, domains, split_names, domain, split)
            labels = outcomes[idx]
            acquisition, acquisition_logits, archived = [], None, None
            if split == "val":
                acquisition = [acquisition_val(receipts, stream, z, j, domain) for z in c.SEEDS]
            else:
                reference = original_data[dataset].domains[domain]
                c.need(np.array_equal(reference.ids, found), f"Test vault ID mismatch in {dataset}/{domain}")
                labels = reference.labels
                acquisition_logits = np.asarray(
                    [[original_runs[stream, z, m].post(j, j).logits for m in c.LEVELS] for z in c.SEEDS]
                )
                archived = np.asarray(
                    [
                        score.Ranking.from_logits(
                            labels, original_runs[stream, z, "sgfc"].post(len(order), j).logits
                        ).unweighted()[0]
                        - score.Ranking.from_logits(
                            labels, original_runs[stream, z, "ewc"].post(len(order), j).logits
                        ).unweighted()[0]
                        for z in c.SEEDS
                    ]
                )
            logits = []
            for seed in c.SEEDS:
                record = predictions[stream, seed]
                start, stop = record[f"{split}_offsets"][j - 1 : j + 1]
                logits.append(record[f"{split}_logits"][:, start:stop])
            aps, draws = ap_grid(score, dataset, domain, labels, np.asarray(logits), acquisition_logits)
            if split == "test":
                acquisition = aps[:, -2:]
            take = len(c.CONFIGS)
            snapshot = (
                aps[:, :take],
                draws[:take],
                np.asarray(acquisition),
                archived,
                None if split == "val" else draws[-2:],
            )
            panels.append(snapshot)
            where = dict(
                loc, domain=domain, scope="prior_domain", n_records=len(labels), n_positive=int(labels.sum())
            )
            effects(effect_rows, cell_rows, anova_totals, where, *snapshot[:2])
            bridge(bridge_rows, where, *snapshot)
        macro = [np.mean(part, axis=0) if part[0] is not None else None for part in zip(*panels, strict=True)]
        where = dict(loc, domain="", scope="prior_macro", n_records=None, n_positive=None)
        effects(effect_rows, cell_rows, anova_totals, where, *macro[:2])
        bridge(bridge_rows, where, *macro)
    return {
        "effects.csv": effect_rows,
        "cell_ap.csv": cell_rows,
        "anova_totals.csv": anova_totals,
        "acquisition_bridge.csv": bridge_rows,
    }


def commit_split(out_dir, split, outputs, metadata):
    folder = out_dir / split
    manifest = {}
    payloads = {}
    for filename, rows in outputs.items():
        result = StringIO(newline="")
        writer = csv.DictWriter(result, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        raw = result.getvalue().encode("utf-8")
        manifest[filename] = dict(c.byte_receipt(raw), rows=len(rows))
        payloads[filename] = raw
    meta = c.json_bytes(dict(metadata, status="complete", split=split, artifacts=manifest))
    payloads["score_audit.json"] = meta
    for name, raw in payloads.items():
        path = folder / name
        if path.is_file():
            c.need(path.read_bytes() == raw, f"Existing committed score differs: {path}")
        else:
            c.atomic_write(path, lambda f: f.write(raw))
    print(f"Complete: {folder}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_dir", type=Path, default=c.HERE.parent)
    parser.add_argument("--inputs", type=Path, required=True, help="Kaggle transplant_scored_inputs.zip")
    parser.add_argument("--out_dir", type=Path, default=c.HERE / "scored")
    parser.add_argument(
        "--val_only", action="store_true", help="Commit VAL tables without accessing test outcomes"
    )
    parser.add_argument("--expect_protocol_sha256")
    args = parser.parse_args(argv)
    project, out_dir = args.project_dir.resolve(), args.out_dir.resolve()
    c.need(out_dir.is_relative_to(c.HERE) and out_dir != c.HERE, "Output belongs under transplant/")
    protocol, lock = c.load_protocol(expected_sha=args.expect_protocol_sha256, offline=True)
    audit_path = project / "scored/score_audit.json"
    scorer_path = project / "score_results.py"
    c.need(
        c.digest(audit_path) == protocol["offline_phase1_audit_sha256"]
        and c.digest(scorer_path) == protocol["offline_phase1_scorer_sha256"],
        "Phase-1 scoring lock differs",
    )
    audit = c.read_json(audit_path)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(project))
    import score_results as score

    c.need(
        Path(score.__file__).resolve() == scorer_path and score.BOOTSTRAP_REPLICATES == 2000,
        "Wrong paired scorer",
    )
    cohorts = cohort_metadata(protocol, project, score)
    predictions, manifest = read_bundle(args.inputs, protocol, lock, cohorts)
    receipts = archived_receipts(protocol, project)
    metadata = {
        "protocol_sha256": lock,
        "input_sha256": c.digest(args.inputs),
        "n_checkpoints": manifest["n_checkpoints"],
        "n_configurations": manifest["n_configurations_total"],
        "missing_or_extra_prediction_rows": 0,
        "resampling": "Stratified by patient outcome within dataset/domain, shared across alleles and fixed seeds",
    }
    val = score_split(score, "val", predictions, cohorts, receipts)
    commit_split(
        out_dir,
        "val",
        val,
        dict(
            metadata,
            interpretation="VAL-first mechanism diagnostic",
            acquisition_ap="archived acquisition VAL checkpoints, scalar AP only",
            sealed_test_labels_read=False,
        ),
    )
    if not args.val_only:
        data, runs = test_runs(score, project, protocol, audit, receipts)
        test = score_split(score, "test", predictions, cohorts, receipts, data, runs)
        commit_split(
            out_dir,
            "test_descriptive",
            test,
            dict(
                metadata,
                interpretation="descriptive retrospective test diagnostic",
                acquisition_ap="recomputed from archived acquisition logits",
                sealed_test_labels_read=True,
            ),
        )


if __name__ == "__main__":
    main()
