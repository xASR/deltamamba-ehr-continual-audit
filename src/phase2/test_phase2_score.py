"""End-to-end CPU scoring on invented patients and receipts in a temporary directory."""

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase2_common as c
import phase2_run as runner
import score_phase2 as ext
from test_phase2 import score, synthetic_dataset


def token(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def fake_predictions(folder, key, ds):
    rows = []
    for item, model_stage in score.expected_blocks(key):
        domain_id = key.order[item.domain_stage - 1]
        domain = ds.domains[domain_id]
        tag = "identical-source" if model_stage == 1 else key.method
        rng = np.random.default_rng(int(token(key.seed, key.stream, tag, model_stage, domain_id)[:16], 16))
        logits = np.round(rng.normal(size=len(domain.ids)), 1).astype(np.float32)
        rows.append(
            dict(
                record_id=domain.ids,
                domain_id=np.repeat(domain_id, len(logits)),
                phase=np.repeat(item.phase, len(logits)),
                receiver_method=np.repeat("", len(logits)),
                theta_donor_method=np.repeat("", len(logits)),
                stage=np.full(len(logits), item.stage),
                domain_stage=np.full(len(logits), item.domain_stage),
                model_stage=np.full(len(logits), model_stage),
                measurements_per_hour=domain.densities,
                logits=logits,
                probabilities=(1 / (1 + np.exp(-logits.astype(float)))).astype(np.float32),
            )
        )
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "predictions.npz",
        schema_version=1,
        manifest_sha256=ds.manifest_sha256,
        **key.columns(),
        **{name: np.concatenate([r[name] for r in rows]) for name in rows[0]},
    )
    return c.receipt(folder / "predictions.npz")


def fake_archives(project, data):
    fingerprint = token("synthetic archived code")
    lock = dict(
        schema_version=1,
        kind="validation_lambda_calibration",
        lambda_cl=100,
        source_fit=dict(max_epochs=25),
        identity=dict(
            schema_version=1,
            **data["p12"].identity(),
            stream="p12",
            timing="decoupled",
            order=list(c.ORDERS["p12"]),
            pilot=False,
            code_sha256=fingerprint,
        ),
        trials=[
            dict(method=m, lambda_cl=g, fit=dict(max_epochs=15))
            for m in ("ewc", "sgfc")
            for g in score.LAMBDA_GRID
        ],
    )
    tables = {}
    for stream, order in c.ORDERS.items():
        ds = data[stream[:3]]
        rates = np.full((2 * ds.channel_count, 8), 0.1)
        grid = np.array(score.DECAY_GRID[ds.name])
        curve = np.exp(-grid[:, None, None] * rates)
        snap = dict(
            units="hours",
            formula="exp(-rate * step)",
            grid=grid.tolist(),
            rates=rates.tolist(),
            mean=curve.mean(axis=(1, 2)).tolist(),
            p10=np.quantile(curve, 0.1, axis=(1, 2)).tolist(),
            p90=np.quantile(curve, 0.9, axis=(1, 2)).tolist(),
        )
        for seed in c.SEEDS:
            base = project / f"seed_{seed}"
            c.save(base / "lambda_lock.json", lock)
            lambda_hash = c.digest(base / "lambda_lock.json")
            for method in c.BASES:
                key = score.RunKey(stream, "decoupled", method, seed)
                dest = base / key.directory()
                predictions = fake_predictions(dest, key, ds)
                receipt = dict(
                    schema_version=1,
                    status="complete",
                    source_sha256=token(stream, seed, "source"),
                    identity=dict(
                        schema_version=1,
                        **ds.identity(),
                        stream=stream,
                        timing="decoupled",
                        method=method,
                        seed=seed,
                        order=list(order),
                        pilot=False,
                        code_sha256=fingerprint,
                        lambda_cl=100.0,
                        lambda_lock_sha256=lambda_hash,
                    ),
                    density_cutpoints=ds.domains[order[0]].train_cutpoints.tolist(),
                    density_reference="Source training records",
                    decay_curves=[dict(stage=i, **snap) for i in range(1, len(order) + 1)],
                    artifacts={
                        "predictions.npz": predictions,
                        "final.pt": dict(bytes=42, sha256=token(stream, seed, method)),
                    },
                    stages=[
                        dict(
                            domain_id=d,
                            stage=k,
                            fit=dict(
                                history=[dict(val_penalty_to_bce=0.1)] * 6,
                                best_epoch=1,
                                best_epoch_penalty_to_bce=0.1,
                            ),
                        )
                        for k, d in enumerate(order, 1)
                    ],
                )
                c.save(dest / "metrics.json", receipt)
                if ds.name == "p19" and method == "lwf":
                    tables[stream, method, seed] = score.load_blocks(dest / "predictions.npz", key, ds)
    c.save(
        project / "scored/score_audit.json",
        dict(
            status="complete",
            missing_prediction_rows=0,
            n_training_runs=279,
            n_rate_swap_runs=9,
            code_sha256=fingerprint,
            lambda_lock_sha256=lambda_hash,
            datasets={
                name: dict(**ds.identity(), test_labels_sha256=ds.labels_sha256) for name, ds in data.items()
            },
        ),
    )
    return tables


def fake_new(root, data, targets, lock, split, tables):
    for stream, order in c.ORDERS.items():
        ds = data[stream[:3]]
        parents = {z: targets["runs"][f"{stream}/{z}"]["source_sha256"] for z in c.SEEDS}
        decisions = {}
        for k in range(2, len(order) + 1):
            rows = []
            for coef in c.GRID:
                trial = {}
                for z in c.SEEDS:
                    grad = dict(
                        ids_sha256=split[stream, z, k]["probe"],
                        n=64,
                        ratio=0.25,
                        bce_norm=2.0,
                        regularizer_norm=0.5,
                    )
                    trial[str(z)] = dict(
                        finite=True,
                        history=[coef / 1e4] * 6,
                        best_epoch=1,
                        parent_sha256=parents[z],
                        state_sha256=token(stream, k, z, coef),
                        gradient_probe=grad,
                    )
                rows.append(c.evaluate_candidate(coef, trial, targets, stream, k))
            choice, matched = c.choose(rows)
            assert (choice, matched) == (1000.0, True)
            dec = dict(
                protocol_sha256=lock,
                stream=stream,
                stage=k,
                candidates=rows,
                selected_lambda=choice,
                matched=matched,
            )
            dp = c.decision_path(root, stream, k)
            c.save(dp, dec)
            selected = next(row for row in rows if row["coef"] == choice)
            decisions[k] = (choice, c.digest(dp), selected)
            parents = {z: selected["seeds"][str(z)]["state_sha256"] for z in c.SEEDS}
        for z in c.SEEDS:
            for arm in c.ARMS:
                key = score.RunKey(stream, "decoupled", arm, z)
                folder = c.run_dir(root, stream, z, arm)
                file = fake_predictions(folder, key, ds)
                parent = targets["runs"][f"{stream}/{z}"]["source_sha256"]
                stages = [dict(domain=order[0], stage=1, checkpoint_sha256=parent)]
                for k in range(2, len(order) + 1):
                    choice, signature, sel = decisions[k]
                    picked = sel["seeds"][str(z)]
                    fit = dict(
                        history=[
                            dict(epoch=i, val={"auprc": 0.5}, val_penalty_to_bce=x)
                            for i, x in enumerate(picked["history"], 1)
                        ],
                        best_epoch=1,
                        epochs_ran=6,
                        best_epoch_penalty_to_bce=picked["history"][0],
                        gradient_probe=picked["gradient_probe"],
                    )
                    g = dict(
                        domain=order[k - 1],
                        stage=k,
                        parent_sha256=parent,
                        update_seconds=1.0,
                        peak_bytes=256,
                        fit=fit,
                        val_drift=[],
                    )
                    if arm == "sgfc_matched":
                        parent = picked["state_sha256"]
                        g.update(decision_sha256=signature, lambda_cl=choice)
                    else:
                        parent = token(stream, z, arm, k)
                        fit["curvature"] = dict(
                            C_f=2.0, C_q=0.25, coefficient=8.0, n=64, ids_sha256=split[stream, z, k]["probe"]
                        )
                        if arm == "shuffled":
                            fit.update(
                                {
                                    name: split[stream, z, k][name]
                                    for name in ("train_donors_sha256", "val_donors_sha256")
                                }
                            )
                        g["val_drift"] = [
                            dict(
                                domain=d,
                                acquisition_stage=j,
                                n=split[stream, z, j]["n_val"],
                                b_rms=0.02,
                                v_rms=0.01 if arm == "paired" else 0.02,
                            )
                            for j, d in enumerate(order[: k - 1], 1)
                        ]
                    g["checkpoint_sha256"] = parent
                    stages.append(g)
                c.save(
                    folder / "metrics.json",
                    dict(
                        schema=1,
                        status="complete",
                        source_origin="mounted",
                        identity=c.identity(stream, z, arm, targets, lock),
                        stages=stages,
                        artifacts={"predictions.npz": file},
                    ),
                )
                if ds.name == "p19" and arm == "paired":
                    tables[stream, arm, z] = score.load_blocks(folder / "predictions.npz", key, ds)


def independent_ap(y, logits, weights):
    result = np.zeros(len(weights))
    n_pos = weights @ y
    for level in np.unique(logits):
        above = logits >= level
        pos_at = (logits == level) & (y == 1)
        tp = weights @ (above * (y == 1))
        total = weights @ above
        result += (
            (weights @ pos_at) / n_pos * np.divide(tp, total, out=np.zeros_like(result), where=total != 0)
        )
    return result


class OfflineTests(unittest.TestCase):
    def test_all_27_receipts_cpu_score_paired_bootstrap_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            for name in ("p12", "p19"):
                synthetic_dataset(project, name)
            dataset = {
                name: score.load_dataset(project / "processed", project / "processed_test_labels", name)
                for name in ("p12", "p19")
            }
            tables = fake_archives(project, dataset)
            targets = c.build_targets(project)
            code = project / "phase2"
            c.save(code / "phase1_targets.json", targets)
            protocol = {"offline_phase1_audit_sha256": c.digest(project / "scored/score_audit.json")}
            c.save(code / "phase2_protocol.json", protocol)
            lock = c.digest(code / "phase2_protocol.json")
            bundle = project / "gpu"
            for name in ("phase1_targets.json", "phase2_protocol.json"):
                c.atomic(bundle / name, lambda f: f.write((code / name).read_bytes()))
            fake_new(bundle, dataset, targets, lock, ext.split_receipts(project / "processed"), tables)
            runner.bundle(bundle, lock)
            out = project / "out"
            out.mkdir()
            with patch.object(c, "HERE", code), ext.inputs(bundle / "phase2_scored_inputs.zip") as restored:
                ext.calculations(
                    score,
                    restored,
                    project,
                    project / "processed",
                    project / "processed_test_labels",
                    out,
                    protocol,
                    targets,
                    lock,
                )
                bad = c.run_dir(restored, "p19_ab", 11, "paired") / "predictions.npz"
                with bad.open("ab") as f:
                    f.write(b"tamper")
                with self.assertRaisesRegex(ValueError, "Bundle receipt mismatch"):
                    ext.check_bundle(restored, lock)
            audit = c.read(out / "phase2_score_audit.json")
            self.assertEqual(
                (
                    audit["n_phase2_runs"],
                    audit["n_locked_baselines"],
                    audit["missing_prediction_rows"],
                    audit["verified_prediction_rows"],
                    audit["scale_matched_stages"],
                ),
                (27, 45, 0, 1512, 5),
            )
            self.assertTrue(audit["smaller_prior_val_value_drift"])
            self.assertIn(r"\toprule", (out / "performance.tex").read_text())
            with (out / "bootstrap_contrasts.csv").open() as f:
                main = next(csv.DictReader(f))
            self.assertEqual(
                (main["method"], main["reference"], int(main["replicates"])), ("paired", "lwf", 2000)
            )
            # Independent AP definition, one weight draw for a hospital across both directions and every seed.
            difference = np.zeros(2001)
            for domain, dom in dataset["p19"].domains.items():
                weights = np.vstack(
                    [np.ones((1, len(dom.ids)), int)]
                    + [w for _, w in score.resamples("p19", domain, dom.labels)]
                )
                for stream in ("p19_ab", "p19_ba"):
                    j = c.ORDERS[stream].index(domain) + 1
                    for seed in c.SEEDS:
                        for arm, sign in (("paired", 1), ("lwf", -1)):
                            logits = tables[stream, arm, seed][score.BlockKey("post", 2, j)].logits
                            difference += sign * independent_ap(dom.labels, logits, weights) / 12
            np.testing.assert_allclose(
                [float(main[k]) for k in ("estimate", "ci_low", "ci_high")],
                [difference[0], *np.quantile(difference[1:], [0.025, 0.975])],
                rtol=1e-9,
                atol=1e-12,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
