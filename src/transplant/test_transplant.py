"""Synthetic CPU checks. No project test labels or trained checkpoints are required."""

import copy
from itertools import permutations
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import run_transplant as runner
import score_transplant as scorer
import transplant_common as c

CODE = Path(os.environ.get("PHASE1_CODE_DIR", c.HERE.parent.parent / "work/phase2_locked_imports")).resolve()
sys.path.insert(0, str(CODE))
import models
import torch

sys.path.insert(0, str(c.HERE.parent))
import score_results as phase1


def dummy_model():
    model = models.DeltaMamba(3, "decoupled")
    model.set_update_mode("adapter")
    return model.eval()


def make_batch():
    observed = torch.rand(4, 5, 3) > 0.25
    return models.TemporalBatch(
        torch.randn(4, 5, 3).masked_fill(~observed, 0.0),
        observed,
        torch.arange(1, 6, dtype=torch.float32).expand(4, 5),
        torch.ones(4, 5, dtype=torch.bool),
        torch.randn(4, 2),
        torch.ones(4, 2, dtype=torch.bool),
        torch.full((4,), 12.0),
    )


class TensorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        torch.set_num_threads(2)
        self.ewc = dummy_model()
        self.sgfc = copy.deepcopy(self.ewc)
        with torch.no_grad():
            for model in (self.ewc, self.sgfc):
                for p in model.parameters():
                    if p.requires_grad:
                        p.add_(torch.randn_like(p) * 0.05)
        self.receiver = copy.deepcopy(self.ewc)
        scaler = {"x": torch.zeros(3), "static": 1.0}
        self.endpoints = tuple(
            dict(model=copy.deepcopy(m.state_dict()), source_sha256="source", scaler=scaler)
            for m in (self.ewc, self.sgfc)
        )
        self.batch = make_batch()

    def test_partition_and_reconstruction(self):
        groups, wo = runner.verify_pair(torch, self.receiver, *self.endpoints)
        self.assertEqual([len(groups[k]) for k in "HPT"], [6, 8, 2])
        self.assertEqual(set(wo), {"bank.left.w_o", "bank.right.w_o"})
        names = list(groups["H"] + groups["P"] + groups["T"])
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(set(names), {k for k, v in self.receiver.named_parameters() if v.requires_grad})
        states = tuple(cp["model"] for cp in self.endpoints)
        with torch.inference_mode():
            donor_models = (self.ewc, self.sgfc)
            for config in c.CONFIGS:
                runner.install_configuration(torch, self.receiver, states, groups, wo, config)
                if config in c.FACTORIAL:
                    h, p, t = map(int, config)
                    out_owner = p
                else:
                    h = p = t = int(config == "sgfc_plus_ewc_wo")
                    out_owner = 1 - p
                for key, param in self.receiver.readout_parameters().items():
                    self.assertTrue(torch.equal(param, donor_models[h].readout_parameters()[key]))
                effective = self.receiver.effective_projections()
                for key in ("theta", *c.PROJECTIONS):
                    owner = t if key == "theta" else out_owner if key == "w_o" else p
                    self.assertTrue(
                        torch.equal(effective[key], donor_models[owner].effective_projections()[key])
                    )
                if config in ("000", "111"):
                    self.assertTrue(torch.equal(self.receiver(self.batch), donor_models[h](self.batch)))
                if config in ("001", "110"):
                    alt = donor_models[h](
                        self.batch, theta_override=donor_models[t].effective_projections()["theta"]
                    )
                    self.assertTrue(torch.equal(self.receiver(self.batch), alt))

    def test_changed_frozen_tensor_scaler_or_missing_partition_rejected(self):
        bad = copy.deepcopy(self.endpoints[1])
        bad["model"]["bank.base.w_o"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "shared bank.base.w_o"):
            runner.verify_pair(torch, self.receiver, self.endpoints[0], bad)
        bad = copy.deepcopy(self.endpoints[1])
        bad["scaler"]["x"][0] += 1
        with self.assertRaisesRegex(ValueError, "source scaler"):
            runner.verify_pair(torch, self.receiver, self.endpoints[0], bad)
        self.receiver.head[0].weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "partition"):
            runner.tensor_partition(self.receiver)

    def test_logit_tolerance(self):
        x = np.array([-4.0, 0, 0.5], dtype=np.float32)
        self.assertTrue(c.require_close(x, x.copy(), "test")["bitwise_equal"])
        y = x.copy()
        y[1] = c.ATOL / 2
        self.assertLess(c.require_close(y, x, "test")["max_error_over_tolerance"], 1)
        y[1] = c.ATOL * 2
        with self.assertRaisesRegex(ValueError, "FP32 bound"):
            c.require_close(y, x, "test")


class ScoreTests(unittest.TestCase):
    def test_factorial_coefficients_and_shapley_match_known_polynomial(self):
        coeff = {"H": 2.0, "P": 3.0, "T": 4.0, "HP": 5.0, "HT": 6.0, "PT": 7.0, "HPT": 9.0}
        values = {}
        for config in c.FACTORIAL:
            levels = {f: 2 * int(level) - 1 for f, level in zip("HPT", config, strict=True)}
            values[config] = 10.0 + sum(b * np.prod([levels[f] for f in term]) for term, b in coeff.items())
        values["ewc_plus_sgfc_wo"] = values["000"] + 2.5
        values["sgfc_plus_ewc_wo"] = values["111"] - 3.5
        cell = np.array([values[x] for x in c.CONFIGS])
        terms = scorer.contrast_terms()
        for factor, b in coeff.items():
            kind = "main_effect" if len(factor) == 1 else "interaction"
            self.assertAlmostEqual(terms[kind, factor] @ cell, 2 * b)
        exact = dict.fromkeys("HPT", 0.0)
        for ordering in permutations(range(3)):
            selected = ["0"] * 3
            for i in ordering:
                prior = values["".join(selected)]
                selected[i] = "1"
                exact["HPT"[i]] += (values["".join(selected)] - prior) / 6
        for factor, effect in exact.items():
            self.assertAlmostEqual(terms["shapley", factor] @ cell, effect)
        self.assertAlmostEqual(sum(exact.values()), values["111"] - values["000"])
        self.assertAlmostEqual(terms["w_o_control", "w_o_sgfc_in_ewc_context"] @ cell, 2.5)
        self.assertAlmostEqual(terms["w_o_control", "w_o_sgfc_in_sgfc_context"] @ cell, 3.5)

    def test_paired_ap_with_ties_and_bwt_bridge(self):
        y = np.asarray([1, 0, 0, 1, 0, 1, 0], dtype=np.uint8)
        logits = (
            np.random.default_rng(87).integers(-2, 4, size=(3, len(c.CONFIGS) + 2, len(y))).astype(np.float32)
        )
        points, draws = scorer.ap_grid(phase1, "p19", "A", y, logits[:, :-2], logits[:, -2:])
        samples = np.vstack(
            [np.ones((1, len(y)), dtype=np.int32), *[w for _, w in phase1.resamples("p19", "A", y)]]
        )
        expected = []
        for seed in logits:
            row = []
            for logit in seed:
                ap = np.zeros(len(samples))
                for threshold in np.unique(logit):
                    at = logit == threshold
                    above = logit >= threshold
                    tp = samples @ (above & (y == 1))
                    predicted = samples @ above
                    precision = np.divide(tp, predicted, out=np.zeros(len(samples)), where=predicted > 0)
                    ap += (samples @ (at & (y == 1))) * precision / (samples @ y)
                row.append(ap)
            expected.append(row)
        expected = np.asarray(expected)
        np.testing.assert_allclose(points, expected[:, :, 0], atol=1e-12)
        np.testing.assert_allclose(draws, expected[:, :, 1:].mean(axis=0), atol=1e-12)
        rows = []
        scorer.bridge(rows, {}, points[:, :-2], draws[:-2], points[:, -2:], acquisition_draws=draws[-2:])
        bwt = (expected[:, 7] - expected[:, 0] - (expected[:, -1] - expected[:, -2])).mean(axis=0)
        self.assertAlmostEqual(rows[-1]["bwt_gap_using_hybrid_final"], bwt[0])
        np.testing.assert_allclose(
            [rows[-1]["bwt_gap_ci_low"], rows[-1]["bwt_gap_ci_high"]],
            np.quantile(bwt[1:], (0.025, 0.975)),
            atol=1e-12,
        )

    def test_all_nine_pairs_zip_coverage_receipts_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(c, "HERE", Path(tmp)):
            root = Path(tmp)
            fake = dict(phase1_pairs={})
            cohorts = {}
            for dataset, domain_names in (("p12", "1234"), ("p19", "AB")):
                entries = [
                    (f"{d}-{s}-{i}", d, s, int(i % 2) if s == "val" else -1)
                    for d in domain_names
                    for s in c.SPLITS
                    for i in range(8)
                ]
                ids, domains, split, outcome = map(np.asarray, zip(*entries))
                cohorts[dataset] = ids, domains, split, outcome.astype(np.int8)
            predictions, refs, checks = {}, {}, {}
            for stream, seed in c.PAIRS:
                key = c.pair_name(stream, seed)
                fake["phase1_pairs"][key] = {
                    "source_sha256": "source",
                    **{m: {"checkpoint": c.byte_receipt(f"{key}/{m}".encode())} for m in c.LEVELS},
                }
                dataset, full_order = c.STREAMS[stream]
                order = full_order[:-1]
                ids, domains, splits, _ = cohorts[dataset]
                record = {"domains": np.asarray(order)}
                for split in c.SPLITS:
                    counts = [c.indices_and_ids(ids, domains, splits, d, split)[1] for d in order]
                    record[f"{split}_ids"] = np.concatenate(counts)
                    record[f"{split}_offsets"] = np.arange(len(order) + 1) * 8
                    record[f"{split}_logits"] = (
                        np.random.default_rng(seed)
                        .normal(size=(len(c.CONFIGS), sum(map(len, counts))))
                        .astype(np.float32)
                    )
                logits = record["test_logits"]
                refs[f"{stream}_{seed}_endpoints"] = logits[[0, 7]]
                refs[f"{stream}_{seed}_rate_swaps"] = logits[[1, 6], :8]
                checks[key] = c.test_reference_checks(stream, seed, logits, record["test_offsets"], refs)
                predictions[stream, seed] = record
            (root / "transplant_protocol.json").write_bytes(c.json_bytes(fake))
            np.savez_compressed(root / "logit_references.npz", **refs)
            lock = c.digest(root / "transplant_protocol.json")
            paths = {}
            for stream, seed in c.PAIRS:
                key = c.pair_name(stream, seed)
                for method in c.LEVELS:
                    f = root / "checkpoints" / c.original_run(stream, seed, method) / "final.pt"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(f"{key}/{method}".encode())
                    paths[stream, seed, method] = f
            self.assertEqual(runner.discover_checkpoints([root / "checkpoints"], fake), paths)
            paths["p19_ab", 23, "ewc"].write_bytes(b"mismatch")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                runner.discover_checkpoints([root / "checkpoints"], fake)
            path = root / "scored.zip"
            runner.write_bundle(path, lock, fake, predictions, checks, {}, "dummy")
            rows, manifest = scorer.read_bundle(path, fake, lock, cohorts)
            self.assertEqual(
                (len(rows), manifest["n_checkpoints"], manifest["n_configurations_total"]), (9, 18, 90)
            )
            self.assertEqual(sum(len(r["test_ids"]) for r in rows.values()), 120)
            receipts, old_runs = {}, {}
            sealed = {"p12": SimpleNamespace(domains={}), "p19": SimpleNamespace(domains={})}
            for stream, seed in c.PAIRS:
                ds, order = c.STREAMS[stream]
                ids, domains, splits, _ = cohorts[ds]
                for method in c.LEVELS:
                    receipts[stream, seed, method] = {
                        "stages": [
                            {
                                "stage": j,
                                "domain_id": d,
                                "val_after": {"auprc": 0.5 + (0.1 if j > 1 and method == "sgfc" else 0)},
                            }
                            for j, d in enumerate(order, 1)
                        ],
                    }
                    key = phase1.RunKey(stream, "decoupled", method, seed)
                    blocks = {}
                    for j, domain in enumerate(order[:-1], 1):
                        _, found = c.indices_and_ids(ids, domains, splits, domain, "test")
                        sealed[ds].domains[domain] = SimpleNamespace(ids=found, labels=np.arange(8) % 2)
                        start, end = rows[stream, seed]["test_offsets"][j - 1 : j + 1]
                        last = rows[stream, seed]["test_logits"][0 if method == "ewc" else 7, start:end]
                        first = np.arange(8).astype(np.float32)
                        if method == "sgfc" and j > 1:
                            first = -first
                        blocks[phase1.BlockKey("post", j, j)] = phase1.Block(first, first, first)
                        blocks[phase1.BlockKey("post", len(order), j)] = phase1.Block(last, last, last)
                    old_runs[stream, seed, method] = phase1.Run(key, root, path, {}, blocks, None, {})
            validation = scorer.score_split(phase1, "val", rows, cohorts, receipts)
            descriptive = scorer.score_split(phase1, "test", rows, cohorts, receipts, sealed, old_runs)
            loc = {"stream": "p12", "scope": "prior_macro", "row_type": "seed_mean"}
            for table, expected_ci in ((validation, False), (descriptive, True)):
                (bridge,) = [
                    r for r in table["acquisition_bridge.csv"] if all(r[k] == v for k, v in loc.items())
                ]
                self.assertAlmostEqual(
                    bridge["bwt_gap_using_hybrid_final"],
                    bridge["final_hybrid_gap"] - bridge["acquisition_gap"],
                )
                self.assertEqual(bridge["bwt_gap_ci_low"] is not None, expected_ci)
                domains = {r["scope"] for r in table["effects.csv"]}
                self.assertEqual(domains, {"prior_domain", "prior_macro"})
            corrupt = root / "bad.zip"
            with ZipFile(path) as src, ZipFile(corrupt, "w") as dst:
                for name in src.namelist():
                    raw = src.read(name)
                    if name == c.prediction_name("p12", 11):
                        raw += b"tamper"
                    dst.writestr(name, raw)
            with self.assertRaisesRegex(ValueError, "Prediction receipt"):
                scorer.read_bundle(corrupt, fake, lock, cohorts)


if __name__ == "__main__":
    unittest.main(verbosity=2)
