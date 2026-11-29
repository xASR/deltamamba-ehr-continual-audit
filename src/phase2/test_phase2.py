"""CPU tests on manufactured records. Set PHASE1_CODE_DIR to the original three-script directory."""

import ast
import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import phase2_common as c
import phase2_run as r
import score_phase2 as offline

import sys

sys.path.insert(0, str(c.HERE.parent))
import score_results as score

CODE = Path(os.environ.get("PHASE1_CODE_DIR", c.HERE.parent.parent)).resolve()
r.backend(CODE)
t, torch, models = r.t, r.torch, r.models


def synthetic_dataset(root, dataset="p19", train_size=68):
    data, vault = root / "processed", root / "processed_test_labels"
    data.mkdir(exist_ok=True)
    vault.mkdir(exist_ok=True)
    order = c.ORDERS["p12" if dataset == "p12" else "p19_ab"]
    rng = np.random.default_rng(125 if dataset == "p12" else 126)
    ids, domains, splits, labels, values, times, statics = [], [], [], [], [], [], []
    for di, d in enumerate(order):
        for split, count in (("train", train_size), ("val", 8), ("test", 8)):
            for i in range(count):
                ids.append(f"{dataset}-{d}-{split}-{i:03}")
                domains.append(d)
                splits.append(split)
                labels.append((i + di) % 2)
                n = i % 4
                times.append(np.arange(1, n + 1, dtype=np.int32) * (1 if dataset == "p12" else 60))
                v = rng.normal(5 + 3 * di + (50 if split != "train" else 0), 1, (n, 3)).astype("float32")
                v[rng.random(v.shape) < 0.25] = np.nan
                if n:
                    v[:, 0] = i / 20 + 3 * di + (50 if split != "train" else 0)
                values.append(v)
                statics.append([40 + i % 30, i % 2])
    ids, domains, splits, labels = map(np.asarray, (ids, domains, splits, labels))
    partitions = np.asarray(["A"] * len(ids))
    manifest = score.split_manifest(dataset, ids, partitions, domains, splits)
    offsets = np.r_[0, np.cumsum(list(map(len, times)))]
    meta = dict(schema_version=np.int32(1), dataset=dataset, manifest_sha256=manifest)
    np.savez_compressed(
        data / f"{dataset}.npz",
        **meta,
        record_id=ids,
        domain_id=domains,
        release_partition=partitions,
        split=splits,
        outcome=np.where(splits == "test", -1, labels).astype("int8"),
        offsets=offsets,
        times_min=np.concatenate(times),
        values=np.concatenate(values),
        static=np.asarray(statics, np.float32),
        dynamic_names=np.asarray(["a", "b", "c"]),
        static_names=np.asarray(["Age", "Gender"]),
        landmark_min=np.int32(score.LANDMARK_MINUTES[dataset]),
    )
    select = splits == "test"
    np.savez_compressed(
        vault / f"{dataset}_test_labels.npz",
        **meta,
        record_id=ids[select],
        domain_id=domains[select],
        outcome=labels[select].astype("uint8"),
    )
    return t.Cohort(data / f"{dataset}.npz")


def make_context(root, cohort, stream="p19_ab", seed=11):
    return t.RunContext(
        cohort,
        c.digest(root / "processed" / f"{cohort.dataset}.npz"),
        t.code_fingerprint(),
        stream,
        c.ORDERS[stream],
        "decoupled",
        seed,
        torch.device("cpu"),
        False,
        root / "regenerated",
        4,
    )


def new_model(ctx, scaler):
    t.seed_fit(25)
    m = t.make_model(len(ctx.cohort.dynamic_names), "decoupled", scaler, ctx.device)
    m.set_update_mode("adapter")
    return m


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.cohort = synthetic_dataset(cls.root)
        cls.ctx = make_context(cls.root, cls.cohort)
        cls.scale = cls.cohort.fit_scaler(cls.ctx.indices("A", "train"))
        cls.med = r.verified_medians(cls.ctx, cls.scale)
        cls.train = cls.ctx.indices("B", "train")

    @classmethod
    def tearDownClass(cls):
        r.source_medians.cache_clear()
        cls.temp.cleanup()

    def test_exact_imported_phase1_code(self):
        self.assertEqual(t.code_fingerprint(), c.read(c.HERE / "phase1_targets.json")["code_sha256"])

    def test_no_batchnorm_and_shared_dropout(self):
        tree = ast.parse(Path(models.__file__).read_text(encoding="utf-8"))
        ops = {n.attr.lower() for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(any("batchnorm" in op or op == "batch_norm" for op in ops))
        for m in [models.DeltaMamba(3, v) for v in models.TIMINGS] + [models.GRUD(3, torch.zeros(3))]:
            self.assertFalse(
                any(isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) for layer in m.modules())
            )
        model = new_model(self.ctx, self.scale).train()
        x = self.ctx.batch(self.train[:16], self.scale)
        ref = r.reference(x, self.med)
        torch.manual_seed(41)
        initial = torch.get_rng_state().clone()
        model(ref)
        expected = torch.get_rng_state().clone()
        torch.set_rng_state(initial)
        f, b, v = r.components(model, ref, ref)
        self.assertTrue(torch.equal(f, b) and torch.count_nonzero(v) == 0)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected))
        self.assertFalse(torch.equal(initial, expected))

    def test_reference_medians_and_unobserved_slots(self):
        ids = self.ctx.indices("A", "train")
        raw = np.concatenate(
            [self.cohort.values[self.cohort.offsets[i] : self.cohort.offsets[i + 1]] for i in ids]
        )
        np.testing.assert_array_equal(np.nanmedian(raw, axis=0), self.scale.dynamic_median)
        self.assertFalse(np.allclose(np.nanmedian(self.cohort.values, axis=0), self.scale.dynamic_median))
        x = self.ctx.batch(self.train[:8], self.scale)
        x = replace(
            x,
            values=x.values.masked_fill(~x.observed, -731.0),
            times_h=x.times_h.masked_fill(~x.valid, -99.0),
        )
        x0 = r.reference(x, self.med)
        torch.testing.assert_close(x0.values[x.observed], self.med.expand_as(x.values)[x.observed])
        self.assertTrue(torch.equal(x.values[~x.observed], x0.values[~x.observed]))
        for k in ("static", "static_observed", "landmark_h", "times_h", "valid", "observed"):
            self.assertTrue(torch.equal(getattr(x, k), getattr(x0, k)))
        empty = self.ctx.batch(self.train[[0, 4]], self.scale)
        f, b, v = r.components(new_model(self.ctx, self.scale).eval(), empty, r.reference(empty, self.med))
        self.assertTrue(torch.isfinite(f).all() and torch.equal(f, b) and torch.count_nonzero(v) == 0)

    def test_derangement_and_recipient(self):
        names = np.asarray([f"id{i}" for i in range(65)])
        ids = np.arange(65)
        lengths = ids // 2
        mapping = c.derange(ids, lengths, names, 101, width=8)
        np.testing.assert_array_equal(np.sort(mapping), ids)
        self.assertFalse(np.any(mapping == ids))
        for i in range(0, 56, 8):
            np.testing.assert_array_equal(np.sort(mapping[i : i + 8]), ids[i : i + 8])
        np.testing.assert_array_equal(np.sort(mapping[56:]), ids[56:])
        np.testing.assert_array_equal(mapping, c.derange(ids[::-1], lengths[::-1], names, 101, width=8))
        with self.assertRaises(ValueError):
            c.derange(ids[:1], lengths[:1], names, 101)
        d = r.map_donors(self.ctx, self.train, 2, "train", "shuffled")
        ids = self.train[1:9]
        x, neutral = r.views(self.ctx, ids, self.scale, self.med, d)
        donor = self.ctx.batch(d[ids], self.scale)
        self.assertTrue(
            torch.equal(neutral.times_h, donor.times_h) and torch.equal(neutral.observed, donor.observed)
        )
        x = replace(x, landmark_h=torch.full_like(x.landmark_h, 1.0))
        ref = r.reference(x, self.med, donor)
        for k in ("static", "static_observed", "landmark_h"):
            self.assertTrue(torch.equal(getattr(ref, k), getattr(x, k)))
        self.assertTrue((ref.times_h <= x.landmark_h[:, None]).all())
        self.assertFalse(ref.observed[~ref.valid].any())
        self.assertEqual(
            c.schedule_seed(11, "p19_ab", 2, "train"),
            t.derived_seed(11, "p19_ab", 2, "train", "schedule-permutation-v1"),
        )

    def test_curvature_matches_independent_analytic_logistic_trace(self):
        class Linear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(0.125))
                self.b = torch.nn.Parameter(torch.tensor(0.5))
                self.frozen = torch.nn.Parameter(torch.tensor(0.3), requires_grad=False)

            def forward(self, x):
                return self.w * x.values.sum((1, 2)) + self.b + self.frozen

        ids = r.probe_ids(self.ctx, self.train, 2)
        np.testing.assert_array_equal(ids, r.probe_ids(self.ctx, self.train[::-1], 2))
        self.assertEqual(len(set(ids)), 64)
        for method in ("paired", "shuffled"):
            m = Linear()
            donor = r.map_donors(self.ctx, self.train, 2, "train", method)
            result = r.curvature(self.ctx, m, self.scale, self.med, donor, ids)
            x, b = r.views(self.ctx, ids, self.scale, self.med, donor)
            z = x.values.sum((1, 2)).double()
            v = z - b.values.sum((1, 2)).double()
            p = ((0.125 * z + 0.8) / 2).sigmoid()
            q = (0.125 * v / 2).sigmoid()
            expected = [
                (p * (1 - p) * (z.square() + 1)).mean().item(),
                (q * (1 - q) * v.square()).mean().item(),
            ]
            np.testing.assert_allclose([result["C_f"], result["C_q"]], expected, rtol=2e-6)
            self.assertAlmostEqual(result["coefficient"], result["C_f"] / result["C_q"])
        with mock.patch.object(
            r, "views", side_effect=lambda ctx, ids, sc, med, ds: (ctx.batch(ids, sc), ctx.batch(ids, sc))
        ):
            with self.assertRaisesRegex(ValueError, "Degenerate"):
                r.curvature(self.ctx, Linear(), self.scale, self.med, None, ids)

    def test_full_value_fit_and_gradient_probe(self):
        cxt = self.ctx
        original = t.RunContext.indices

        def trainval_only(ctx, domain, split):
            self.assertIn(split, ("train", "val"))
            return original(ctx, domain, split)

        with mock.patch.object(t.RunContext, "indices", trainval_only):
            for arm in ("paired", "shuffled"):
                model = new_model(cxt, self.scale)
                rng = torch.get_rng_state()
                before = r.read_components(cxt, model, self.scale, self.med, cxt.indices("A", "val"))
                fit = r.value_fit(cxt, model, self.scale, self.med, 2, arm)
                offline.check_fit(fit)
                self.assertTrue(np.isfinite(fit["gradient_probe"]["ratio"]))
                after = r.read_components(cxt, model, self.scale, self.med, cxt.indices("A", "val"))
                self.assertGreater(np.linalg.norm(after - before), 0)
                self.assertEqual("train_donors_sha256" in fit, arm == "shuffled")
                self.assertNotEqual(rng.numel(), 0)

    def test_source_hash_is_enforced_even_for_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = replace(self.ctx, out_dir=Path(tmp))
            p = Path(tmp) / "original.pt"
            payload = dict(identity=ctx.source_identity(), dummy=torch.tensor([1.0]))
            t.atomic_torch(p, payload)
            expected = c.digest(p)
            with mock.patch.object(t, "source_checkpoint", side_effect=AssertionError("unexpected fallback")):
                self.assertEqual(r.checked_source(ctx, expected, [p])[1], "mounted")
                with self.assertRaisesRegex(ValueError, "disagree"):
                    r.checked_source(ctx, "0" * 64, [p])

            def regenerate(_):
                dest = ctx.source_path()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(p.read_bytes())
                return payload, expected, False

            with mock.patch.object(t, "source_checkpoint", side_effect=regenerate):
                self.assertEqual(r.checked_source(ctx, expected, [])[1], "regenerated")
            ctx.source_path().unlink()
            with mock.patch.object(t, "source_checkpoint", side_effect=regenerate):
                with self.assertRaisesRegex(ValueError, "byte-for-byte"):
                    r.checked_source(ctx, "f" * 64, [])

    def test_forward_p12_acquisition_drift_resume_and_sealed_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            co = synthetic_dataset(root, "p12")
            ctx = make_context(root, co, "p12", 23)
            sc = co.fit_scaler(ctx.indices(ctx.order[0], "train"))
            m = new_model(ctx, sc)
            m.set_update_mode("full")
            f = root / "original.pt"
            t.atomic_torch(
                f, dict(identity=ctx.source_identity(), model=t.cpu_state(m), scaler=t.scaler_state(sc))
            )
            target = dict(
                datasets={
                    "p12": dict(artifact_sha256=ctx.artifact_sha256, manifest_sha256=co.manifest_sha256)
                },
                runs={"p12/23": dict(source_sha256=c.digest(f))},
                code_sha256=ctx.code_sha256,
                lambda_lock_sha256="a" * 64,
            )
            config = SimpleNamespace(out_dir=root / "phase2_results", sources={"p12/23": [f]})
            r.source.cache_clear()
            with (
                mock.patch.multiple(r, create=True, A=config, TARGET=target, LOCK="test"),
                mock.patch.object(r, "context", return_value=ctx),
            ):
                for k in (2, 3, 4):
                    r.fit_value(ctx, "paired", k)
                r.export(ctx, "paired")
                with mock.patch.object(r, "value_fit", side_effect=AssertionError("resume retrained")):
                    r.fit_value(ctx, "paired", 4)
                folder = c.run_dir(config.out_dir, "p12", 23, "paired")
                record = c.read(folder / "metrics.json")
                stages = record["stages"]
                self.assertEqual([x["domain"] for x in stages], list(ctx.order))
                for k, g in enumerate(stages[1:], 1):
                    self.assertEqual(g["parent_sha256"], stages[k - 1]["checkpoint_sha256"])
                    self.assertEqual([d["domain"] for d in g["val_drift"]], list(ctx.order[:k]))
                ds = score.load_dataset(root / "processed", root / "processed_test_labels", "p12")
                key = score.RunKey("p12", "decoupled", "paired", 23)
                blocks = score.load_blocks(folder / "predictions.npz", key, ds)
                self.assertEqual(len(blocks), 13)
                with mock.patch.object(
                    t, "sealed_prediction", side_effect=AssertionError("resume repredicted")
                ):
                    r.export(ctx, "paired")
            r.source.cache_clear()

    def test_scale_rule_and_midpoint(self):
        records = {str(s): dict(finite=True, history=[0.2] * 6, best_epoch=1) for s in c.SEEDS}
        target = {
            "runs": {f"p12/{s}": {"ewc": {"2": dict(history=[0.2] * 6, best_epoch=1)}} for s in c.SEEDS}
        }
        row = c.evaluate_candidate(100, records, target, "p12", 2)
        self.assertEqual(c.choose([row]), (100, True))
        records["11"] = dict(finite=True, history=[0.02] * 6, best_epoch=1)
        low = c.evaluate_candidate(100, records, target, "p12", 2)
        self.assertFalse(low["eligible"])
        high = dict(low, coef=10000, group_ratios=[2.0, 2.0], error=math.log(2))
        self.assertEqual(c.midpoint([low, high]), 1000.0)
        self.assertIsNone(c.midpoint([low, row, high]))
        records["11"] = dict(finite=True, history=[0.0] * 6, best_epoch=1)
        self.assertFalse(c.evaluate_candidate(100, records, target, "p12", 2)["valid"])
        with self.assertRaises(ValueError):
            c.choose([dict(valid=False)])

    def test_real_sgfc_candidate_resume_on_synthetic_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            co = synthetic_dataset(root, train_size=256)
            ctx = make_context(root, co)
            scaler = co.fit_scaler(ctx.indices("A", "train"))
            model = new_model(ctx, scaler)
            model.set_update_mode("full")
            f = root / "source.pt"
            t.atomic_torch(
                f,
                dict(identity=ctx.source_identity(), model=t.cpu_state(model), scaler=t.scaler_state(scaler)),
            )
            target = dict(
                datasets={
                    "p19": dict(artifact_sha256=ctx.artifact_sha256, manifest_sha256=co.manifest_sha256)
                },
                runs={"p19_ab/11": dict(source_sha256=c.digest(f))},
                code_sha256=ctx.code_sha256,
                lambda_lock_sha256="a" * 64,
            )
            a = SimpleNamespace(out_dir=root / "phase2_results", sources={"p19_ab/11": [f]})
            r.source.cache_clear()
            with (
                mock.patch.multiple(r, create=True, A=a, TARGET=target, LOCK="test"),
                mock.patch.object(r, "context", return_value=ctx),
            ):
                summary = r.fit_candidate(ctx, 2, 100.0)
                self.assertTrue(summary["finite"])
                self.assertGreater(summary["gradient_probe"]["bce_norm"], 0)
                self.assertEqual(summary["parent_sha256"], c.digest(f))
                with mock.patch.object(t, "fit", side_effect=AssertionError("resume retrained")):
                    self.assertEqual(summary, r.fit_candidate(ctx, 2, 100.0))
                path = r.candidate_dir(ctx, 2, 100.0) / "state.pt"
                with path.open("ab") as dst:
                    dst.write(b"changed")
                with self.assertRaisesRegex(ValueError, "Resume checkpoint"):
                    r.fit_candidate(ctx, 2, 100.0)
            r.source.cache_clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
