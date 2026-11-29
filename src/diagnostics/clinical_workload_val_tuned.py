"""Select recall thresholds on saved VAL logits, then apply them to sealed test.

The original transplant contains prior-domain VAL logits for the verified EWC
and SGFC endpoints. Other cells require a private, checkpoint-bound VAL export.
The CSV exposes coverage and never substitutes a test-derived threshold.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np


SEEDS = (11, 23, 47)
TARGETS = (50, 80)
ORDERS = {"p12": ("3", "2", "1", "4"), "p19_ab": ("A", "B"), "p19_ba": ("B", "A")}
ARMS = {
    ("decoupled", "seq_ft"): "Decoupled Seq-FT",
    ("decoupled", "ewc"): "Decoupled EWC",
    ("decoupled", "lwf"): "Decoupled LwF",
    ("decoupled", "sgfc"): "Decoupled SGFC",
    ("decoupled", "paired"): "Paired",
    ("decoupled", "shuffled"): "Shuffled",
    ("time_embedding", "seq_ft"): "Time-Embedding Seq-FT",
    ("grud", "grud"): "GRU-D",
}
EFFECT_ENDPOINTS = {("decoupled", "ewc"): "000", ("decoupled", "sgfc"): "111"}
PHASE2 = {"paired", "shuffled"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return sha256(value if isinstance(value, bytes) else value.read_bytes()).hexdigest()


def npz(raw, keys):
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        return {k: archive[k] for k in keys}


def verify_receipt(raw, receipt, description):
    check(receipt["bytes"] == len(raw) and receipt["sha256"] == digest(raw), f"Receipt mismatch: {description}")


def val_cutoff(scores, outcome, target_percent):
    """Largest logit at the requested positive rank. Include all ties."""
    positive = scores[outcome == 1]
    check(len(positive) > 0 and target_percent in TARGETS, "Missing VAL positives or invalid recall target")
    rank = (len(positive) * target_percent + 99) // 100
    return float(np.partition(positive, len(positive) - rank)[len(positive) - rank])


def operating_point(scores, outcome, cutoff):
    alarm = scores >= cutoff
    n_alarm = int(alarm.sum())
    n_pos = int(np.count_nonzero(outcome == 1))
    check(len(scores) == len(outcome) and len(scores) > 0 and n_pos > 0, "Invalid evaluation denominator")
    tp = int(np.count_nonzero(alarm & (outcome == 1)))
    return {"recall": tp / n_pos, "alerts_per_100": n_alarm * 100 / len(outcome),
            "ppv": tp / n_alarm if n_alarm else None}


def align_scores(ids, logits, expected_ids, description):
    check(ids.ndim == logits.ndim == 1 and len(ids) == len(logits), f"Array shape: {description}")
    check(ids.dtype.kind == "U" and logits.dtype.kind == "f" and np.isfinite(logits).all(), f"Invalid scores: {description}")
    order = np.argsort(ids)
    check(np.array_equal(ids[order], expected_ids), f"Unexpected or duplicate records: {description}")
    return logits[order]


@dataclass(frozen=True)
class LockedThreshold:
    cutoff: float
    val_recall: float
    n_val: int
    n_val_positive: int
    source: str


class Archive:
    def __init__(self, root, val_dir):
        self.root = root
        self.val_dir = val_dir
        self.p1 = json.loads((root / "scored/score_audit.json").read_bytes())
        p2_path = root / "phase2_results/phase2_scored_inputs.zip"
        tx_path = root / "transplant/transplant_scored_inputs.zip"
        self.p2_audit = json.loads((p2_path.parent / "phase2_scored/phase2_score_audit.json").read_bytes())
        self.tx_audit = json.loads((tx_path.parent / "scored/val/score_audit.json").read_bytes())
        check(all(v["status"] == "complete" for v in (self.p1, self.p2_audit, self.tx_audit)), "Expected completed audits")
        check(digest(tx_path) == self.tx_audit["input_sha256"], "Transplant archive bytes changed")
        check(not self.tx_audit["sealed_test_labels_read"], "Expected VAL-first receipt")
        self.p2 = ZipFile(p2_path)
        self.tx = ZipFile(tx_path)
        for z in (self.p2, self.tx):
            check(len(set(z.namelist())) == len(z.namelist()), "Duplicate zip members")
        p2_manifest = self.p2.read("bundle_manifest.json")
        check(digest(p2_manifest) == self.p2_audit["bundle_manifest_sha256"], "Phase 2 bundle manifest changed")
        self.p2_manifest = json.loads(p2_manifest)
        self.tx_manifest = json.loads(self.tx.read("manifest.json"))
        protocol = self.tx.read("transplant_protocol.json")
        check(digest(protocol) == self.tx_audit["protocol_sha256"] == self.tx_manifest["protocol_sha256"], "Transplant lock mismatch")
        self.tx_lock = json.loads(protocol)
        self.cohorts = {d: self.read_cohort(d) for d in ("p12", "p19")}
        self.receipts = {}

    def close(self):
        self.p2.close()
        self.tx.close()

    def read_cohort(self, dataset):
        raw = (self.root / "processed" / f"{dataset}.npz").read_bytes()
        receipt = self.p1["datasets"][dataset]
        check(digest(raw) == receipt["artifact_sha256"], f"Processed archive mismatch: {dataset}")
        data = npz(raw, ("record_id", "domain_id", "split", "outcome", "manifest_sha256"))
        check(str(data["manifest_sha256"]) == receipt["manifest_sha256"], "Cohort manifest mismatch")
        check(np.all(data["outcome"][data["split"] == "test"] == -1), "Training artifact contains test outcomes")
        return data

    def cohort(self, stream, domain, split):
        dataset = "p12" if stream == "p12" else "p19"
        d = self.cohorts[dataset]
        keep = (d["split"] == split) & (d["domain_id"] == domain)
        ids = d["record_id"][keep]
        order = np.argsort(ids)
        return ids[order], d["outcome"][keep][order]

    def load_test_outcomes(self, dataset):
        path = self.root / "processed_test_labels" / f"{dataset}_test_labels.npz"
        raw = path.read_bytes()
        ref = self.p1["datasets"][dataset]
        check(digest(raw) == ref["test_labels_sha256"], "Test-outcome receipt mismatch")
        labeled = npz(raw, ("record_id", "domain_id", "outcome", "manifest_sha256"))
        check(str(labeled["manifest_sha256"]) == ref["manifest_sha256"], "Test-outcome manifest mismatch")
        check(np.isin(labeled["outcome"], (0, 1)).all(), "Test-outcome values are invalid")
        return labeled

    def run_receipt(self, stream, timing, method, seed):
        key = (stream, timing, method, seed)
        if key not in self.receipts:
            if method in PHASE2:
                base = f"runs/{stream}/{method}/seed_{seed}"
                name = base + "/metrics.json"
                raw = self.p2.read(name)
                verify_receipt(raw, self.p2_manifest["files"][name], "Phase 2 run receipt")
            else:
                base = self.root / f"seed_{seed}/runs/{stream}/{timing}/{method}/seed_{seed}"
                raw = (base / "metrics.json").read_bytes()
            m = json.loads(raw)
            check(m["status"] == "complete", f"Unfinished run: {key}")
            who = m["identity"]
            check(all(who[x] == y for x, y in zip(("stream", "timing", "method", "seed"), key, strict=True)),
                  f"Unexpected run identity: {key}")
            final = m["stages"][-1]["checkpoint_sha256"] if method in PHASE2 else m["artifacts"]["final.pt"]["sha256"]
            self.receipts[key] = m, base, final
        return self.receipts[key]

    def read_reference_val(self, stream, seed):
        key = f"{stream}/seed_{seed}"
        member = f"predictions/{key}.npz"
        raw = self.tx.read(member)
        verify_receipt(raw, self.tx_manifest["artifacts"][member], "Transplant VAL block")
        with np.load(BytesIO(raw), allow_pickle=False) as a:
            domains, offsets = a["domains"], a["val_offsets"]
            ids, logits = a["val_ids"], a["val_logits"]
        check(tuple(domains) == ORDERS[stream][:-1], "Transplant must cover the prior domains in stream order")
        check(len(offsets) == len(domains) + 1 and offsets[0] == 0 and offsets[-1] == len(ids) and
              logits.shape == (len(self.tx_manifest["configurations"]), len(ids)), "Invalid transplant offsets")
        for (timing, method), endpoint in EFFECT_ENDPOINTS.items():
            metrics, base, final = self.run_receipt(stream, timing, method, seed)
            locked = self.tx_lock["phase1_pairs"][key][method]
            check(final == locked["checkpoint"]["sha256"] and digest(base / "metrics.json") == locked["metrics_sha256"]
                  and metrics["artifacts"]["predictions.npz"] == locked["prediction_receipt"], "VAL endpoint checkpoint mismatch")
            row = self.tx_manifest["configurations"].index(endpoint)
            for i, dom in enumerate(domains):
                index = slice(offsets[i], offsets[i + 1])
                expected, _ = self.cohort(stream, str(dom), "val")
                yield (timing, method, str(dom)), (align_scores(ids[index], logits[row, index], expected, "VAL transplant"),
                                                   "archived_transplant_val")

    def add_private_val(self, val, stream, seed):
        if self.val_dir is None:
            return
        for timing, method in ARMS:
            path = self.val_dir / f"{stream}/{timing}/{method}/seed_{seed}/val_predictions.npz"
            if not path.is_file():
                continue
            m, _, final = self.run_receipt(stream, timing, method, seed)
            b = npz(path.read_bytes(), ("record_id", "domain_id", "logits", "manifest_sha256", "checkpoint_sha256"))
            dataset_ref = self.p1["datasets"][m["identity"]["dataset"]]["manifest_sha256"]
            check(str(b["checkpoint_sha256"]) == final and str(b["manifest_sha256"]) == dataset_ref, "Unmatched VAL export")
            supplied = set(b["domain_id"])
            check(supplied.issubset(ORDERS[stream]) and len(b["record_id"]) == len(b["domain_id"]) == len(b["logits"]), "Invalid VAL export domains")
            for dom in supplied:
                mask = b["domain_id"] == dom
                expected, _ = self.cohort(stream, dom, "val")
                out = align_scores(b["record_id"][mask], b["logits"][mask], expected, "Private checkpoint-bound VAL")
                key = (timing, method, str(dom))
                if key in val:
                    check(np.allclose(val[key][0], out, **self.tx_lock["logit_tolerance"]), "Private VAL disagrees with transplant endpoint")
                else:
                    val[key] = (out, "private_checkpoint_bound_val")

    def test_scores(self, stream, timing, method, seed):
        m, base, _ = self.run_receipt(stream, timing, method, seed)
        if method in PHASE2:
            name = base + "/predictions.npz"
            raw = self.p2.read(name)
            verify_receipt(raw, self.p2_manifest["files"][name], "Phase 2 bundle prediction")
        else:
            raw = (base / "predictions.npz").read_bytes()
        verify_receipt(raw, m["artifacts"]["predictions.npz"], "Original archived test prediction")
        b = npz(raw, ("record_id", "domain_id", "logits", "stage", "phase", "manifest_sha256"))
        dataset = m["identity"]["dataset"]
        check(str(b["manifest_sha256"]) == self.p1["datasets"][dataset]["manifest_sha256"], "Test prediction manifest mismatch")
        by_domain = {}
        for dom in ORDERS[stream]:
            mask = (b["stage"] == len(ORDERS[stream])) & (b["phase"] == "post") & (b["domain_id"] == dom)
            expected, _ = self.cohort(stream, dom, "test")
            by_domain[dom] = align_scores(b["record_id"][mask], b["logits"][mask], expected, "Final test group")
        return by_domain


def lock_val(archive):
    locked = {}
    for stream in ORDERS:
        for seed in SEEDS:
            val = dict(archive.read_reference_val(stream, seed))
            archive.add_private_val(val, stream, seed)
            for (timing, method, domain), (scores, source) in val.items():
                _, labels = archive.cohort(stream, domain, "val")
                for target in TARGETS:
                    cutoff = val_cutoff(scores, labels, target)
                    vp = operating_point(scores, labels, cutoff)
                    locked[stream, timing, method, seed, domain, target] = LockedThreshold(
                        cutoff, vp["recall"], len(labels), int(np.count_nonzero(labels == 1)), source,
                    )
    return locked


def score_test(archive, locked):
    labels = {d: archive.load_test_outcomes(d) for d in ("p12", "p19")}
    evaluated = {}
    for stream, timing, method, seed in dict.fromkeys(k[:4] for k in locked):
        dataset = "p12" if stream == "p12" else "p19"
        lab = labels[dataset]
        scores = archive.test_scores(stream, timing, method, seed)
        for domain in ORDERS[stream]:
            mask = lab["domain_id"] == domain
            order = np.argsort(lab["record_id"][mask])
            expected, _ = archive.cohort(stream, domain, "test")
            check(np.array_equal(lab["record_id"][mask][order], expected), "Test labels differ from dataset split")
            truth = lab["outcome"][mask][order]
            for target in TARGETS:
                key = stream, timing, method, seed, domain, target
                if key in locked:
                    record = locked[key]
                    evaluated[key] = operating_point(scores[domain], truth, record.cutoff) | {
                        "n_test": len(truth), "n_test_positive": int(np.count_nonzero(truth == 1)),
                    }
    return evaluated


MEASURES = ("recall", "alerts_per_100", "ppv")
FIELDS = ("stream", "timing", "method", "arm", "scope", "domain", "target_recall", "status", "seed", "n_seeds",
          "domains_expected", "domains_scored", "val_source", "threshold_logit", "threshold_probability",
          "val_realized_recall", "n_val", "n_val_positive", "n_test", "n_test_positive", "ppv_seeds",
          "test_recall_mean", "test_recall_sd", "alerts_per_100_mean", "alerts_per_100_sd", "ppv_mean", "ppv_sd")


def summarize(metrics):
    output = {}
    for raw, name in zip(MEASURES, ("test_recall", "alerts_per_100", "ppv"), strict=True):
        finite = [m[raw] for m in metrics if m[raw] is not None]
        output[name + "_mean"] = mean(finite) if finite else None
        output[name + "_sd"] = stdev(finite) if len(finite) > 1 else None
        if raw == "ppv":
            output["ppv_seeds"] = len(finite)
    return output


def rows_for_release(locked, evaluated):
    out = []
    for stream, domains in ORDERS.items():
        for (timing, method), display in ARMS.items():
            common = dict(stream=stream, timing=timing, method=method, arm=display)
            for target in TARGETS:
                base = common | dict(target_recall=target / 100)
                complete = []
                for dom in domains:
                    keys = [(stream, timing, method, seed, dom, target) for seed in SEEDS]
                    use = [key for key in keys if key in evaluated]
                    status = "complete" if len(use) == len(SEEDS) else "missing_val_predictions"
                    summary = summarize([evaluated[k] for k in use]) if status == "complete" else {}
                    if status == "complete":
                        complete.append(dom)
                        summary |= {k: evaluated[use[0]][k] for k in ("n_test", "n_test_positive")}
                    out.append(base | dict(scope="domain", domain=dom, status=status, n_seeds=len(use),
                                           domains_expected=1, domains_scored=int(status == "complete")) | summary)
                    for key in use:
                        source, result = locked[key], evaluated[key]
                        sig = float(np.exp(-np.logaddexp(0, -source.cutoff)))
                        out.append(base | dict(scope="domain_seed", domain=dom, status="complete", seed=key[3],
                            n_seeds=1, domains_expected=1, domains_scored=1, val_source=source.source,
                            threshold_logit=source.cutoff, threshold_probability=sig, val_realized_recall=source.val_recall,
                            n_val=source.n_val, n_val_positive=source.n_val_positive, n_test=result["n_test"],
                            n_test_positive=result["n_test_positive"]) | summarize([result]))

                full = len(complete) == len(domains)
                macro = base | dict(scope="stream_macro", status="complete" if full else "missing_val_predictions",
                                    n_seeds=len(SEEDS) if full else 0, domains_expected=len(domains), domains_scored=len(complete))
                if not full:
                    out.append(macro)
                if complete:
                    groups = [[evaluated[stream, timing, method, seed, dom, target] for dom in complete] for seed in SEEDS]
                    seed_macro = [{key: mean(r[key] for r in g) if all(r[key] is not None for r in g) else None
                                   for key in MEASURES} for g in groups]
                    identity = macro if full else base | dict(scope="available_domain_macro", status="partial",
                        domain="+".join(complete), n_seeds=len(SEEDS), domains_expected=len(domains), domains_scored=len(complete))
                    out.append(identity | summarize(seed_macro))
    return out


def write_once(path, content):
    if path.exists():
        check(path.read_bytes() == content, f"Preserve the previous result and choose a new output directory: {path}")
    else:
        with path.open("xb") as output:
            output.write(content)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--val-dir", type=Path, help="Private directory of optional frozen-checkpoint VAL exports")
    args = p.parse_args()
    archive = Archive(args.project_dir.resolve(), args.val_dir)
    try:
        thresholds = lock_val(archive)
        result = score_test(archive, thresholds)
    finally:
        archive.close()
    rows = rows_for_release(thresholds, result)
    domain_seed_count = len(result) // len(TARGETS)
    expected = sum(map(len, ORDERS.values())) * len(ARMS) * len(SEEDS)
    audit = dict(status="complete" if domain_seed_count == expected else "partial_saved_val_coverage",
                 usable_domain_seed_cells=domain_seed_count, expected_domain_seed_cells=expected,
                 thresholds_locked=len(thresholds), sources=dict(sorted(Counter(t.source for t in thresholds.values()).items())),
                 full_stream_macros=sum(r["scope"] == "stream_macro" and r["status"] == "complete" for r in rows),
                 rules="Final checkpoints. Select on VAL logits before opening test outcomes. Preserve ties. Equal-domain means within seed, then equal-seed means and sample SD. A missing arm or domain is never imputed.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_data = StringIO()
    writer = csv.DictWriter(csv_data, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = csv_data.getvalue().encode()
    audit["output_sha256"] = digest(output)
    write_once(args.out_dir / "clinical_workload_val_tuned.csv", output)
    write_once(args.out_dir / "clinical_workload_val_tuned_audit.json", (json.dumps(audit, indent=2) + "\n").encode())
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
