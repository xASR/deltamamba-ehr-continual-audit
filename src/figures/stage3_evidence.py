"""Verified read-only inputs and numeric provenance for Stage 3A."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
GROUPS = {
    "p1": ("scored", "score_audit.json", "outputs"),
    "p2": ("phase2_results/phase2_scored", "phase2_score_audit.json", "outputs"),
    "add": ("manuscript_kit/addons", "upgrade_audit.json", "outputs"),
    "val": ("transplant/scored/val", "score_audit.json", "artifacts"),
    "test": ("transplant/scored/test_descriptive", "score_audit.json", "artifacts"),
}
STREAMS = ("p12", "p19_ab", "p19_ba")
DISPLAY = {
    "p12": "P12",
    "p19_ab": "P19 A→B",
    "p19_ba": "P19 B→A",
    "reverse_p12": "P12 reverse",
    "p19_both": "P19 composite",
}
TIMINGS = ("vanilla", "time_embedding", "direct_dt", "decoupled")
METHODS = ("seq_ft", "ewc", "lwf", "replay", "sgfc")
NAMES = {
    "seq_ft": "Seq-FT",
    "ewc": "EWC",
    "lwf": "LwF",
    "replay": "Replay",
    "sgfc": "SGFC",
    "vanilla": "Vanilla",
    "time_embedding": "Time embedding",
    "direct_dt": "Direct Δt",
    "decoupled": "Decoupled",
    "grud": "GRU-D",
    "pooled": "Pooled",
    "paired": "Paired",
    "shuffled": "Shuffled",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def save_csv(path, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


@dataclass(frozen=True)
class Row:
    fields: dict[str, str]
    path: str
    line: int

    def __getitem__(self, key):
        return self.fields[key]


@dataclass(frozen=True)
class Number:
    value: float
    refs: tuple[str, ...]
    operation: str = "CSV field"


class Evidence:
    def __init__(self, project=PROJECT):
        self.project = project.resolve()
        self.audits = {}
        self.files = {}
        self.tables = {}
        self.numbers = []
        self.section = ""
        for group, (folder, name, field) in GROUPS.items():
            path = self.project / folder / name
            audit = json.loads(path.read_bytes())
            require(audit["status"] == "complete", f"Incomplete input audit: {path}")
            self.audits[group] = audit
            self.files[f"{folder}/{name}"] = hash_file(path)
            for filename, receipt in audit[field].items():
                file = path.parent / filename
                raw = file.read_bytes()
                digest = sha256(raw).hexdigest()
                require(digest == receipt["sha256"], f"Changed audited file: {file}")
                if "bytes" in receipt:
                    require(len(raw) == receipt["bytes"], f"Unexpected byte count: {file}")
                self.files[f"{folder}/{filename}"] = digest
                if file.suffix == ".csv":
                    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
                    rows = [Row(dict(row), f"{folder}/{filename}", reader.line_num) for row in reader]
                    if "rows" in receipt:
                        require(len(rows) == receipt["rows"], f"Unexpected row count: {file}")
                    self.tables[group, filename] = rows
        for phase in ("p1", "p2"):
            a = self.audits[phase]
            require(
                a["missing_prediction_rows"] == a["extra_prediction_rows"] == 0 and len(a["seeds"]) == 3,
                f"Incomplete prediction accounting in {phase}",
            )
        for split, test in (("val", False), ("test", True)):
            a = self.audits[split]
            require(
                a["missing_or_extra_prediction_rows"] == 0 and a["sealed_test_labels_read"] is test,
                f"Transplant provenance error: {split}",
            )
        require(
            self.audits["val"]["input_sha256"] == self.audits["test"]["input_sha256"],
            "Transplant splits use different input bundles",
        )
        require(
            self.audits["p2"]["phase1_audit_sha256"] == self.files["scored/score_audit.json"]
            and self.audits["add"]["phase2_score_audit_sha256"]
            == self.files["phase2_results/phase2_scored/phase2_score_audit.json"],
            "Phase audits disagree",
        )
        design = self.project / "manuscript_kit/design_settings.csv"
        self.files["manuscript_kit/design_settings.csv"] = hash_file(design)
        with design.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.tables["design", design.name] = [
                Row(dict(row), "manuscript_kit/design_settings.csv", reader.line_num) for row in reader
            ]
        self.final = {
            stream: max(int(r["stage"]) for r in self.rows("p1", "metrics_summary.csv", stream=stream))
            for stream in (*STREAMS, "reverse_p12", "p12_pooled", "p19_pooled")
        }

    def rows(self, group, name, **where):
        return [r for r in self.tables[group, name] if all(r[k] == str(v) for k, v in where.items())]

    def row(self, group, name, **where):
        rows = self.rows(group, name, **where)
        require(len(rows) == 1, f"{group}/{name} expected one row for {where}, got {len(rows)}")
        return rows[0]

    def number(self, row, key):
        v = float(row[key])
        require(math.isfinite(v), f"Non-finite field {row.path}:{row.line}:{key}")
        return Number(v, (f"{row.path}:L{row.line}:{key}",))

    def calc(self, operation, value, *parts):
        return Number(float(value), tuple(dict.fromkeys(p for a in parts for p in a.refs)), operation)

    def use(self, name, number):
        if isinstance(number, (list, tuple)):
            return [self.use(f"{name}[{i}]", a) for i, a in enumerate(number)]
        require(isinstance(number, Number), f"Untracked number: {name}")
        self.numbers.append(
            dict(
                section=self.section,
                statistic=name,
                value=format(number.value, ".17g"),
                expression=number.operation,
                source=" | ".join(number.refs),
            )
        )
        return number.value

    def fmt(self, name, value, pattern=".5f"):
        return format(self.use(name, value), pattern)

    def setting(self, setting):
        return self.number(self.row("design", "design_settings.csv", setting=setting), "value")

    def v(self, row, field, label=None):
        return self.use(label or field, self.number(row, field))

    def triple(self, row, label):
        return tuple(self.v(row, k, f"{label}.{k}") for k in ("estimate", "ci_low", "ci_high"))

    def metrics(self, stream, timing, method, scope, *, group="p1", domain=None, seed=None):
        if stream not in self.final:
            raise KeyError(stream)
        where = dict(stream=stream, timing=timing, method=method, stage=self.final[stream], scope=scope)
        if domain is not None:
            where["domain_id"] = domain
        if seed is not None:
            where["seed"] = seed
        return self.row(group, "metrics_by_seed.csv" if seed is not None else "metrics_summary.csv", **where)

    def phase2_contrast(self, stream, metric, reference, method="paired"):
        return self.row(
            "p2", "bootstrap_contrasts.csv", stream=stream, metric=metric, method=method, reference=reference
        )

    def effect(self, split, stream, kind, term, *, scope="prior_macro", domain=None):
        q = dict(stream=stream, kind=kind, term=term, scope=scope)
        if domain is not None:
            q["domain"] = domain
        return self.row(split, "effects.csv", **q)

    def ratio(self, numerator, denominator, operation="numerator / denominator"):
        require(denominator.value != 0, f"Zero denominator for {operation}")
        return self.calc(operation, numerator.value / denominator.value, numerator, denominator)

    def verify_unchanged(self):
        for name, digest in self.files.items():
            require(hash_file(self.project / name) == digest, f"Input changed while reading: {name}")
