"""Build the public PhysioNet cohorts for the locked DeltaMamba-EHR protocol.

Requires Python 3.10+ and NumPy. Download and build both cohorts on CPU:
    python build_datasets.py --raw_dir raw --out_dir processed

Use --no_download for existing files. Put set-a/b/c folders or archives and
Outcomes-a/b/c.txt in raw/p12, and training_setA/B folders or ZIPs in raw/p19.
The release layouts also work, with training/training_setA/B under raw/p19.

Upload only processed/ to the training dataset. The sibling
processed_test_labels/ directory is for the split steward and final scorer.
Neither scaling statistics nor per-record test outcomes are in processed/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator

import numpy as np


SCHEMA_VERSION = 1
SPLIT_SALT = "20261127"
SPLITS = ("train", "val", "test")
STATIC_NAMES = ("Age", "Gender")
P12_NAMES = tuple(
    "Albumin ALP ALT AST Bilirubin BUN Cholesterol Creatinine DiasABP FiO2 GCS "
    "Glucose HCO3 HCT HR K Lactate Mg MAP MechVent Na NIDiasABP NIMAP NISysABP "
    "PaCO2 PaO2 pH Platelets RespRate SaO2 SysABP Temp TropI TropT Urine WBC Weight".split()
)
P19_NAMES = tuple(
    "HR O2Sat Temp SBP MAP DBP Resp EtCO2 BaseExcess HCO3 FiO2 pH PaCO2 SaO2 AST "
    "BUN Alkalinephos Calcium Chloride Creatinine Bilirubin_direct Glucose Lactate "
    "Magnesium Phosphate Potassium Bilirubin_total TroponinI Hct Hgb PTT WBC "
    "Fibrinogen Platelets".split()
)
P12_DOMAINS = {"1": "CCU", "2": "CSRU", "3": "MICU", "4": "SICU"}
P19_DOMAINS = {"A": "Hospital A", "B": "Hospital B"}
P12_ID = re.compile(r"[0-9]+")
P19_ID = re.compile(r"p[0-9]+")
P12_MINUTE = re.compile(r"([0-9]+):([0-5][0-9])")
P12_CHANNELS = {name: column for column, name in enumerate(P12_NAMES)}
S3 = "https://physionet-open.s3.amazonaws.com/"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    release: str
    channels: tuple[str, ...]
    domains: dict[str, str]
    raw_counts: dict[str, int]
    landmark_min: int
    endpoint: str
    license_name: str
    license_url: str
    citation: str

    @property
    def source_url(self) -> str:
        return f"https://physionet.org/content/{self.release}/1.0.0/"

    @property
    def files_url(self) -> str:
        return f"https://physionet.org/files/{self.release}/1.0.0/"


P12 = DatasetSpec(
    "p12", "challenge-2012", P12_NAMES, P12_DOMAINS, dict.fromkeys("ABC", 4000), 2880,
    "In-hospital mortality using observations through ICU hour 48",
    "Open Data Commons Attribution License v1.0",
    "https://opendatacommons.org/licenses/by/1-0/",
    "Silva et al., Predicting In-Hospital Mortality of Patients in Intensive Care: "
    "The PhysioNet/Computing in Cardiology Challenge 2012.",
)
P19 = DatasetSpec(
    "p19", "challenge-2019", P19_NAMES, P19_DOMAINS, {"A": 20336, "B": 20000}, 720,
    "Incident challenge-defined sepsis after ICU hour 12 through recorded follow-up",
    "Creative Commons Attribution 4.0 International",
    "https://creativecommons.org/licenses/by/4.0/",
    "Reyna et al., Early Prediction of Sepsis From Clinical Data: The PhysioNet/"
    "Computing in Cardiology Challenge 2019, doi:10.1097/CCM.0000000000004145.",
)


@dataclass
class Record:
    record_id: str
    partition: str
    domain: str
    outcome: int
    times_min: np.ndarray
    values: np.ndarray
    static: np.ndarray
    split: str = ""


@dataclass
class Audit:
    partitions: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    exclusions: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    transformations: Counter = field(default_factory=Counter)
    inputs: dict[str, str] = field(default_factory=dict)


def _open_url(url: str, timeout: float = 18):
    request = urllib.request.Request(url, headers={"User-Agent": "DeltaMamba-EHR/1.0"})
    for attempt in range(3):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            if (error.code not in (408, 425, 429) and error.code < 500) or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(0.5 * (2 ** attempt))


def _atomic_write(path: Path, mode: str, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"encoding": "utf-8", "newline": "\n"} if mode == "w" else {}
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **options) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _download(url: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size:
        return

    def copy(stream):
        with _open_url(url) as response:
            content_type = response.headers.get_content_type()
            if content_type == "text/html":
                raise ValueError(f"Received HTML instead of a data file from {url}")
            shutil.copyfileobj(response, stream)
            length = response.headers.get("Content-Length")
            if length is not None and stream.tell() != int(length):
                raise OSError(f"Incomplete download from {url}")
            if stream.tell() == 0:
                raise OSError(f"Empty download from {url}")

    _atomic_write(destination, "wb", copy)


def _local_archive(
    root: Path, folders: tuple[str, ...], archives: tuple[str, ...], suffix: str,
    pattern: re.Pattern, expected: int,
) -> Path | None:
    for name in archives:
        path = root / name
        if path.is_file() and path.stat().st_size:
            return path
    for name in folders:
        path = root / name
        if path.is_dir() and sum(bool(pattern.fullmatch(file.stem))
                                 for file in path.glob(f"*{suffix}")) == expected:
            return path
    return None


def _p19_s3_records(group: str) -> list[tuple[str, str]]:
    prefix = f"challenge-2019/1.0.0/training/{group}/"
    params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    keys = []
    while True:
        with _open_url(S3 + "?" + urllib.parse.urlencode(params)) as response:
            root = ET.fromstring(response.read())
        for entry in root.findall("{*}Contents"):
            key = entry.findtext("{*}Key", "")
            name = PurePosixPath(key).name
            if key == prefix + name and name.endswith(".psv") and P19_ID.fullmatch(name[:-4]):
                keys.append((name, S3 + urllib.parse.quote(key, safe="/")))
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            return keys
        params["continuation-token"] = token


def _p19_http_records(group: str) -> list[tuple[str, str]]:
    base = P19.files_url + f"training/{group}/"
    with _open_url(base) as response:
        document = response.read().decode("utf-8")
    names = sorted(set(re.findall(r'href="(p[0-9]+\.psv)"', document)))
    return [(name, base + name) for name in names]


def _p19_group(root: Path, partition: str, download: bool, workers: int, audit: Audit) -> Path:
    group = f"training_set{partition}"
    zip_name = f"{group}.zip"
    expected = P19.raw_counts[partition]
    path = _local_archive(root, (group, f"training/{group}"), (zip_name,), ".psv", P19_ID, expected)
    if path is not None:
        audit.inputs[partition] = f"local:{path.name}"
        return path
    if not download:
        raise FileNotFoundError(f"Put {zip_name} or the complete {group}/ in {root}")

    for base in (
        "https://archive.physionet.org/users/shared/challenge-2019/",
        P19.files_url,
    ):
        url = base + zip_name
        try:
            path = root / zip_name
            _download(url, path)
            if not zipfile.is_zipfile(path):
                raise ValueError(f"Invalid ZIP at {path}. Move the file aside and retry.")
            audit.inputs[partition] = url
            return path
        except (OSError, ValueError) as error:
            if path.is_file():
                raise
            print(f"{group}: archive unavailable ({error}); trying the next source", file=sys.stderr)

    try:
        entries = _p19_s3_records(group)
        if len(entries) != expected:
            raise ValueError(f"Open S3 index listed {len(entries)} of {expected} records")
    except (OSError, ValueError, ET.ParseError) as error:
        print(f"{group}: {error}; trying the PhysioNet file index", file=sys.stderr)
        entries = _p19_http_records(group)
    if len(entries) != expected or len({name for name, _ in entries}) != expected:
        raise ValueError(f"{group}: source did not list {expected} distinct PSV records")

    print(f"{group}: caching {expected} individual public files with {workers} workers", file=sys.stderr)
    folder = root / group

    def fetch(entry: tuple[str, str]) -> None:
        name, url = entry
        _download(url, folder / name)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, _ in enumerate(executor.map(fetch, entries), start=1):
            if index % 2000 == 0 or index == expected:
                print(f"{group}: {index}/{expected} cached", file=sys.stderr)
    audit.inputs[partition] = entries[0][1].rsplit("/", 1)[0] + "/"
    return folder


def _p12_group(root: Path, partition: str, download: bool, audit: Audit) -> tuple[Path, Path]:
    group = f"set-{partition.lower()}"
    name = f"{group}.tar.gz"
    records = _local_archive(root, (group,), (name, f"{group}.zip"), ".txt", P12_ID,
                             P12.raw_counts[partition])
    audit.inputs[partition] = f"local:{records.name}" if records else P12.files_url + name
    if records is None:
        if not download:
            raise FileNotFoundError(f"Put {name}, {group}.zip or the complete {group}/ in {root}")
        records = root / name
        _download(P12.files_url + name, records)
    outcomes = root / f"Outcomes-{partition.lower()}.txt"
    audit.inputs[f"{partition}_outcomes"] = (
        f"local:{outcomes.name}" if outcomes.is_file() else P12.files_url + outcomes.name
    )
    if not outcomes.is_file():
        if not download:
            raise FileNotFoundError(outcomes)
        _download(P12.files_url + outcomes.name, outcomes)
    return records, outcomes


def _record_bytes(path: Path, suffix: str, regex: re.Pattern) -> Iterator[tuple[str, str]]:
    def stem(member: str) -> str | None:
        entry = PurePosixPath(member)
        if entry.suffix == suffix and regex.fullmatch(entry.stem):
            return entry.stem
        return None

    if path.is_dir():
        for file in sorted(path.glob(f"*{suffix}")):
            identifier = stem(file.name)
            if identifier is not None and file.is_file():
                yield identifier, file.read_text(encoding="utf-8-sig")
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                identifier = stem(member.filename)
                if identifier is not None and not member.is_dir():
                    yield identifier, archive.read(member).decode("utf-8-sig")
    else:
        # Read archive members directly. This never extracts paths or symbolic links.
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                identifier = stem(member.name)
                if identifier is not None and member.isfile():
                    with archive.extractfile(member) as stream:
                        yield identifier, stream.read().decode("utf-8-sig")


def _number(text: str | None) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return math.nan
    # Guard conversion to the FP32 artifact dtype as well.
    if not math.isfinite(value) or abs(value) > 3.402823466e38:
        return math.nan
    return value


def _columns(reader: csv.DictReader, required: Iterable[str]) -> None:
    names = reader.fieldnames or []
    if len(names) != len(set(names)) or set(required) - set(names):
        raise ValueError(f"Unexpected columns: {names}")


def _read_p12_outcomes(path: Path) -> dict[str, float]:
    outcomes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _columns(reader, ("RecordID", "In-hospital_death"))
        for row in reader:
            identifier = (row["RecordID"] or "").strip()
            if not P12_ID.fullmatch(identifier):
                raise ValueError(f"{path}: malformed outcome RecordID")
            identifier = str(int(identifier))
            if identifier in outcomes:
                raise ValueError(f"{path}: duplicate outcome RecordID {identifier}")
            outcomes[identifier] = _number(row["In-hospital_death"])
    return outcomes


def parse_p12_record(
    record_id: str, partition: str, raw: str, outcome: float | None, stats: Counter,
) -> tuple[Record | None, str]:
    reader = csv.DictReader(io.StringIO(raw))
    _columns(reader, ("Time", "Parameter", "Value"))
    dynamic = defaultdict(lambda: defaultdict(list))
    static = defaultdict(list)
    domains = set()

    for row in reader:
        stamp = P12_MINUTE.fullmatch((row["Time"] or "").strip())
        if stamp is None:
            return None, "invalid_timestamp"
        hours, minutes = map(int, stamp.groups())
        minute = 60 * hours + minutes
        if minute > P12.landmark_min:
            stats["p12_rows_after_48h_discarded"] += 1
            continue
        name = (row["Parameter"] or "").strip()
        # Convert the documented sentinel before deduplicating observations.
        value = _number(row["Value"])
        if value == -1.0:
            stats["p12_minus_one_rows_marked_missing"] += 1
            value = math.nan
        if minute == 0 and name == "RecordID":
            if not math.isfinite(value) or value != int(record_id):
                raise ValueError(f"P12 RecordID mismatch for {record_id}")
        elif minute == 0 and name == "ICUType" and math.isfinite(value):
            domains.add(str(int(value)) if value.is_integer() else "invalid")
        elif minute == 0 and name in STATIC_NAMES and math.isfinite(value):
            if name == "Age" or value in (0.0, 1.0):
                static[name].append(value)
        elif name in P12_CHANNELS and math.isfinite(value):
            dynamic[minute][P12_CHANNELS[name]].append(value)

    if len(domains) != 1 or not domains.issubset(P12_DOMAINS):
        return None, "invalid_or_missing_icu_type"
    if outcome not in (0.0, 1.0):
        return None, "missing_or_invalid_mortality_outcome"

    times = np.array(sorted(dynamic), dtype=np.uint16)
    values = np.full((len(times), len(P12_NAMES)), np.nan, dtype=np.float32)
    for index, minute in enumerate(times):
        for channel, observed in dynamic[int(minute)].items():
            if len(observed) == 1:
                values[index, channel] = observed[0]
            else:
                stats["p12_duplicate_measurements_collapsed"] += len(observed) - 1
                values[index, channel] = np.median(observed)
    age = np.median(static["Age"]) if static["Age"] else np.nan
    sexes = set(static["Gender"])
    sex = next(iter(sexes)) if len(sexes) == 1 else np.nan
    return Record(record_id, partition, next(iter(domains)), int(outcome), times, values,
                  np.asarray([age, sex], dtype=np.float32)), ""


def parse_p19_record(
    record_id: str, partition: str, raw: str, stats: Counter,
) -> tuple[Record | None, str]:
    reader = csv.reader(io.StringIO(raw), delimiter="|")
    header = next(reader, [])
    required = (*P19_NAMES, *STATIC_NAMES, "ICULOS", "SepsisLabel")
    if len(header) != len(set(header)) or set(required) - set(header):
        raise ValueError(f"{record_id}: unexpected P19 PSV columns")
    columns = {name: header.index(name) for name in required}
    dynamic = [columns[name] for name in P19_NAMES]
    landmark = P19.landmark_min // 60
    observed_times = []
    observed_values = []
    static = np.full(len(STATIC_NAMES), np.nan, dtype=np.float32)
    first_positive = 0
    first_hour = 0
    end_hour = 0
    bad_labels = False

    for row in reader:
        if len(row) != len(header):
            return None, "malformed_hour_row"
        raw_iculos = _number(row[columns["ICULOS"]])
        if not math.isfinite(raw_iculos) or not raw_iculos.is_integer() or raw_iculos < 1:
            return None, "invalid_hour_index"
        hour = int(raw_iculos)
        if first_hour == 0:
            first_hour = hour
            if first_hour > 1:
                stats["p19_records_starting_after_hour_1"] += 1
        elif hour != end_hour + 1:
            return None, "invalid_hour_index"
        end_hour = hour
        label = _number(row[columns["SepsisLabel"]])
        if label == 1 and first_positive == 0:
            first_positive = hour
        if label not in (0, 1) or (label == 0 and first_positive > 0):
            bad_labels = True
        if hour > landmark:
            continue
        for i, name in enumerate(STATIC_NAMES):
            if np.isnan(static[i]):
                value = _number(row[columns[name]])
                if name == "Age" or value in (0.0, 1.0):
                    static[i] = value
        # P19 uses NaN. Signed clinical measurements, including -1, remain valid.
        values = [_number(row[column]) for column in dynamic]
        if any(map(math.isfinite, values)):
            observed_times.append(60 * hour)
            observed_values.append(values)
        else:
            stats["p19_empty_landmark_hours_dropped"] += 1

    if first_hour == 0 or end_hour < landmark:
        return None, "shorter_than_12h"
    if first_hour > landmark:
        return None, "starts_after_landmark"
    if bad_labels:
        return None, "inconsistent_sepsis_label"
    if first_positive == first_hour:
        return None, "first_hour_positive_left_censored"
    if first_positive:
        onset = first_positive + 6
        if onset <= landmark:
            return None, "sepsis_at_or_before_landmark"
        if onset > end_hour:
            return None, "onset_after_recorded_followup"

    return Record(
        record_id, partition, partition, int(first_positive != 0),
        np.array(observed_times, dtype=np.uint16),
        np.asarray(observed_values, dtype=np.float32).reshape(-1, len(P19_NAMES)), static,
    ), ""

def ingest(spec: DatasetSpec, root: Path, download: bool, workers: int) -> tuple[list[Record], Audit]:
    audit = Audit()
    records = []
    seen = set()
    for partition, expected in spec.raw_counts.items():
        print(f"{spec.name.upper()} {partition}: reading {expected:,} release records", file=sys.stderr)
        local_ids = set()
        if spec.name == "p12":
            data, label_file = _p12_group(root, partition, download, audit)
            labels = _read_p12_outcomes(label_file)
            files = _record_bytes(data, ".txt", P12_ID)
        else:
            data = _p19_group(root, partition, download, workers, audit)
            files = _record_bytes(data, ".psv", P19_ID)

        counts = audit.partitions[partition]
        for stem, raw in files:
            identifier = str(int(stem)) if spec.name == "p12" else f"p{int(stem[1:]):06d}"
            if identifier in seen:
                raise ValueError(f"{spec.name}: duplicate record ID {identifier}")
            seen.add(identifier)
            local_ids.add(identifier)
            counts["raw_records"] += 1
            if spec.name == "p12":
                record, reason = parse_p12_record(identifier, partition, raw, labels.get(identifier),
                                                  audit.transformations)
            else:
                record, reason = parse_p19_record(identifier, partition, raw, audit.transformations)
            if record is None:
                audit.exclusions[partition][reason] += 1
            else:
                records.append(record)
                counts["eligible_records"] += 1
                counts["eligible_positives"] += record.outcome
        if len(local_ids) != expected:
            raise ValueError(f"{spec.name} {partition}: found {len(local_ids):,}, expected {expected:,}")
        if spec.name == "p12":
            counts["outcome_rows"] = len(labels)
            counts["raw_ids_without_outcome_row"] = len(local_ids - labels.keys())
            counts["outcome_ids_without_raw_file"] = len(labels.keys() - local_ids)
    if not records:
        raise ValueError(f"{spec.name}: zero eligible records")
    return records, audit


def assign_splits(records: list[Record], dataset: str) -> str:
    strata = defaultdict(list)
    for record in records:
        partition = record.partition if dataset == "p12" else ""
        strata[(partition, record.domain, record.outcome)].append(record)
    for members in strata.values():
        members.sort(key=lambda r: hashlib.sha256(
            f"{SPLIT_SALT}|{dataset}|{r.record_id}".encode("ascii")
        ).digest())
        n_train = 70 * len(members) // 100
        n_val = 10 * len(members) // 100
        for index, record in enumerate(members):
            record.split = SPLITS[(index >= n_train) + (index >= n_train + n_val)]

    records.sort(key=lambda record: record.record_id)
    manifest = hashlib.sha256()
    for record in records:
        line = f"{dataset}|{record.record_id}|{record.partition}|{record.domain}|{record.split}\n"
        manifest.update(line.encode("ascii"))
    return manifest.hexdigest()


def _quantiles(values: Iterable[float]) -> dict[str, float] | None:
    vector = np.asarray(list(values), dtype=np.float64)
    if not len(vector):
        return None
    return dict(zip(("min", "p25", "p50", "p75", "p90", "p95", "p99", "max"),
                    np.percentile(vector, (0, 25, 50, 75, 90, 95, 99, 100)).tolist()))


def _counts(records: list[Record]) -> dict:
    positive = sum(r.outcome for r in records)
    n = len(records)
    return {"n": n, "positive": positive, "negative": n - positive,
            "prevalence": positive / n if n else None}


def _gap_stats(histogram: np.ndarray) -> dict:
    n = int(histogram.sum())
    if not n:
        return {"n": 0, "fraction_over_1h": None, "hours": None}
    cumulative = histogram.cumsum()
    nonzero = np.flatnonzero(histogram)
    def quantile(q):
        rank = q * (n - 1)
        lower = int(np.searchsorted(cumulative, int(math.floor(rank)) + 1))
        upper = int(np.searchsorted(cumulative, int(math.ceil(rank)) + 1))
        return (lower + (rank - math.floor(rank)) * (upper - lower)) / 60
    summary = {f"p{p}": quantile(p / 100) for p in (25, 50, 75, 90, 95, 99)}
    summary.update(min=float(nonzero[0]) / 60, max=float(nonzero[-1]) / 60)
    return {"n": n, "fraction_over_1h": int(histogram[61:].sum()) / n, "hours": summary}


def _timing_profile(records: list[Record], spec: DatasetSpec) -> dict:
    channels = len(spec.channels)
    end = spec.landmark_min
    global_hist = np.zeros(end + 1, dtype=np.int64)
    channel_hist = np.zeros((channels, end + 1), dtype=np.int64)
    observed_counts = np.zeros(channels, dtype=np.int64)
    lengths, densities, entry, tail, patient_gap = [], [], [], [], []
    for record in records:
        time_min = record.times_min.astype(np.int32)
        obs = np.isfinite(record.values).T
        channel, event = np.nonzero(obs)
        lengths.append(len(time_min))
        densities.append(len(event) / (end / 60))
        observed_counts += obs.sum(axis=1)
        tail.append((end - time_min[-1]) / 60 if len(time_min) else end / 60)
        if len(time_min):
            entry.append(time_min[0] / 60)
        gaps = np.diff(time_min)
        if len(gaps):
            np.add.at(global_hist, gaps, 1)
            patient_gap.append(float(np.median(gaps)) / 60)
        same_channel = channel[1:] == channel[:-1]
        elapsed = np.diff(time_min[event])
        np.add.at(channel_hist, (channel[1:][same_channel], elapsed[same_channel]), 1)
    tokens = sum(lengths)
    return {
        "empty_sequences": lengths.count(0), "event_tokens": tokens,
        "events_per_record": _quantiles(lengths),
        "measurements_per_hour_per_record": _quantiles(densities),
        "first_event_hours": _quantiles(entry), "landmark_tail_hours": _quantiles(tail),
        "patient_median_interevent_hours": _quantiles(patient_gap),
        "global_interevent_gaps": _gap_stats(global_hist),
        "all_channel_gaps": _gap_stats(channel_hist.sum(axis=0)),
        "per_channel": {
            name: {"observations": int(observed_counts[i]),
                   "observed_fraction_of_event_tokens": float(observed_counts[i] / tokens) if tokens else None,
                   "consecutive_observation_gaps": _gap_stats(channel_hist[i])}
            for i, name in enumerate(spec.channels)
        },
    }


def _write_artifacts(
    spec: DatasetSpec, records: list[Record], audit: Audit, manifest: str,
    out_dir: Path, labels_dir: Path,
) -> dict:
    splits = np.asarray([r.split for r in records])
    outcomes = np.asarray([r.outcome for r in records], dtype=np.int8)
    ids = np.asarray([r.record_id for r in records])
    domains = np.asarray([r.domain for r in records])
    is_test = splits == "test"
    offsets = np.zeros(len(records) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r.times_min) for r in records])
    common = dict(schema_version=np.int32(SCHEMA_VERSION), dataset=spec.name,
                  manifest_sha256=manifest)
    artifact = out_dir / f"{spec.name}.npz"
    seal = labels_dir / f"{spec.name}_test_labels.npz"
    _atomic_write(seal, "wb", lambda f: np.savez_compressed(
        f, **common, record_id=ids[is_test], domain_id=domains[is_test], outcome=outcomes[is_test],
    ))
    _atomic_write(artifact, "wb", lambda f: np.savez_compressed(
        f, **common, record_id=ids, domain_id=domains, split=splits,
        release_partition=np.asarray([r.partition for r in records]),
        outcome=np.where(is_test, -1, outcomes).astype(np.int8),
        offsets=offsets, times_min=np.concatenate([r.times_min for r in records]),
        values=np.concatenate([r.values for r in records], axis=0),
        static=np.stack([r.static for r in records]), dynamic_names=np.asarray(spec.channels),
        static_names=np.asarray(STATIC_NAMES), landmark_min=np.uint16(spec.landmark_min),
    ))
    by_domain = {}
    for code, name in spec.domains.items():
        subset = [r for r in records if r.domain == code]
        by_domain[code] = {
            "name": name, **_counts(subset),
            "splits": {split: _counts([r for r in subset if r.split == split]) for split in SPLITS},
            "timing": _timing_profile(subset, spec),
        }
    partitions = {}
    for code in spec.raw_counts:
        subset = [r for r in records if r.partition == code]
        counts = audit.partitions[code]
        reasons = dict(sorted(audit.exclusions[code].items()))
        if counts["raw_records"] != len(subset) + sum(reasons.values()):
            raise RuntimeError(f"{spec.name} {code}: eligibility counts did not reconcile")
        partitions[code] = {**counts, **_counts(subset), "exclusions": reasons}

    h = hashlib.sha256()
    with artifact.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    report = {
        "schema_version": SCHEMA_VERSION, "dataset": spec.name,
        "release": spec.source_url, "endpoint": spec.endpoint,
        "unit_of_disjointness": "released ICU stay" if spec.name == "p12" else "released patient record",
        "license": spec.license_name, "license_url": spec.license_url,
        "citation": spec.citation, "inputs": audit.inputs,
        "landmark_hours": spec.landmark_min / 60,
        "split_salt": SPLIT_SALT, "manifest_sha256": manifest,
        "artifact": artifact.name, "artifact_sha256": h.hexdigest(),
        "eligible": _counts(records), "partitions": partitions,
        "preprocessing_counts": dict(sorted(audit.transformations.items())),
        "splits": {split: _counts([r for r in records if r.split == split]) for split in SPLITS},
        "timing": _timing_profile(records, spec), "domains": by_domain,
    }
    _atomic_write(out_dir / f"{spec.name}_audit.json", "w",
                  lambda f: json.dump(report, f, indent=2, allow_nan=False))
    return report


@dataclass(frozen=True)
class TrainScaler:
    dynamic_median: np.ndarray
    dynamic_iqr: np.ndarray
    dynamic_mean_scaled: np.ndarray
    age_median: np.float32
    age_iqr: np.float32


class Cohort:
    """Ragged artifact reader for CPU preprocessing and the training runner.

    indices("3", "train") selects P12 MICU training stays. Fit only on the
    permitted source or offline-pooled training indices. batch() returns NumPy
    arrays matching models.TemporalBatch, except outcomes and IDs stay separate.
    """

    def __init__(self, path: Path | str):
        with np.load(path, allow_pickle=False) as payload:
            if int(payload["schema_version"]) != SCHEMA_VERSION:
                raise ValueError(f"Unsupported cohort schema in {path}")
            self.dataset = str(payload["dataset"])
            self.manifest_sha256 = str(payload["manifest_sha256"])
            self.landmark_min = int(payload["landmark_min"])
            for name in ("record_id", "domain_id", "release_partition", "split", "outcome",
                         "offsets", "times_min", "values", "static", "dynamic_names", "static_names"):
                setattr(self, name, payload[name])
        n, j = len(self.record_id), len(self.dynamic_names)
        if (self.offsets.shape != (n + 1,) or self.offsets[0] != 0
                or np.any(np.diff(self.offsets) < 0) or self.offsets[-1] != len(self.times_min)
                or self.values.shape != (len(self.times_min), j) or self.static.shape != (n, 2)
                or any(x.shape != (n,) for x in (self.split, self.outcome, self.domain_id, self.release_partition))
                or not np.isin(self.split, SPLITS).all() or np.unique(self.record_id).size != n):
            raise ValueError(f"Malformed ragged cohort in {path}")
        test = self.split == "test"
        if not np.all(self.outcome[test] == -1) or not np.isin(self.outcome[~test], (0, 1)).all():
            raise ValueError(f"Invalid outcomes or unsealed test labels in {path}")

    def indices(self, domain: str | int, split: str) -> np.ndarray:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split}")
        return np.flatnonzero((self.domain_id == str(domain)) & (self.split == split))

    def lengths(self, indices: Iterable[int]) -> np.ndarray:
        item = self._indices(indices)
        return self.offsets[item + 1] - self.offsets[item]

    def _indices(self, indices: Iterable[int]) -> np.ndarray:
        item = np.asarray(list(indices), dtype=np.int64)
        if item.ndim != 1 or np.any(item < 0) or np.any(item >= len(self.record_id)):
            raise IndexError("Indices must address cohort rows")
        return item

    def fit_scaler(self, train_indices: Iterable[int]) -> TrainScaler:
        item = self._indices(train_indices)
        if not len(item) or not np.all(self.split[item] == "train") or len(np.unique(item)) != len(item):
            raise ValueError("Scaler requires distinct permitted training records")
        rows = np.concatenate([self.values[self.offsets[i]:self.offsets[i + 1]] for i in item])
        medians = np.zeros(rows.shape[1], dtype=np.float32)
        iqrs = np.ones_like(medians)
        means = np.zeros_like(medians)
        for column in range(rows.shape[1]):
            values = rows[:, column]
            valid = values[np.isfinite(values)]
            if len(valid):
                q1, median, q3 = np.percentile(valid.astype(np.float64), [25, 50, 75])
                medians[column] = median
                iqrs[column] = q3 - q1 if q3 - q1 >= 1e-6 else 1
                means[column] = (valid.mean(dtype=np.float64) - median) / iqrs[column]
        ages = self.static[item, 0]
        ages = ages[np.isfinite(ages)]
        q1, age, q3 = np.percentile(ages, [25, 50, 75]) if len(ages) else (0, 0, 1)
        age_iqr = q3 - q1 if q3 - q1 >= 1e-6 else 1
        return TrainScaler(medians, iqrs, means, np.float32(age), np.float32(age_iqr))

    def batch(self, indices: Iterable[int], scaler: TrainScaler) -> dict[str, np.ndarray]:
        item = self._indices(indices)
        if not len(item):
            raise ValueError("Cannot form an empty batch")
        lengths = self.offsets[item + 1] - self.offsets[item]
        b, t, j = len(item), int(lengths.max()), len(self.dynamic_names)
        values = np.zeros((b, t, j), dtype=np.float32)
        observed = np.zeros_like(values, dtype=bool)
        times = np.zeros((b, t), dtype=np.float32)
        valid = np.arange(t)[None, :] < lengths[:, None]
        static = self.static[item].copy()
        static_observed = np.isfinite(static)
        static[:, 0] = (static[:, 0] - scaler.age_median) / scaler.age_iqr
        static[~static_observed] = 0.0
        for row, (i, length) in enumerate(zip(item, lengths)):
            start, stop = self.offsets[i:i + 2]
            raw = self.values[start:stop]
            event_times = self.times_min[start:stop]
            if np.any(event_times[1:] <= event_times[:-1]) or np.any(event_times > self.landmark_min):
                raise ValueError(f"Invalid event ordering or landmark in {self.record_id[i]}")
            mask = np.isfinite(raw)
            scaled = (raw - scaler.dynamic_median) / scaler.dynamic_iqr
            values[row, :length] = np.where(mask, scaled, 0.0)
            observed[row, :length] = mask
            times[row, :length] = event_times / np.float32(60)
        if not np.isfinite(values).all() or not np.isfinite(static).all():
            raise ValueError("Nonfinite value after scaling")
        return dict(values=values, observed=observed, times_h=times, valid=valid,
                    static=static, static_observed=static_observed,
                    landmark_h=np.full(b, self.landmark_min / 60, dtype=np.float32))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_dir", type=Path, default=Path("raw"))
    parser.add_argument("--out_dir", type=Path, default=Path("processed"))
    parser.add_argument("--labels_dir", type=Path, help="defaults to <out_dir>_test_labels")
    parser.add_argument("--dataset", choices=("both", "p12", "p19"), default="both")
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--download_workers", type=int, default=12)
    arguments = parser.parse_args(argv)
    if arguments.download_workers < 1:
        parser.error("--download_workers must be positive")
    out = arguments.out_dir.resolve()
    labels = (arguments.labels_dir or out.with_name(out.name + "_test_labels")).resolve()
    if out == labels or out in labels.parents or labels in out.parents:
        parser.error("Use separate, non-nested directories for --out_dir and --labels_dir")
    try:
        for spec in (P12, P19):
            if arguments.dataset not in ("both", spec.name):
                continue
            raw = arguments.raw_dir / spec.name
            if not raw.is_dir() and arguments.no_download and arguments.dataset == spec.name:
                raw = arguments.raw_dir
            records, audit = ingest(spec, raw, not arguments.no_download, arguments.download_workers)
            manifest = assign_splits(records, spec.name)
            for domain in spec.domains:
                for split in SPLITS:
                    classes = {r.outcome for r in records if r.domain == domain and r.split == split}
                    if classes != {0, 1}:
                        raise ValueError(f"{spec.name} {domain}/{split}: both classes are required")
            report = _write_artifacts(spec, records, audit, manifest, out, labels)
            print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile, ET.ParseError) as error:
        parser.exit(1, f"Build failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
