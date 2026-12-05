#!/usr/bin/env python3
"""Build a fail-closed, locally verified five-class ABCDEF release manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("CWRU", "JNU", "UESTC", "Ottawa", "PU", "SEU")
LABELS = ("normal", "inner_race", "outer_race", "ball", "combined")
CLASS_TO_ID = {label: index for index, label in enumerate(LABELS)}
PROTOCOLS = ("condition_holdout", "shared_topic")
EXPECTED_COUNTS = {"CWRU": 149, "JNU": 12, "UESTC": 80, "Ottawa": 60, "PU": 2559, "SEU": 10}
PU_SOURCE_RECORD_COUNT = 2560
PU_KNOWN_BAD_ID = "N15_M01_F10_KA08_2"
PU_KNOWN_BAD_MEMBER = {
    "bearing": "KA08",
    "archive": "KA08.rar",
    "archive_sha256": "aa5c16a379859f67018e23818d671bd12a5c820eb75d02d3a037a16b8a06fd7f",
    "member": "KA08/N15_M01_F10_KA08_2.mat",
    "member_sha256": "e137cbb2368caa8bd56889eff8609d2569d2c196a85107e16aa4740437f2ccb3",
    "error_type": "TypeError",
    "error": "Expecting matrix here",
    "status": "unreadable_official_mat_member",
}
PINNED = {
    "JNU": ("数据集/全量公开发布/jnu_download_manifest.json", 12),
    "UESTC": ("数据集/全量公开发布/uestc_download_manifest.json", 80),
    "SEU": ("数据集/全量公开发布/seu_download_manifest.json", 10),
}


class ManifestError(ValueError):
    """An input is incomplete, inconsistent, or not verified."""


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Cannot read JSON source manifest {path}: {exc}") from exc


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ManifestError(message)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _source_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_digests(path: Path) -> tuple[str, str]:
    sha256, git_sha1 = hashlib.sha256(), hashlib.sha1()
    size = path.stat().st_size
    git_sha1.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha256.update(block)
            git_sha1.update(block)
    return sha256.hexdigest(), git_sha1.hexdigest()


def _validate_pu_inventory(records: list[dict[str, Any]], errors: list[dict[str, Any]],
                           archive_doc: dict[str, Any]) -> list[dict[str, Any]]:
    files = archive_doc.get("files", [])
    bearings = {row.get("bearing") for row in files}
    _need(archive_doc.get("official_index_archive_count") == 32 and len(files) == 32
          and len(bearings) == 32 and None not in bearings,
          "PU source inventory must enumerate all 32 official bearing archives")
    locked_archives = {row.get("name"): row.get("sha256") for row in files}
    _need(locked_archives.get(PU_KNOWN_BAD_MEMBER["archive"]) == PU_KNOWN_BAD_MEMBER["archive_sha256"],
          "PU KA08 archive hash differs from the pinned source archive")

    expected_ids = {
        f"{condition}_{bearing}_{trial}"
        for bearing in bearings
        for condition in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10")
        for trial in range(1, 21)
    }
    observed_ids = [str(row.get("id", "")) for row in records]
    _need(len(observed_ids) == len(set(observed_ids)), "PU record IDs are not unique")
    missing = expected_ids - set(observed_ids)
    unexpected = set(observed_ids) - expected_ids
    _need(not unexpected, "PU records contain IDs outside the 32×4×20 official inventory")

    if not missing and not errors and len(records) == PU_SOURCE_RECORD_COUNT:
        return []

    _need(missing == {PU_KNOWN_BAD_ID} and len(records) == PU_SOURCE_RECORD_COUNT - 1,
          "PU source coverage differs from the single documented unreadable official member")
    _need(len(errors) == 1, "PU decode error list must contain exactly the documented official member")
    error = errors[0]
    for key, value in PU_KNOWN_BAD_MEMBER.items():
        _need(error.get(key) == value, f"PU decode exception changed at {key}")
    _need(locked_archives.get(error.get("archive")) == error.get("archive_sha256"),
          "PU decode exception archive hash is not pinned by archive_sources.json")
    return [{"id": PU_KNOWN_BAD_ID, "dataset": "PU", "kind": "unreadable_official_mat_member",
             "archive": error["archive"], "archive_sha256": error["archive_sha256"],
             "member": error["member"], "member_sha256": error["member_sha256"],
             "reason": error["error"]}]


def _read_sources(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    source_paths = {
        "CWRU": "数据集/全量公开发布/cwru/records.json",
        "CWRU_audit": "数据集/全量公开发布/cwru/source_audit.json",
        "Ottawa": "数据集/full_dataset_manifest.json",
        "PU": "数据集/全量公开发布/pu/records.json",
        "PU_archive_sources": "数据集/全量公开发布/pu/archive_sources.json",
        "PU_decode_errors": "数据集/全量公开发布/pu/decode_errors.json",
        "SEU_rate": "数据集/external/seu_domain_manifest.json",
        **{name: item[0] for name, item in PINNED.items()},
    }
    missing = [f"{name}: {root / rel}" for name, rel in source_paths.items() if not (root / rel).is_file()]
    _need(not missing, "Required local source manifest(s) missing:\n- " + "\n- ".join(missing))
    docs = {name: _json(root / rel) for name, rel in source_paths.items()}

    cwru = docs["CWRU"]
    audit = docs["CWRU_audit"]
    _need(isinstance(cwru, list) and len(cwru) == EXPECTED_COUNTS["CWRU"], "CWRU records.json must contain 149 validated records")
    _need(audit.get("official_url_count") == 161 and audit.get("signal_readable_url_count") == 149,
          "CWRU audit must account for 161 official files and 149 readable signals")
    exclusions = audit.get("invalid_or_mismatched_source_records")
    _need(isinstance(exclusions, list) and len(exclusions) == 12,
          "CWRU audit must enumerate all 12 corrupt/mismatched official files")
    _need(len({row.get("id") for row in cwru}) == len(cwru), "CWRU record IDs are not unique")
    _need(len({row.get("source_file_id") for row in cwru}) == len(cwru), "CWRU source file IDs are not unique")

    datasets: dict[str, list[dict[str, Any]]] = {"CWRU": cwru}
    for name, (rel, expected) in PINNED.items():
        doc = docs[name]
        _need(doc.get("dataset") == name.lower(), f"{name} pinned manifest has wrong dataset identity")
        _need(doc.get("expected") == expected and doc.get("verified") == expected,
              f"{name} pinned manifest is incomplete: expected {expected}, verified {doc.get('verified')}")
        _need(doc.get("failures") == [], f"{name} pinned manifest reports failures")
        rows = doc.get("records")
        _need(isinstance(rows, list) and len(rows) == expected, f"{name} pinned manifest must contain {expected} files")
        _need(all(row.get("verified") is True for row in rows), f"{name} has an unverified pinned file")
        _need(len({row.get("source_path") for row in rows}) == expected, f"{name} source paths are not unique")
        datasets[name] = rows

    ottawa_doc = docs["Ottawa"].get("datasets", {}).get("Ottawa", {})
    ottawa = ottawa_doc.get("records", [])
    _need(len(ottawa) == EXPECTED_COUNTS["Ottawa"], "Ottawa source manifest must contain 60 local MAT records")
    datasets["Ottawa"] = ottawa

    pu = docs["PU"]
    _need(isinstance(pu, list), "PU records.json must be a list; acquisition is not performed by this builder")
    pu_exclusions = _validate_pu_inventory(pu, docs["PU_decode_errors"], docs["PU_archive_sources"])
    datasets["PU"] = pu

    seu_rate = docs["SEU_rate"]
    _need(seu_rate.get("audited") is True and seu_rate.get("sampling_rate_hz") == 5120,
          "SEU audited domain manifest must provide its 5,120 Hz sampling-rate evidence")
    return datasets, docs, exclusions, pu_exclusions


def _canonical(label: Any, dataset: str, record_id: str) -> str:
    aliases = {"ball_fault": "ball", "combined_fault": "combined"}
    value = aliases.get(label, label)
    _need(value in CLASS_TO_ID, f"{dataset} {record_id}: unknown explicit class label {label!r}")
    return value


def _jnu_label_and_rpm(source_path: str, record_id: str) -> tuple[str, int]:
    match = re.fullmatch(r"(ib|ob|tb|bf|cb|cf|n)(600|800|1000)(?:_[^/]*)?\.csv", Path(source_path).name, re.I)
    _need(match is not None, f"JNU {record_id}: unrecognized class/speed token in {source_path!r}")
    prefix, rpm = match.group(1).lower(), int(match.group(2))
    labels = {"n": "normal", "ib": "inner_race", "ob": "outer_race", "tb": "ball", "bf": "ball", "cb": "combined", "cf": "combined"}
    return labels[prefix], rpm


def _uestc_label_rpm_part(source_path: str, record_id: str) -> tuple[str, int, int]:
    match = re.search(r"(?:^|/)([NIOBC])_(800|1000|1200|1400)_([1-5])\.mat$", source_path, re.I)
    _need(match is not None, f"UESTC {record_id}: unrecognized class/speed/part path {source_path!r}")
    labels = {"n": "normal", "i": "inner_race", "o": "outer_race", "b": "ball", "c": "combined"}
    return labels[match.group(1).lower()], int(match.group(2)), int(match.group(3))


def _seu_label_condition(source_path: str, record_id: str) -> tuple[str, str]:
    match = re.fullmatch(r"(health|normal|inner|inner_race|outer|outer_race|ball|bf|comb|combined|compound)[_-](20_0|30_2)\.csv", Path(source_path).name, re.I)
    _need(match is not None, f"SEU {record_id}: unknown class/condition in {source_path!r}")
    labels = {
        "health": "normal", "normal": "normal", "inner": "inner_race", "inner_race": "inner_race",
        "outer": "outer_race", "outer_race": "outer_race", "ball": "ball", "bf": "ball",
        "comb": "combined", "combined": "combined", "compound": "combined",
    }
    return labels[match.group(1).lower()], match.group(2)


def _ottawa_fields(record: dict[str, Any]) -> tuple[str, str, int]:
    name = record.get("filename") or Path(record["path"]).name
    match = re.fullmatch(r"([HIOBC])-([A-D])-([123])\.mat", name, re.I)
    _need(match is not None, f"Ottawa {record.get('record_id')}: invalid record filename {name!r}")
    labels = {"h": "normal", "i": "inner_race", "o": "outer_race", "b": "ball", "c": "combined"}
    return labels[match.group(1).lower()], match.group(2).upper(), int(match.group(3))


def _normalize(datasets: dict[str, list[dict[str, Any]]], root: Path) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for dataset, source_rows in datasets.items():
        rows: list[dict[str, Any]] = []
        for source in source_rows:
            if dataset == "CWRU":
                rid = str(source.get("id", ""))
                _need(source.get("path") and source.get("variable") and source.get("rate") and source.get("sha256"),
                      f"CWRU {rid}: missing path/rate/variable/SHA-256 metadata")
                _need(Path(source["path"]).stem == str(source.get("source_file_id")),
                      f"CWRU {rid}: path and source file ID disagree")
                label = _canonical(source.get("label"), dataset, rid)
                row = {
                    "id": rid, "path": source["path"], "filename": Path(source["path"]).name, "format": "mat",
                    "label": label, "rate": int(source["rate"]), "sample_rate_hz": int(source["rate"]),
                    "variable": source["variable"], "condition": source.get("condition"),
                    "source_split_group": source.get("split_group") or rid,
                    "sample_count": int(source.get("sample_count", 0)), "_expected_size": int(source.get("file_size", 0)),
                    "_expected_sha256": source["sha256"], "_expected_signal_sha256": source.get("signal_sha256"),
                    "source_manifest": "数据集/全量公开发布/cwru/records.json",
                }
            elif dataset in PINNED:
                rel = str(source.get("path", ""))
                source_path = str(source.get("source_path", ""))
                rid = Path(source_path).stem
                _need(rel and source_path and source.get("bytes") and source.get("git_blob_sha1"),
                      f"{dataset} {rid}: missing pinned path/size/Git blob hash")
                if dataset == "JNU":
                    label, rpm = _jnu_label_and_rpm(source_path, rid)
                    variable, column, numeric_rows_only, rate = None, 0, False, 50000
                    extras = {"rpm": rpm}
                elif dataset == "UESTC":
                    label, rpm, part = _uestc_label_rpm_part(source_path, rid)
                    variable, column, numeric_rows_only, rate = "Data", 0, False, 20000
                    extras = {"rpm": rpm, "part": part}
                else:
                    label, condition = _seu_label_condition(source_path, rid)
                    variable, column, numeric_rows_only, rate = None, 1, True, 5120
                    extras = {"condition": condition}
                row = {
                    "id": rid, "path": rel, "filename": Path(rel).name,
                    "format": Path(rel).suffix.lower().lstrip("."), "label": label,
                    "rate": rate, "sample_rate_hz": rate, "variable": variable,
                    "signal_column": column, "numeric_rows_only": numeric_rows_only,
                    "source_path": source_path, "source_manifest": PINNED[dataset][0],
                    "_expected_size": int(source["bytes"]), "_expected_git_blob_sha1": source["git_blob_sha1"],
                    **extras,
                }
            elif dataset == "Ottawa":
                rid = str(source.get("record_id") or source.get("filename") or "")
                _need(source.get("path") and source.get("size_bytes"), f"Ottawa {rid}: missing path/file size")
                filename_label, profile, trial = _ottawa_fields(source)
                label = _canonical(source.get("label"), dataset, rid)
                _need(label == filename_label, f"Ottawa {rid}: explicit label disagrees with filename class")
                rate = int(float(source.get("native_sample_rate_hz", 200000)))
                row = {
                    "id": rid, "path": source["path"], "filename": source.get("filename") or Path(source["path"]).name,
                    "format": "mat", "label": label, "rate": rate, "sample_rate_hz": rate,
                    "variable": "Channel_1", "profile": profile, "trial": trial,
                    "source_split_group": f"Ottawa:{label}:{profile}:{trial}",
                    "source_manifest": "数据集/full_dataset_manifest.json",
                    "_expected_size": int(source["size_bytes"]),
                }
            else:  # PU
                rid = str(source.get("id", ""))
                info = source.get("signal_info", {})
                _need(source.get("path") and source.get("bearing") and source.get("condition") and source.get("rate") and info.get("sha256"),
                      f"PU {rid}: missing path/bearing/condition/rate/signal hash metadata")
                label = _canonical(source.get("label"), dataset, rid)
                match = re.fullmatch(r"(N09_M07_F10|N15_M01_F10|N15_M07_F04|N15_M07_F10)_(K(?:[A-Z]\d{2}|\d{3}))_(\d+)", rid, re.I)
                _need(match is not None and Path(source["path"]).stem == rid,
                      f"PU {rid}: path/condition/bearing/trial name is invalid")
                _need((match.group(1), match.group(2).upper(), int(match.group(3))) ==
                      (str(source["condition"]), str(source["bearing"]).upper(), int(source.get("trial", 0))),
                      f"PU {rid}: explicit condition/bearing/trial disagrees with filename")
                row = {
                    "id": rid, "path": source["path"], "filename": Path(source["path"]).name,
                    "format": "npy", "label": label, "rate": int(source["rate"]),
                    "sample_rate_hz": int(source["rate"]), "bearing": str(source["bearing"]),
                    "condition": str(source["condition"]), "trial": int(source.get("trial", 0)),
                    "variable": None, "source_manifest": "数据集/全量公开发布/pu/records.json",
                    "sample_count": int(info.get("samples", 0)), "dtype": info.get("dtype"),
                    "_expected_size": None, "_expected_sha256": info["sha256"],
                }
            row["dataset"] = dataset
            row["class_id"] = CLASS_TO_ID[row["label"]]
            row["path"] = str(row["path"])
            rows.append(row)
        _need(len(rows) == EXPECTED_COUNTS[dataset], f"{dataset} normalized record count changed")
        _need(len({row["id"] for row in rows}) == len(rows), f"{dataset} normalized record IDs are not unique")
        result[dataset] = rows
    _validate_source_combinations(result)
    return result


def _validate_source_combinations(datasets: dict[str, list[dict[str, Any]]]) -> None:
    jnu = datasets["JNU"]
    _need(Counter(row["label"] for row in jnu) == Counter({"normal": 3, "inner_race": 3, "outer_race": 3, "ball": 3}),
          "JNU must contain each of its four explicitly named classes at 600/800/1000 RPM")
    _need({(row["label"], row["rpm"]) for row in jnu} == {
        (label, rpm) for label in ("normal", "inner_race", "outer_race", "ball") for rpm in (600, 800, 1000)
    }, "JNU class/speed coverage is incomplete")

    uestc = datasets["UESTC"]
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for row in uestc:
        groups[(row["label"], row["rpm"])].append(row["part"])
    _need(len(groups) == 16 and all(sorted(parts) == [1, 2, 3, 4, 5] for parts in groups.values()),
          "UESTC must contain five contiguous parts for every observed class+RPM group")
    _need({row["rpm"] for row in uestc} == {800, 1000, 1200, 1400}, "UESTC speed coverage is incomplete")
    _need({row["label"] for row in uestc} == {"normal", "inner_race", "outer_race", "ball"},
          "UESTC class coverage differs from the expected four explicitly named source classes")
    _need({(row["label"], row["rpm"]) for row in uestc} == {
        (label, rpm) for label in ("normal", "inner_race", "outer_race", "ball") for rpm in (800, 1000, 1200, 1400)
    }, "UESTC class/speed groups are incomplete")

    seu_pairs = {(row["label"], row["condition"]) for row in datasets["SEU"]}
    _need(len(seu_pairs) == 10 and {row["condition"] for row in datasets["SEU"]} == {"20_0", "30_2"},
          "SEU must contain exactly the five named classes in its two public conditions (20_0 and 30_2)")

    pu = datasets["PU"]
    by_bearing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pu:
        by_bearing[row["bearing"]].append(row)
    _need(len(by_bearing) == 32 and all(len(rows) == (79 if bearing == "KA08" else 80)
                                        for bearing, rows in by_bearing.items()),
          "PU must cover all bearings; only KA08 may lack the documented unreadable member")
    _need(all(set(row["condition"] for row in rows) == {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"}
              and all(Counter(row["condition"] for row in rows)[condition] ==
                      (19 if bearing == "KA08" and condition == "N15_M01_F10" else 20)
                      for condition in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"))
              for bearing, rows in by_bearing.items()), "PU bearing/condition coverage is incomplete")

    ottawa = datasets["Ottawa"]
    _need(len({(row["label"], row["profile"], row["trial"]) for row in ottawa}) == 60,
          "Ottawa label/profile/trial groups are not unique")
    _need({(row["label"], row["profile"], row["trial"]) for row in ottawa} == {
        (label, profile, trial) for label in LABELS for profile in "ABCD" for trial in (1, 2, 3)
    }, "Ottawa class/profile/trial coverage is incomplete")


def _mat_signal(path: Path, variable: str) -> Any:
    try:
        import numpy as np
        from scipy.io import loadmat
    except ImportError as exc:
        raise ManifestError("MAT validation requires numpy and scipy in the selected Python environment") from exc
    try:
        values = loadmat(path, variable_names=[variable], squeeze_me=False)
    except Exception as exc:
        raise ManifestError(f"Invalid MAT file {path}: {exc}") from exc
    _need(variable in values, f"MAT variable {variable!r} missing from {path}")
    signal = np.asarray(values[variable])
    _need(signal.ndim in (1, 2) and (signal.ndim == 1 or 1 in signal.shape),
          f"MAT signal {variable!r} is not a vector in {path}: shape={signal.shape}")
    _need(np.issubdtype(signal.dtype, np.number) and signal.size >= 2048 and np.isfinite(signal).all(),
          f"MAT signal is nonnumeric, nonfinite, or shorter than 2,048 samples in {path}")
    return signal.reshape(-1)


def _csv_signal(path: Path, row: dict[str, Any]) -> Any:
    import numpy as np

    if row["dataset"] == "JNU":
        try:
            signal = np.loadtxt(path, delimiter=",", dtype=np.float64)
        except Exception as exc:
            raise ManifestError(f"Invalid JNU numeric CSV {path}: {exc}") from exc
        _need(signal.ndim <= 2 and (signal.ndim < 2 or 1 in signal.shape) and signal.size >= 2048
              and np.issubdtype(signal.dtype, np.number) and np.isfinite(signal).all(),
              f"JNU CSV signal has invalid vector shape/data: {path}")
        return signal.reshape(-1)

    marker, delimiter = None, None
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for index, line in enumerate(stream):
            first = line.rstrip("\r\n")
            for candidate in ("\t", ","):
                if first.split(candidate, 1)[0].strip() == "Data":
                    marker, delimiter = index, candidate
                    break
            if marker is not None:
                break
    _need(marker is not None, f"SEU CSV has no Data section: {path}")
    try:
        matrix = np.loadtxt(path, delimiter=delimiter, skiprows=marker + 1, usecols=tuple(range(8)), dtype=np.float64)
    except Exception as exc:
        raise ManifestError(f"Invalid SEU numeric Data section {path}: {exc}") from exc
    _need(matrix.ndim == 2 and matrix.shape[1] == 8 and matrix.shape[0] >= 2048 and np.isfinite(matrix).all(),
          f"SEU Data section must be a finite N x 8 matrix: {path}")
    return matrix[:, row["signal_column"]]


def _verify_payload(row: dict[str, Any], root: Path) -> None:
    import numpy as np

    path = _source_path(root, row["path"])
    _need(path.is_file(), f"{row['dataset']} {row['id']}: missing payload {path}")
    size = path.stat().st_size
    expected_size = row.get("_expected_size")
    _need(expected_size is None or size == expected_size,
          f"{row['dataset']} {row['id']}: file-size mismatch {size} != {expected_size}")
    digest, git_digest = _file_digests(path)
    if row.get("_expected_sha256"):
        _need(digest == row["_expected_sha256"], f"{row['dataset']} {row['id']}: SHA-256 mismatch")
    if row.get("_expected_git_blob_sha1"):
        _need(git_digest == row["_expected_git_blob_sha1"], f"{row['dataset']} {row['id']}: pinned Git blob SHA-1 mismatch")

    if row["format"] == "mat":
        signal = _mat_signal(path, row["variable"])
        if row.get("sample_count"):
            _need(signal.size == row["sample_count"],
                  f"{row['dataset']} {row['id']}: signal length {signal.size} != manifest {row['sample_count']}")
        if row["dataset"] == "CWRU" and row.get("_expected_signal_sha256"):
            canonical = np.ascontiguousarray(signal, dtype="<f8")
            signal_digest = hashlib.sha256(canonical.view(np.uint8)).hexdigest()
            _need(signal_digest == row["_expected_signal_sha256"], f"CWRU {row['id']}: selected-signal SHA-256 mismatch")
        row["signal_samples"] = int(signal.size)
    elif row["format"] == "csv":
        signal = _csv_signal(path, row)
        row["signal_samples"] = int(signal.size)
        if row["dataset"] == "SEU":
            row["signal_columns"] = 8
    elif row["format"] == "npy":
        try:
            signal = np.load(path, mmap_mode="r", allow_pickle=False)
        except Exception as exc:
            raise ManifestError(f"Invalid PU NPY file {path}: {exc}") from exc
        _need(signal.ndim == 1 and signal.dtype == np.float32 and signal.size >= 2048,
              f"PU {row['id']}: expected a float32 vector with at least 2,048 samples")
        for start in range(0, signal.size, 1_000_000):
            _need(np.isfinite(signal[start:start + 1_000_000]).all(), f"PU {row['id']}: nonfinite signal value")
        _need(signal.size == row["sample_count"], f"PU {row['id']}: NPY sample count mismatch")
        _need(row.get("dtype") == "float32", f"PU {row['id']}: source manifest dtype is not float32")
        row["signal_samples"] = int(signal.size)
    else:
        raise ManifestError(f"Unsupported signal format {row['format']!r} in {row['dataset']} {row['id']}")

    row["sha256"] = digest
    row["file_size"] = size
    row["hash_verification"] = (
        "source_sha256" if row.get("_expected_sha256") else
        "pinned_git_blob_sha1" if row.get("_expected_git_blob_sha1") else
        "computed_sha256; source manifest supplied size but no digest"
    )
    for key in tuple(row):
        if key.startswith("_"):
            del row[key]


def _stable_key(dataset: str, protocol: str, label: str, group: str) -> str:
    return hashlib.sha256(f"{dataset}\0{protocol}\0{label}\0{group}".encode()).hexdigest()


def _balanced_group_splits(groups: Iterable[str], dataset: str, protocol: str, label: str,
                           splits: tuple[str, ...] = ("train", "validation", "test")) -> dict[str, str]:
    values = sorted(set(groups), key=lambda group: _stable_key(dataset, protocol, label, group))
    _need(len(values) >= len(splits), f"{dataset}/{protocol}/{label}: too few groups for all splits")
    n = len(values)
    if len(splits) == 3:
        if n == 3:
            return dict(zip(values, splits))
        n_train, n_validation = max(1, round(n * 0.70)), max(1, round(n * 0.15))
        while n_train + n_validation >= n:
            if n_train > 1 and n_train / n > 0.70:
                n_train -= 1
            else:
                n_validation -= 1
        counts = {"train": n_train, "validation": n_validation, "test": n - n_train - n_validation}
    else:
        n_train = max(1, round(n * 0.85))
        counts = {"train": n_train, "validation": n - n_train}
        if counts["validation"] < 1:
            counts["train"], counts["validation"] = n - 1, 1
    result = {}
    offset = 0
    for split in splits:
        for group in values[offset:offset + counts[split]]:
            result[group] = split
        offset += counts[split]
    _need(len(result) == len(values) and set(result.values()) == set(splits),
          f"{dataset}/{protocol}/{label}: failed to allocate every group")
    return result


def _assign_grouped(rows: list[dict[str, Any]], dataset: str, protocol: str,
                    group_for: Any, split_for_groups: Any = None,
                    splits: tuple[str, ...] = ("train", "validation", "test")) -> None:
    by_label: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        group = str(group_for(row))
        by_label[row["label"]][group].append(row)
    assignments: dict[str, str] = {}
    for label, groups in by_label.items():
        if split_for_groups is None:
            assignments.update(_balanced_group_splits(groups, dataset, protocol, label, splits))
        else:
            assignments.update({group: split_for_groups(group, group_rows) for group, group_rows in groups.items()})
    for row in rows:
        group = str(group_for(row))
        row.setdefault("protocols", {})[protocol] = {"split": assignments[group], "split_group": group}


def _assignments(rows: dict[str, list[dict[str, Any]]]) -> None:
    for dataset, records in rows.items():
        if dataset == "CWRU":
            test = lambda row: row["condition"] == "3 HP"
            for protocol in PROTOCOLS:
                if protocol == "shared_topic":
                    _assign_grouped(records, dataset, protocol, lambda row: f"CWRU:file:{row['id']}")
                else:
                    held = [row for row in records if test(row)]
                    remaining = [row for row in records if not test(row)]
                    _assign_grouped(remaining, dataset, protocol,
                                    lambda row: f"CWRU:source:{row['source_split_group']}", splits=("train", "validation"))
                    for row in held:
                        row.setdefault("protocols", {})[protocol] = {"split": "test", "split_group": f"CWRU:load:{row['condition']}:{row['source_split_group']}"}
        elif dataset == "JNU":
            _assign_grouped(records, dataset, "shared_topic", lambda row: f"JNU:file:{row['id']}")
            for row in records:
                split = {600: "train", 800: "validation", 1000: "test"}[row["rpm"]]
                row.setdefault("protocols", {})["condition_holdout"] = {"split": split, "split_group": f"JNU:file:{row['id']}"}
        elif dataset == "UESTC":
            _assign_grouped(records, dataset, "shared_topic", lambda row: f"UESTC:{row['label']}:{row['rpm']}rpm")
            for row in records:
                split = "test" if row["rpm"] == 1400 else "validation" if row["rpm"] == 1000 else "train"
                row.setdefault("protocols", {})["condition_holdout"] = {"split": split, "split_group": f"UESTC:{row['label']}:{row['rpm']}rpm"}
        elif dataset == "Ottawa":
            for row in records:
                split = {1: "train", 2: "validation", 3: "test"}[row["trial"]]
                group = f"Ottawa:trial:{row['trial']}"
                assignment = {"split": split, "split_group": group}
                row.setdefault("protocols", {})["shared_topic"] = assignment.copy()
                row["protocols"]["condition_holdout"] = {
                    "split": "test" if row["profile"] == "D" else "validation" if row["profile"] == "C" else "train",
                    "split_group": f"Ottawa:profile:{row['profile']}:{row['label']}:{row['trial']}",
                }
        elif dataset == "PU":
            _assign_grouped(records, dataset, "shared_topic", lambda row: f"PU:bearing:{row['bearing']}")
            for row in records:
                condition = row["condition"]
                split = "test" if condition == "N15_M07_F10" else "validation" if condition == "N15_M01_F10" else "train"
                row.setdefault("protocols", {})["condition_holdout"] = {
                    "split": split, "split_group": f"PU:bearing:{row['bearing']}:condition:{condition}"
                }
        else:  # SEU: 20_0 is one temporal train/validation group; 30_2 is held out.
            for row in records:
                split = "test" if row["condition"] == "30_2" else "train"
                group = f"SEU:condition:{row['condition']}"
                assignment = {"split": split, "split_group": group}
                if row["condition"] == "20_0":
                    boundary = math.floor(row["signal_samples"] * 0.70)
                    _need(boundary >= 2048 and row["signal_samples"] - boundary >= 2048,
                          f"SEU {row['id']}: temporal train/validation segments are too short")
                    assignment["time_ranges"] = [
                        {"split": "train", "start_sample": 0, "stop_sample": boundary},
                        {"split": "validation", "start_sample": boundary, "stop_sample": row["signal_samples"]},
                    ]
                    assignment["time_range_unit"] = "sample_index"
                row.setdefault("protocols", {})["condition_holdout"] = assignment.copy()
                row["protocols"]["shared_topic"] = assignment.copy()


def _validate_assignments(rows: dict[str, list[dict[str, Any]]]) -> None:
    for dataset, records in rows.items():
        for protocol in PROTOCOLS:
            groups: dict[str, set[str]] = defaultdict(set)
            roles: set[str] = set()
            for row in records:
                protocols = row.get("protocols", {})
                _need(set(protocols) == set(PROTOCOLS), f"{dataset} {row['id']}: missing/extra protocol assignment")
                assignment = protocols[protocol]
                _need(assignment.get("split") in {"train", "validation", "test"} and assignment.get("split_group"),
                      f"{dataset} {row['id']}/{protocol}: invalid split assignment")
                groups[assignment["split_group"]].add(assignment["split"])
                if "time_ranges" in assignment:
                    ranges = assignment["time_ranges"]
                    _need(dataset == "SEU" and len(ranges) >= 2, f"{dataset} {row['id']}: time ranges only allowed for SEU")
                    cursor = 0
                    for segment in ranges:
                        _need(segment["split"] in {"train", "validation", "test"}
                              and segment["start_sample"] == cursor
                              and segment["stop_sample"] > segment["start_sample"],
                              f"{dataset} {row['id']}/{protocol}: temporal ranges overlap or have gaps")
                        roles.add(segment["split"])
                        cursor = segment["stop_sample"]
                    _need(cursor == row["signal_samples"], f"SEU {row['id']}/{protocol}: temporal ranges do not cover the signal")
                else:
                    roles.add(assignment["split"])
            for group, splits in groups.items():
                _need(len(splits) == 1, f"{dataset} {protocol}: split group {group} leaked across splits")
            _need(roles == {"train", "validation", "test"},
                  f"{dataset}/{protocol}: expected nonempty train/validation/test, found {sorted(roles)}")


def _split_counts(records: list[dict[str, Any]], protocol: str) -> dict[str, int]:
    counts = Counter()
    for row in records:
        assignment = row["protocols"][protocol]
        if "time_ranges" in assignment:
            counts.update(segment["split"] for segment in assignment["time_ranges"])
        else:
            counts[assignment["split"]] += 1
    return {split: counts[split] for split in ("train", "validation", "test")}


def _labels(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["label"] for row in records)
    return {label: counts[label] for label in LABELS}


def _label_split_counts(records: list[dict[str, Any]], protocol: str) -> dict[str, dict[str, int]]:
    counts = {split: Counter() for split in ("train", "validation", "test")}
    for row in records:
        assignment = row["protocols"][protocol]
        roles = [part["split"] for part in assignment.get("time_ranges", [])] or [assignment["split"]]
        for split in roles:
            counts[split][row["label"]] += 1
    return {split: {label: counts[split][label] for label in LABELS} for split in counts}


def build_manifest(root: Path = ROOT) -> dict[str, Any]:
    root = root.resolve()
    sources, source_docs, exclusions, pu_exclusions = _read_sources(root)
    records = _normalize(sources, root)
    for dataset in DATASETS:
        print(f"VALIDATING {dataset}: {len(records[dataset])} source records", file=sys.stderr, flush=True)
        for row in records[dataset]:
            _verify_payload(row, root)
    _assignments(records)
    _validate_assignments(records)

    source_manifest_names = {
        "CWRU": "数据集/全量公开发布/cwru/records.json",
        "CWRU_audit": "数据集/全量公开发布/cwru/source_audit.json",
        "JNU": PINNED["JNU"][0], "UESTC": PINNED["UESTC"][0], "SEU": PINNED["SEU"][0],
        "Ottawa": "数据集/full_dataset_manifest.json", "PU": "数据集/全量公开发布/pu/records.json",
        "PU_archive_sources": "数据集/全量公开发布/pu/archive_sources.json",
        "PU_decode_errors": "数据集/全量公开发布/pu/decode_errors.json",
        "SEU_rate": "数据集/external/seu_domain_manifest.json",
    }
    provenance = {}
    for name, relative in source_manifest_names.items():
        path = root / relative
        provenance[name] = {"path": relative, "sha256": _sha256(path)}
        if name in PINNED:
            provenance[name].update(repo=source_docs[name].get("repo"), commit=source_docs[name].get("commit"),
                                    expected=source_docs[name].get("expected"), verified=source_docs[name].get("verified"))

    output_datasets = {}
    for dataset in DATASETS:
        rows = records[dataset]
        output_datasets[dataset] = {
            "scope": "locally verified official source records; explicit source exceptions are listed at manifest root",
            "record_count": len(rows),
            "label_presence_counts": _labels(rows),
            "protocol_split_counts": {protocol: _split_counts(rows, protocol) for protocol in PROTOCOLS},
            "label_presence_by_protocol_split": {
                protocol: _label_split_counts(rows, protocol) for protocol in PROTOCOLS
            },
            "records": rows,
        }
    cwru_exclusions = [
        {"id": row.get("id"), "source_url": row.get("source_url"),
         "kind": "corrupt_or_mismatched_official_signal", "reason": row.get("error")}
        for row in exclusions
    ]
    return {
        "schema_version": 3,
        "scope": "all locally available official source records; one unreadable official PU member is explicitly excluded",
        "source_inventory_complete": True,
        "complete": not bool(pu_exclusions),
        "training_admissible": True,
        "class_ontology": list(LABELS),
        "class_to_id": CLASS_TO_ID,
        "record_count": sum(len(rows) for rows in records.values()),
        "datasets": output_datasets,
        "protocol_assignments": {
            "condition_holdout": {
                "description": "Hold out the named operating condition; retain records/groups intact except SEU time ranges.",
                "split_rules": {
                    "CWRU": "3 HP test; other signal groups split into train/validation",
                    "JNU": "600 RPM train; 800 RPM validation; 1000 RPM test",
                    "UESTC": "800+1200 RPM train; 1000 RPM validation; 1400 RPM test",
                    "Ottawa": "profiles A+B train; C validation; D test",
                    "PU": "N15_M07_F10 test; N15_M01_F10 validation; other declared conditions train",
                    "SEU": "20_0 temporal train/validation; 30_2 test",
                },
                "SEU_time_range_policy": "For 20_0 the first 70% samples are train and remaining 30% validation; 30_2 is test.",
            },
            "shared_topic": {
                "description": "Per-domain source-group split with source-specific groups; no physical-specimen independence is inferred from files that lack specimen IDs.",
                "split_rules": {
                    "CWRU": "file-level, stratified by label",
                    "JNU": "file-level, stratified by label",
                    "UESTC": "five contiguous parts grouped by class+RPM before stratification",
                    "Ottawa": "trial 1 train; trial 2 validation; trial 3 test",
                    "PU": "published bearing ID groups, stratified by explicit label",
                    "SEU": "20_0 temporal train/validation; 30_2 test",
                },
                "SEU_time_range_policy": "Only two public conditions are present: 20_0 temporal train/validation; 30_2 test.",
            },
        },
        "provenance": {
            "source_manifests": provenance,
            "class_mapping": {
                "CWRU": "explicit records.json label",
                "Ottawa": "explicit local full_dataset_manifest.json label; ball_fault/combined_fault normalized without collapsing",
                "PU": "explicit acquire_pu_full.py records.json label; ball_fault/combined_fault normalized without collapsing",
                "JNU": "anchored source filename token n/ib/ob/tb (aliases bf/cb/cf accepted); unknown tokens fail closed",
                "UESTC": "anchored source path token N/I/O/B/C; unknown tokens fail closed",
                "SEU": "anchored source filename token health/inner/outer/ball/comb; unknown tokens fail closed",
            },
            "sampling_rates_hz": {
                "CWRU": "explicit per-record rate",
                "JNU": "50,000 Hz canonical runner rate; pinned download manifest contains no rate field",
                "UESTC": "20,000 Hz canonical runner rate; pinned download manifest contains no rate field",
                "Ottawa": "explicit native_sample_rate_hz from local manifest",
                "PU": "explicit per-record rate",
                "SEU": "5,120 Hz from local audited SEU domain manifest",
            },
            "independence_limit": "Group splits preserve the stated source recording/group IDs; no physical specimen independence is inferred from filenames or signal files.",
        },
        "exclusions": {"CWRU_corrupt_or_mismatched_official_files": cwru_exclusions,
                       "CWRU_excluded_count": len(cwru_exclusions),
                       "PU_unreadable_official_members": pu_exclusions,
                       "PU_excluded_count": len(pu_exclusions)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="project data root (default: repository root)")
    parser.add_argument("--output", type=Path, required=True, help="new output JSON path; existing files are never overwritten")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f"refusing to overwrite existing output: {output}")
    if not output.parent.is_dir():
        parser.error(f"output directory does not exist: {output.parent}")
    try:
        manifest = build_manifest(args.root)
    except (ManifestError, OSError, ValueError) as exc:
        parser.error(str(exc))
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {manifest['record_count']} verified source records to {output}")
    for dataset in DATASETS:
        section = manifest["datasets"][dataset]
        print(f"{dataset}: {section['record_count']} labels={section['label_presence_counts']}")


if __name__ == "__main__":
    main()
