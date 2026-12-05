#!/usr/bin/env python3
"""Build a read-only inventory of all locally available six-dataset files.

The scanner never downloads files, loads MAT/CSV payloads, or computes new
checksums.  It uses existing manifests for metadata and only calls stat() on
files discovered on disk.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("CWRU", "JNU", "UESTC", "Ottawa", "PU", "SEU")
MAPPED_LABELS = ("normal", "inner_race", "outer_race")
CLASS_IDS = {label: index for index, label in enumerate(MAPPED_LABELS)}
DATA_SUFFIXES = {".mat", ".csv"}
ARTIFACT_SUFFIXES = {".zip", ".rar", ".pdf"}
IGNORED_DIRS = {".git", "__pycache__"}


def relative_path(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def path_key(value: str | Path, root: Path) -> str:
    """Normalize manifest paths without touching file contents."""
    path = Path(value)
    if path.is_absolute():
        return relative_path(path, root)
    return path.as_posix().lstrip("./")


def file_record(path: Path, root: Path, dataset: str, kind: str) -> dict[str, Any]:
    stat = path.stat()
    return {
        "dataset": dataset,
        "path": relative_path(path, root),
        "filename": path.name,
        "format": path.suffix.lower().lstrip("."),
        "artifact_type": kind,
        "size_bytes": stat.st_size,
    }


def iter_files(directory: Path, suffixes: set[str]) -> Iterable[Path]:
    if not directory.is_dir():
        return
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if any(part in IGNORED_DIRS or part.startswith(".") for part in path.relative_to(directory).parts):
            continue
        yield path


def merge_metadata(record: dict[str, Any], *sources: dict[str, Any] | None) -> dict[str, Any]:
    """Add non-empty source fields, preserving the discovered file identity."""
    for source in sources:
        if not source:
            continue
        for key, value in source.items():
            if value in (None, "", []):
                continue
            if key not in record:
                record[key] = value
    return record


def classify(record: dict[str, Any], label: str | None) -> dict[str, Any]:
    label = label.strip() if isinstance(label, str) and label.strip() else None
    record["label"] = label
    if label in CLASS_IDS:
        record["class_id"] = CLASS_IDS[label]
        record["record_status"] = "mapped_three_class"
    elif label:
        record["class_id"] = None
        record["record_status"] = "unmapped_extra_class"
    else:
        record["class_id"] = None
        record["record_status"] = "raw_record"
    return record


def manifest_indexes(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    indexes: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    def add(dataset: str, key: str, row: dict[str, Any]) -> None:
        current = indexes[dataset].setdefault(key, {})
        for field, value in row.items():
            if value not in (None, "", []):
                current.setdefault(field, value)

    for row in load_csv(root / "数据集/abc/manifest.csv"):
        path = row.get("source_path")
        dataset = row.get("dataset", "").strip()
        if path and dataset:
            add(dataset, path_key(path, root), row)

    for row in load_csv(root / "数据集/cwru/manifest.csv"):
        filename = row.get("filename")
        if filename:
            key = path_key(Path("数据集/cwru/raw/12k_DE") / filename, root)
            add("CWRU", key, row)

    for row in load_csv(root / "数据集/cwru/raw_inventory.csv"):
        filename = row.get("filename")
        if filename:
            key = path_key(Path("数据集/cwru/raw/12k_DE") / filename, root)
            add("CWRU", key, row)

    pu = load_json(root / "数据集/external/pu_domain_manifest.json") or {}
    for row in pu.get("records", []):
        if row.get("path"):
            add("PU", path_key(row["path"], root), row)

    seu = load_json(root / "数据集/external/seu_domain_manifest.json") or {}
    for row in seu.get("records", []):
        if row.get("path"):
            add("SEU", path_key(row["path"], root), row)

    downloads = load_json(root / "数据集/external/download_manifest.json") or []
    for row in downloads:
        if row.get("path"):
            dataset = {"seu": "SEU", "pu": "PU"}.get(row.get("dataset", "").lower())
            if dataset:
                add(dataset, path_key(row["path"], root), row)
    return indexes


def label_from_cwru(path: Path, metadata: dict[str, Any]) -> str | None:
    return metadata.get("label")


def label_from_jnu(path: Path, metadata: dict[str, Any]) -> str | None:
    if metadata.get("label"):
        return metadata["label"]
    name = path.stem.lower()
    if name.startswith("ib"):
        return "inner_race"
    if name.startswith("ob"):
        return "outer_race"
    if name.startswith("n"):
        return "normal"
    return None


def label_from_uestc(path: Path, metadata: dict[str, Any]) -> str | None:
    if metadata.get("label"):
        return metadata["label"]
    prefix = path.stem.upper().split("_", 1)[0]
    return {"N": "normal", "I": "inner_race", "O": "outer_race"}.get(prefix)


def label_from_ottawa(path: Path, metadata: dict[str, Any]) -> str | None:
    if metadata.get("label"):
        return metadata["label"]
    parent = path.parent.name.lower()
    if "healthy" in parent:
        return "normal"
    if "inner race" in parent:
        return "inner_race"
    if "outer race" in parent:
        return "outer_race"
    if "ball fault" in parent:
        return "ball_fault"
    if "combination of faults" in parent:
        return "combined_fault"
    return None


def label_from_pu(path: Path, metadata: dict[str, Any]) -> str | None:
    if metadata.get("label"):
        return metadata["label"]
    return {"K005": "normal", "KI04": "inner_race", "KA04": "outer_race"}.get(path.parent.name.upper())


def label_from_seu(path: Path, metadata: dict[str, Any]) -> str | None:
    if metadata.get("label"):
        return metadata["label"]
    name = path.stem.lower()
    if name.startswith("health"):
        return "normal"
    if name.startswith("inner"):
        return "inner_race"
    if name.startswith("outer"):
        return "outer_race"
    return None


LABEL_RULES = {
    "CWRU": label_from_cwru,
    "JNU": label_from_jnu,
    "UESTC": label_from_uestc,
    "Ottawa": label_from_ottawa,
    "PU": label_from_pu,
    "SEU": label_from_seu,
}


def scan_dataset(dataset: str, root: Path, indexes: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    directories = {
        "CWRU": [root / "数据集/cwru/raw"],
        "JNU": [root / "数据集/external/jnu/raw"],
        "UESTC": [root / "数据集/external/uestc/raw"],
        "Ottawa": [root / "数据集/ottawa/raw"],
        "PU": [root / "数据集/external/pu"],
        "SEU": [root / "数据集/external/seu"],
    }
    records = []
    for path in (file for directory in directories[dataset] for file in iter_files(directory, DATA_SUFFIXES)):
        key = relative_path(path, root)
        metadata = indexes.get(dataset, {}).get(key, {})
        record = file_record(path, root, dataset, "data_file")
        record["record_id"] = metadata.get("record_id") or path.stem
        merge_metadata(record, metadata)
        classify(record, LABEL_RULES[dataset](path, metadata))
        records.append(record)

    artifacts = []
    for path in (file for directory in directories[dataset] for file in iter_files(directory, ARTIFACT_SUFFIXES)):
        artifact = file_record(path, root, dataset, "artifact")
        artifact["artifact_role"] = "archive" if path.suffix.lower() in {".zip", ".rar"} else "documentation"
        artifacts.append(artifact)

    records.sort(key=lambda row: row["path"])
    artifacts.sort(key=lambda row: row["path"])
    counts = Counter(row["record_status"] for row in records)
    return {
        "dataset": dataset,
        "scope": "all locally available data files under configured raw roots",
        "records": records,
        "artifacts": artifacts,
        "record_count": len(records),
        "counts": {status: counts.get(status, 0) for status in ("raw_record", "mapped_three_class", "unmapped_extra_class")},
        "artifact_count": len(artifacts),
    }


def build_manifest(root: Path = ROOT) -> dict[str, Any]:
    root = root.resolve()
    indexes = manifest_indexes(root)
    datasets = {dataset: scan_dataset(dataset, root, indexes) for dataset in DATASETS}
    records = [record for dataset in datasets.values() for record in dataset["records"]]
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "scope": "local_available_files_only",
        "downloads_performed": False,
        "payloads_read": False,
        "checksums_computed": False,
        "shared_three_class_labels": list(MAPPED_LABELS),
        "classification_field": "record_status",
        "classification_values": ["raw_record", "mapped_three_class", "unmapped_extra_class"],
        "datasets": datasets,
        "record_count": len(records),
        "counts": {
            status: sum(dataset["counts"][status] for dataset in datasets.values())
            for status in ("raw_record", "mapped_three_class", "unmapped_extra_class")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="continual_forgetting directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output JSON path; defaults to <root>/数据集/full_dataset_manifest.json",
    )
    args = parser.parse_args()
    manifest = build_manifest(args.root)
    output = args.output or (args.root / "数据集/full_dataset_manifest.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "record_count": manifest["record_count"], "counts": manifest["counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
