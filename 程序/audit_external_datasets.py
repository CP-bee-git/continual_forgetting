"""Audit the downloaded PU/SEU files and write admission manifests.

This script is deliberately conservative: a manifest is marked audited only
after the source file and signal structure checks pass. It never invents a
sampling rate from a filename.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
PU_ROOT = ROOT / "数据集/external/pu"
SEU_ROOT = ROOT / "数据集/external/seu"
PU_LABELS = {"K005": "normal", "KI04": "inner_race", "KA04": "outer_race"}
PU_MD5 = {
    "K005.rar": "28d91412ad14583fbdfda958b64a8267",
    "KI04.rar": "a5a634fcdcb33a8501e7411d30441c6d",
    "KA04.rar": "f87503ed69a624ba6e1d9e573e6c09fb",
}
SEU_SHA1 = {
    "health_30_2.csv": "9b54d93b4a0583837cf5ef4336760a7a727d4785",
    "inner_30_2.csv": "156ecf9446e17bc1fe7c3da169973793228c45db",
    "outer_30_2.csv": "154cdc24b50d4ed4278313ebcc41ba80737f00bd",
}


def digest(path: Path, algorithm: str) -> str:
    digest_algorithm = "sha1" if algorithm == "git-blob-sha1" else algorithm
    h = hashlib.new(digest_algorithm)
    if algorithm == "git-blob-sha1":
        h.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def audit_pu() -> dict:
    records = []
    expected_conditions = {
        "N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"
    }
    for folder, label in PU_LABELS.items():
        files = sorted((PU_ROOT / "extracted" / folder).glob("*.mat"))
        if len(files) != 80:
            raise RuntimeError(f"PU {folder}: expected 80 MAT records, found {len(files)}")
        for path in files:
            mat = loadmat(path, squeeze_me=True, struct_as_record=False)
            root = next(
                value for key, value in mat.items()
                if not key.startswith("__") and hasattr(value, "_fieldnames")
            )
            x_signals = [item for item in np.asarray(root.X, dtype=object).reshape(-1)
                         if getattr(item, "Raster", None) == "HostService"]
            y_signals = [item for item in np.asarray(root.Y, dtype=object).reshape(-1)
                         if getattr(item, "Name", None) == "vibration_1"]
            if len(x_signals) != 1 or len(y_signals) != 1:
                raise RuntimeError(f"PU signal ambiguity in {path}")
            time_signal = np.asarray(x_signals[0].Data, dtype=np.float64).reshape(-1)
            vibration = np.asarray(y_signals[0].Data, dtype=np.float64).reshape(-1)
            if time_signal.size != vibration.size or vibration.size < 250_000:
                raise RuntimeError(f"PU unexpected signal length in {path}: {vibration.size}")
            duration = float(time_signal[-1] - time_signal[0])
            rate = (vibration.size - 1) / duration
            if not 63_000 <= rate <= 66_000:
                raise RuntimeError(f"PU sampling rate out of range in {path}: {rate}")
            match = re.match(r"(N\d+_M\d+_F\d+)_", path.stem)
            if not match or match.group(1) not in expected_conditions:
                raise RuntimeError(f"PU condition not recognized: {path.name}")
            records.append({
                "path": str(path.relative_to(ROOT)),
                "record_id": path.stem,
                "label": label,
                "sampling_rate_hz": 64_000,
                "signal_source": "Y.vibration_1.Data",
                "time_source": "X[Raster=HostService].Data",
                "native_samples": int(vibration.size),
                "duration_seconds": duration,
                "estimated_sampling_rate_hz": rate,
                "condition": match.group(1),
                "archive": f"{folder}.rar",
                "sha256": digest(path, "sha256"),
                "split_group": path.stem.rsplit("_", 1)[0],
                "variable": None,
                "mat_group": "Y",
                "mat_name": "vibration_1",
            })
    for archive_name, expected in PU_MD5.items():
        archive = PU_ROOT / archive_name
        actual = digest(archive, "md5")
        if actual != expected:
            raise RuntimeError(f"PU archive checksum mismatch: {archive}: {actual}")
    return {
        "audited": True,
        "dataset": "PU_Paderborn_subset",
        "source": "Paderborn University Bearing Data Center",
        "archive_md5": PU_MD5,
        "labels": PU_LABELS,
        "signal": "Y.vibration_1.Data",
        "sampling_rate_hz": 64_000,
        "records": records,
        "record_count": len(records),
        "scope_note": "K005/KI04/KA04 subset; four named conditions and 20 recordings per condition/class.",
    }


def csv_audit(path: Path) -> dict:
    header = []
    data_rows = 0
    columns = None
    in_data = False
    with path.open("r", encoding="utf-8-sig", errors="strict") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped == "Data":
                in_data = True
                continue
            if not in_data:
                if stripped:
                    header.append(stripped)
                continue
            fields = [field for field in re.split(r"[\s,;]+", stripped) if field]
            if len(fields) != 8:
                raise RuntimeError(f"Malformed SEU data row in {path}: expected 8 columns, got {len(fields)}")
            try:
                [float(field) for field in fields]
            except ValueError:
                raise RuntimeError(f"Non-numeric SEU data row in {path}: {stripped[:120]!r}")
            data_rows += 1
            columns = len(fields)
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "git_blob_sha1": digest(path, "git-blob-sha1"),
        "numeric_rows": data_rows,
        "numeric_columns": columns,
        "declared_total_data_rows": 4_194_304,
        "header_row_count_matches_file": data_rows == 4_194_304,
        "header_excerpt": header[:12],
    }


def audit_seu() -> dict:
    records = []
    labels = {"health_30_2.csv": "normal", "inner_30_2.csv": "inner_race", "outer_30_2.csv": "outer_race"}
    for name, label in labels.items():
        path = SEU_ROOT / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing SEU file: {path}")
        actual = digest(path, "git-blob-sha1")
        if actual != SEU_SHA1[name]:
            raise RuntimeError(f"SEU Git blob SHA-1 mismatch: {path}: {actual}")
        info = csv_audit(path)
        info.update({
            "record_id": path.stem,
            "label": label,
            "sampling_rate_hz": 5_120,
            "sampling_rate_evidence": "Shao et al., Sensors 2026, section 3.1.3; not encoded in CSV header",
            "signal_column": 1,
            "signal_channel": "Channel2: planetary gearbox x-axis vibration (1-based channel numbering)",
            "numeric_rows_only": True,
            "condition": "30_2 (source identifier; not rewritten as rpm)",
        })
        records.append(info)
    expected_rows = 1_048_560
    if any(item["numeric_rows"] != expected_rows or item["numeric_columns"] != 8 for item in records):
        raise RuntimeError(
            f"SEU numeric data shape differs from the selected published records; "
            f"expected {expected_rows} rows x 8 columns"
        )
    return {
        "audited": True,
        "dataset": "SEU_bearing_subset",
        "source": "cathysiyu/Mechanical-datasets pinned commit",
        "labels": labels,
        "sampling_rate_hz": 5_120,
        "sampling_rate_evidence": "Shao et al., Sensors 2026, section 3.1.3; CSV header itself does not specify sampling rate",
        "channel_selection": "Channel2, planetary gearbox x-axis vibration; Channels2-4 are the three effective axes per pinned author README",
        "header_discrepancy_note": "CSV metadata declares 4,194,304 total data rows, while the verified published files contain 1,048,560 numeric rows x 8 channels; retain this discrepancy and use observed file shape, not the declared count.",
        "records": records,
        "record_count": len(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pu", action="store_true")
    parser.add_argument("--seu", action="store_true")
    args = parser.parse_args()
    if not args.pu and not args.seu:
        args.pu = args.seu = True
    if args.pu:
        output = ROOT / "数据集/external/pu_domain_manifest.json"
        output.write_text(json.dumps(audit_pu(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {output}")
    if args.seu:
        output = ROOT / "数据集/external/seu_domain_manifest.json"
        output.write_text(json.dumps(audit_seu(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
