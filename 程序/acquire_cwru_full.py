import argparse
import concurrent.futures
import datetime as dt
import fcntl
import hashlib
import http.client
import json
import logging
import os
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import numpy as np
from lxml import html
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "数据集/全量公开发布/cwru"
VOLUME = Path("/run/media/w-ubuntu/新加卷")
ORIGIN = "https://engineering.case.edu"
INDEX = f"{ORIGIN}/bearingdatacenter/download-data-file"
APPARATUS = f"{ORIGIN}/bearingdatacenter/apparatus-and-procedures"
PAGES = {
    "normal": ("normal-baseline-data", 4, 0),
    "12k_drive": ("12k-drive-end-bearing-fault-data", 60, 20),
    "48k_drive": ("48k-drive-end-bearing-fault-data", 52, 8),
    "12k_fan": ("12k-fan-end-bearing-fault-data", 45, 15),
}
FAULTS = (("inner_race", None), ("ball", None), ("outer_race", 6),
          ("outer_race", 3), ("outer_race", 12))
CHANNEL_KEY = re.compile(r"X(\d+)_(DE|FE|BA)_time", re.I)
LOG = logging.getLogger("cwru")


def atomic_write(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def request(opener, url, *, method="GET", headers=None):
    if not url.startswith(ORIGIN + "/"):
        raise ValueError(f"Not a CWRU URL: {url}")
    req = urllib.request.Request(url, method=method, headers={
        "Accept-Encoding": "identity", "User-Agent": "continual-forgetting-cwru/1.0",
        **(headers or {}),
    })
    response = opener.open(req, timeout=30)
    if not response.url.startswith(ORIGIN + "/"):
        response.close()
        raise ValueError(f"Unexpected download origin: {response.url}")
    return response


def retry(operation, routes, name):
    for attempt in range(5):
        route, opener = routes[attempt % len(routes)]
        try:
            return operation(opener, route)
        except (OSError, ValueError, http.client.HTTPException) as error:
            LOG.warning("%s via %s attempt %d: %s", name, route, attempt + 1, error)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def parse_page(document, group, page_url):
    normal = group == "normal"
    prefix_size, faults = (2, (("normal", None),)) if normal else (3, FAULTS)
    rows = document.xpath("//table/tr | //table/thead/tr | //table/tbody/tr")
    entries, gaps = [], []
    diameter = None
    for row in rows:
        cells = row.xpath("./td | ./th")
        text = [" ".join(cell.text_content().split()) for cell in cells]
        if len(cells) <= prefix_size or not text[prefix_size - 2].isdigit():
            continue
        hp, rpm = text[prefix_size - 2:prefix_size]
        if hp not in ("0", "1", "2", "3") or not rpm.isdigit() or len(cells) != prefix_size + len(faults):
            raise ValueError(f"Unexpected {group} table row: {text}")
        if not normal and text[0]:
            diameter = int(round(1000 * float(text[0].removesuffix('"'))))
        for cell, (label, clock) in zip(cells[prefix_size:], faults):
            info = {"page": group, "page_url": page_url, "condition": hp, "table_rpm": int(rpm),
                    "label": label, "fault_diameter_mils": diameter, "outer_race_clock": clock}
            native = " ".join(cell.text_content().split())
            links = cell.xpath(".//a[@href]")
            if not links and native == "*":
                gaps.append(info)
                continue
            if len(links) != 1:
                raise ValueError(f"Unexpected {group} table cell: {native!r}")
            link = urljoin(page_url, links[0].get("href"))
            match = re.fullmatch(r"/sites/default/files/(\d+)\.mat", urlsplit(link).path)
            if not match or not link.startswith(ORIGIN + "/") or not native:
                raise ValueError(f"Unexpected {group} data link: {link} ({native!r})")
            entries.append({**info, "file_id": int(match[1]), "url": link, "native_label": native})
    expected_links, expected_gaps = PAGES[group][1:]
    all_mat_links = [href for href in document.xpath("//a/@href") if urlsplit(href).path.lower().endswith(".mat")]
    if (len(entries), len(gaps), len(all_mat_links)) != (expected_links, expected_gaps, expected_links):
        raise ValueError(f"Unexpected {group} page coverage: {len(entries)} links, {len(gaps)} unavailable, "
                         f"{len(all_mat_links)} MAT links in page")
    return entries, gaps


def read_index(routes=None):
    snapshots = OUTPUT / "sources"
    snapshots.mkdir(exist_ok=True)

    def page(url):
        path = snapshots / (urlsplit(url).path.rsplit("/", 1)[-1] + ".html")
        if routes is not None:
            def fetch(opener, route):
                with request(opener, url) as response:
                    data = response.read()
                LOG.info("INDEX %s %d bytes via %s", url, len(data), route)
                return data

            atomic_write(path, retry(fetch, routes, url))
        return html.parse(str(path)).getroot()

    index = {urljoin(INDEX, href) for href in page(INDEX).xpath("//a/@href")}
    page(APPARATUS)
    entries, gaps = [], []
    for group, (slug, _, _) in PAGES.items():
        url = f"{ORIGIN}/bearingdatacenter/{slug}"
        if url not in index:
            raise ValueError(f"Not linked from official index: {url}")
        records, unavailable = parse_page(page(url), group, url)
        entries.extend(records)
        gaps.extend(unavailable)
    if len({item["file_id"] for item in entries}) != len(entries):
        raise ValueError("CWRU index has reused a filename; audit the colliding rows before downloading")
    LOG.info("TABLE %s; %d URL entries; %d officially unavailable cells",
             dict(Counter(entry["page"] for entry in entries)), len(entries), len(gaps))
    return entries, gaps


def probe(entry, routes):
    def head(opener, route):
        with request(opener, entry["url"], method="HEAD") as response:
            size = int(response.headers.get("Content-Length", 0))
            etag = response.headers.get("ETag")
            if response.status != 200 or size <= 128 or not etag or etag.startswith("W/"):
                raise ValueError(f"Expected a sized MAT with a strong ETag, got {response.status}, {size}, {etag}")
            LOG.info("HEAD %s %d bytes %s via %s", entry["url"], size, etag, route)
            return {"bytes": size, "etag": etag, "last_modified": response.headers.get("Last-Modified")}

    return retry(head, routes, entry["url"])


def raw_directory(headers):
    size = sum(meta["bytes"] for meta in headers.values())
    if size <= 2 * 1024**3:
        return OUTPUT / "raw"
    if not VOLUME.is_mount():
        raise OSError(f"CWRU is {size} bytes but the requested data volume is not mounted: {VOLUME}")
    return VOLUME / "continual_learning_full_data/cwru"


def mat_arrays(path):
    with path.open("rb") as stream:
        if not stream.read(128).startswith(b"MATLAB 5.0 MAT-file"):
            raise ValueError(f"Not a MATLAB v5 file: {path.name}")
        stream.seek(0)
        arrays = loadmat(stream, verify_compressed_data_integrity=True)
    if not any(CHANNEL_KEY.fullmatch(key) and vector(value) for key, value in arrays.items()):
        raise ValueError(f"No decodable CWRU accelerometer vector: {path.name}")
    return arrays


def vector(value):
    return (value.ndim == 2 and 1 in value.shape and value.size >= 2048
            and value.dtype.kind in "fiu" and np.isfinite(value).all())


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def iso_now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def selected_channel(entry, variables):
    preferred = "FE" if entry["page"] == "12k_fan" else "DE"
    available = {match[2].upper(): key for key in variables if (match := CHANNEL_KEY.fullmatch(key))}
    if preferred in available:
        return preferred, available[preferred], False
    fallback = "FE" if preferred == "DE" else "DE"
    if fallback in available:
        return fallback, available[fallback], True
    raise ValueError(f"Neither {preferred} nor {fallback} channel is available")


def inspect_record(entry, raw):
    target = raw / f"{entry['file_id']}.mat"
    arrays = mat_arrays(target)
    channels = [key for key, value in arrays.items()
                if CHANNEL_KEY.fullmatch(key) and vector(value)]
    mismatched = [key for key in channels if int(CHANNEL_KEY.fullmatch(key)[1]) != entry["file_id"]]
    if mismatched:
        raise ValueError(f"MAT id mismatch: {mismatched}")
    channel, variable, fallback = selected_channel(entry, channels)
    rpm_keys = [key for key in arrays if re.fullmatch(r"X\d+RPM", key, re.I)
                and int(re.fullmatch(r"X(\d+)RPM", key, re.I)[1]) == entry["file_id"]]
    if len(rpm_keys) > 1:
        raise ValueError(f"Expected at most one scalar RPM variable for file {entry['file_id']}, got {rpm_keys}")
    rpm_name = rpm_keys[0] if rpm_keys else None
    rpm = arrays[rpm_name] if rpm_name else None
    if rpm is not None and (rpm.size != 1 or not np.isfinite(rpm).all()):
        raise ValueError(f"Invalid scalar RPM variable {rpm_name}")
    rate = 12_000 if entry["page"] in ("normal", "12k_drive", "12k_fan") else 48_000
    signal = np.ascontiguousarray(np.asarray(arrays[variable]).reshape(-1), dtype="<f8")
    signal_sha256 = hashlib.sha256(signal.view(np.uint8)).hexdigest()
    return {
        "path": str(target.relative_to(ROOT)) if target.is_relative_to(ROOT) else str(target),
        "label": entry["label"],
        "condition": f"{entry['condition']} HP",
        "rate": rate,
        "variable": variable,
        "id": f"cwru-{entry['file_id']}",
        "sha256": file_hash(target),
        "native_label": str(entry["native_label"]),
        "channel": channel,
        "available_channels": sorted({CHANNEL_KEY.fullmatch(key)[2].upper() for key in channels}),
        "mat_variables": sorted(key for key in arrays if not key.startswith("__")),
        "physical_role": "fan_end" if entry["page"] == "12k_fan" else "drive_end",
        "sample_count": int(arrays[variable].size),
        "signal_sha256": signal_sha256,
        "file_size": target.stat().st_size,
        "source_page": entry["page"],
        "source_url": entry["url"],
        "source_file_id": entry["file_id"],
        "table_rpm": entry["table_rpm"],
        "rpm_variable": rpm_name,
        "mat_rpm": float(np.asarray(rpm).reshape(-1)[0]) if rpm is not None else None,
        "fault_diameter_mils": entry["fault_diameter_mils"],
        "outer_race_clock": entry["outer_race_clock"],
        "channel_fallback": fallback,
        # Keep raw files indivisible when making train/validation/test splits.
        "split_group": f"cwru-signal-sha256-{signal_sha256}",
    }


def build_records(entries, gaps, raw, declared_bytes, started_at):
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(inspect_record, entry, raw): entry for entry in entries}
        inspected, invalid_records = [], []
        for future in concurrent.futures.as_completed(futures):
            entry = futures[future]
            try:
                inspected.append(future.result())
            except Exception as error:
                invalid_records.append({"id": f"cwru-{entry['file_id']}", "source_url": entry["url"],
                                        "source_page": entry["page"], "error": str(error)})
    inspected.sort(key=lambda record: record["id"])
    invalid_records.sort(key=lambda record: record["id"])
    by_digest = {}
    by_signal = {}
    records, duplicates, signal_relations, exceptions = [], [], [], []
    exceptions.extend({"id": item["id"], "kind": "unreadable_or_mismatched_signal", "detail": item["error"]}
                     for item in invalid_records)
    for record in inspected:
        digest = record["sha256"]
        canonical = by_digest.get(digest)
        if canonical is not None:
            duplicates.append({"duplicate_id": record["id"], "canonical_id": canonical["id"],
                               "duplicate_kind": "identical_file", "sha256": digest,
                               "duplicate_path": record["path"]})
            continue
        by_digest[digest] = record
        previous_signal = by_signal.get(record["signal_sha256"])
        if previous_signal is not None:
            if record["rate"] == previous_signal["rate"]:
                duplicates.append({"duplicate_id": record["id"], "canonical_id": previous_signal["id"],
                                   "duplicate_kind": "identical_selected_signal",
                                   "signal_sha256": record["signal_sha256"], "duplicate_path": record["path"],
                                   "labels_match": record["label"] == previous_signal["label"]})
                if record["label"] != previous_signal["label"]:
                    exceptions.append({"id": record["id"], "kind": "identical_signal_label_conflict",
                                       "detail": f"Same selected signal as {previous_signal['id']} but "
                                                 f"labels {record['label']} and {previous_signal['label']}"})
                continue
            signal_relations.append({"id": record["id"], "related_id": previous_signal["id"],
                                     "signal_sha256": record["signal_sha256"], "rate": record["rate"],
                                     "related_rate": previous_signal["rate"]})
        else:
            by_signal[record["signal_sha256"]] = record
        records.append(record)
        if record["channel_fallback"]:
            exceptions.append({"id": record["id"], "kind": "channel_fallback",
                               "detail": f"Used {record['channel']} because preferred channel was absent"})
        if record["mat_rpm"] is not None and record["table_rpm"] != round(record["mat_rpm"]):
            exceptions.append({"id": record["id"], "kind": "rpm_mismatch",
                               "detail": f"table={record['table_rpm']} mat={record['mat_rpm']}"})
    write_json(OUTPUT / "records.json", records)
    snapshots = []
    for path in sorted((OUTPUT / "sources").glob("*.html")):
        snapshots.append({"path": str(path.relative_to(OUTPUT)), "sha256": file_hash(path),
                           "bytes": path.stat().st_size})
    page_counts = Counter(entry["page"] for entry in entries)
    audit = {
        "generated_at_utc": iso_now(),
        "acquisition_started_at_utc": started_at,
        "official_index": INDEX,
        "apparatus_page": APPARATUS,
        "source_snapshots": snapshots,
        "page_counts": dict(page_counts),
        "unavailable_table_cells": gaps,
        "official_url_count": len(entries),
        "signal_readable_url_count": len(inspected),
        "invalid_or_mismatched_source_records": invalid_records,
        "unique_sha256_count": len(records),
        "declared_total_bytes": declared_bytes,
        "raw_root": str(raw),
        "label_counts": dict(Counter(record["label"] for record in records)),
        "condition_counts": dict(Counter(record["condition"] for record in records)),
        "rate_counts_hz": dict(Counter(str(record["rate"]) for record in records)),
        "channel_counts": dict(Counter(record["channel"] for record in records)),
        "duplicates_not_counted": duplicates,
        "identical_signal_different_rate_relations": signal_relations,
        "exceptions": exceptions,
        "rate_evidence": {
            "12k_fault_pages": "Official CWRU download page grouping: 12k drive-end and 12k fan-end.",
            "48k_fault_page": "Official CWRU download page grouping: 48k drive-end.",
            "normal": "Normal baseline page has no rate column; assigned 12,000 Hz from the official apparatus page's base acquisition rate and the conventional 97-100 normal baseline release. The MAT files contain no sampling-rate variable.",
        },
        "channel_policy": {
            "drive_fault": "DE preferred; FE only if DE is absent.",
            "fan_fault": "FE preferred; DE only if FE is absent.",
            "normal": "DE preferred as the canonical drive-side reference.",
            "excluded": "BA and RPM variables are metadata/support channels, not selected vibration records.",
        },
        "split_leakage_policy": "Do not split windows from one split_group across train/validation/test; exact duplicate raw files are downloaded and audited but counted once.",
        "manifest_schema": "records.json is a list; path is relative to continual_forgetting when raw data is in the project, otherwise absolute.",
    }
    write_json(OUTPUT / "source_audit.json", audit)
    LOG.info("MANIFEST %d unique records; labels=%s; rates=%s; duplicates=%d; exceptions=%d",
             len(records), dict(Counter(record["label"] for record in records)),
             dict(Counter(record["rate"] for record in records)), len(duplicates), len(exceptions))
    return records


def download(entry, meta, raw, routes):
    target = raw / f"{entry['file_id']}.mat"
    if target.exists():
        if target.stat().st_size != meta["bytes"]:
            raise ValueError(f"Will not overwrite unexpectedly sized {target}")
        mat_arrays(target)
        LOG.info("VERIFIED existing %s %d bytes sha256=%s", target.name, meta["bytes"], file_hash(target))
        return

    part = target.with_suffix(".mat.part")
    stamp = target.with_suffix(".mat.part.json")
    pinned = {"url": entry["url"], **meta}
    if part.exists() and (not stamp.exists() or json.loads(stamp.read_text()) != pinned):
        LOG.warning("DISCARD stale partial %s (source identity changed or unknown)", part.name)
        part.unlink()
    write_json(stamp, pinned)

    def transfer(opener, route):
        total = meta["bytes"]
        offset = part.stat().st_size if part.exists() else 0
        if offset > total:
            part.unlink()
            raise ValueError(f"Oversize partial: {offset}/{total}")
        if offset < total:
            headers = {"Range": f"bytes={offset}-", "If-Range": meta["etag"]} if offset else {}
            LOG.info("GET %s %d/%d bytes via %s", entry["url"], offset, total, route)
            with request(opener, entry["url"], headers=headers) as response:
                if response.headers.get("ETag") != meta["etag"]:
                    raise ValueError("ETag differs from HEAD; not appending")
                if offset:
                    if (response.status, response.headers.get("Content-Range")) != (
                        206, f"bytes {offset}-{total - 1}/{total}"
                    ):
                        raise ValueError("Server did not honor exact Range; not appending")
                elif response.status != 200:
                    raise ValueError(f"Expected HTTP 200, got {response.status}")
                if int(response.headers.get("Content-Length", 0)) != total - offset:
                    raise ValueError("Unexpected body length; not appending")
                with part.open("ab") as stream:
                    while block := response.read1(256 * 1024):
                        stream.write(block)
                    stream.flush()
                    os.fsync(stream.fileno())
            if part.stat().st_size != total:
                raise OSError(f"Short body: {part.stat().st_size}/{total}; keeping partial")
        try:
            mat_arrays(part)
        except (OSError, ValueError) as error:
            part.unlink()
            raise ValueError(f"Complete response did not pass MAT validation: {error}") from error
        digest = file_hash(part)
        part.replace(target)
        stamp.unlink()
        LOG.info("PUBLISHED %s %d bytes sha256=%s via %s", target.name, total, digest, route)

    retry(transfer, routes, target.name)


def main():
    parser = argparse.ArgumentParser(description="Acquire the complete official CWRU MAT release.")
    parser.add_argument("--proxy", help="Explicit HTTP proxy URL; direct is used when omitted")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--audit-only", action="store_true",
                         help="Verify completed files and build records.json without downloading")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(OUTPUT / "download.log", encoding="utf-8"),
    ])
    logging.Formatter.converter = time.gmtime
    direct = ("direct", urllib.request.build_opener(urllib.request.ProxyHandler({})))
    routes = [("proxy", urllib.request.build_opener(urllib.request.ProxyHandler({"https": args.proxy}))), direct
              ] if args.proxy else [direct]
    with (OUTPUT / ".acquire.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        entries, gaps = read_index(None if args.audit_only else routes)
        if args.audit_only:
            headers = json.loads((OUTPUT / "sources/http.json").read_text(encoding="utf-8"))
            if len(headers) != len(entries):
                raise SystemExit(f"Expected 161 probed sources, found {len(headers)}")
            raw = raw_directory(headers)
            missing = [entry["file_id"] for entry in entries
                       if not (raw / f"{entry['file_id']}.mat").is_file()
                       or (raw / f"{entry['file_id']}.mat").stat().st_size
                       != headers[str(entry["file_id"])]["bytes"]]
            if missing:
                raise SystemExit(f"Cannot audit incomplete acquisition: {len(missing)} files missing/short; "
                                 f"first ids: {missing[:20]}")
            started_at = "unknown"
            log_path = OUTPUT / "download.log"
            if log_path.is_file():
                for line in log_path.open(encoding="utf-8"):
                    if "INFO TABLE " in line:
                        started_at = line[:line.index(" INFO ")] + "Z"
                        break
            build_records(entries, gaps, raw,
                          sum(meta["bytes"] for meta in headers.values()), started_at)
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            headers = dict(zip((str(entry["file_id"]) for entry in entries),
                               pool.map(lambda entry: probe(entry, routes), entries)))
            write_json(OUTPUT / "sources/http.json", headers)
            raw = raw_directory(headers)
            raw.mkdir(parents=True, exist_ok=True)
            LOG.info("DOWNLOAD %d official files, %d bytes to %s", len(entries),
                     sum(meta["bytes"] for meta in headers.values()), raw)
            futures = {pool.submit(download, entry, headers[str(entry["file_id"])], raw, routes): entry
                       for entry in entries}
            errors = []
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as error:
                    entry = futures[future]
                    errors.append({"file_id": entry["file_id"], "url": entry["url"], "error": str(error)})
                    LOG.error("FAILED %s: %s", entry["url"], error)
            write_json(OUTPUT / "download_errors.json", errors)
            if errors:
                raise SystemExit(f"{len(errors)} downloads failed; see download.log and download_errors.json")
        started_at = iso_now()
        build_records(entries, gaps, raw,
                      sum(meta["bytes"] for meta in headers.values()), started_at)


if __name__ == "__main__":
    main()
