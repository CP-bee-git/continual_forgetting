#!/usr/bin/env python3
"""Acquire and decode all 32 official Paderborn bearing archives."""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import ctypes.util
import hashlib
import html.parser
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "数据集/全量公开发布/pu/records.json"
DATA_ROOT = Path("/run/media/w-ubuntu/新加卷/continual_learning_full_data/pu")
ARCHIVE_ROOT = DATA_ROOT / "archives"
SIGNAL_ROOT = DATA_ROOT / "signals"
WORK_ROOT = DATA_ROOT / "work"
SOURCE_MANIFEST = DATA_ROOT / "archive_sources.json"
PROGRESS = DATA_ROOT / "download_progress.json"
DECODE_ERRORS = DATA_ROOT / "decode_errors.json"
OFFICIAL_INDEX = "https://groups.uni-paderborn.de/kat/BearingDataCenter/"
ZENODO_RECORD = "https://zenodo.org/api/records/15845309"
LOCK_URL = (
    "https://raw.githubusercontent.com/VictorBauler/BearingDatasets/"
    "6301b4ac050783a7bb1698f8a5bd00b633ebfeef/"
    "src/bearing_datasets/datasets/paderborn/files.lock.json"
)
CHUNK_SIZE = 4 * 1024 * 1024
USER_AGENT = "continual-forgetting-pu-acquisition/1.0"

# Official damage profiles and Lessmeier et al., PHM Europe 2016, Tables 4-5.
# The profile PDF inside every archive is checked before its records are admitted.
BEARINGS: dict[str, dict] = {}
for _code in (f"K{i:03d}" for i in range(1, 7)):
    BEARINGS[_code] = {
        "label": "normal",
        "native_label": "healthy / undamaged bearing",
        "components": [],
        "evidence": "official undamaged-bearing group; profile has no damage section",
    }
for _code, _where, _method, _level in (
    ("KA01", "outer", "electrical-discharge machining", 1),
    ("KA03", "outer", "electric engraver", 2),
    ("KA05", "outer", "electric engraver", 1),
    ("KA06", "outer", "electric engraver", 2),
    ("KA07", "outer", "drilling", 1),
    ("KA08", "outer", "drilling", 2),
    ("KA09", "outer", "drilling", 2),
    ("KI01", "inner", "electrical-discharge machining", 1),
    ("KI03", "inner", "electric engraver", 1),
    ("KI05", "inner", "electric engraver", 1),
    ("KI07", "inner", "electric engraver", 2),
    ("KI08", "inner", "electric engraver", 2),
):
    _label = "outer_race" if _where == "outer" else "inner_race"
    _component = "OR" if _where == "outer" else "IR"
    BEARINGS[_code] = {
        "label": _label,
        "native_label": f"artificial single-point {_where}-race damage; {_method}; level {_level}",
        "components": [_component],
        "evidence": "Lessmeier et al. (2016), PHM Europe, Table 4; official bearing profile PDF",
    }
for _code, _components, _damage in (
    ("KA04", ["OR"], "real outer-race fatigue pitting"),
    ("KA15", ["OR"], "real outer-race plastic deformation / indentations"),
    ("KA16", ["OR"], "real outer-race fatigue pitting"),
    ("KA22", ["OR"], "real outer-race fatigue pitting"),
    ("KA30", ["OR"], "real outer-race fatigue pitting and plastic-deformation indentations"),
    ("KB23", ["IR", "OR"], "real combined inner- and outer-race fatigue pitting"),
    ("KB24", ["IR", "OR"], "real combined inner- and outer-race fatigue pitting"),
    ("KB27", ["IR", "OR"], "real combined inner-/outer-race plastic-deformation indentations"),
    ("KI04", ["IR", "OR"], "real combined inner-race pitting and outer-race indentations"),
    ("KI14", ["IR", "OR"], "inner-race fatigue pitting and outer-race particle-caused indentations"),
    ("KI16", ["IR"], "real inner-race fatigue pitting"),
    ("KI17", ["IR"], "real inner-race fatigue pitting"),
    ("KI18", ["IR"], "real inner-race fatigue pitting"),
    ("KI21", ["IR"], "real inner-race fatigue pitting"),
):
    _label = (
        "combined_fault" if set(_components) == {"IR", "OR"}
        else "inner_race" if _components == ["IR"]
        else "outer_race"
    )
    BEARINGS[_code] = {
        "label": _label,
        "native_label": _damage,
        "components": _components,
        "evidence": "Lessmeier et al. (2016), PHM Europe, Table 5; official bearing profile PDF",
    }

CONDITIONS = {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"}


class IndexParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.names: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href", "") or ""
            if re.fullmatch(r"[A-Z0-9]+\.rar", href):
                self.names.add(href)


def opener_for(proxy: str | None) -> urllib.request.OpenerDirector:
    handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
    return urllib.request.build_opener(*handlers)


def request_bytes(opener: urllib.request.OpenerDirector, url: str, *, method: str = "GET",
                  headers: dict[str, str] | None = None, timeout: int = 60) -> tuple[bytes, object]:
    request_headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    request_headers.update(headers or {})
    request = urllib.request.Request(url, headers=request_headers, method=method)
    with opener.open(request, timeout=timeout) as response:
        return response.read(), response


def get_json(opener: urllib.request.OpenerDirector, url: str) -> dict:
    payload, _ = request_bytes(opener, url)
    return json.loads(payload)


def official_length(opener: urllib.request.OpenerDirector, name: str) -> dict:
    url = OFFICIAL_INDEX + name
    last_error = None
    for attempt in range(5):
        try:
            _, response = request_bytes(opener, url, method="HEAD", timeout=45)
            length = int(response.headers["Content-Length"])
            if response.status != 200:
                raise IOError(f"official HEAD {name}: HTTP {response.status}")
            return {"url": url, "bytes": length, "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified")}
        except (OSError, urllib.error.URLError, KeyError, ValueError) as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Cannot verify official archive length for {name}: {last_error}")


def build_source_inventory(opener: urllib.request.OpenerDirector, workers: int) -> dict:
    index_bytes, _ = request_bytes(opener, OFFICIAL_INDEX)
    parser = IndexParser()
    parser.feed(index_bytes.decode("utf-8", errors="replace"))
    lock = get_json(opener, LOCK_URL)
    zenodo = get_json(opener, ZENODO_RECORD)
    lock_by_name = {row["name"]: row for row in lock}
    mirror_by_name = {row["key"]: row for row in zenodo.get("files", [])}
    expected_names = {f"{code}.rar" for code in BEARINGS}
    if parser.names != expected_names or set(lock_by_name) != expected_names:
        raise RuntimeError(
            f"Official index/GitHub lock do not match expected 32 archives: "
            f"index={len(parser.names)}, lock={len(lock_by_name)}"
        )
    if set(mirror_by_name) != expected_names - {"KA08.rar"}:
        raise RuntimeError(f"Zenodo record file set mismatch: {len(mirror_by_name)} files")

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 8)) as pool:
        futures = {pool.submit(official_length, opener, name): name for name in sorted(expected_names)}
        official = {futures[f]: f.result() for f in concurrent.futures.as_completed(futures)}

    files = []
    for name in sorted(expected_names):
        locked = lock_by_name[name]
        size = int(locked["size"])
        sha256 = locked["sha256"].lower()
        if official[name]["bytes"] != size or len(sha256) != 64:
            raise RuntimeError(f"Official size/GitHub SHA-256 lock mismatch: {name}")
        row = {
            "name": name,
            "bearing": name[:-4],
            "bytes": size,
            "sha256": sha256,
            "official": official[name],
        }
        if name in mirror_by_name:
            mirror = mirror_by_name[name]
            checksum = str(mirror.get("checksum", ""))
            algorithm, _, digest = checksum.partition(":")
            if int(mirror["size"]) != size or algorithm.lower() != "md5" or len(digest) != 32:
                raise RuntimeError(f"Zenodo size/checksum mismatch: {name}")
            row["mirror"] = {
                "url": f"https://zenodo.org/api/records/15845309/files/{name}/content",
                "bytes": size,
                "md5": digest.lower(),
                "record_doi": "10.5281/zenodo.15845309",
            }
            row["download_url"] = row["mirror"]["url"]
        else:
            row["download_url"] = official[name]["url"]
        files.append(row)

    return {
        "dataset": "Paderborn Bearing DataCenter",
        "audited_at_unix": int(time.time()),
        "official_index": OFFICIAL_INDEX,
        "official_index_archive_count": len(parser.names),
        "official_head_checks": "HTTP 200 and exact Content-Length for all 32 archive URLs",
        "sha256_reference": LOCK_URL,
        "sha256_reference_commit": "6301b4ac050783a7bb1698f8a5bd00b633ebfeef",
        "mirror_record": "https://zenodo.org/records/15845309",
        "mirror_record_doi": "10.5281/zenodo.15845309",
        "mirror_note": "31 archives; KA08 is absent and is fetched from the official host",
        "files": files,
    }


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(payload, out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def digest_file(path: Path, algorithms: tuple[str, ...] = ("sha256",)) -> dict[str, str]:
    hashes = {name: hashlib.new(name) for name in algorithms}
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            for digest in hashes.values():
                digest.update(block)
    return {name: digest.hexdigest() for name, digest in hashes.items()}


def copy_existing_archives(inventory: dict) -> None:
    legacy = ROOT / "数据集/external/pu"
    for item in inventory["files"]:
        name = item["name"]
        target = ARCHIVE_ROOT / name
        if target.is_file() and target.stat().st_size == item["bytes"]:
            continue
        source = legacy / name
        if not source.is_file() or source.stat().st_size != item["bytes"]:
            continue
        sums = digest_file(source, ("sha256", "md5"))
        if sums["sha256"] != item["sha256"]:
            continue
        if item.get("mirror") and sums["md5"] != item["mirror"]["md5"]:
            continue
        temporary = target.with_suffix(".rar.copying")
        shutil.copyfile(source, temporary)
        temporary.replace(target)
        print(f"COPIED verified existing archive {name} ({item['bytes']} bytes)", flush=True)


def fetch_chunk(opener: urllib.request.OpenerDirector, item: dict, start: int, end: int,
                chunk: Path) -> None:
    expected = end - start + 1
    if chunk.is_file() and chunk.stat().st_size == expected:
        return
    chunk.parent.mkdir(parents=True, exist_ok=True)
    chunk.unlink(missing_ok=True)
    temp = chunk.with_suffix(".fetching")
    temp.unlink(missing_ok=True)
    headers = {"Range": f"bytes={start}-{end}", "Cache-Control": "no-cache"}
    last_error = None
    for attempt in range(7):
        try:
            request = urllib.request.Request(item["download_url"], headers={
                "User-Agent": USER_AGENT, "Accept-Encoding": "identity", **headers,
            })
            with opener.open(request, timeout=300) as response:
                content_range = response.headers.get("Content-Range", "")
                wanted = f"bytes {start}-{end}/{item['bytes']}"
                if response.status != 206 or content_range != wanted:
                    raise IOError(f"Range validation failed for {item['name']}: "
                                  f"HTTP {response.status}, Content-Range={content_range!r}, wanted={wanted!r}")
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) != expected:
                    raise IOError(f"Range Content-Length mismatch for {item['name']}: {content_length}")
                written = 0
                with temp.open("wb") as out:
                    while block := response.read(1024 * 1024):
                        out.write(block)
                        written += len(block)
                    out.flush()
                    os.fsync(out.fileno())
            if written != expected:
                raise IOError(f"Range body length mismatch for {item['name']}: {written} != {expected}")
            temp.replace(chunk)
            return
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_error = exc
            temp.unlink(missing_ok=True)
            time.sleep(min(2 ** attempt, 45))
    raise RuntimeError(f"Range {start}-{end} failed for {item['name']} after retries: {last_error}")


def download_archives(inventory: dict, opener: urllib.request.OpenerDirector, workers: int) -> None:
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    parts_root = DATA_ROOT / ".range_parts"
    copy_existing_archives(inventory)
    pending: list[tuple[dict, int, int, Path]] = []
    for item in inventory["files"]:
        target = ARCHIVE_ROOT / item["name"]
        if target.is_file() and target.stat().st_size == item["bytes"]:
            sums = digest_file(target, ("sha256", "md5") if item.get("mirror") else ("sha256",))
            if sums["sha256"] == item["sha256"] and (
                not item.get("mirror") or sums["md5"] == item["mirror"]["md5"]
            ):
                print(f"VERIFIED existing {item['name']}", flush=True)
                continue
            target.rename(target.with_suffix(".rar.invalid"))
        for start in range(0, item["bytes"], CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, item["bytes"]) - 1
            chunk = parts_root / item["name"] / f"{start:012d}-{end:012d}.part"
            if chunk.is_file() and chunk.stat().st_size == end - start + 1:
                continue
            pending.append((item, start, end, chunk))

    total_bytes = sum(end - start + 1 for _, start, end, _ in pending)
    print(f"DOWNLOAD_START archives={len(inventory['files'])} pending_ranges={len(pending)} "
          f"pending_bytes={total_bytes} workers={workers} chunk={CHUNK_SIZE}", flush=True)
    atomic_json(PROGRESS, {"state": "downloading", "archives": 32,
                           "verified_archives": sum(1 for p in ARCHIVE_ROOT.glob("*.rar")),
                           "pending_ranges": len(pending), "pending_bytes": total_bytes,
                           "started_at_unix": int(time.time())})

    completed = 0
    transferred = 0
    last_progress = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_chunk, opener, item, start, end, chunk): (item, start, end, chunk)
                   for item, start, end, chunk in pending}
        for future in concurrent.futures.as_completed(futures):
            item, start, end, chunk = futures[future]
            future.result()
            completed += 1
            transferred += end - start + 1
            if completed % 20 == 0 or completed == len(pending) or time.monotonic() - last_progress > 30:
                elapsed = max(time.monotonic() - last_progress, 0.001)
                rate = transferred / max(time.time() - inventory.get("_download_started", time.time()), 0.001)
                print(f"RANGES {completed}/{len(pending)} ({transferred}/{total_bytes} pending bytes) "
                      f"last_rate={transferred / elapsed:.0f} B/s aggregate_avg={rate:.0f} B/s "
                      f"latest={item['name']}:{start}-{end}", flush=True)
                last_progress = time.monotonic()
                transferred = 0
                inventory["_download_started"] = inventory.get("_download_started", time.time())

    for item in inventory["files"]:
        target = ARCHIVE_ROOT / item["name"]
        if target.is_file() and target.stat().st_size == item["bytes"]:
            sums = digest_file(target, ("sha256", "md5") if item.get("mirror") else ("sha256",))
            if sums["sha256"] != item["sha256"] or (
                item.get("mirror") and sums["md5"] != item["mirror"]["md5"]
            ):
                target.rename(target.with_suffix(".rar.invalid"))
        if not target.exists():
            chunks = sorted((parts_root / item["name"]).glob("*.part"))
            temporary = target.with_suffix(".rar.assembling")
            with temporary.open("wb") as out:
                expected_start = 0
                for chunk in chunks:
                    start = int(chunk.name.split("-", 1)[0])
                    if start != expected_start:
                        raise RuntimeError(f"Missing/out-of-order range for {item['name']} at {expected_start}")
                    with chunk.open("rb") as source:
                        shutil.copyfileobj(source, out, 8 * 1024 * 1024)
                    expected_start += chunk.stat().st_size
                out.flush()
                os.fsync(out.fileno())
            if temporary.stat().st_size != item["bytes"]:
                raise RuntimeError(f"Assembled size mismatch {item['name']}: {temporary.stat().st_size}")
            sums = digest_file(temporary, ("sha256", "md5") if item.get("mirror") else ("sha256",))
            if sums["sha256"] != item["sha256"] or (
                item.get("mirror") and sums["md5"] != item["mirror"]["md5"]
            ):
                raise RuntimeError(f"Archive checksum mismatch for {item['name']}: {sums}")
            temporary.replace(target)
            shutil.rmtree(parts_root / item["name"], ignore_errors=True)
            print(f"ARCHIVE_VERIFIED {item['name']} {item['bytes']} bytes sha256={sums['sha256']}", flush=True)

    shutil.rmtree(parts_root, ignore_errors=True)
    atomic_json(PROGRESS, {"state": "archives_verified", "archives": 32,
                           "verified_archives": 32, "bytes": sum(x["bytes"] for x in inventory["files"]),
                           "finished_at_unix": int(time.time())})


def load_inventory(opener: urllib.request.OpenerDirector, workers: int, refresh: bool) -> dict:
    if refresh or not SOURCE_MANIFEST.is_file():
        inventory = build_source_inventory(opener, workers)
        atomic_json(SOURCE_MANIFEST, inventory)
        print(f"SOURCE_AUDIT_OK official=32 zenodo=31 missing_mirror=KA08 "
              f"total_bytes={sum(x['bytes'] for x in inventory['files'])}", flush=True)
        return inventory
    return json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))


def archive_lib() -> ctypes.CDLL:
    library = ctypes.util.find_library("archive")
    if not library:
        raise RuntimeError("libarchive is required to stream RAR members without expanding archives")
    lib = ctypes.CDLL(library)
    lib.archive_read_new.restype = ctypes.c_void_p
    lib.archive_read_support_filter_all.argtypes = [ctypes.c_void_p]
    lib.archive_read_support_format_all.argtypes = [ctypes.c_void_p]
    lib.archive_read_open_filename.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.archive_read_open_filename.restype = ctypes.c_int
    lib.archive_read_next_header.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.archive_read_next_header.restype = ctypes.c_int
    lib.archive_entry_pathname.argtypes = [ctypes.c_void_p]
    lib.archive_entry_pathname.restype = ctypes.c_char_p
    lib.archive_read_data.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.archive_read_data.restype = ctypes.c_ssize_t
    lib.archive_error_string.argtypes = [ctypes.c_void_p]
    lib.archive_error_string.restype = ctypes.c_char_p
    lib.archive_read_free.argtypes = [ctypes.c_void_p]
    return lib


def profile_text(path: Path, bearing: str) -> str:
    result = subprocess.run(["pdftotext", "-layout", str(path), "-"], check=True,
                            capture_output=True, text=True)
    text = result.stdout
    if f"Bearing: {bearing}" not in text and f"bearing code: {bearing}" not in text.lower():
        raise RuntimeError(f"Archive profile PDF does not identify bearing {bearing}: {path}")
    expected = BEARINGS[bearing]["components"]
    if expected:
        normalized = re.sub(r"\s+", " ", text)
        at = normalized.find("Component")
        if at < 0:
            raise RuntimeError(f"Profile lacks a damage Component field: {bearing}")
        component_fields = normalized[at:at + 260].split("Damage occurrence", 1)[0]
        for component in expected:
            found = re.search(rf"\b{component}\b", component_fields)
            # KA08's official profile labels the drilled component "AR";
            # Lessmeier et al. (2016), Table 4, identifies KA08 as outer ring.
            documented_ka08_alias = (
                bearing == "KA08" and component == "OR"
                and re.search(r"\bAR\b", component_fields)
            )
            if not found and not documented_ka08_alias:
                raise RuntimeError(f"Profile component evidence mismatch: {bearing} lacks {component}")
        found = {name for name in ("IR", "OR") if re.search(rf"\b{name}\b", component_fields)}
        if bearing == "KA08" and re.search(r"\bAR\b", component_fields):
            found.add("OR")
        if found != set(expected):
            raise RuntimeError(f"Profile has unexpected/mixed component evidence for {bearing}: {found}")
    elif "Number of damages" in text or "Damage location" in text:
        raise RuntimeError(f"Healthy-bearing profile unexpectedly contains damage entries: {bearing}")
    return text


def parse_record_name(name: str, bearing: str) -> tuple[str, int]:
    match = re.fullmatch(r"(N\d+_M\d+_F\d+)_([A-Z0-9]+)_(\d+)\.mat", PurePosixPath(name).name)
    if not match or match.group(2) != bearing or match.group(1) not in CONDITIONS:
        raise RuntimeError(f"Unrecognized PU member name: {name}")
    return match.group(1), int(match.group(3))


def _timestamp_stats(times: np.ndarray) -> dict[str, float]:
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    if times.size < 2 or not np.isfinite(times).all():
        raise RuntimeError("HostService time vector is too short or non-finite")
    intervals = np.diff(times)
    if np.any(intervals <= 0):
        raise RuntimeError("HostService timestamps are not strictly increasing")
    median_interval = float(np.median(intervals))
    duration = float(times[-1] - times[0])
    return {
        "median_interval_seconds": median_interval,
        "robust_rate_hz": 1.0 / median_interval,
        "endpoint_rate_hz": (times.size - 1) / duration,
        "nonmedian_interval_fraction": float(np.mean(np.abs(intervals - median_interval) > median_interval * .05)),
    }


def member_signal(mat_path: Path) -> tuple[np.ndarray, float, str, dict[str, float]]:
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    roots = [value for key, value in mat.items()
             if not key.startswith("__") and hasattr(value, "_fieldnames")]
    if len(roots) != 1 or not hasattr(roots[0], "Y") or not hasattr(roots[0], "X"):
        raise RuntimeError(f"MAT root is not the expected PU X/Y structure: {mat_path.name}")
    root = roots[0]
    vibration = [x for x in np.asarray(root.Y, dtype=object).reshape(-1)
                 if getattr(x, "Name", None) == "vibration_1"]
    host_time = [x for x in np.asarray(root.X, dtype=object).reshape(-1)
                 if getattr(x, "Raster", None) == "HostService"]
    if len(vibration) != 1 or len(host_time) != 1:
        raise RuntimeError(f"Ambiguous PU vibration/time signal in {mat_path.name}")
    values = np.asarray(vibration[0].Data).reshape(-1)
    times = np.asarray(host_time[0].Data, dtype=np.float64).reshape(-1)
    if values.size != times.size or values.size < 12_000:
        raise RuntimeError(f"Unexpected signal length in {mat_path.name}: {values.size}/{times.size}")
    timing = _timestamp_stats(times)
    rate = timing["robust_rate_hz"]
    if not 63_000 <= rate <= 66_000:
        raise RuntimeError(f"Unexpected median timestamp rate {rate:.3f} Hz: {mat_path.name}")
    if not np.isfinite(values).all():
        raise RuntimeError(f"Non-finite vibration values: {mat_path.name}")
    return values.astype(np.float32, copy=False), rate, str(values.dtype), timing


def update_records(rows: list[dict], bearing: str | None = None) -> None:
    existing = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else []
    bearing = bearing or (rows[0]["bearing"] if rows else None)
    by_id = {row["id"]: row for row in existing if bearing is None or row.get("bearing") != bearing}
    by_id.update({row["id"]: row for row in rows})
    ordered = sorted(by_id.values(), key=lambda x: (x["bearing"], x["condition"], x["trial"]))
    atomic_json(MANIFEST, ordered)


def decode_archives(inventory: dict) -> None:
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    SIGNAL_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    lib = archive_lib()
    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        raise RuntimeError("pdftotext is required to verify official bearing profile evidence")
    total = 0
    decode_errors: list[dict] = []
    for archive in inventory["files"]:
        bearing = archive["bearing"]
        rar = ARCHIVE_ROOT / archive["name"]
        if not rar.is_file() or rar.stat().st_size != archive["bytes"]:
            raise RuntimeError(f"Missing/unverified archive; run --phase download first: {rar}")
        hashes = digest_file(rar, ("sha256", "md5") if archive.get("mirror") else ("sha256",))
        if hashes["sha256"] != archive["sha256"] or (
            archive.get("mirror") and hashes["md5"] != archive["mirror"]["md5"]
        ):
            raise RuntimeError(f"Archive checksum changed before decode: {rar}")
        print(f"DECODE_START {bearing}", flush=True)
        reader = lib.archive_read_new()
        lib.archive_read_support_filter_all(reader)
        lib.archive_read_support_format_all(reader)
        status = lib.archive_read_open_filename(reader, os.fsencode(rar), 64 * 1024)
        if status != 0:
            error = lib.archive_error_string(reader)
            lib.archive_read_free(reader)
            raise RuntimeError(f"Cannot open RAR {rar}: {error.decode() if error else status}")
        profile = WORK_ROOT / f"{bearing}.profile.pdf"
        log = WORK_ROOT / f"{bearing}.measuring_log.pdf"
        mat_tmp = WORK_ROOT / f"{bearing}.member.mat"
        rows: list[dict] = []
        member_failures: list[dict] = []
        mats = 0
        buffer = ctypes.create_string_buffer(1024 * 1024)
        entry = ctypes.c_void_p()
        try:
            while True:
                status = lib.archive_read_next_header(reader, ctypes.byref(entry))
                if status == 1:  # ARCHIVE_EOF
                    break
                if status < 0:
                    error = lib.archive_error_string(reader)
                    raise RuntimeError(f"RAR member error {bearing}: {error.decode() if error else status}")
                raw_name = lib.archive_entry_pathname(entry)
                member = raw_name.decode("utf-8", errors="replace") if raw_name else ""
                safe = PurePosixPath(member)
                if safe.is_absolute() or ".." in safe.parts:
                    raise RuntimeError(f"Unsafe member path in {bearing}.rar: {member}")
                lower = safe.name.lower()
                destination = profile if lower == f"{bearing.lower()}.pdf" else (
                    log if lower in {f"measuring_log_{bearing.lower()}.pdf", f"{bearing.lower()}_measuring_log.pdf"}
                    else mat_tmp if lower.endswith(".mat") else None
                )
                if destination is None:
                    continue
                with destination.open("wb") as out:
                    while True:
                        count = lib.archive_read_data(reader, buffer, len(buffer))
                        if count == 0:
                            break
                        if count < 0:
                            error = lib.archive_error_string(reader)
                            raise RuntimeError(f"Cannot read {member}: {error.decode() if error else count}")
                        out.write(buffer.raw[:count])
                if destination == mat_tmp:
                    condition, trial = parse_record_name(member, bearing)
                    try:
                        signal, measured_rate, source_dtype, timing = member_signal(mat_tmp)
                    except Exception as error:
                        failure = {
                            "bearing": bearing,
                            "archive": archive["name"],
                            "archive_sha256": archive["sha256"],
                            "member": member,
                            "member_sha256": digest_file(mat_tmp)["sha256"],
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "status": "unreadable_official_mat_member",
                        }
                        member_failures.append(failure)
                        print(f"DECODE_MEMBER_ERROR {member} {type(error).__name__}: {error}", flush=True)
                        mat_tmp.unlink(missing_ok=True)
                        continue
                    stem = PurePosixPath(member).stem
                    out_path = SIGNAL_ROOT / bearing / f"{stem}.npy"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    if not out_path.exists():
                        temp_signal = out_path.with_suffix(".npy.writing")
                        with temp_signal.open("wb") as out:
                            np.save(out, signal, allow_pickle=False)
                            out.flush()
                            os.fsync(out.fileno())
                        temp_signal.replace(out_path)
                    else:
                        check = np.load(out_path, mmap_mode="r", allow_pickle=False)
                        if (check.ndim != 1 or check.size != signal.size or check.dtype != np.float32
                                or not np.array_equal(check, signal)):
                            raise RuntimeError(f"Existing signal cache is invalid: {out_path}")
                    row = {
                        "path": str(out_path),
                        "label": BEARINGS[bearing]["label"],
                        "id": stem,
                        "condition": condition,
                        "rate": 64000,
                        "bearing": bearing,
                        "trial": trial,
                        "native_label": BEARINGS[bearing]["native_label"],
                        "verification": {
                            "bearing_profile": f"{bearing}.pdf inside {archive['name']}",
                            "measurement_log": f"measuring_log_{bearing}.pdf inside {archive['name']}",
                            "evidence": BEARINGS[bearing]["evidence"],
                            "profile_sha256": None,
                            "measurement_log_sha256": None,
                        },
                        "source": {
                            "archive": str(rar),
                            "official_url": archive["official"]["url"],
                            "download_url": archive["download_url"],
                            "archive_sha256": archive["sha256"],
                            "member": member,
                            "signal_source": "Y.vibration_1.Data",
                        },
                        "signal_info": {
                            "samples": int(signal.size),
                            "dtype": "float32",
                            "source_dtype": source_dtype,
                            "measured_rate_hz": measured_rate,
                            "nominal_rate_hz": 64000,
                            "host_time_endpoint_rate_hz": timing["endpoint_rate_hz"],
                            "host_time_median_interval_seconds": timing["median_interval_seconds"],
                            "host_time_nonmedian_interval_fraction": timing["nonmedian_interval_fraction"],
                            "sha256": digest_file(out_path)["sha256"],
                        },
                    }
                    rows.append(row)
                    mats += 1
                    mat_tmp.unlink(missing_ok=True)
        finally:
            lib.archive_read_free(reader)
            mat_tmp.unlink(missing_ok=True)

        if not profile.is_file() or not log.is_file():
            raise RuntimeError(f"Missing official profile/log PDF in {bearing}.rar")
        profile_text(profile, bearing)
        profile_hash = digest_file(profile)["sha256"]
        log_hash = digest_file(log)["sha256"]
        for row in rows:
            row["verification"]["profile_sha256"] = profile_hash
            row["verification"]["measurement_log_sha256"] = log_hash
        if mats + len(member_failures) != 80:
            raise RuntimeError(f"Expected 80 MAT trials in {bearing}.rar, decoded={mats}, failures={len(member_failures)}")
        update_records(rows, bearing=bearing)
        decode_errors.extend(member_failures)
        total += mats
        print(f"DECODE_VERIFIED {bearing} records={mats} errors={len(member_failures)} total={total} "
              f"label={BEARINGS[bearing]['label']}", flush=True)
        profile.unlink(missing_ok=True)
        log.unlink(missing_ok=True)

    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if len({row["id"] for row in records}) != len(records):
        raise RuntimeError(f"Final manifest contains duplicate IDs: {len(records)} records")
    labels = {}
    for row in records:
        labels[row["label"]] = labels.get(row["label"], 0) + 1
        if not Path(row["path"]).is_file():
            raise RuntimeError(f"Manifest signal missing: {row['path']}")
    atomic_json(DECODE_ERRORS, decode_errors)
    complete = len(records) == 32 * 80 and not decode_errors
    atomic_json(PROGRESS, {"state": "decoded" if complete else "decode_incomplete", "archives": 32,
                           "verified_archives": 32, "records": len(records),
                           "expected_records": 32 * 80, "decode_errors": len(decode_errors),
                           "labels": labels, "finished_at_unix": int(time.time())})
    state = "DECODE_COMPLETE" if complete else "DECODE_INCOMPLETE"
    print(f"{state} records={len(records)}/{32 * 80} errors={len(decode_errors)} "
          f"labels={labels} manifest={MANIFEST}", flush=True)


def self_test() -> None:
    assert len(BEARINGS) == 32
    assert sum(row["label"] == "normal" for row in BEARINGS.values()) == 6
    assert parse_record_name("N15_M07_F10_KI04_7.mat", "KI04") == ("N15_M07_F10", 7)
    timing = _timestamp_stats(np.cumsum(np.array([1 / 64000] * 9 + [1 / 234000])))
    assert abs(timing["robust_rate_hz"] - 64000) < 1
    assert timing["endpoint_rate_hz"] > 66_000
    try:
        parse_record_name("N00_M00_F00_KI04_7.mat", "KI04")
    except RuntimeError:
        pass
    else:
        raise AssertionError("unknown conditions must fail")
    assert BEARINGS["KI04"]["label"] == "combined_fault"
    assert BEARINGS["KI14"]["label"] == "combined_fault"
    assert BEARINGS["KA04"]["label"] == "outer_race"
    print("SELF_TEST_OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("sources", "download", "decode", "all"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
                        or "http://127.0.0.1:7890")
    parser.add_argument("--refresh-sources", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 12:
        parser.error("--workers must be between 1 and 12")
    if args.self_test:
        self_test()
        if len(sys.argv) == 2:
            return
    for directory in (DATA_ROOT, ARCHIVE_ROOT, SIGNAL_ROOT, WORK_ROOT, MANIFEST.parent):
        directory.mkdir(parents=True, exist_ok=True)
    opener = opener_for(args.proxy)
    if args.phase == "sources":
        load_inventory(opener, args.workers, True)
        return
    inventory = load_inventory(opener, args.workers, args.refresh_sources)
    if args.phase in ("download", "all"):
        download_archives(inventory, opener, args.workers)
    if args.phase in ("decode", "all"):
        decode_archives(inventory)


if __name__ == "__main__":
    main()
