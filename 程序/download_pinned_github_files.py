#!/usr/bin/env python3
"""Resumable, checksum-verified download of the complete GitHub bearing releases.

Uses a pinned commit and GitHub blob SHA-1 from a pre-fetched recursive tree.  Raw
files are stored on the large local data disk; the repo path is a symlink so the
manifest remains reproducible from the project root.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "数据集/全量公开发布"
PROXY = os.environ.get("HTTPS_PROXY", "http://127.0.0.1:7890")
DATA = {
    "jnu": {
        "repo": "ClarkGableWang/JNU-Bearing-Dataset", "commit": "75b33611b51649d1da8ff5999397899420753e5b",
        "tree": "/tmp/cl-jnu-tree.json", "target": DATA_ROOT / "jnu",
        "paths": lambda tree: [x for x in tree if x["type"] == "blob" and x["path"].lower().endswith(".csv")],
    },
    "uestc": {
        "repo": "ChangLiu2024/UESTC-Bearing-Dataset", "commit": "782c6ddddcd63e0ef97019dbfeec9887e36bca1e",
        "tree": "/tmp/cl-uestc-tree.json", "target": DATA_ROOT / "uestc",
        "paths": lambda tree: [x for x in tree if x["type"] == "blob" and x["path"].lower().endswith(".mat")],
    },
    "seu": {
        "repo": "cathysiyu/Mechanical-datasets", "commit": "9732a2820f4cdf91fa7d1d0cc95442376660f5dd",
        "tree": "/tmp/cl-seu-tree.json", "target": DATA_ROOT / "seu/bearing",
        "paths": lambda tree: [x for x in tree if x["type"] == "blob" and x["path"].startswith("gearbox/bearingset/") and x["path"].lower().endswith(".csv")],
    },
}

def git_blob_sha1(path: Path) -> str:
    size = path.stat().st_size
    h = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()

def load_entries(name: str) -> tuple[dict, list[dict]]:
    cfg = DATA[name]
    p = Path(cfg["tree"])
    if not p.exists():
        raise FileNotFoundError(f"missing pinned tree {p}; fetch the GitHub API tree first")
    obj = json.loads(p.read_text())
    entries = cfg["paths"](obj.get("tree", []))
    return cfg, entries

def download_one(cfg: dict, entry: dict, timeout: int) -> dict:
    source_path = entry["path"]
    relative = Path(source_path).name if cfg["repo"].startswith("Clark") else Path(source_path).relative_to("gearbox/bearingset") if cfg["repo"].startswith("cathys") else Path(source_path).relative_to("Data")
    target = cfg["target"] / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_size, expected_sha = int(entry["size"]), entry["sha"]
    if target.is_file() and target.stat().st_size == expected_size and git_blob_sha1(target) == expected_sha:
        return {"path": str(target.relative_to(ROOT)), "source_path": source_path, "bytes": expected_size, "git_blob_sha1": expected_sha, "verified": True, "status": "existing_verified"}
    part = target.with_name(target.name + ".part")
    # Pin directly to GitHub raw: jsDelivr currently returns 403 for SEU and
    # may stall on large files. raw.githubusercontent.com supports byte ranges,
    # so existing .part files can be resumed and verified against the Git blob.
    url = f"https://raw.githubusercontent.com/{cfg['repo']}/{cfg['commit']}/{source_path}"
    cmd = ["curl", "--proxy", PROXY, "-fL", "--retry", "4", "--retry-all-errors", "--retry-delay", "2", "--connect-timeout", "20", "--max-time", str(timeout), "-C", "-", "-o", str(part), url]
    started = time.monotonic()
    last = None
    for attempt in range(3):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and part.exists():
            last = None; break
        last = (result.stderr or result.stdout)[-1000:]
        time.sleep(2 + attempt * 2)
    if last:
        raise RuntimeError(f"download failed {source_path}: {last}")
    actual_size = part.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(f"size mismatch {source_path}: {actual_size} != {expected_size}")
    actual_sha = git_blob_sha1(part)
    if actual_sha != expected_sha:
        raise RuntimeError(f"Git blob SHA mismatch {source_path}: {actual_sha} != {expected_sha}")
    part.replace(target)
    return {"path": str(target.relative_to(ROOT)), "source_path": source_path, "bytes": actual_size, "git_blob_sha1": actual_sha, "verified": True, "status": "downloaded", "seconds": round(time.monotonic() - started, 2)}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["jnu", "uestc", "seu", "all"], default="all")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()
    names = list(DATA) if args.dataset == "all" else [args.dataset]
    for name in names:
        cfg, entries = load_entries(name)
        # Paths may already be fully verified from previous attempts.
        print(f"[{name}] {len(entries)} files; {sum(int(x['size']) for x in entries)/1024/1024:.1f} MiB", flush=True)
        out = DATA_ROOT / f"{name}_download_manifest.json"
        results = []
        failures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download_one, cfg, entry, args.timeout): entry for entry in entries}
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                entry = futures[future]
                try:
                    r = future.result(); results.append(r); print(f"[{name}] {i}/{len(entries)} OK {entry['path']}", flush=True)
                except Exception as exc:
                    failures.append({"source_path": entry["path"], "error": repr(exc)}); print(f"[{name}] {i}/{len(entries)} FAIL {entry['path']}: {exc}", flush=True)
                out.write_text(json.dumps({"dataset": name, "repo": cfg["repo"], "commit": cfg["commit"], "expected": len(entries), "verified": len(results), "failures": failures, "records": sorted(results, key=lambda x: x["source_path"])}, ensure_ascii=False, indent=2), encoding="utf-8")
        if failures:
            print(f"[{name}] completed with {len(failures)} failures; rerun resumes .part files", file=sys.stderr)
            if args.dataset != "all": raise SystemExit(2)
    print("done", flush=True)
if __name__ == "__main__": main()
