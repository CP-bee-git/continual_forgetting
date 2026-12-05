import argparse
import concurrent.futures
import functools
import fcntl
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHUNK_SIZE = 1 * 1024 * 1024
RETRIES = 5
USER_AGENT = "continual-forgetting-research/1.0"
SEU_COMMIT = "9732a2820f4cdf91fa7d1d0cc95442376660f5dd"
FILES = {
    "pu": [
        ("K005.rar", 167366765, "md5", "28d91412ad14583fbdfda958b64a8267",
         "https://groups.uni-paderborn.de/kat/BearingDataCenter/K005.rar"),
        ("KI04.rar", 172644279, "md5", "a5a634fcdcb33a8501e7411d30441c6d",
         "https://groups.uni-paderborn.de/kat/BearingDataCenter/KI04.rar"),
        ("KA04.rar", 180920703, "md5", "f87503ed69a624ba6e1d9e573e6c09fb",
         "https://groups.uni-paderborn.de/kat/BearingDataCenter/KA04.rar"),
    ],
    "seu": [
        ("health_30_2.csv", 80208353, "git-blob-sha1", "9b54d93b4a0583837cf5ef4336760a7a727d4785",
         "https://api.github.com/repos/cathysiyu/Mechanical-datasets/git/blobs/9b54d93b4a0583837cf5ef4336760a7a727d4785"),
        ("inner_30_2.csv", 80291118, "git-blob-sha1", "156ecf9446e17bc1fe7c3da169973793228c45db",
         "https://api.github.com/repos/cathysiyu/Mechanical-datasets/git/blobs/156ecf9446e17bc1fe7c3da169973793228c45db"),
        ("outer_30_2.csv", 80174707, "git-blob-sha1", "154cdc24b50d4ed4278313ebcc41ba80737f00bd",
         "https://api.github.com/repos/cathysiyu/Mechanical-datasets/git/blobs/154cdc24b50d4ed4278313ebcc41ba80737f00bd"),
    ],
}


@functools.lru_cache(maxsize=1)
def github_token() -> str | None:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token or not shutil.which("gh"):
        return token
    result = subprocess.run(
        ["gh", "auth", "token", "--hostname", "github.com"],
        check=False, capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def fetch_range(url: str, start: int, end: int, expected: int) -> bytes:
    if "api.github.com/repos/" in url and "/git/blobs/" in url:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}range={start}-{end}"
    headers = {
        "Range": f"bytes={start}-{end}",
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.github.raw" if "api.github.com" in url else "application/octet-stream",
        "Accept-Encoding": "identity",
        "Cache-Control": "no-cache",
    }
    if "api.github.com" in url:
        token = github_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        url,
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read()
        content_range = response.headers.get("Content-Range", "")
        expected_prefix = f"bytes {start}-{end}/"
        if response.status != 206 or not (
            content_range.startswith(expected_prefix)
            or content_range == f"bytes {start}-{end}/*"
        ):
            raise IOError(f"Server did not honor range {start}-{end}: {response.status}, {content_range!r}")
    if len(data) != expected:
        raise IOError(f"Range {start}-{end} returned {len(data)} bytes, expected {expected}")
    return data


def download_chunk(url: str, chunk_path: Path, start: int, end: int) -> None:
    expected = end - start + 1
    if chunk_path.is_file() and chunk_path.stat().st_size == expected:
        return
    chunk_path.unlink(missing_ok=True)
    last_error = None
    for attempt in range(RETRIES):
        try:
            data = fetch_range(url, start, end, expected)
            with chunk_path.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            return
        except (OSError, urllib.error.URLError, http.client.HTTPException, TimeoutError) as error:
            last_error = error
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"Could not fetch bytes {start}-{end} after {RETRIES} attempts: {last_error}")


def digest_file(path: Path, algorithm: str) -> str:
    digest = hashlib.md5() if algorithm == "md5" else hashlib.sha1()
    if algorithm == "git-blob-sha1":
        size = path.stat().st_size
        digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_stream(url: str, target: Path, size: int) -> None:
    headers = {"User-Agent": USER_AGENT}
    if "api.github.com" in url:
        headers["Accept"] = "application/vnd.github.raw"
        token = github_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    temporary = target.with_suffix(target.suffix + ".download")
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        if response.status != 200:
            raise IOError(f"Unexpected full-download status for {url}: {response.status}")
        declared_size = response.headers.get("Content-Length")
        if declared_size and int(declared_size) != size:
            raise IOError(f"Server declared {declared_size} bytes for {target}, expected {size}")
        received = 0
        last_report = 0
        while block := response.read(1024 * 1024):
            output.write(block)
            received += len(block)
            if received - last_report >= 16 * 1024 * 1024 or received == size:
                print(f"{target.name}: {received}/{size} bytes", flush=True)
                last_report = received
        output.flush()
        os.fsync(output.fileno())
    if temporary.stat().st_size != size:
        raise IOError(f"Downloaded size mismatch for {target}: {temporary.stat().st_size} != {size}")


def download_one(dataset: str, entry: tuple, base: Path, workers: int) -> dict:
    name, size, algorithm, expected_digest, url = entry
    target_dir = base / dataset
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / name
    if target.is_file() and target.stat().st_size == size:
        actual_digest = digest_file(target, algorithm)
        if actual_digest == expected_digest:
            print(f"VERIFIED existing {dataset}/{name} {algorithm}={actual_digest}", flush=True)
            return {
                "dataset": dataset, "path": str(target.relative_to(ROOT)), "bytes": size,
                "checksum_algorithm": algorithm, "checksum": actual_digest,
                "source": url, "verified": True,
            }
        raise IOError(f"Existing target checksum mismatch: {target}")
    if "api.github.com/repos/" in url and "/git/blobs/" in url:
        print(f"{dataset}/{name}: downloading pinned GitHub blob ({size} bytes)", flush=True)
        temporary = target.with_suffix(target.suffix + ".download")
        download_stream(url, target, size)
        if temporary.stat().st_size != size:
            raise IOError(f"Downloaded size mismatch for {target}: {temporary.stat().st_size} != {size}")
        actual_digest = digest_file(temporary, algorithm)
        if actual_digest != expected_digest:
            raise IOError(f"Checksum mismatch for {target}: {actual_digest} != {expected_digest}")
        temporary.replace(target)
        print(f"VERIFIED {dataset}/{name} {algorithm}={actual_digest}", flush=True)
        return {
            "dataset": dataset,
            "path": str(target.relative_to(ROOT)),
            "bytes": size,
            "checksum_algorithm": algorithm,
            "checksum": actual_digest,
            "source": url,
            "verified": True,
        }
    # Keep partial downloads from different chunk-size revisions isolated.
    chunks_dir = target_dir / f".{name}.chunks-{CHUNK_SIZE}"
    chunks_dir.mkdir(exist_ok=True)
    chunks = []
    for start in range(0, size, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, size) - 1
        chunks.append((start, end, chunks_dir / f"{start:012d}-{end:012d}.part"))

    print(f"{dataset}/{name}: {size} bytes, {len(chunks)} chunks", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_chunk, url, path, start, end) for start, end, path in chunks]
        for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            future.result()
            if index % 16 == 0 or index == len(futures):
                print(f"{dataset}/{name}: {index}/{len(futures)} chunks complete", flush=True)

    temporary = target.with_suffix(target.suffix + ".assembling")
    with temporary.open("wb") as output:
        for _, _, chunk_path in chunks:
            with chunk_path.open("rb") as chunk:
                for block in iter(lambda: chunk.read(1024 * 1024), b""):
                    output.write(block)
        output.flush()
        os.fsync(output.fileno())
    if temporary.stat().st_size != size:
        raise IOError(f"Assembled size mismatch for {target}: {temporary.stat().st_size} != {size}")
    actual_digest = digest_file(temporary, algorithm)
    if actual_digest != expected_digest:
        raise IOError(f"Checksum mismatch for {target}: {actual_digest} != {expected_digest}")
    temporary.replace(target)
    for _, _, chunk_path in chunks:
        chunk_path.unlink()
    chunks_dir.rmdir()
    print(f"VERIFIED {dataset}/{name} {algorithm}={actual_digest}", flush=True)
    return {
        "dataset": dataset,
        "path": str(target.relative_to(ROOT)),
        "bytes": size,
        "checksum_algorithm": algorithm,
        "checksum": actual_digest,
        "source": url,
        "verified": True,
    }


def update_download_manifest(path: Path, record: dict) -> None:
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        keyed = {(item["dataset"], item["path"]): item for item in current}
        keyed[(record["dataset"], record["path"])] = record
        payload = sorted(keyed.values(), key=lambda item: (item["dataset"], item["path"]))
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download selected PU and SEU source files with resumable range chunks.")
    parser.add_argument("--dataset", choices=("pu", "seu", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent range requests per file")
    parser.add_argument("--output", type=Path, default=ROOT / "数据集/external")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    selected = FILES if args.dataset == "all" else {args.dataset: FILES[args.dataset]}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "download_manifest.json"
    for dataset, entries in selected.items():
        for entry in entries:
            record = download_one(dataset, entry, args.output, args.workers)
            update_download_manifest(manifest, record)
    print(f"All selected files verified. Manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
