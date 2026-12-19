"""Retrieve the public ABC pilot, independently of the original Linux symlinks."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / '数据集' / '全量公开发布'
CACHE = HERE / 'signals'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(item):
    record, url = item
    target = CACHE / record['dataset'] / record['filename']
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        part = target.with_suffix(target.suffix + '.part')
        subprocess.run(['curl', '-fsSL', '--retry', '3', '--connect-timeout', '15',
                        '--max-time', '120', '-o', str(part), url], check=True)
        if checksum(part) != record['sha256']:
            raise ValueError(f'Invalid download {url}')
        part.replace(target)
    elif checksum(target) != record['sha256']:
        raise ValueError(f'Existing file failed SHA-256: {target}')
    return target.name


def jobs(domains):
    manifest = read(ROOT / '数据集' / 'abcdef_full_release_manifest.json')
    for key in domains:
        name = dict(A='CWRU', B='JNU', C='UESTC', F='SEU')[key]
        if key == 'A':
            urls = {r['path']: r['source_url'] for r in read(DATA / 'cwru/records.json')}
        else:
            info = read(DATA / (name.lower() + '_download_manifest.json'))
            base = f"https://raw.githubusercontent.com/{info['repo']}/{info['commit']}/"
            urls = {r['path']: base + quote(r['source_path']) for r in info['records']}
        for r in manifest['datasets'][name]['records']:
            yield r, urls[r['path']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domains', default='BC', help='letters in ABCF')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    items = list(jobs(dict.fromkeys(args.domains)))
    errors = []
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch, j) for j in items]
        for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                print(i, len(items), f.result(), flush=True)
            except Exception as exc:
                print(exc, flush=True)
                errors.append(str(exc))
    if errors:
        raise SystemExit(f'{len(errors)} failed. Rerun to retry.')
