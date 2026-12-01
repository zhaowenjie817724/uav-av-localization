"""Resumable parallel ranged download of one file; the result is checked against the server's length only.

    python -I fetch_ranges.py <url> <target> [--workers N] [--segment-mib M]

Segments live in <target>.seg/ and are resumed one by one. The target appears only when every byte is
present. A JSON receipt beside it records URL, response headers, size, MD5 and SHA-256 of what was received,
because this source publishes no checksum to compare with.
"""
import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

AGENT = {"User-Agent": "Mozilla/5.0 (research data download; resumable)"}


def head(url):
    request = urllib.request.Request(url, headers=AGENT, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        headers = dict(response.headers.items())
    if headers.get("Accept-Ranges") != "bytes" or "Content-Length" not in headers:
        raise ValueError("The server does not offer byte ranges with a known length")
    return headers


def fetch(url, path, first, last, validator):
    size = last - first + 1
    for attempt in range(40):
        have = path.stat().st_size if path.exists() else 0
        if have == size:
            return
        if have > size:
            path.unlink()
            have = 0
        try:
            request = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={first + have}-{last}",
                                                           "If-Range": validator})
            with urllib.request.urlopen(request, timeout=90) as response, path.open("ab") as stream:
                if response.status != 206:
                    raise ValueError(f"HTTP {response.status}: the file changed or ranges were refused")
                shutil.copyfileobj(response, stream, 256 * 1024)
        except Exception as exc:
            print(f"retry {path.name} #{attempt + 1}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(60, 3 * (attempt + 1)))
    if path.stat().st_size != size:
        raise RuntimeError(f"Segment incomplete: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--segment-mib", type=int, default=16)
    args = parser.parse_args()
    target = args.target.resolve()
    if target.exists():
        raise FileExistsError(target)
    headers = head(args.url)
    size, validator = int(headers["Content-Length"]), headers.get("ETag") or headers["Last-Modified"]
    folder = target.with_name(target.name + ".seg")
    folder.mkdir(parents=True, exist_ok=True)
    step = args.segment_mib * 1024 ** 2
    spans = [(first, min(first + step, size) - 1) for first in range(0, size, step)]
    paths = [folder / f"{index:05d}" for index in range(len(spans))]
    started = time.monotonic()

    def report():
        done = sum(p.stat().st_size for p in paths if p.exists())
        print(f"{done / size:6.1%}  {done / 2**20:8.0f} MiB  {time.monotonic() - started:6.0f} s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(fetch, args.url, path, *span, validator) for path, span in zip(paths, spans)]
        while not all(job.done() for job in jobs):
            time.sleep(60)
            report()
        for job in jobs:
            job.result()
    partial = target.with_name(target.name + ".part")
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with partial.open("wb") as stream:
        for path in paths:
            data = path.read_bytes()
            md5.update(data)
            sha256.update(data)
            stream.write(data)
    if partial.stat().st_size != size:
        raise RuntimeError("Assembled size differs from Content-Length")
    partial.replace(target)
    shutil.rmtree(folder)
    receipt = dict(url=args.url, size=size, md5=md5.hexdigest(), sha256=sha256.hexdigest(), response_headers=headers,
                   received_at_utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - started,
                   note="No publisher checksum exists for this file; the digests describe the bytes received.")
    target.with_name(target.name + ".receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
