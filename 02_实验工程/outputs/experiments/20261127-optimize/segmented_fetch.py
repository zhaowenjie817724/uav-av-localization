"""Parallel ranged download of the strong_inputs.py file set into <target>.part.

Segments are kept under <target>.seg/ and resumed individually. A .part file is
assembled only once every segment is complete, so strong_inputs.py --download can
then verify size and published MD5 and rename it. Evaluation labels are excluded
because the file list comes from strong_inputs.entries().
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import shutil
import time
import urllib.request

from strong_inputs import entries

SEGMENT = 32 * 1024 ** 2


def fetch(url, path, first, last):
    size = last - first + 1
    for attempt in range(12):
        have = path.stat().st_size if path.exists() else 0
        if have == size:
            return
        if have > size:
            path.unlink()
            have = 0
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={first + have}-{last}"})
            with urllib.request.urlopen(request, timeout=60) as response, path.open("ab") as stream:
                if response.status != 206:
                    raise ValueError(f"HTTP {response.status} instead of partial content")
                shutil.copyfileobj(response, stream, 1024 ** 2)
        except Exception as exc:
            print(f"retry {path.parent.name}/{path.name} #{attempt + 1}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    if path.stat().st_size != size:
        raise RuntimeError(f"Segment incomplete: {path}")


def download(item, pool):
    target, expected, url = item["target"], item["size"], item["links"]["self"]
    partial = target.with_name(target.name + ".part")
    if target.exists() or (partial.exists() and partial.stat().st_size == expected):
        print(f"{target.name}: already present", flush=True)
        return
    if partial.exists():
        raise ValueError(f"Unexpected partial file, remove or finish it first: {partial}")
    folder = target.with_name(target.name + ".seg")
    folder.mkdir(parents=True, exist_ok=True)
    spans = [(first, min(first + SEGMENT, expected) - 1) for first in range(0, expected, SEGMENT)]
    paths = [folder / f"{index:04d}" for index in range(len(spans))]
    started = time.monotonic()
    list(pool.map(lambda job: fetch(url, job[0], *job[1]), zip(paths, spans)))
    with partial.open("xb") as stream:
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, stream, 8 * 1024 ** 2)
    if partial.stat().st_size != expected:
        raise RuntimeError(f"Assembled size mismatch: {partial}")
    shutil.rmtree(folder)
    print(f"{target.name}: assembled {expected / 1e9:.2f} GB in {time.monotonic() - started:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for entry in sorted(entries(), key=lambda e: e["size"]):
            download(entry, pool)
