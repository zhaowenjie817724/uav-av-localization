"""Bounded downloads of public FOA media and Sony weights; evaluation labels excluded.

Default probes one MiB per file. --download completes missing files with size/MD5
checks, keeping .part files on failure. Maximum 25 minutes per file.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]


def entries():
    sources = [("starss23-dev-release.json", {"foa_dev.zip", "foa_eval.zip"}, WORKSPACE / "data/archives/STARSS23"),
               ("sony-weights-release.json", {"params_swa_20251029062140_154940_0040000.pth"},
                WORKSPACE / "data/weights/open-vocabulary-seld")]
    result = []
    for name, selected, folder in sources:
        release = json.loads((HERE / "research" / name).read_text())
        for file in release["files"]:
            if file["key"] in selected:
                result.append({**file, "target": folder / file["key"]})
    if len(result) != 3 or sum(e["size"] for e in result) > 7_000_000_000:
        raise ValueError("Unexpected download scope")
    return result


def retrieve(item, download):
    path, expected = item["target"], item["size"]
    url = item["links"]["self"]
    started = time.monotonic()
    if path.exists():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "md5").hexdigest()
        if path.stat().st_size != expected or "md5:" + digest != item["checksum"]:
            raise ValueError(f"Existing file does not match release: {path.name}")
        return dict(name=path.name, status="already_verified", bytes=expected)
    if not download:
        request = urllib.request.Request(url, headers={"Range": "bytes=0-1048575"})
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read(1048576)
            status, content_range = response.status, response.headers.get("Content-Range")
        return dict(name=path.name, status="probe_only", http_status=status, content_range=content_range,
            bytes=len(body), mib_per_second=len(body) / 1048576 / max(time.monotonic()-started, .001), expected_size=expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    received = partial.stat().st_size if partial.exists() else 0
    if received > expected:
        raise ValueError("Partial download larger than published file")
    request = urllib.request.Request(url, headers={"Range": f"bytes={received}-"} if received else {})
    if received < expected:
        with urllib.request.urlopen(request, timeout=35) as response:
            if received and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {received}-")):
                raise ValueError("Server did not honor resume range; existing partial retained")
            with partial.open("ab" if received else "xb") as stream:
                next_report = received + 128 * 1024 ** 2
                while True:
                    if time.monotonic() - started > 1500:
                        raise TimeoutError("25-minute per-file budget reached; partial retained")
                    chunk = response.read(4 * 1024 ** 2)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > expected:
                        raise ValueError("Response exceeds published length")
                    stream.write(chunk)
                    if received >= next_report:
                        print(f"{path.name}: {received/1e9:.2f}/{expected/1e9:.2f} GB", flush=True)
                        next_report += 128 * 1024 ** 2
    if received != expected:
        raise ValueError(f"Incomplete download: {received}/{expected}")
    with partial.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if "md5:" + digest != item["checksum"]:
        raise ValueError("Published MD5 mismatch; partial retained")
    partial.rename(path)
    return dict(name=path.name, status="verified", bytes=received, md5=digest,
                elapsed_seconds=time.monotonic()-started, path=str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(retrieve, item, args.download): item["key"] for item in entries()}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                result = dict(name=futures[future], status="failed", reason=f"{type(exc).__name__}: {exc}")
            rows.append(result)
            print(json.dumps(result), flush=True)
    output = "strong-input-download.json" if args.download else "strong-input-probe.json"
    (HERE / "research" / output).write_text(json.dumps(rows, indent=2))
