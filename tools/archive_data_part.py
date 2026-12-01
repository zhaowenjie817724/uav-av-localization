"""Upload one byte-exact raw-data part from its pinned public source."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import urllib.request

from archive_raw_data import assets, command, verified

ROOT = Path(__file__).resolve().parents[1]
SEGMENT_BYTES = 32 * 1024**2


def fetch_segment(url, first, size, target):
    # Vary the query by the exact range to avoid intermediate caches reusing a
    # different byte-range response for the same object URL.
    request_url = url + ("&" if "?" in url else "?") + f"archive_range={first}-{first + size - 1}"
    for attempt in range(1, 5):
        try:
            request = urllib.request.Request(request_url, headers={"Range": f"bytes={first}-{first + size - 1}", "User-Agent": "uav-data-archive/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{first + size - 1}/"):
                    raise ValueError("Source did not honor the requested byte range")
                payload = response.read(size + 1)
            if len(payload) != size:
                raise ValueError(f"Incomplete source segment: {len(payload)}/{size}")
            target.write_bytes(payload)
            return target
        except Exception:
            if attempt == 4:
                raise
            time.sleep(attempt * 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/raw-data-manifest.json").read_text())
    config = json.loads((ROOT / "data/cloud-transfer.json").read_text())
    if args.asset not in config["asset_names"]:
        raise ValueError("Asset is outside the declared transfer list")
    row, index, part = next((row, i, part) for row in manifest["files"] for i, part in enumerate(row["parts"]) if part["name"] == args.asset)
    source = config["range_sources"][row["path"]]
    if source["size"] != row["bytes"]:
        raise ValueError("Source member size differs from local reference")
    repository, tag = manifest["repository"], manifest["release_tag"]
    releases = json.loads(command(["gh", "api", f"repos/{repository}/releases", "--paginate"]))
    release_id = next(r["id"] for r in releases if r["tag_name"] == tag)
    existing = assets(repository, release_id).get(args.asset)
    if verified(existing, part):
        print(f"Already verified on GitHub: {args.asset}", flush=True)
        return
    if existing and existing["state"] == "uploaded":
        raise ValueError("Completed remote asset differs from local reference")
    first = source["offset"] + index * manifest["part_bytes"]
    with tempfile.TemporaryDirectory(prefix="verified-data-part-") as temporary:
        folder = Path(temporary)
        spans = [(offset, min(SEGMENT_BYTES, part["bytes"] - offset)) for offset in range(0, part["bytes"], SEGMENT_BYTES)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(fetch_segment, source["url"], first + offset, size, folder / f"segment-{offset:010d}"): (offset, size) for offset, size in spans}
            completed = 0
            for future in as_completed(jobs):
                future.result()
                completed += jobs[future][1]
                print(f"Downloaded {completed:,}/{part['bytes']:,} bytes for {args.asset}", flush=True)
        target = folder / args.asset
        digest = hashlib.sha256()
        with target.open("wb") as output:
            for offset, _ in spans:
                data = (folder / f"segment-{offset:010d}").read_bytes()
                digest.update(data)
                output.write(data)
        if target.stat().st_size != part["bytes"] or digest.hexdigest() != part["sha256"]:
            raise ValueError("Downloaded part differs from the local original SHA-256")
        print(f"Complete part SHA-256 matches: {args.asset}", flush=True)
        for attempt in range(1, 4):
            try:
                existing = assets(repository, release_id).get(args.asset)
                if not verified(existing, part):
                    command(["gh", "release", "upload", tag, str(target), "--repo", repository, "--clobber"])
                if not verified(assets(repository, release_id).get(args.asset), part):
                    raise ValueError("GitHub asset size/SHA-256 mismatch")
                print(f"Verified on GitHub: {args.asset}", flush=True)
                break
            except RuntimeError:
                if attempt == 3:
                    raise
                time.sleep(attempt * 3)


if __name__ == "__main__":
    main()
