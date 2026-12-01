"""Download, verify and restore the raw archives using only Python's standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 8 * 1024 * 1024


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matches(path, spec):
    return path.is_file() and path.stat().st_size == spec["bytes"] and checksum(path) == spec["sha256"]


def safe_path(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()) or path == folder.resolve():
        raise ValueError(f"Path outside destination: {name}")
    return path


def download(url, target, spec):
    if matches(target, spec):
        return
    if target.exists():
        raise ValueError(f"Existing cache file has a different checksum: {target}")
    pending = target.with_name(target.name + ".download")
    for attempt in range(1, 4):
        try:
            start = pending.stat().st_size if pending.exists() else 0
            if start > spec["bytes"]:
                raise ValueError(f"Partial download is too large: {pending}")
            if start < spec["bytes"]:
                headers = {"User-Agent": "uav-av-localization-data/1.0"}
                if start:
                    headers["Range"] = f"bytes={start}-"
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    resumed = start > 0 and response.status == 206
                    if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise ValueError("Unexpected Content-Range in download response")
                    with pending.open("ab" if resumed else "wb") as stream:
                        shutil.copyfileobj(response, stream, BLOCK)
            if not matches(pending, spec):
                # A complete but corrupt download cannot be repaired with Range.
                if pending.exists() and pending.stat().st_size >= spec["bytes"]:
                    pending.unlink()
                raise ValueError(f"Downloaded part failed size/SHA-256 verification: {target.name}")
            pending.replace(target)
            return
        except (OSError, urllib.error.URLError, ValueError) as exc:
            if attempt == 3:
                raise
            print(f"Retry {attempt}/3: {target.name}: {exc}", flush=True)
            time.sleep(attempt * 2)


def restore(row, archives, cache, base_url, offline=False, keep_parts=False):
    destination = safe_path(archives, row["path"])
    if matches(destination, row):
        print(f"Verified existing: {row['path']}", flush=True)
        return
    if destination.exists():
        raise ValueError(f"Existing archive has a different checksum; move it before retrying: {destination}")
    if sum(part["bytes"] for part in row["parts"]) != row["bytes"]:
        raise ValueError(f"Invalid part sizes in manifest: {row['path']}")
    pieces = []
    for part in row["parts"]:
        if Path(part["name"]).name != part["name"] or "\\" in part["name"]:
            raise ValueError("Release asset names must be plain filenames")
        piece = safe_path(cache, part["name"])
        if offline:
            if not matches(piece, part):
                raise ValueError(f"Missing or corrupt local part: {piece}")
        else:
            print(f"Downloading: {part['name']} ({part['bytes']:,} bytes)", flush=True)
            download(base_url + urllib.parse.quote(part["name"]), piece, part)
        pieces.append(piece)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".assembling")
    sha = hashlib.sha256()
    try:
        with temporary.open("wb") as output:
            for piece in pieces:
                with piece.open("rb") as stream:
                    while block := stream.read(BLOCK):
                        output.write(block)
                        sha.update(block)
        if temporary.stat().st_size != row["bytes"] or sha.hexdigest() != row["sha256"]:
            raise ValueError(f"Restored archive failed size/SHA-256 verification: {row['path']}")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    if not keep_parts and not offline:
        for piece in pieces:
            piece.unlink()
    print(f"Restored and verified: {row['path']}", flush=True)


def main():
    manifest = json.loads((ROOT / "data/raw-data-manifest.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = sorted({row["path"].split("/")[0] for row in manifest["files"]})
    parser.add_argument("--only", choices=datasets, action="append", help="Select one dataset; may be repeated")
    parser.add_argument("--archives-dir", type=Path, default=ROOT / "02_实验工程/data/archives")
    parser.add_argument("--from-directory", type=Path, help="Read downloaded Release parts here without network access")
    parser.add_argument("--keep-parts", action="store_true", help="Keep downloaded parts after restoring an archive")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing archives without downloading")
    args = parser.parse_args()
    rows = [r for r in manifest["files"] if not args.only or r["path"].split("/")[0] in args.only]
    cache = args.from_directory or ROOT / ".data-downloads"
    if not args.verify_only and not args.from_directory:
        cache.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if args.verify_only:
            if not matches(safe_path(args.archives_dir, row["path"]), row):
                raise ValueError(f"Archive missing or checksum mismatch: {row['path']}")
            print(f"Verified: {row['path']}", flush=True)
        else:
            restore(row, args.archives_dir, cache, manifest["base_url"],
                    offline=bool(args.from_directory), keep_parts=args.keep_parts)
    print(f"All {len(rows)} selected files verified successfully.")


if __name__ == "__main__":
    main()
