"""Archive selected public originals on GitHub, verifying full and per-part hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def command(args):
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(proc.stderr or proc.stdout)
    return proc.stdout


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assets(repository, release_id):
    return {a["name"]: a for a in json.loads(command([
        "gh", "api", f"repos/{repository}/releases/{release_id}/assets", "--paginate"
    ]))}


def verified(asset, spec):
    return (asset and asset["state"] == "uploaded" and asset["size"] == spec["bytes"]
            and asset.get("digest") == "sha256:" + spec["sha256"])


def main():
    manifest = json.loads((ROOT / "data/raw-data-manifest.json").read_text(encoding="utf-8"))
    sources = json.loads((ROOT / "data/cloud-transfer.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", choices=sources["sources"], required=True)
    args = parser.parse_args()
    row = next(r for r in manifest["files"] if r["path"] == args.archive)
    selected = set(sources["asset_names"])
    parts = [(i, part) for i, part in enumerate(row["parts"]) if part["name"] in selected]
    repository = manifest["repository"]
    tag = manifest["release_tag"]
    releases = json.loads(command(["gh", "api", f"repos/{repository}/releases", "--paginate"]))
    release_id = next(r["id"] for r in releases if r["tag_name"] == tag)
    current = assets(repository, release_id)
    if all(verified(current.get(p["name"]), p) for _, p in parts):
        print(f"All selected parts already verified: {args.archive}", flush=True)
        return
    with tempfile.TemporaryDirectory(prefix="raw-data-archive-") as scratch:
        original = Path(scratch) / "original.zip"
        print(f"Downloading {args.archive} ({row['bytes']:,} bytes)", flush=True)
        command(["curl", "--fail", "--location", "--retry", "4", "--retry-delay", "3",
                 "--retry-all-errors", "--max-time", "1500", "--output", str(original),
                 sources["sources"][args.archive]])
        if original.stat().st_size != row["bytes"] or sha256(original) != row["sha256"]:
            raise ValueError(f"Original archive differs from the local reference: {args.archive}")
        print(f"Original size and SHA-256 match: {args.archive}", flush=True)
        with original.open("rb") as stream:
            for index, part in parts:
                current = assets(repository, release_id)
                existing = current.get(part["name"])
                if verified(existing, part):
                    print(f"Already verified: {part['name']}", flush=True)
                    continue
                if existing and existing["state"] == "uploaded":
                    raise ValueError(f"Existing completed asset differs from manifest: {part['name']}")
                target = Path(scratch) / part["name"]
                stream.seek(index * manifest["part_bytes"])
                payload = stream.read(part["bytes"])
                if len(payload) != part["bytes"] or hashlib.sha256(payload).hexdigest() != part["sha256"]:
                    raise ValueError(f"Part does not match reference: {part['name']}")
                target.write_bytes(payload)
                del payload
                for attempt in range(1, 4):
                    try:
                        print(f"Uploading {part['name']}", flush=True)
                        command(["gh", "release", "upload", tag, str(target), "--repo", repository, "--clobber"])
                        uploaded = assets(repository, release_id).get(part["name"])
                        if not verified(uploaded, part):
                            raise ValueError(f"GitHub size/SHA-256 mismatch: {part['name']}")
                        print(f"Verified on GitHub: {part['name']}", flush=True)
                        break
                    except RuntimeError:
                        if attempt == 3:
                            raise
                        time.sleep(attempt * 3)
                target.unlink()
        print(f"All selected parts verified: {args.archive}", flush=True)


if __name__ == "__main__":
    main()
