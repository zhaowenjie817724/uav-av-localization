"""Build a ZIP and verify every archived file against the delivery manifest."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "04_核对记录"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    for name in ("results_check.json", "delivery_check.json", "figure_table_check.json"):
        if not json.loads((REPORT / name).read_text(encoding="utf-8"))["passed"]:
            raise RuntimeError(f"Review failed: {name}")
    target = ROOT.with_suffix(".zip")
    if target.exists():
        raise FileExistsError(f"The delivery ZIP already exists: {target}")
    manifest_path = REPORT / "package_manifest.csv"
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p != manifest_path
                   and not any(part in ("__pycache__", ".pytest_cache", ".git", ".venv-review") for part in p.parts))
    rows = [dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in files]
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    files.append(manifest_path)
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for path in files:
            z.write(path, (Path(ROOT.name) / path.relative_to(ROOT)).as_posix())
    with ZipFile(target) as z:
        if z.testzip() is not None:
            raise RuntimeError("ZIP CRC verification failed")
        if len(z.namelist()) != len(files) or len(set(z.namelist())) != len(files):
            raise RuntimeError("ZIP member count or uniqueness check failed")
        for row in rows:
            name = ROOT.name + "/" + row["path"]
            if hashlib.sha256(z.read(name)).hexdigest() != row["sha256"]:
                raise RuntimeError(f"ZIP content differs from the manifest: {row['path']}")
        if z.read(ROOT.name + "/" + manifest_path.relative_to(ROOT).as_posix()) != manifest_path.read_bytes():
            raise RuntimeError("The archived delivery manifest differs")
    checksum = sha(target)
    target.with_suffix(".zip.sha256").write_text(f"{checksum}  {target.name}\n", encoding="utf-8")
    receipt = dict(passed=True, zip=target.name, bytes=target.stat().st_size, sha256=checksum,
                   files=len(files), crc_check="passed", sha256_checked_members=len(rows),
                   note="The package manifest itself was compared byte for byte.")
    target.with_suffix(".zip.check.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
