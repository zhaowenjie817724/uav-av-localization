"""Bring the C/N additions packed by cn_queue.py into the confirmation folder and check them.

  python integrate.py <pulled folder> [--confirm DIR]
The pulled folder holds cn-additions.tar, cn-additions.SHA256SUMS and report.json. Nothing that the
first return's SHA256SUMS lists is written, that file itself is never touched, and no existing file
is replaced by different content. Afterwards the six models and their 24 prediction folders are counted.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
CONFIRM = HERE.parent / "20261126-confirm"
TAGS = [f"{family}_s{seed}" for family in "CN" for seed in range(3)]
CONDITIONS = ("clean", "noise", "occlusion", "both")


def digest(path, algorithm="sha256"):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def manifest(path):
    entries = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        value, name = line.split(maxsplit=1)
        if name in entries:
            raise ValueError(f"Duplicate manifest entry: {name}")
        entries[name] = value
    return entries


def integrate(pulled, confirm):
    pulled, confirm = Path(pulled), Path(confirm)
    report = json.loads((pulled / "report.json").read_text(encoding="utf-8"))
    for name in ("cn-additions.tar", "cn-additions.SHA256SUMS"):
        if digest(pulled / name) != report["sha256"][name]:
            raise ValueError(f"{name} differs from the hash recorded on the server")
    if report["first_return_changed"]:
        raise ValueError(f"Files of the first return changed on the server: {report['first_return_changed'][:5]}")
    first_before = digest(confirm / "returned/SHA256SUMS")
    first = {"returned/" + name for name in manifest(confirm / "returned/SHA256SUMS")}
    wanted = manifest(pulled / "cn-additions.SHA256SUMS")
    written = same = 0
    with tarfile.open(pulled / "cn-additions.tar") as archive:
        members = archive.getmembers()
        if sorted(m.name for m in members) != sorted(wanted):
            raise ValueError("Archive members differ from the manifest")
        for member in members:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or parts[0] != "returned" or ".." in parts or member.name in first \
                    or member.name == "returned/SHA256SUMS":
                raise ValueError(f"Refused archive member: {member.name}")
        for member in members:
            target = confirm.joinpath(*PurePosixPath(member.name).parts)
            if target.exists():
                if digest(target) != wanted[member.name]:
                    raise FileExistsError(f"A different file already exists: {target}")
                same += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            with archive.extractfile(member) as source, partial.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            if digest(partial) != wanted[member.name]:
                partial.unlink()
                raise ValueError(f"Checksum mismatch after extraction: {member.name}")
            partial.replace(target)
            written += 1
    if digest(confirm / "returned/SHA256SUMS") != first_before:
        raise RuntimeError("The first return's SHA256SUMS changed")
    return dict(written=written, already_identical=same, listed=len(wanted), **inventory(confirm))


def inventory(confirm):
    """Final checkpoints and complete prediction folders (79 recordings) per model."""
    names = {line.split(",")[0] for line in (Path(confirm) / "returned/eval-index.csv").read_text(encoding="utf-8").splitlines()[1:]}
    models, missing = {}, []
    for tag in TAGS:
        found = list((Path(confirm) / "returned/models" / tag).glob("*/params_*_0020000.pth"))
        models[tag] = len(found)
        if len(found) != 1:
            missing.append(f"{tag}: {len(found)} final checkpoints")
            continue
        for condition in CONDITIONS:
            have = {p.stem for p in (found[0].parent / f"pred_E_{condition}_0020000_speech").glob("*.npy")}
            if have != names:
                missing.append(f"{tag} E_{condition}: {len(have)} of {len(names)} recordings")
    return dict(final_checkpoints=models, incomplete=missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pulled", type=Path)
    parser.add_argument("--confirm", type=Path, default=CONFIRM)
    args = parser.parse_args()
    result = integrate(args.pulled, args.confirm)
    print(json.dumps(result, indent=2))
    sys.exit(1 if result["incomplete"] else 0)
