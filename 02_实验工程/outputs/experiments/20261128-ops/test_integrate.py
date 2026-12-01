import hashlib
import json
import tarfile

import pytest

import integrate


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(tmp_path, tamper=None, extra_member=None, changed=()):
    """A confirmation folder with a first return, and a pulled folder with complete C/N additions."""
    confirm, pulled, source = tmp_path / "confirm", tmp_path / "pulled", tmp_path / "source"
    names = ["mix001", "mix002"]
    (confirm / "returned/models/A_s0/1").mkdir(parents=True)
    (confirm / "returned/models/A_s0/1/params_1_0020000.pth").write_bytes(b"a-model")
    (confirm / "returned/eval-index.csv").write_text("recording,audio_member,video_member\n" +
                                                    "".join(f"{n},a,b\n" for n in names), encoding="utf-8")
    first = {"models/A_s0/1/params_1_0020000.pth": sha(b"a-model"),
             "eval-index.csv": integrate.digest(confirm / "returned/eval-index.csv")}
    (confirm / "returned/SHA256SUMS").write_text("".join(f"{d}  {n}\n" for n, d in first.items()), encoding="utf-8")
    files = {}
    for tag in integrate.TAGS:
        files[f"returned/models/{tag}/9/params_9_0020000.pth"] = f"{tag}-weights".encode()
        for condition in integrate.CONDITIONS:
            for name in names:
                files[f"returned/models/{tag}/9/pred_E_{condition}_0020000_speech/{name}.npy"] = f"{tag}{condition}{name}".encode()
    files["returned/server-evidence/logs/train-C_s0-v3-x.log"] = b"log"
    if extra_member:
        files[extra_member] = b"intruder"
    pulled.mkdir()
    (pulled / "cn-additions.SHA256SUMS").write_text("".join(f"{sha(data)}  {name}\n" for name, data in files.items()),
                                                    encoding="utf-8")
    with tarfile.open(pulled / "cn-additions.tar", "x") as archive:
        for name, data in files.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"corrupted" if name == tamper else data)
            archive.add(path, arcname=name, recursive=False)
    (pulled / "report.json").write_text(json.dumps(dict(
        first_return_changed=list(changed),
        sha256={name: integrate.digest(pulled / name) for name in ("cn-additions.tar", "cn-additions.SHA256SUMS")})),
        encoding="utf-8")
    return confirm, pulled, len(files)


def test_complete_additions_are_written_and_counted(tmp_path):
    confirm, pulled, count = build(tmp_path)
    before = integrate.digest(confirm / "returned/SHA256SUMS")
    result = integrate.integrate(pulled, confirm)
    assert result["written"] == count and result["already_identical"] == 0 and not result["incomplete"]
    assert set(result["final_checkpoints"].values()) == {1}
    assert integrate.digest(confirm / "returned/SHA256SUMS") == before
    again = integrate.integrate(pulled, confirm)                       # a second run changes nothing
    assert again["written"] == 0 and again["already_identical"] == count


def test_corrupted_member_is_refused_and_leaves_no_file(tmp_path):
    name = "returned/models/C_s1/9/params_9_0020000.pth"
    confirm, pulled, _ = build(tmp_path, tamper=name)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        integrate.integrate(pulled, confirm)
    assert not (confirm / name).exists() and not (confirm / (name + ".part")).exists()


@pytest.mark.parametrize("member", ["returned/models/A_s0/1/params_1_0020000.pth", "returned/SHA256SUMS",
                                    "elsewhere/file.txt"])
def test_members_of_the_first_return_or_outside_are_refused(tmp_path, member):
    confirm, pulled, _ = build(tmp_path, extra_member=member)
    with pytest.raises(ValueError, match="Refused archive member"):
        integrate.integrate(pulled, confirm)
    assert not (confirm / "returned/models/C_s0").exists()             # nothing was written before the refusal


def test_existing_different_file_is_not_replaced(tmp_path):
    confirm, pulled, _ = build(tmp_path)
    target = confirm / "returned/models/N_s2/9/params_9_0020000.pth"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"something else")
    with pytest.raises(FileExistsError):
        integrate.integrate(pulled, confirm)
    assert target.read_bytes() == b"something else"


def test_changed_first_return_or_wrong_archive_hash_stops(tmp_path):
    confirm, pulled, _ = build(tmp_path, changed=["eval-index.csv"])
    with pytest.raises(ValueError, match="first return changed"):
        integrate.integrate(pulled, confirm)
    confirm, pulled, _ = build(tmp_path / "second")
    with (pulled / "cn-additions.tar").open("ab") as stream:
        stream.write(b"\0" * 512)
    with pytest.raises(ValueError, match="differs from the hash"):
        integrate.integrate(pulled, confirm)


def test_incomplete_predictions_are_reported(tmp_path):
    confirm, pulled, _ = build(tmp_path)
    integrate.integrate(pulled, confirm)
    (confirm / "returned/models/N_s1/9/pred_E_both_0020000_speech/mix002.npy").unlink()
    assert integrate.inventory(confirm)["incomplete"] == ["N_s1 E_both: 1 of 2 recordings"]
