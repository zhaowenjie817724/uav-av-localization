"""Supplementary experiment: the frozen stack on top of a published strong SELD network.

Network: Sony Open-Vocabulary SELD (embed-ACCDOA, medium, FOA input), published weights, inference only.
Nothing of the frozen version-3 implementation is changed; its filter, parameters and statistics are imported.

    python strong.py infer --split dev|eval     network outputs on the 0.1 s label grid (no labels read)
    python strong.py upstream-check             official SELD scores on dev-test against the published ones
    python strong.py select                     readout rule, development rooms 2, 8 and 15 only
    python strong.py freeze | verify            pin code, readout rule, weights and network outputs
    python strong.py tracks --stage formal|eval label-free trajectories with a hash manifest
    python strong.py score --stage formal|eval  formal rooms are exploratory; eval needs the published labels

The network reads FOA audio, so only the conditions with unmodified audio exist here: clean and
occlusion. The rotor-noise conditions were rendered for the microphone array and are not rebuilt in FOA.
"""
import argparse
import hashlib
import io
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "20261127-optimize"
UPSTREAM = HERE.parent / "_upstream/ovseld-3beb131"
sys.path.insert(0, str(V3))
import numpy as np
import pandas as pd
import optimization as v3
from optimization import frozen, methods, difference

sys.path.append(str(UPSTREAM))                       # after everything else: only net/ and feature/ come from here

WORKSPACE = HERE.parents[2]
ARCHIVES = WORKSPACE / "data/archives/STARSS23"
WEIGHTS = WORKSPACE / "data/weights/open-vocabulary-seld/params_swa_20251029062140_154940_0040000.pth"
PUBLISHED_MD5 = {"foa_dev.zip": "316b834ee6393c22862c314cc3c7ebb0", "foa_eval.zip": "7caa61bb6ea997f5bfac5b20177f505a",
                 WEIGHTS.name: "c5d192d610671a38e19e2fa7c721e434"}
UPSTREAM_TARBALL_SHA256 = "2c8ca8e93dec0ba2a91ffc3ff8f3882bfb9ffd27a53d2f319bf0c71fc44794e0"
# Upstream script/eval_seld_foa.sh and util/args.py defaults.
FS, FFT, HOP, WINDOW_S, STEP_S, ACTIVITY_THRESHOLD = 24000, 512, 240, 2.55, 2.40, 0.3
NET_RATE = round(FS / HOP)                           # 100 network frames per second
WINDOW = round(WINDOW_S * FS / HOP) + 1              # 256 network frames per input
STEP = round(STEP_S * NET_RATE)                      # 240 network frames kept per input
PER_LABEL = NET_RATE // 10                           # 10 network frames per 0.1 s label frame
SPEECH = (0, 1)                                      # STARSS23 classes: female speech, male speech
SILENT = 13                                          # index of the "silent" text embedding appended to the 13 classes
READOUTS = ("speech_active", "max_activity", "speech_similarity")
CONDITIONS = ("clean", "occlusion")
TAG = "S"


def md5(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def spectrogram(wav, convertor):
    """Upstream WavConvertor.wav_path2wav for an array already at 24 kHz, then its wav2spec."""
    if len(wav) % HOP:
        wav = wav[:-(len(wav) % HOP)]
    padded = np.concatenate((np.zeros((FFT - HOP, wav.shape[1]), dtype="float32"), wav), axis=0)
    return convertor.wav2spec(padded), len(wav) / FS


def starts(duration):
    """Upstream SELDDetector.set_duration, kept digit for digit (including its float arithmetic)."""
    if duration % STEP_S == 0 or abs(duration % STEP_S - STEP_S) < 1e-10:
        return np.arange(0, duration + STEP_S, STEP_S)
    return np.arange(0, duration, STEP_S)


def label_frames(xyz, emb, classes, duration):
    """Upstream SELDDetector.detect before thresholding, for every track and 0.1 s label frame.

    xyz: tracks x 3 x network frames; emb: tracks x 512 x network frames (float64, as upstream stores them).
    Returns the upstream activity, azimuth and elevation (activity-weighted angle means), the cosine
    similarity of the activity-weighted embedding with the 13 class texts and "silent", and the plain
    mean of the Cartesian vector, whose direction has no wrap-around problem at +-180 degrees.
    """
    count = min(int(duration * 10), xyz.shape[-1] // PER_LABEL)
    xyz = xyz[:, :, :count * PER_LABEL].reshape(3, 3, count, PER_LABEL)
    emb = emb[:, :, :count * PER_LABEL].reshape(3, emb.shape[1], count, PER_LABEL)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    activity = np.minimum(np.sqrt(x ** 2 + y ** 2 + z ** 2), 1)
    total = activity.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        azimuth = (activity * np.arctan2(y, x)).sum(-1) / total
        elevation = (activity * np.arctan2(z, np.sqrt(x ** 2 + y ** 2))).sum(-1) / total
        pooled = (activity[:, None] * emb).sum(-1) / total[:, None]                   # tracks x 512 x frames
        cosine = np.einsum("tef,ke->tkf", pooled, classes) / (
            np.linalg.norm(pooled, axis=1)[:, None] * np.linalg.norm(classes, axis=1)[None, :, None])
    return dict(activity=activity.mean(-1), azimuth=azimuth, elevation=elevation,
                similarity=cosine.astype(np.float32), vector=xyz.mean(-1))


def infer(split, batch=16, limit=None):
    import soundfile as sf
    import torch
    from net.net_seld import EmbedACCDOA
    from wav_convertor import WavConvertor
    archive = ARCHIVES / f"foa_{split}.zip"
    if md5(WEIGHTS) != PUBLISHED_MD5[WEIGHTS.name] or frozen.sha256(UPSTREAM.with_name(UPSTREAM.name + ".tar.gz")) != UPSTREAM_TARBALL_SHA256:
        raise ValueError("Weights or upstream code differ from the recorded release")
    out = HERE / "raw" / split
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = EmbedACCDOA(in_channels=7, target_embed_size=512, normalize="none",
                      net_config=json.loads((UPSTREAM / "net/net_medium.json").read_text()))
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model_state_dict"])
    net.to(device).eval()
    convertor = WavConvertor(SimpleNamespace(feature_config=str(UPSTREAM / "feature/feature.json"),
        sampling_frequency=FS, train_wav_length=WINDOW_S, stft_hop_size=HOP, test_wav_hop_length=STEP_S,
        fft_size=FFT, feature="amp_phasediff"))
    folder = UPSTREAM / "class_clap_npy/630k-audioset-best/thisisasoundof"
    classes = np.concatenate([np.load(folder / "class_clap_text_embedding_STARSS23.npy"),
                              np.load(folder / "class_clap_text_embedding_silent.npy").reshape(1, -1)]).astype(np.float64)
    if classes.shape != (14, 512):
        raise ValueError(f"Unexpected class embedding shape {classes.shape}")
    with ZipFile(archive) as z:
        members = sorted(m for m in z.namelist() if m.endswith(".wav"))[:limit]
        for number, member in enumerate(members, 1):
            path = out / (Path(member).stem + ".npz")
            if path.exists():
                continue
            wav, rate = sf.read(io.BytesIO(z.read(member)), dtype="float32", always_2d=True)
            if rate != FS or wav.shape[1] != 4:
                raise ValueError(f"{member}: expected four FOA channels at 24 kHz")
            spec, duration = spectrogram(wav, convertor)
            times = starts(duration)
            xyz = np.zeros((3, 3, len(times) * STEP))
            emb = np.zeros((3, 512, len(times) * STEP))
            cut = (WINDOW - STEP) // 2
            with torch.inference_mode():
                for first in range(0, len(times), batch):
                    index = [int(t * NET_RATE) for t in times[first:first + batch]]
                    x = torch.from_numpy(np.stack([spec[:, :, i:i + WINDOW] for i in index])).float().to(device)
                    doa, embedding = net(x)
                    doa = doa[..., cut:cut + STEP].cpu().numpy()
                    embedding = embedding[..., cut:cut + STEP].cpu().numpy()
                    for k in range(len(index)):
                        span = slice((first + k) * STEP, (first + k + 1) * STEP)
                        xyz[:, :, span], emb[:, :, span] = doa[k], embedding[k]
            partial = path.with_suffix(".tmp.npz")
            np.savez_compressed(partial, duration=duration, **label_frames(xyz, emb, classes, duration))
            partial.replace(path)
            print(f"{split} {number}/{len(members)} {path.stem} {duration:.1f} s", flush=True)


def raw(split, recording):
    with np.load(HERE / "raw" / split / f"{recording}.npz", allow_pickle=False) as archive:
        return dict(archive)


def upstream_check():
    """The upstream detector's output files for dev-test, scored with the upstream metric code."""
    listing = (UPSTREAM / "data_dcase2023_task3/list_dataset/dcase2023t3_foa_devtest.txt").read_text().split()
    work = HERE / "upstream-check"
    pred, ref = work / "pred", work / "metadata_dev"
    pred.mkdir(parents=True, exist_ok=True)
    if not ref.exists():
        with ZipFile(WORKSPACE / "data/archives/STARSS23/metadata_dev.zip") as z:
            for member in z.namelist():
                if member.endswith(".csv"):
                    target = work / member
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(member))
    for item in listing:
        data = raw("dev", Path(item).stem)
        rows = []
        for f in range(data["activity"].shape[1]):
            for track in range(3):
                similarity = data["similarity"][track, :, f]
                best = int(np.argmax(similarity))
                if data["activity"][track, f] > ACTIVITY_THRESHOLD and best < SILENT and similarity[best] > 0.0:
                    rows.append((f, best, math.degrees(data["azimuth"][track, f]), math.degrees(data["elevation"][track, f])))
        pd.DataFrame(rows).to_csv(pred / (Path(item).stem + ".csv"), index=False, header=False)
    import types
    # The upstream metric files import IPython's debugging helper without using it.
    sys.modules.setdefault("IPython", types.SimpleNamespace(embed=None, get_ipython=lambda: None))
    if not hasattr(np, "NaN"):
        np.NaN = np.nan                              # alias removed in NumPy 2; the upstream metric code still uses it
    from seld_eval_dcase2024 import all_seld_eval
    er, f, le, lr, seld, _ = all_seld_eval(ref_files_folder=str(ref), pred_output_format_files=str(pred),
                                           test_dataset="STARSS23", result_path=str(work / "result.txt"))
    published = dict(ER=0.725, F=0.212, LE=23.40, LR=0.332, SELD=0.578)
    ours = dict(ER=float(er), F=float(f), LE=float(le), LR=float(lr), SELD=float(seld))
    v3.write_json(work / "comparison.json", dict(recordings=len(listing), reproduced=ours, published_readme=published,
        difference={k: ours[k] - published[k] for k in published}))
    print(json.dumps(dict(reproduced=ours, published=published), indent=2))


def readout(data, frame, rule):
    """Azimuth of one network track at every requested label frame; NaN past the network output.

    speech_active      most active track whose nearest class text is a speech class; without one, the most active track
    max_activity       most active track whatever its class
    speech_similarity  track with the largest activity x cosine similarity to the closer speech class
    The direction is that of the mean Cartesian vector over the label frame.
    """
    activity, similarity, vector = data["activity"], data["similarity"], data["vector"]
    speech = np.isin(np.nan_to_num(similarity, nan=-np.inf).argmax(axis=1), SPEECH)
    if rule == "speech_active":
        score = np.where(speech.any(axis=0, keepdims=True), np.where(speech, activity, -np.inf), activity)
    elif rule == "max_activity":
        score = activity
    elif rule == "speech_similarity":
        score = activity * np.nan_to_num(similarity[:, SPEECH, :].max(axis=1), nan=-1.0)
    else:
        raise ValueError(rule)
    best = score.argmax(axis=0)
    column = np.arange(activity.shape[1])
    azimuth = np.arctan2(vector[best, 1, column], vector[best, 0, column])
    out = np.full(len(frame), np.nan)
    inside = frame < len(azimuth)
    out[inside] = azimuth[frame[inside]]
    return out


def select():
    if (HERE / "freeze.json").exists():
        raise RuntimeError("Selection is closed after freezing")
    rows = []
    for rec, row in frozen.recordings("dev").items():
        targets, _ = frozen.labels("dev", row)
        frame = frozen.cached("dev", rec, ("clean",))["clean"]["frame"]
        target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
        data = raw("dev", rec)
        for rule in READOUTS:
            az = readout(data, frame, rule)
            valid = np.isfinite(target) & np.isfinite(az)
            rows.append(dict(recording=rec, room=row["room"], readout=rule, n=int(valid.sum()),
                             output_pct=100 * valid.sum() / np.isfinite(target).sum(),
                             mae_deg=float(np.rad2deg(abs(difference(az[valid], target[valid]))).mean())))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "selection-recordings.csv", index=False)
    objective = table.groupby(["readout", "room"]).mae_deg.mean().groupby("readout").mean()
    chosen = min(READOUTS, key=lambda rule: (objective[rule], READOUTS.index(rule)))
    v3.write_json(HERE / "selection.json", dict(readout=chosen, candidates=list(READOUTS),
        objective="clean recordings of rooms 2, 8, 15; equal recordings within room, equal rooms; network output alone",
        objective_mae_deg={rule: float(objective[rule]) for rule in READOUTS},
        by_room={rule: {room: float(v) for room, v in table[table.readout == rule].groupby("room").mae_deg.mean().items()}
                 for rule in READOUTS}))
    print(json.dumps(json.loads((HERE / "selection.json").read_text()), indent=2))


def raw_manifest(split):
    return {path.name: frozen.sha256(path) for path in sorted((HERE / "raw" / split).glob("*.npz"))}


def freeze():
    if (HERE / "freeze.json").exists():
        raise FileExistsError("The strong-model supplement is already frozen")
    if any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5):
        raise RuntimeError("Evaluation labels already exist; cannot claim a pre-label freeze")
    outputs = {split: raw_manifest(split) for split in ("dev", "eval")}
    if len(outputs["dev"]) != 168 or len(outputs["eval"]) != 79:
        raise ValueError("Network outputs are incomplete")
    v3.write_json(HERE / "raw-manifest.json", outputs)
    v3.write_json(HERE / "freeze.json", dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        registration="local hash record; supplementary experiment, not part of the confirmatory sequence",
        evaluation_labels_present=False, v3_freeze_sha256=frozen.sha256(V3 / "freeze.json"),
        upstream_tarball_sha256=UPSTREAM_TARBALL_SHA256, published_md5=PUBLISHED_MD5,
        files={name: frozen.sha256(HERE / name) for name in
               ("strong.py", "test_strong.py", "selection.json", "selection-recordings.csv", "raw-manifest.json",
                "upstream-check/comparison.json")}))
    verify()
    print("Strong-model supplement frozen and verified")


def verify():
    v3.verify()
    spec = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    if spec["v3_freeze_sha256"] != frozen.sha256(V3 / "freeze.json"):
        raise ValueError("Frozen against another version-3 record")
    for name, digest in spec["files"].items():
        if frozen.sha256(HERE / name) != digest:
            raise ValueError(f"Changed after the strong-model freeze: {name}")
    return spec


def trajectories(stage):
    verify()
    if any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5):
        raise RuntimeError("Label-free generation must precede evaluation metadata download")
    rule = json.loads((HERE / "selection.json").read_text())["readout"]
    temperature = json.loads((V3 / "dev/selection.json").read_text())["temperature"]
    manifest = json.loads((HERE / "raw-manifest.json").read_text())["eval" if stage == "eval" else "dev"]
    out = HERE / stage
    out.mkdir(exist_ok=True)
    if (out / "tracks.json").exists():
        raise FileExistsError("Tracks already sealed")
    entries = {}
    names = frozen.recordings(stage)
    for number, rec in enumerate(names, 1):
        source = HERE / "raw" / ("eval" if stage == "eval" else "dev") / f"{rec}.npz"
        if frozen.sha256(source) != manifest[source.name]:
            raise ValueError(f"Network output changed: {source.name}")
        path = out / f"{rec}.npz"
        if path.exists():
            raise FileExistsError(f"Partial output exists: {path}; retain it and record recovery")
        data, arrays = raw("eval" if stage == "eval" else "dev", rec), {}
        for condition, cache in frozen.cached(stage, rec, CONDITIONS).items():
            frame, cand = cache["frame"], cache["cand_geom"]
            az = readout(data, frame, rule)
            vision = v3.soft_visual(cand, cache["cand_association"], temperature)
            point, _ = v3.posterior_filter(frame, az, methods.acoustic(az) * vision)
            prefix = f"{condition}/{TAG}/"
            arrays.update({condition + "/frame": frame, prefix + "baseline": az, prefix + "weighted": point,
                           **{prefix + name: value for name, value in methods.stacked(frame, az, cand).items()}})
        np.savez_compressed(path, **arrays)
        entries[path.name] = frozen.sha256(path)
        print(f"{stage} strong-model tracks {number}/{len(names)}", flush=True)
    v3.write_json(out / "tracks.json", dict(stage=stage, readout=rule, temperature=temperature, files=entries,
        freeze_sha256=frozen.sha256(HERE / "freeze.json"), labels_used=False,
        sealed_at_utc=datetime.now(timezone.utc).isoformat()))
    if stage == "eval":
        status = V3 / "eval/strong-model-status.json"
        if status.exists():
            raise FileExistsError("Strong-model status already recorded")
        evidence = ["../20261127-strong/eval/tracks.json", "../20261127-strong/freeze.json",
                    "../20261127-strong/upstream-check/comparison.json"]
        v3.write_json(status, dict(status="sealed", recorded_at_utc=datetime.now(timezone.utc).isoformat(),
            reason="Open-Vocabulary SELD (published weights, FOA) inferred on all 79 evaluation recordings; "
                   "clean and occlusion trajectories sealed before any evaluation label was obtained.",
            evidence=[dict(file=name, sha256=frozen.sha256(V3 / name)) for name in evidence]))


COMPARISONS = [(f"{TAG}/weighted", f"{TAG}/baseline"), (f"{TAG}/weighted", f"{TAG}/stack_multi"),
               (f"{TAG}/stack_multi", f"{TAG}/baseline"), (f"{TAG}/stack_audio", f"{TAG}/baseline"),
               ("weighted", f"{TAG}/baseline"), (f"{TAG}/weighted", "weighted"), (f"{TAG}/baseline", "grid_audio")]


def eval_sites():
    """Evaluation recording -> 'sony' or 'tau', read from the publisher's file-name map ('unknown' if unnamed)."""
    import re
    sites = {}
    for line in frozen._published("metadata_eval_map_to_original_filenames.txt").read_text(encoding="utf-8-sig").splitlines():
        clip = re.findall(r"(?<![A-Za-z0-9_])mix_?\d+(?![A-Za-z0-9_])", line)
        if len(clip) == 1:
            found = {site for site in ("sony", "tau") if site in line.lower()}
            sites[clip[0]] = found.pop() if len(found) == 1 else "unknown"
    return sites


def score_stage(stage):
    verify()
    from score import describe
    from stats import summary
    out = HERE / stage
    manifest = json.loads((out / "tracks.json").read_text())
    if (out / "recordings.csv").exists():
        raise FileExistsError("This stage was already scored")
    if stage == "eval" and not (V3 / "eval/score-started.json").exists():
        raise RuntimeError("The confirmatory scoring of version 3 comes first")
    room_map, index = frozen.rooms(stage), frozen.index()
    sites = eval_sites() if stage == "eval" else {}
    first = json.loads((V3 / stage / "tracks.json").read_text())
    rows, contrasts = [], []
    for rec, row in frozen.recordings(stage).items():
        path = out / f"{rec}.npz"
        if frozen.sha256(path) != manifest["files"][path.name] or \
                frozen.sha256(V3 / stage / path.name) != first["files"][path.name]:
            raise ValueError("Trajectory hash mismatch")
        targets, _ = frozen.labels(stage, {**row, "room": room_map[rec]})
        site = sites[rec] if stage == "eval" else index[rec]["site"]
        with np.load(path, allow_pickle=False) as strong, np.load(V3 / stage / path.name, allow_pickle=False) as srp:
            for condition in CONDITIONS:
                prefix = condition + "/"
                frame = strong[prefix + "frame"]
                np.testing.assert_array_equal(frame, srp[prefix + "frame"])
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                z = {name[len(prefix):]: strong[name] for name in strong.files if name.startswith(prefix + TAG + "/")}
                z.update({name: srp[prefix + name] for name in ("weighted", "grid_multi", "grid_top1", "grid_audio")})
                head = dict(recording=rec, room=room_map[rec], site=site, condition=condition)
                for name, value in z.items():
                    found = describe(target, value)
                    if found:
                        rows.append({**head, "estimator": name, "n_target": int(np.isfinite(target).sum()), **found})
                for method, reference in COMPARISONS:
                    a, b = z[method], z[reference]
                    valid = np.isfinite(target) & np.isfinite(a) & np.isfinite(b)
                    if valid.any():
                        contrasts.append({**head, "comparison": f"{method}_minus_{reference}", "n": int(valid.sum()),
                            "delta_deg": float(np.rad2deg(abs(difference(a[valid], target[valid])) -
                                                          abs(difference(b[valid], target[valid]))).mean())})
    pd.DataFrame(rows).to_csv(out / "recordings.csv", index=False)
    paired = pd.DataFrame(contrasts)
    paired.to_csv(out / "contrasts-recordings.csv", index=False)
    status = "supplementary" if stage == "eval" else "exploratory_previously_inspected_rooms"
    effects = []
    for scope, part in [("all", paired), *paired.groupby("site")]:
        for (condition, name), group in part.groupby(["condition", "comparison"]):
            effects.append(dict(scope=scope, condition=condition, comparison=name, status=status,
                                **summary(group.to_dict("records"), "delta_deg")))
    pd.DataFrame(effects).to_csv(out / "effects.csv", index=False)
    levels = pd.DataFrame(rows).groupby(["condition", "estimator"])[["mae_deg", "hit15_pct", "gross30_pct"]].mean()
    levels.to_csv(out / "levels.csv")
    print(levels.to_string())
    print(pd.DataFrame(effects)[["scope", "condition", "comparison", "rooms", "recordings", "point", "low", "high",
                                 "p", "rooms_negative"]].to_string(index=False))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("infer", "upstream-check", "select", "freeze", "verify", "tracks", "score"))
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    parser.add_argument("--stage", choices=("formal", "eval"), default="formal")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "infer": infer(args.split, args.batch, args.limit)
    elif args.command == "upstream-check": upstream_check()
    elif args.command == "select": select()
    elif args.command == "freeze": freeze()
    elif args.command == "verify": verify(); print("verified")
    elif args.command == "tracks": trajectories(args.stage)
    else: score_stage(args.stage)
