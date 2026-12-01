"""Supplementary: the published strong network under the protocol's added rotor noise, rendered in FOA.

The strong-model supplement (../20261127-strong) has only the conditions with unmodified audio, because the
rotor-noise condition existed for the microphone array alone. Here the same four rotor sources (the recording's
noise clip, offset, yaw and elevation of features._interference) are rendered as ideal first-order Ambisonics
plane waves in the channel order of the STARSS23 FOA files (W, Y, Z, X) and mixed at the same nominal
scene/added-noise power ratio, taken over the four channels as the microphone rendering does. The two formats
therefore share sources, directions and nominal ratio; they are not the same physical sound field sample for sample.
Nothing frozen is edited: readout rule, temperature, filter and statistics are imported, and the frozen scoring
code of strong.py is run on this layer by pointing it here.

    python strong_noise.py check                      conventions, and the frozen clean outputs reproduced
    python strong_noise.py infer --split dev|eval     network outputs at the protocol ratio (no labels read)
    python strong_noise.py sweep                      development rooms 2, 8, 15 at ten power ratios
    python strong_noise.py freeze | verify            pin this file and the network outputs before any evaluation label
    python strong_noise.py tracks --stage formal|eval label-free trajectories with a hash manifest
    python strong_noise.py score --stage formal|eval  formal rooms are exploratory; eval comes after version 3
    python strong_noise.py curve                      noise curve of the development rooms (diagnostic, nothing selected)
"""
import argparse
import io
import json
import math
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
OUT = HERE / "strong-noise"
STRONG = HERE.parent / "20261127-strong"
sys.path.insert(0, str(STRONG))
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

import strong
from strong import difference, frozen, methods, v3

features = frozen.features
ARCHIVES = strong.WORKSPACE / "data/archives"
CONDITIONS = ("noise", "both")                       # both = the same audio with the occluded video's candidates
LEVELS = (-20, -15, -10, -5, 0, 5, 10, 15, 20, 30)   # scene/added-noise power ratios of the earlier baseline curve


@lru_cache(maxsize=None)
def rotor_clip(noise_id):
    path = ARCHIVES / "AVQ/all_drone_noises.zip"
    with ZipFile(path) as z:
        member, = [m for m in z.namelist() if Path(m).name == noise_id + ".wav"]
    noise, rate = features._read_audio(path, member)
    divisor = math.gcd(rate, strong.FS)
    return resample_poly(noise[:, 0], strong.FS // divisor, rate // divisor)


def encode(sources, azimuth, elevation):
    """Far-field sources (sources x samples) as FOA (samples x W, Y, Z, X), the STARSS23 README's responses."""
    gains = np.stack([np.ones(len(azimuth)), np.sin(azimuth) * np.cos(elevation),
                      np.full(len(azimuth), np.sin(elevation)), np.cos(azimuth) * np.cos(elevation)])
    return (gains @ sources).T.astype(np.float32)


def rotor_field(recording, length, opt):
    """The four rotor sources of features._interference, same random draws in the same order."""
    if opt["noise_layout"] != "rotors":
        raise ValueError("Only the rotor layout has a direction to encode")
    noise = rotor_clip(opt["noise_id"])
    rng = features._rng(recording, "noise", opt["noise_seed"])
    offset = int(rng.integers(len(noise)))
    yaw = float(rng.uniform(0, 360))
    sources = np.stack([np.resize(np.roll(noise, -(offset + rotor * len(noise) // 4)), length) for rotor in range(4)])
    field = encode(sources, np.deg2rad(yaw + 45 + 90 * np.arange(4)), np.deg2rad(opt["rotor_elevation_deg"]))
    return field, offset, yaw


def mixed(audio, field, db):
    """Scene plus field at `db` dB scene/added-noise power, both powers averaged over samples and channels."""
    noise_power = np.einsum("ij,ij->", field, field, dtype=np.float64) / field.size
    scene_power = np.einsum("ij,ij->", audio, audio, dtype=np.float64) / audio.size
    if noise_power <= 0 or scene_power <= 0:
        raise ValueError("Silent scene or noise")
    gain = math.sqrt(scene_power / noise_power) * 10 ** (-db / 20)
    return audio + field * np.float32(gain), gain


def foa(split, recording):
    with ZipFile(ARCHIVES / f"STARSS23/foa_{split}.zip") as z:
        member, = [m for m in z.namelist() if m.endswith("/" + recording + ".wav")]
        import soundfile as sf
        wav, rate = sf.read(io.BytesIO(z.read(member)), dtype="float32", always_2d=True)
    if rate != strong.FS or wav.shape[1] != 4:
        raise ValueError(f"{recording}: expected four FOA channels at 24 kHz")
    return wav


class Network:
    """The network of strong.infer, loaded once; __call__ is its per-recording loop for an array."""

    def __init__(self, batch=16):
        import torch
        from net.net_seld import EmbedACCDOA
        from wav_convertor import WavConvertor
        tarball = strong.UPSTREAM.with_name(strong.UPSTREAM.name + ".tar.gz")
        if strong.md5(strong.WEIGHTS) != strong.PUBLISHED_MD5[strong.WEIGHTS.name] or \
                frozen.sha256(tarball) != strong.UPSTREAM_TARBALL_SHA256:
            raise ValueError("Weights or upstream code differ from the recorded release")
        self.torch, self.batch = torch, batch
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net = EmbedACCDOA(in_channels=7, target_embed_size=512, normalize="none",
                               net_config=json.loads((strong.UPSTREAM / "net/net_medium.json").read_text()))
        self.net.load_state_dict(torch.load(strong.WEIGHTS, map_location="cpu", weights_only=True)["model_state_dict"])
        self.net.to(self.device).eval()
        self.convertor = WavConvertor(SimpleNamespace(feature_config=str(strong.UPSTREAM / "feature/feature.json"),
            sampling_frequency=strong.FS, train_wav_length=strong.WINDOW_S, stft_hop_size=strong.HOP,
            test_wav_hop_length=strong.STEP_S, fft_size=strong.FFT, feature="amp_phasediff"))
        folder = strong.UPSTREAM / "class_clap_npy/630k-audioset-best/thisisasoundof"
        self.classes = np.concatenate([np.load(folder / "class_clap_text_embedding_STARSS23.npy"),
            np.load(folder / "class_clap_text_embedding_silent.npy").reshape(1, -1)]).astype(np.float64)
        if self.classes.shape != (14, 512):
            raise ValueError(f"Unexpected class embedding shape {self.classes.shape}")

    def __call__(self, wav):
        torch = self.torch
        spec, duration = strong.spectrogram(wav, self.convertor)
        times = strong.starts(duration)
        xyz = np.zeros((3, 3, len(times) * strong.STEP))
        emb = np.zeros((3, 512, len(times) * strong.STEP))
        cut = (strong.WINDOW - strong.STEP) // 2
        with torch.inference_mode():
            for first in range(0, len(times), self.batch):
                index = [int(t * strong.NET_RATE) for t in times[first:first + self.batch]]
                x = torch.from_numpy(np.stack([spec[:, :, i:i + strong.WINDOW] for i in index])).float().to(self.device)
                doa, embedding = self.net(x)
                doa = doa[..., cut:cut + strong.STEP].cpu().numpy()
                embedding = embedding[..., cut:cut + strong.STEP].cpu().numpy()
                for k in range(len(index)):
                    span = slice((first + k) * strong.STEP, (first + k + 1) * strong.STEP)
                    xyz[:, :, span], emb[:, :, span] = doa[k], embedding[k]
        return dict(duration=duration, **strong.label_frames(xyz, emb, self.classes, duration))


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp.npz")
    np.savez_compressed(partial, **arrays)
    partial.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def prepared(stage, split, recording):
    """FOA scene, its rotor field and the protocol ratio; stops unless offset and yaw are the cached rendering's."""
    opt = frozen.settings(recording, frozen.config(stage))
    wav = foa(split, recording)
    field, offset, yaw = rotor_field(recording, len(wav), opt)
    cache = frozen.cached(stage, recording, ("noise",))["noise"]
    if not np.all(cache["noise_offset_sample"] == offset) or \
            not np.allclose(cache["noise_yaw_deg"], yaw, rtol=0, atol=1e-3):
        raise ValueError(f"{recording}: rotor parameters differ from the microphone-array rendering")
    return wav, field, opt, dict(noise_offset_sample=offset, noise_yaw_deg=yaw)


def described(wav, field, gain, db, parameters):
    w = float(10 * np.log10(np.mean(np.square(wav[:, 0], dtype=np.float64)) /
                            np.mean(np.square(field[:, 0] * np.float32(gain), dtype=np.float64))))
    return dict(scene_to_added_noise_db=float(db), noise_gain=gain, omni_channel_ratio_db=w, **parameters)


def infer(split):
    net = Network()
    start, done = time.monotonic(), 0
    for stage in (("eval",) if split == "eval" else ("dev", "formal")):
        for recording in frozen.recordings(stage):
            path = OUT / "raw" / split / f"{recording}.npz"
            if path.exists():
                continue
            wav, field, opt, parameters = prepared(stage, split, recording)
            noisy, gain = mixed(wav, field, opt["mix_to_noise_db"])
            save(path, {**net(noisy), **described(wav, field, gain, opt["mix_to_noise_db"], parameters)})
            done += 1
            print(f"{split} {stage} {recording} {done} new, {time.monotonic() - start:.0f} s", flush=True)


def sweep():
    net = Network()
    start = time.monotonic()
    for number, recording in enumerate(frozen.recordings("dev"), 1):
        pending = [db for db in LEVELS if not (OUT / "raw-sweep" / f"db{db:+d}" / f"{recording}.npz").exists()]
        if not pending:
            continue
        wav, field, opt, parameters = prepared("dev", "dev", recording)
        for db in pending:
            noisy, gain = mixed(wav, field, db)
            save(OUT / "raw-sweep" / f"db{db:+d}" / f"{recording}.npz",
                 {**net(noisy), **described(wav, field, gain, db, parameters)})
        print(f"sweep {number}/20 {recording} {time.monotonic() - start:.0f} s", flush=True)


def check():
    """Channel order and azimuth sign seen by the network, and the frozen clean outputs from this loop."""
    net = Network()
    report = {"reproduction": {}, "plane_wave": {}}
    for recording in ("fold4_room2_mix001", "fold4_room8_mix001"):
        wav = foa("dev", recording)
        ours, theirs = net(wav), strong.raw("dev", recording)
        report["reproduction"][recording] = {name: float(np.nanmax(np.abs(ours[name] - theirs[name])))
                                             for name in ("activity", "vector", "similarity")}
    mono = foa("dev", "fold4_room8_mix001")[: 40 * strong.FS, 0][None]
    for degrees in (60., -120.):
        found = net(encode(mono, np.deg2rad([degrees]), 0.))
        best = found["activity"].argmax(axis=0)
        column = np.arange(found["activity"].shape[1])
        active = found["activity"][best, column] > strong.ACTIVITY_THRESHOLD
        azimuth = np.arctan2(found["vector"][best, 1, column], found["vector"][best, 0, column])[active]
        error = np.rad2deg(np.abs(difference(azimuth, np.deg2rad(degrees))))
        report["plane_wave"][str(degrees)] = dict(active_label_frames=int(active.sum()), frames=int(len(active)),
            median_error_deg=float(np.median(error)), within_15_deg_pct=float(100 * np.mean(error <= 15)))
    recording = "fold4_room2_mix001"
    wav, field, opt, _ = prepared("dev", "dev", recording)
    noisy, gain = mixed(wav, field, opt["mix_to_noise_db"])
    added = noisy - wav
    report["ratio"] = dict(recording=recording, nominal_db=opt["mix_to_noise_db"],
        realised_db=float(10 * np.log10(np.mean(np.square(wav, dtype=np.float64)) / np.mean(np.square(added, dtype=np.float64)))))
    v3.write_json(OUT / "check.json", report)
    print(json.dumps(report, indent=2))
    worst = max(max(values.values()) for values in report["reproduction"].values())
    if worst > 1e-3 or any(v["median_error_deg"] > 10 for v in report["plane_wave"].values()) or \
            abs(report["ratio"]["realised_db"] - report["ratio"]["nominal_db"]) > 0.01:
        raise SystemExit("Convention check failed")


def labels_present():
    return any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5)


def freeze():
    if (OUT / "freeze.json").exists():
        raise FileExistsError("The noise layer is already frozen")
    if labels_present():
        raise RuntimeError("Evaluation labels already exist; cannot claim a pre-label freeze")
    strong.verify()
    outputs = {split: {path.name: frozen.sha256(path) for path in sorted((OUT / "raw" / split).glob("*.npz"))}
               for split in ("dev", "eval")}
    expected = {"dev": {*frozen.recordings("dev"), *frozen.recordings("formal")}, "eval": set(frozen.recordings("eval"))}
    if any({name[:-4] for name in outputs[split]} != expected[split] for split in outputs):
        raise ValueError("Network outputs are incomplete")
    v3.write_json(OUT / "raw-manifest.json", outputs)
    v3.write_json(OUT / "freeze.json", dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        registration="local hash record; supplementary noise layer of the strong-model supplement, not confirmatory",
        evaluation_labels_present=False, v3_freeze_sha256=frozen.sha256(strong.V3 / "freeze.json"),
        strong_freeze_sha256=frozen.sha256(STRONG / "freeze.json"),
        files={name: frozen.sha256(OUT / name) for name in ("../strong_noise.py", "raw-manifest.json", "check.json")}))
    verify()
    print("Noise layer frozen and verified")


def verify():
    strong.verify()                                   # version 3 and the strong-model supplement are unchanged
    spec = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))
    if spec["v3_freeze_sha256"] != frozen.sha256(strong.V3 / "freeze.json") or \
            spec["strong_freeze_sha256"] != frozen.sha256(STRONG / "freeze.json"):
        raise ValueError("Frozen against other records")
    for name, digest in spec["files"].items():
        if frozen.sha256(OUT / name) != digest:
            raise ValueError(f"Changed after the noise-layer freeze: {name}")
    return spec


def estimators(data, frame, candidates, strength, rule, temperature):
    azimuth = strong.readout(data, frame, rule)
    vision = v3.soft_visual(candidates, strength, temperature)
    point, _ = v3.posterior_filter(frame, azimuth, methods.acoustic(azimuth) * vision)
    return {"baseline": azimuth, "weighted": point, **methods.stacked(frame, azimuth, candidates)}


def rule_and_temperature():
    return (json.loads((STRONG / "selection.json").read_text())["readout"],
            json.loads((strong.V3 / "dev/selection.json").read_text())["temperature"])


def tracks(stage):
    verify()
    if labels_present():
        raise RuntimeError("Label-free generation must precede evaluation metadata download")
    rule, temperature = rule_and_temperature()
    split = "eval" if stage == "eval" else "dev"
    manifest = json.loads((OUT / "raw-manifest.json").read_text())[split]
    out = OUT / stage
    out.mkdir(exist_ok=True)
    if (out / "tracks.json").exists():
        raise FileExistsError("Tracks already sealed")
    entries = {}
    for recording in frozen.recordings(stage):
        source = OUT / "raw" / split / f"{recording}.npz"
        if frozen.sha256(source) != manifest[source.name]:
            raise ValueError(f"Network output changed: {source.name}")
        path = out / f"{recording}.npz"
        if path.exists():
            raise FileExistsError(f"Partial output exists: {path}; retain it and record recovery")
        data, arrays = load(source), {}
        for condition, cache in frozen.cached(stage, recording, CONDITIONS).items():
            arrays[condition + "/frame"] = cache["frame"]
            for name, value in estimators(data, cache["frame"], cache["cand_geom"], cache["cand_association"],
                                          rule, temperature).items():
                arrays[f"{condition}/{strong.TAG}/{name}"] = value
        np.savez_compressed(path, **arrays)
        entries[path.name] = frozen.sha256(path)
    v3.write_json(out / "tracks.json", dict(stage=stage, readout=rule, temperature=temperature, files=entries,
        freeze_sha256=frozen.sha256(OUT / "freeze.json"), labels_used=False,
        sealed_at_utc=datetime.now(timezone.utc).isoformat()))
    print(f"{stage}: {len(entries)} recordings sealed")


def score(stage):
    """The frozen scoring of strong.py (comparisons, room statistics, site split) on the two noise conditions."""
    verify()
    strong.HERE, strong.CONDITIONS = OUT, CONDITIONS
    strong.score_stage(stage)


def curve():
    from score import describe
    rule, temperature = rule_and_temperature()
    rows = []
    for recording, row in frozen.recordings("dev").items():
        cache = frozen.cached("dev", recording, ("clean",))["clean"]
        targets, _ = frozen.labels("dev", row)
        frame = cache["frame"]
        target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
        for db in LEVELS:
            data = load(OUT / "raw-sweep" / f"db{db:+d}" / f"{recording}.npz")
            if db == frozen.config("dev")["features"]["mix_to_noise_db"]:
                same = load(OUT / "raw" / "dev" / f"{recording}.npz")
                np.testing.assert_allclose(data["vector"], same["vector"], rtol=0, atol=1e-3)
            found = estimators(data, frame, cache["cand_geom"], cache["cand_association"], rule, temperature)
            base = found["baseline"]
            for name, value in found.items():
                values = describe(target, value)
                valid = np.isfinite(target) & np.isfinite(value) & np.isfinite(base)
                delta = np.rad2deg(np.abs(difference(value[valid], target[valid])) -
                                   np.abs(difference(base[valid], target[valid]))).mean()
                rows.append(dict(recording=recording, room=row["room"], scene_to_added_noise_db=db,
                                 estimator=f"{strong.TAG}/{name}", delta_vs_network_deg=float(delta), **values))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "curve-recordings.csv", index=False)
    summary = table.groupby(["scene_to_added_noise_db", "estimator"])[
        ["mae_deg", "hit15_pct", "gross30_pct", "delta_vs_network_deg"]].mean().reset_index()
    rooms = table.groupby(["scene_to_added_noise_db", "estimator", "room"]).delta_vs_network_deg.mean()
    summary["rooms_improved"] = (rooms < 0).groupby(["scene_to_added_noise_db", "estimator"]).sum().to_numpy()
    summary.to_csv(OUT / "curve.csv", index=False)
    print(summary.pivot(index="scene_to_added_noise_db", columns="estimator", values="mae_deg").round(2).to_string())
    print(summary.pivot(index="scene_to_added_noise_db", columns="estimator", values="delta_vs_network_deg").round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "infer", "sweep", "freeze", "verify", "tracks", "score", "curve"))
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    parser.add_argument("--stage", choices=("formal", "eval"), default="formal")
    args = parser.parse_args()
    if args.command == "check": check()
    elif args.command == "infer": infer(args.split)
    elif args.command == "sweep": sweep()
    elif args.command == "freeze": freeze()
    elif args.command == "verify": verify(); print("verified")
    elif args.command == "tracks": tracks(args.stage)
    elif args.command == "score": score(args.stage)
    else: curve()
