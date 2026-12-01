"""Exploratory external check on the AVQ real-flight recordings (7 audio-visual sequences).

Nothing here is confirmatory and nothing is tuned on AVQ. The fusion model, its parameters and the
visual front end are the frozen STARSS23 ones (methods.frozen_filters, COCO_V1 detector, score 0.65,
head-motion ranking, 0.1 s grid, 0.2 s audio window ending at the bin end, 300-2500 Hz, 4 degree scan,
peak-margin rule 0.025). Three things had to differ because the hardware differs:
  1. Audio: 8 microphones at 44.1 kHz with the positions of misc/mic_pos.mat (STFT 1024/512), instead
     of the 4-capsule 24 kHz scan. Steering is done in the frequency domain; the sign convention is
     the same physical one as scripts/acoustics.py.
  2. Vision: a pinhole camera, so no panoramic wrap padding; bearing = atan((u - cx) / fx) with the
     intrinsics of misc/cameraParams.mat scaled from 1920 to the 1280-pixel working width.
  3. Frames: camera bearings and the annotation are mapped into the array frame with the authors'
     linear calibration (angle_a = slope * angle_v + offset). Errors are therefore array-frame degrees.
The annotation was derived from the video by the authors, so visual accuracy is not independent of it.

Usage:  python -P avq_external.py tracks [--only S2/seq3]   then   python -P avq_external.py score
"""
import argparse
import io
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import loadmat

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL.parent / "20261126-confirm"))
import frozen                      # noqa: E402  (also puts the frozen project on sys.path)
import methods                     # noqa: E402
from scripts import features       # noqa: E402

ARCHIVE = frozen.WORKSPACE / "data/archives/AVQ-flight/avq.zip"
WEIGHTS = frozen.WORKSPACE / "data/weights" / features.WEIGHT_NAME
OUT = LOCAL / "avq-external"
WIDTH = 1280
# misc/cameraParams.mat IntrinsicMatrix, calibrated at 1920x1080; misc/readme.txt calibration.
SUBSETS = {
    "S1": dict(fx=889.2300, cx=947.5715, slope=-1.14, offset=-28.23),
    "S2": dict(fx=872.5889, cx=924.2466, slope=-1.1820, offset=-29.08),
}
# Condition labels from the specification table in AVQ.docx (the table calls S1/seq4 "seq5").
SEQUENCES = {
    "S1/seq4": ("Video.mp4", "muted, 2 talkers at 9 locations"),
    "S2/seq3": ("video.mp4", "muted, constrained"),
    "S2/seq4": ("video.mp4", "muted, unconstrained"),
    "S2/seq5": ("video.mp4", "rotors constant 100%, constrained"),
    "S2/seq6": ("video.mp4", "rotors constant 100%, unconstrained"),
    "S2/seq7": ("video.mp4", "rotors dynamic, constrained"),
    "S2/seq8": ("video.mp4", "rotors dynamic, unconstrained"),
}
N_FFT, HOP = 1024, 512


def wrap(deg):
    return (np.asarray(deg, dtype=float) + 180.0) % 360.0 - 180.0


def band_stft(z, seq):
    """Band-limited STFT of the 8 channels: (frames, bins, 8) complex64, plus rate and bin frequencies."""
    out, rate, keep, freq = [], None, None, None
    names = {n.lower(): n for n in z.namelist()}
    window = np.hanning(N_FFT).astype(np.float32)
    for ch in range(8):
        x, sr = sf.read(io.BytesIO(z.read(names[f"{seq}/mono-00{ch}.wav".lower()])), dtype="float32")
        if x.ndim != 1 or (rate or sr) != sr:
            raise ValueError(f"Unexpected audio layout in {seq} channel {ch}")
        rate = sr
        if keep is None:
            hz = np.fft.rfftfreq(N_FFT, 1 / sr)
            keep = (hz >= 300) & (hz <= 2500)
            freq = hz[keep]
        frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
        spec = np.empty((len(frames), keep.sum()), np.complex64)
        for a in range(0, len(frames), 4096):
            spec[a:a + 4096] = np.fft.rfft(frames[a:a + 4096] * window, axis=-1)[:, keep]
        power = np.add.reduceat(np.square(x[:len(frames) * HOP]), np.arange(0, len(frames) * HOP, HOP)) / HOP
        out.append((spec, power))
    count = min(len(s) for s, _ in out)
    return (np.stack([s[:count] for s, _ in out], axis=-1),
            np.mean([p[:count] for _, p in out], axis=0), rate, freq)


def sound(z, subset, seq, bins):
    """Array-frame azimuth (rad) per 0.1 s bin, with the frozen window, band and peak-margin rule."""
    positions = loadmat(io.BytesIO(z.read(f"{subset}/misc/mic_pos.mat")))["mic_pos"].T      # (8, 3) metres
    spec, power, rate, freq = band_stft(z, seq)
    i, j = np.triu_indices(8, k=1)
    az = np.deg2rad(np.arange(-180, 180, 4))
    grid_az, grid_el = np.meshgrid(az, np.deg2rad([-35, 0, 35]))
    look = np.stack([np.cos(grid_el) * np.cos(grid_az), np.cos(grid_el) * np.sin(grid_az), np.sin(grid_el)], axis=-1)
    # Xi * conj(Xj) peaks at lag t_i - t_j; the microphone nearer the source is earlier.
    delay = -(positions[i] - positions[j]) @ look.reshape(-1, 3).T / 343.0                  # (pairs, directions)
    steer = np.exp(2j * np.pi * freq[:, None, None] * delay[None]).astype(np.complex64)      # (bins, pairs, directions)
    out = np.full(len(bins), np.nan)
    for n, k in enumerate(bins):
        end = int(round((k + 1) * 0.1 * rate))
        first = max(0, -(-(end - int(0.2 * rate)) // HOP))
        last = (end - N_FFT) // HOP
        if last < first or last >= len(spec) or power[first:last + 1].mean() < 1e-7:
            continue
        block = spec[first:last + 1]
        cross = block[:, :, i] * np.conj(block[:, :, j])
        cross = (cross / np.maximum(np.abs(cross), 1e-12)).mean(axis=0)
        by_az = np.einsum("fp,fpd->d", cross, steer).real.reshape(3, len(az)).max(axis=0) / (len(freq) * len(i))
        best = int(by_az.argmax())
        far = np.cos(az - az[best]) < np.cos(np.deg2rad(30))
        peak = by_az[best]
        if peak > 0 and (peak - by_az[far].max()) / max(abs(peak), 1e-12) >= features.DEFAULTS["audio_min_margin"]:
            out[n] = az[best]
    return out


def pinhole_people(model, image, threshold):
    import cv2
    import torch
    with torch.inference_mode():
        x = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        result = model([x])[0]
    keep = (result["labels"] == 1) & (result["scores"] >= threshold)
    boxes = []
    for (x0, y0, x1, y1), score in zip(result["boxes"][keep].numpy(), result["scores"][keep].numpy()):
        left, top = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        right, bottom = min(image.shape[1], int(np.ceil(x1))), min(image.shape[0], int(np.ceil(y1)))
        if right > left and bottom > top:
            boxes.append((float(score), (left, top, right - left, bottom - top)))
    return boxes


def vision(z, subset, seq, bins, scratch):
    """Ranked person bearings in the camera frame (deg), frozen ranking: head motion + 0.05 * score."""
    cam = SUBSETS[subset]
    fx, cx = cam["fx"] * WIDTH / 1920, cam["cx"] * WIDTH / 1920
    model = features.frozen_person_model(WEIGHTS, "cpu", 720, WIDTH)
    path = scratch / "video.mp4"
    with z.open(f"{seq}/{SEQUENCES[seq][0]}") as src, path.open("wb") as dest:
        shutil.copyfileobj(src, dest)
    cand = np.full((len(bins), features.MAX_CANDIDATES), np.nan)
    pts = np.full(len(bins), np.nan)
    start = time.monotonic()
    for n, t, image, previous in features.video_frames(path, bins, WIDTH, True, 1):
        ranked = sorted(((features._head_activity(image, previous, box) + 0.05 * score, box)
                         for score, box in pinhole_people(model, image, features.DEFAULTS["coco_min_score"])),
                        reverse=True)[:features.MAX_CANDIDATES]
        for k, (_, (x, y, w, h)) in enumerate(ranked):
            cand[n, k] = np.rad2deg(np.arctan2(x + w / 2 - cx, fx))
        pts[n] = t
        if n % 500 == 0:
            print(f"  {seq} vision {n}/{len(bins)} {time.monotonic() - start:.0f}s", flush=True)
    path.unlink()
    return cand, pts


def truth(z, seq, pts):
    """Annotated camera-frame bearing (deg) of the active source at each video time; NaN when silent."""
    table = loadmat(io.BytesIO(z.read(f"{seq}/angle_vad.mat")))["angles"]
    out = np.full(len(pts), np.nan)
    seen = np.isfinite(pts)
    if table.shape[1] == 5:                               # time | angle_a | angle_b | vad_a | vad_b
        row = np.clip(np.searchsorted(table[:, 0], pts[seen]), 0, len(table) - 1)
        angle = np.where(table[row, 3] > 0, table[row, 1], np.where(table[row, 4] > 0, table[row, 2], np.nan))
        ok = np.abs(table[row, 0] - pts[seen]) < 0.05
    else:                                                 # video frame (30 fps, 1-based) | angle | VAD
        number = np.rint(pts[seen] * 30).astype(int) + 1
        row = np.clip(np.searchsorted(table[:, 0], number), 0, len(table) - 1)
        angle = np.where(table[row, 2] > 0, table[row, 1], np.nan)
        ok = table[row, 0] == number
    out[seen] = np.where(ok & np.isfinite(angle), angle, np.nan)
    return out


def tracks(only):
    (OUT / "tracks").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        for seq in SEQUENCES:
            target = OUT / "tracks" / (seq.replace("/", "_") + ".npz")
            if (only and seq not in only) or target.exists():
                continue
            subset = seq.split("/")[0]
            cal = SUBSETS[subset]
            seconds = z.getinfo(next(n for n in z.namelist() if n.lower() == f"{seq}/mono-000.wav".lower())).file_size / 88200
            bins = np.arange(int(seconds * 10) - 1)
            print(f"{seq}: {len(bins)} bins", flush=True)
            audio = sound(z, subset, seq, bins)
            # A new, empty directory per sequence, away from the scripts.
            with tempfile.TemporaryDirectory(prefix="avq-video-") as tmp:
                cand_v, pts = vision(z, subset, seq, bins, Path(tmp))
            to_array = lambda v: np.deg2rad(wrap(cal["slope"] * v + cal["offset"]))
            cand = to_array(cand_v)
            estimates = methods.frozen_filters(bins, audio, cand)
            np.savez_compressed(target, frame=bins, video_pts=pts, audio=audio, cand=cand, cand_camera_deg=cand_v,
                                target=to_array(truth(z, seq, pts)), **estimates)
            print(f"{seq}: saved", flush=True)


def score():
    import pandas as pd
    rows = []
    for seq, (_, condition) in SEQUENCES.items():
        d = np.load(OUT / "tracks" / (seq.replace("/", "_") + ".npz"))
        active = np.isfinite(d["target"])
        people = np.isfinite(d["cand"]).sum(axis=1)
        nearest = np.nanmin(np.abs(wrap(np.rad2deg(d["cand"] - d["target"][:, None]))),
                            axis=1, initial=np.inf, where=np.isfinite(d["cand"]))
        base = dict(sequence=seq, condition=condition, active_bins=int(active.sum()),
                    audio_available_pct=100 * np.isfinite(d["audio"][active]).mean(),
                    person_seen_pct=100 * (people[active] > 0).mean(), mean_people=people[active].mean(),
                    multi_person_pct=100 * (people[active] > 1).mean(),
                    source_within15_of_a_person_pct=100 * (nearest[active] <= 15).mean())
        # Same bins for every estimator: active source and a filter output (identical support for the three filters).
        common = active & np.isfinite(d["grid_audio"])
        for name in ("audio", "grid_audio", "grid_top1", "grid_multi"):
            use = common & np.isfinite(d[name])
            error = np.abs(wrap(np.rad2deg(d[name][use] - d["target"][use])))
            rows.append({**base, "estimator": "srp_raw" if name == "audio" else name, "scored_bins": int(use.sum()),
                         "mae_deg": error.mean(), "median_deg": np.median(error),
                         "hit15_pct": 100 * (error <= 15).mean(), "gross30_pct": 100 * (error > 30).mean()})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "scores.csv", index=False)
    wide = table.pivot(index="sequence", columns="estimator", values="mae_deg")
    wide["multi_minus_audio"] = wide["grid_multi"] - wide["grid_audio"]
    wide["multi_minus_top1"] = wide["grid_multi"] - wide["grid_top1"]
    wide.to_csv(OUT / "mae-by-sequence.csv")
    (OUT / "summary.json").write_text(json.dumps(dict(
        status="exploratory external check; no confirmatory claim; no parameter tuned on AVQ",
        sequences=len(wide), multi_better_than_audio=int((wide["multi_minus_audio"] < 0).sum()),
        mean_multi_minus_audio_deg=float(wide["multi_minus_audio"].mean()),
        mean_multi_minus_top1_deg=float(wide["multi_minus_top1"].mean())), indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(table.drop(columns="condition").round(1).to_string(index=False))
    print(wide.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("tracks", "score"))
    parser.add_argument("--only", nargs="+", choices=tuple(SEQUENCES))
    args = parser.parse_args()
    tracks(args.only) if args.command == "tracks" else score()
