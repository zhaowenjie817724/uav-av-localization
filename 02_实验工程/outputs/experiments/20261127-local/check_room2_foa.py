"""Check FOA channel polarity / permutation / frequency-band intensity on room2 vs other dev rooms."""
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
import soundfile as sf

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL.parent / "20261127-strong"))
import strong
from strong import frozen, difference

foa_zip = frozen.WORKSPACE / "data/archives/STARSS23/foa_dev.zip"

with zipfile.ZipFile(foa_zip) as fz:
    for rec in (
        "fold4_room2_mix001",
        "fold4_room2_mix002",
        "fold4_room2_mix003",
        "fold4_room2_mix004",
        "fold4_room2_mix005",
        "fold4_room2_mix006",
        "fold4_room8_mix001",
        "fold4_room15_mix006",
    ):
        row = frozen.recordings("dev")[rec]
        targets, _ = frozen.labels("dev", row)
        cache = frozen.cached("dev", rec, ("clean",))["clean"]
        foa_member = row["audio_member"].replace("mic_dev/", "foa_dev/")
        wav, sr = sf.read(io.BytesIO(fz.read(foa_member)), dtype="float32", always_2d=True)
        hop, win = int(0.1 * sr), int(0.2 * sr)
        gt_list, wx, wy, wz = [], [], [], []
        # Also compute speech-band (300-3500 Hz) active intensity
        wx_sb, wy_sb = [], []
        for f in cache["frame"]:
            fi = int(f)
            if fi not in targets:
                continue
            end = min(len(wav), (fi + 1) * hop)
            seg = wav[max(0, end - win) : end]
            gt_list.append(targets[fi][1])
            wx.append(np.mean(seg[:, 0] * seg[:, 3]))
            wy.append(np.mean(seg[:, 0] * seg[:, 1]))
            wz.append(np.mean(seg[:, 0] * seg[:, 2]))
            spec = np.fft.rfft(seg, axis=0)
            freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
            band = (freqs >= 300) & (freqs <= 3500)
            wx_sb.append(np.mean(np.real(spec[band, 0] * np.conj(spec[band, 3]))))
            wy_sb.append(np.mean(np.real(spec[band, 0] * np.conj(spec[band, 1]))))
        gt = np.array(gt_list)
        wx, wy = np.array(wx), np.array(wy)
        wx_sb, wy_sb = np.array(wx_sb), np.array(wy_sb)
        hyps = {
            "(+Y,+X)": np.arctan2(wy, wx),
            "(-Y,+X)": np.arctan2(-wy, wx),
            "(+Y,-X)": np.arctan2(wy, -wx),
            "(-Y,-X)": np.arctan2(-wy, -wx),
            "(+X,+Y)": np.arctan2(wx, wy),
            "(-X,+Y)": np.arctan2(-wx, wy),
            "(+X,-Y)": np.arctan2(wx, -wy),
            "(-X,-Y)": np.arctan2(-wx, -wy),
        }
        maes = {k: round(float(np.mean(np.abs(np.rad2deg(difference(v, gt))))), 1) for k, v in hyps.items()}
        best_k = min(maes, key=maes.get)
        sb_mae = round(float(np.mean(np.abs(np.rad2deg(difference(np.arctan2(wy_sb, wx_sb), gt))))), 1)
        rms = [round(float(np.sqrt(np.mean(wav[:, c] ** 2))), 4) for c in range(4)]
        # Check strong model vs speech-band FOA intensity
        data = strong.raw("dev", rec)
        az_s = strong.readout(data, cache["frame"], "speech_active")
        mask = np.array([int(f) in targets for f in cache["frame"]])
        az_s_gt = az_s[mask]
        valid = np.isfinite(az_s_gt)
        s_vs_sb = round(float(np.mean(np.abs(np.rad2deg(difference(az_s_gt[valid], np.arctan2(wy_sb[valid], wx_sb[valid])))))), 1)
        s_mae = round(float(np.mean(np.abs(np.rad2deg(difference(az_s_gt[valid], gt[valid]))))), 1)
        print(
            f"{rec:20s}: strong={s_mae:5.1f} | sb_IV={sb_mae:5.1f} | strong_vs_sbIV={s_vs_sb:5.1f} | full_IV(+Y,+X)={maes['(+Y,+X)']:5.1f} best={best_k}:{maes[best_k]:5.1f} | rms={rms}",
            flush=True,
        )
