"""Verify AVQ S2 coordinate convention (720p scaled camera intrinsics, 8-mic SRP-PHAT, and Faster R-CNN)."""
import io
import zipfile
from pathlib import Path
import cv2
import numpy as np
import soundfile as sf
from scipy.io import loadmat

ZPATH = Path("data/archives/AVQ-flight/avq.zip")
OUT = Path("outputs/experiments/20261127-local/research/avq-frames")
OUT.mkdir(parents=True, exist_ok=True)

# S2 cameraParams.mat (for 1920x1080), scaled by 1280/1920 = 2/3 for 1280x720 videos
SCALE = 1280.0 / 1920.0
FX_720 = 872.5889 * SCALE
CX_720 = 924.2466 * SCALE


def srp_phat_8mic(audio, sr, mic_pos, angles_deg, fmin=300.0, fmax=3500.0):
    """Wideband SRP-PHAT azimuth scan on 8-mic horizontal array (mic_pos: 3x8)."""
    # audio: (N, 8)
    n_fft = 1024
    win = np.hanning(len(audio))[:, None]
    spec = np.fft.rfft(audio * win, n=n_fft, axis=0)  # (F, 8)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = (freqs >= fmin) & (freqs <= fmax)
    X = spec[band]  # (Fb, 8)
    fb = freqs[band]
    # GCC-PHAT cross-spectra for all 28 pairs
    n_mics = mic_pos.shape[1]
    pairs = [(i, j) for i in range(n_mics) for j in range(i + 1, n_mics)]
    # Steering vectors for unit horizontal directions u(theta) = [cos(theta), sin(theta), 0]
    rad = np.deg2rad(angles_deg)
    u = np.stack([np.cos(rad), np.sin(rad), np.zeros_like(rad)], axis=0)  # (3, A)
    # TDOA for pair (i,j): tau_ij = (r_i - r_j)^T u / c (with sign test)
    c = 343.0
    score = np.zeros(len(angles_deg), dtype=np.float64)
    for i, j in pairs:
        G = X[:, i] * np.conj(X[:, j])
        G /= np.maximum(np.abs(G), 1e-12)
        dr = mic_pos[:, i] - mic_pos[:, j]  # (3,)
        tau = (dr @ u) / c  # (A,)
        # phase factor: exp(-j 2 pi f tau) or +j depending on convention
        phase = np.exp(-2j * np.pi * fb[:, None] * tau[None, :])
        score += np.real(G @ phase)
    return score


with zipfile.ZipFile(ZPATH) as z:
    mic_pos = loadmat(io.BytesIO(z.read("S2/misc/mic_pos.mat")))["mic_pos"]  # (3, 8)
    # Test S2/seq3 (clean speech, muted drone) and S2/seq5 (100% constant drone noise)
    for seq in ("S2/seq3", "S2/seq5"):
        mat = loadmat(io.BytesIO(z.read(f"{seq}/angle_vad.mat")))["angles"]
        # Read all 8 mono WAVs
        wavs = []
        sr = None
        for ch in range(8):
            w, sr = sf.read(io.BytesIO(z.read(f"{seq}/MONO-00{ch}.WAV")), dtype="float32")
            wavs.append(w)
        min_len = min(len(w) for w in wavs)
        audio = np.stack([w[:min_len] for w in wavs], axis=1)  # (N, 8)

        # Evaluate 50 evenly spaced VAD=1 frames across sequence
        vad_rows = mat[mat[:, 2] > 0]
        picks = vad_rows[np.linspace(0, len(vad_rows) - 1, 50, dtype=int)]
        angles_grid = np.linspace(-180.0, 179.0, 360)
        est_a, gt_v, gt_a_cal = [], [], []
        for fr, ang_v, _ in picks:
            t_sec = (fr - 1) / 30.0
            center = int(round(t_sec * sr))
            half = int(round(0.1 * sr))
            if center - half < 0 or center + half > len(audio):
                continue
            seg = audio[center - half : center + half]
            sc = srp_phat_8mic(seg, sr, mic_pos, angles_grid)
            best_deg = float(angles_grid[int(np.argmax(sc))])
            est_a.append(best_deg)
            gt_v.append(float(ang_v))
            gt_a_cal.append(-1.1820 * float(ang_v) - 29.08)
        est_a = np.array(est_a)
        gt_v = np.array(gt_v)
        gt_a_cal = np.array(gt_a_cal)

        def cdiff(a, b):
            return (a - b + 180.0) % 360.0 - 180.0

        # Check both +tau (est_a) and -tau (est_a + 180) and sign flip (-est_a)
        print(f"=== {seq} (50 active frames, sr={sr}, dur={min_len/sr:.1f}s) ===", flush=True)
        for label, pred in [
            ("+est vs cal_a", cdiff(est_a, gt_a_cal)),
            ("est+180 vs cal_a", cdiff(est_a + 180, gt_a_cal)),
            ("-est vs cal_a", cdiff(-est_a, gt_a_cal)),
            ("-est+180 vs cal_a", cdiff(-est_a + 180, gt_a_cal)),
            ("+est vs ang_v", cdiff(est_a, gt_v)),
        ]:
            print(f"  {label:18s}: MAE={np.mean(np.abs(pred)):6.2f} deg, med_signed={np.median(pred):+7.2f} deg, hit15={100*np.mean(np.abs(pred)<=15):5.1f}%", flush=True)

        # Save one 720p-scaled overlay frame to visually verify pixel alignment
        tmp = OUT / (seq.replace("/", "_") + "_tmp.mp4")
        tmp.write_bytes(z.read(f"{seq}/video.mp4"))
        cap = cv2.VideoCapture(str(tmp))
        row = picks[len(picks) // 3]
        pick, ang_v = int(row[0]), float(row[1])
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, pick - 1))
        ok, frame = cap.read()
        if ok:
            h = frame.shape[0]
            u_plus = int(round(CX_720 + FX_720 * np.tan(np.deg2rad(ang_v))))
            u_minus = int(round(CX_720 - FX_720 * np.tan(np.deg2rad(ang_v))))
            cv2.line(frame, (u_plus, 0), (u_plus, h), (0, 255, 0), 3)
            cv2.line(frame, (u_minus, 0), (u_minus, h), (0, 0, 255), 3)
            cv2.putText(frame, f"{seq} 720p-scaled fr={pick} ang_v={ang_v:.2f} green=+ red=-", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            cv2.imwrite(str(OUT / f"{seq.replace('/', '_')}_720scaled_fr{pick}.jpg"), frame)
        cap.release()
        tmp.unlink()
