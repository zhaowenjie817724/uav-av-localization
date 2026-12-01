"""AVQ real-flight feasibility & baseline prototype on S2/seq3..seq8 (720p video + 8-mic array + Faster R-CNN).

Checks:
1. Frozen Faster R-CNN (COCO_V1) person detection recall and visual bearing accuracy on S2/seq3..seq8.
2. Wideband 8-mic SRP-PHAT audio bearing accuracy on muted (seq3-4) vs real-drone flight noise (seq5-8).
3. Frozen circular-grid filter (equal-weight multi-candidate vs audio-only) using exact STARSS23 v2/v3 parameters.
No STARSS23 evaluation data is touched.
"""
import io
import json
import sys
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.io import loadmat

LOCAL = Path(__file__).resolve().parent
WORKSPACE = LOCAL.parents[2]
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(LOCAL.parent / "20261125-4090"))
from scripts import detector as det_mod
import grid as grid_mod

ZPATH = WORKSPACE / "data/archives/AVQ-flight/avq.zip"
WEIGHTS = WORKSPACE / "data/weights" / det_mod.WEIGHT_NAME
OUT = LOCAL / "avq-external"
OUT.mkdir(parents=True, exist_ok=True)

# S2 cameraParams.mat (1920x1080) scaled by 2/3 for 1280x720 videos
SCALE = 1280.0 / 1920.0
FX_720 = 872.5889 * SCALE
CX_720 = 924.2466 * SCALE
# S2 AV calibration from S2/misc/readme.txt & av_calibration.mat:
# angle_a = -1.1820 * angle_v - 29.08  [deg]
# => angle_v_from_a = -(angle_a + 29.08) / 1.1820
CAL_SLOPE = -1.1820
CAL_INTERCEPT = -29.08


def cdiff_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def srp_phat_8mic_batch(audio, sr, mic_pos, centers, win_sec=0.20, fmin=300.0, fmax=3500.0):
    """Wideband SRP-PHAT over 360-deg grid, returning (best_angle_a_deg, peak_margin)."""
    angles_deg = np.linspace(-180.0, 179.0, 360)
    rad = np.deg2rad(angles_deg)
    u = np.stack([np.cos(rad), np.sin(rad), np.zeros_like(rad)], axis=0)  # (3, 360)
    n_fft = 2048
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = (freqs >= fmin) & (freqs <= fmax)
    fb = freqs[band]
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    # Precompute phase table (28, Fb, 360) is too large; compute per pair (Fb, 360)
    c = 343.0
    phase_pairs = []
    for i, j in pairs:
        tau = ((mic_pos[:, i] - mic_pos[:, j]) @ u) / c  # (360,)
        phase_pairs.append(np.exp(-2j * np.pi * fb[:, None] * tau[None, :]).astype(np.complex64))

    half = int(round(0.5 * win_sec * sr))
    win = np.hanning(2 * half).astype(np.float32)[:, None]
    out_ang = np.full(len(centers), np.nan, dtype=np.float64)
    out_margin = np.full(len(centers), np.nan, dtype=np.float64)
    for k, ctr in enumerate(centers):
        if ctr - half < 0 or ctr + half > len(audio):
            continue
        seg = audio[ctr - half : ctr + half] * win
        X = np.fft.rfft(seg, n=n_fft, axis=0)[band].astype(np.complex64)  # (Fb, 8)
        score = np.zeros(360, dtype=np.float64)
        for p_idx, (i, j) in enumerate(pairs):
            G = X[:, i] * np.conj(X[:, j])
            G /= np.maximum(np.abs(G), 1e-12)
            score += np.real(G @ phase_pairs[p_idx])
        best = int(np.argmax(score))
        # margin = (max - median) / (max - min + 1e-9)
        s_min, s_med, s_max = float(score.min()), float(np.median(score)), float(score[best])
        out_ang[k] = float(angles_deg[best])
        out_margin[k] = (s_max - s_med) / max(s_max - s_min, 1e-9)
    return out_ang, out_margin


def detect_persons_pinhole(model, frame_bgr, device, threshold=0.35):
    """Run frozen COCO Faster R-CNN on pinhole 1280x720 frame (no wrap padding)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        x = torch.from_numpy(rgb).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255.0
        res = model([x])[0]
        keep = (res["labels"] == 1) & (res["scores"] >= threshold)
        boxes = res["boxes"][keep].cpu().numpy()
        scores = res["scores"][keep].cpu().numpy()
    cands = []
    for (x0, y0, x1, y1), sc in zip(boxes, scores):
        u_mid = 0.5 * (x0 + x1)
        # Confirmed visually: angle_v = +atan((u - cx) / fx)
        ang_v_deg = float(np.rad2deg(np.arctan2(u_mid - CX_720, FX_720)))
        cands.append((float(sc), ang_v_deg))
    cands.sort(reverse=True)
    return cands


def run():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen Faster R-CNN on {device}...", flush=True)
    model = det_mod.frozen_person_model(WEIGHTS, device, min_size=720, max_size=1280)

    seqs = [
        ("S2/seq3", "muted_1"),
        ("S2/seq4", "muted_2"),
        ("S2/seq5", "drone_const_100_1"),
        ("S2/seq6", "drone_const_100_2"),
        ("S2/seq7", "drone_dynamic_1"),
        ("S2/seq8", "drone_dynamic_2"),
    ]
    rows = []
    with zipfile.ZipFile(ZPATH) as z:
        mic_pos = loadmat(io.BytesIO(z.read("S2/misc/mic_pos.mat")))["mic_pos"]
        for seq, desc in seqs:
            mat = loadmat(io.BytesIO(z.read(f"{seq}/angle_vad.mat")))["angles"]
            # Sample on 0.1 s grid (every 3 video frames at 30 fps) to match STARSS23 10 Hz rate!
            # Keep rows where frame_idx % 3 == 0 (or stride 3 through mat)
            sub = mat[::3]
            frames_1based = sub[:, 0].astype(int)
            gt_v = sub[:, 1].astype(float)
            vad = (sub[:, 2] > 0) & np.isfinite(gt_v)

            # Audio 8-ch
            wavs = []
            sr = None
            for ch in range(8):
                w, sr = sf.read(io.BytesIO(z.read(f"{seq}/MONO-00{ch}.WAV")), dtype="float32")
                wavs.append(w)
            min_len = min(len(w) for w in wavs)
            audio = np.stack([w[:min_len] for w in wavs], axis=1)
            centers = np.round((frames_1based - 1) / 30.0 * sr).astype(int)
            srp_a_deg, srp_margin = srp_phat_8mic_batch(audio, sr, mic_pos, centers)
            # Map audio angle_a into video angle_v frame using S2 calibration:
            # angle_a = -1.1820 * angle_v - 29.08 => angle_v = -(angle_a + 29.08)/1.1820
            srp_v_deg = (cdiff_deg(srp_a_deg, CAL_INTERCEPT)) / CAL_SLOPE
            # Wrap to [-180, 180)
            srp_v_deg = (srp_v_deg + 180.0) % 360.0 - 180.0

            # Video detections at sampled frames
            tmp_vid = OUT / (seq.replace("/", "_") + ".mp4")
            tmp_vid.write_bytes(z.read(f"{seq}/video.mp4"))
            cap = cv2.VideoCapture(str(tmp_vid))
            K = 6
            cand_v_rad = np.full((len(sub), K), np.nan, dtype=np.float64)
            n_cands = np.zeros(len(sub), dtype=int)
            frame_set = {int(f - 1): idx for idx, f in enumerate(frames_1based)}
            cur = 0
            max_f = int(frames_1based.max())
            while cur <= max_f:
                ok, frame = cap.read()
                if not ok:
                    break
                if cur in frame_set:
                    idx = frame_set[cur]
                    cands = detect_persons_pinhole(model, frame, device, threshold=0.35)
                    n_cands[idx] = len(cands)
                    for j, (_, ang_v) in enumerate(cands[:K]):
                        cand_v_rad[idx, j] = np.deg2rad(ang_v)
                cur += 1
            cap.release()
            tmp_vid.unlink()

            # Run frozen circular-grid filter (exact v2/v3 parameters: audio sd=25 bg=0.2, vis sd=8 bg=0.5, reset_rate=0.2)
            audio_rad = np.deg2rad(srp_v_deg)
            frame_10hz = np.arange(len(sub), dtype=np.int32)
            a_lik = grid_mod.likelihood(audio_rad[:, None], 25.0, 0.2)
            v_multi = grid_mod.likelihood(cand_v_rad, 8.0, 0.5)
            v_top1 = grid_mod.likelihood(cand_v_rad[:, :1], 8.0, 0.5)
            est_audio = grid_mod.estimate(frame_10hz, audio_rad, a_lik, 0.2)
            est_multi = grid_mod.estimate(frame_10hz, audio_rad, a_lik * v_multi, 0.2)
            est_top1 = grid_mod.estimate(frame_10hz, audio_rad, a_lik * v_top1, 0.2)

            # Score on active VAD frames
            m = vad & np.isfinite(est_audio) & np.isfinite(est_multi)
            e_srp = np.abs(cdiff_deg(srp_v_deg[m], gt_v[m]))
            e_aud = np.abs(cdiff_deg(np.rad2deg(est_audio[m]), gt_v[m]))
            e_mul = np.abs(cdiff_deg(np.rad2deg(est_multi[m]), gt_v[m]))
            e_top = np.abs(cdiff_deg(np.rad2deg(est_top1[m]), gt_v[m]))
            # Visual-only nearest candidate error when >=1 candidate detected
            has_vis = n_cands[m] > 0
            vis_err = []
            for idx_m in np.where(m)[0]:
                valid_c = cand_v_rad[idx_m][np.isfinite(cand_v_rad[idx_m])]
                if len(valid_c) > 0:
                    vis_err.append(float(np.min(np.abs(cdiff_deg(np.rad2deg(valid_c), gt_v[idx_m])))))
            row = dict(
                seq=seq,
                condition=desc,
                n_10hz_vad=int(m.sum()),
                vis_detect_pct=round(100.0 * float(np.mean(has_vis)), 1),
                vis_mean_cands=round(float(np.mean(n_cands[m])), 2),
                vis_nearest_mae=round(float(np.mean(vis_err)), 2) if vis_err else np.nan,
                srp_raw_mae=round(float(np.mean(e_srp)), 2),
                grid_audio_mae=round(float(np.mean(e_aud)), 2),
                grid_multi_mae=round(float(np.mean(e_mul)), 2),
                grid_top1_mae=round(float(np.mean(e_top)), 2),
                delta_multi_vs_audio=round(float(np.mean(e_mul) - np.mean(e_aud)), 2),
                hit15_audio=round(100.0 * float(np.mean(e_aud <= 15)), 1),
                hit15_multi=round(100.0 * float(np.mean(e_mul <= 15)), 1),
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "avq_s2_probe.csv", index=False)
    print("\n=== AVQ S2 Summary ===", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
