"""Probe AVQ S2 video scenes, camera angle convention, and audio-visual calibration."""
import io
import zipfile
from pathlib import Path
import cv2
import numpy as np
from scipy.io import loadmat

ZPATH = Path("data/archives/AVQ-flight/avq.zip")
OUT = Path("outputs/experiments/20261127-local/research/avq-frames")
OUT.mkdir(parents=True, exist_ok=True)

FX, CX = 872.5889, 924.2466

with zipfile.ZipFile(ZPATH) as z:
    for seq, vname in [("S2/seq3", "S2/seq3/video.mp4"), ("S2/seq5", "S2/seq5/video.mp4")]:
        mat = loadmat(io.BytesIO(z.read(f"{seq}/angle_vad.mat")))["angles"]
        tmp = OUT / (seq.replace("/", "_") + ".mp4")
        tmp.write_bytes(z.read(vname))
        cap = cv2.VideoCapture(str(tmp))
        fps = cap.get(cv2.CAP_PROP_FPS)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"{seq}: {w}x{h} @ {fps:.3f} fps, {nfr} frames, mat_rows={len(mat)}", flush=True)
        vad_idx = np.where(mat[:, 2] > 0)[0]
        for frac, tag in [(0.25, "a"), (0.65, "b")]:
            row = mat[vad_idx[int(len(vad_idx) * frac)]]
            pick, ang = int(row[0]), float(row[1])
            # MATLAB 1-based frame index -> try pick - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, pick - 1))
            ok, frame = cap.read()
            if ok:
                u_plus = int(round(CX + FX * np.tan(np.deg2rad(ang))))
                u_minus = int(round(CX - FX * np.tan(np.deg2rad(ang))))
                cv2.line(frame, (u_plus, 0), (u_plus, h), (0, 255, 0), 3)
                cv2.line(frame, (u_minus, 0), (u_minus, h), (0, 0, 255), 3)
                cv2.putText(
                    frame,
                    f"{seq} fr={pick} ang={ang:.2f} green=+ red=-",
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (255, 255, 0),
                    3,
                )
                imgp = OUT / f"{seq.replace('/', '_')}_{tag}_fr{pick}.jpg"
                cv2.imwrite(str(imgp), frame)
                print(f"  saved {imgp.name}: ang={ang:.2f}, u+={u_plus}, u-={u_minus}", flush=True)
        cap.release()
        tmp.unlink()
