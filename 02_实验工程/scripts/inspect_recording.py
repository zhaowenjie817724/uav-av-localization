"""Make a local, human-review contact sheet for one STARSS23 recording.

The selected frames are fixed before running the detector. Labels are read only
to print the checked reference direction, never to select a detector proposal.
The generated JPEG is a local audit artifact and is not a release asset.
"""

from __future__ import annotations

import argparse
import csv
import io
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .features import DEFAULTS, _anchor, _detect, _make_detector, _new_vision, video_frames


DEFAULT_FRAMES = (162, 688, 1331)


def _member(archive: Path, recording: str, suffix: str) -> str:
    with zipfile.ZipFile(archive) as z:
        matches = [name for name in z.namelist() if name.endswith(recording + suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {recording + suffix!r}, found {len(matches)}")
    return matches[0]


def _single_speech_labels(archive: Path, member: str) -> dict[int, tuple[int, int, int]]:
    rows: dict[int, list[tuple[int, int, int]]] = {}
    with zipfile.ZipFile(archive) as z:
        for frame, cls, source, azimuth, elevation, distance in csv.reader(
                io.TextIOWrapper(z.open(member), encoding="utf-8")):
            if int(cls) not in (0, 1):
                continue
            rows.setdefault(int(frame), []).append(
                (int(azimuth), int(elevation), int(source)))
    return {frame: values[0] for frame, values in rows.items() if len(values) == 1}


def _bearing_label(angle: int) -> str:
    if angle > 45:
        return "left"
    if angle < -45:
        return "right"
    return "front"


def make_contact_sheet(archives: Path, recording: str, frames: tuple[int, ...],
                       output: Path, visual_width: int = 960, detector_name: str = "hog",
                       device: str = "cpu") -> list[dict]:
    if not frames or tuple(sorted(set(frames))) != frames:
        raise ValueError("Pass unique, increasing 100-ms frame numbers")
    starss = archives / "STARSS23"
    video_archive = starss / "video_dev.zip"
    metadata_archive = starss / "metadata_dev.zip"
    video_member = _member(video_archive, recording, ".mp4")
    labels = _single_speech_labels(metadata_archive, _member(metadata_archive, recording, ".csv"))
    missing = [frame for frame in frames if frame not in labels]
    if missing:
        raise ValueError(f"Requested frame(s) do not have a single speech label: {missing}")
    with tempfile.TemporaryDirectory(prefix="starss23-inspect-") as tmp:
        video_path = Path(tmp) / "recording.mp4"
        with zipfile.ZipFile(video_archive) as z, z.open(video_member) as src, video_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        opt = {**DEFAULTS, "detector": detector_name, "detector_device": device, "visual_width": visual_width}
        detector = _make_detector(archives, opt)
        name = "COCO" if detector_name == "torchvision" else "HOG"
        panels, evidence = [], []
        obs = _new_vision(len(frames))
        # Same observation time as the pipeline: the latest frame shown by the end of the label bin.
        for i, time, raw, previous in video_frames(video_path, frames, visual_width,
                                                   detector_name == "torchvision", _anchor(opt)):
            label_frame = frames[i]
            proposals = _detect(detector, raw, i, obs, opt, previous)
            image = raw.copy()
            accepted = bool(np.isfinite(obs["geom"][i]))
            azimuth, elevation, source = labels[label_frame]
            target_x = int(round((0.5 - azimuth / 360) * visual_width)) % visual_width
            cv2.line(image, (target_x, 0), (target_x, image.shape[0] - 1), (255, 180, 0), 2)
            for rank, (score, (x, y, w, h)) in enumerate(proposals):
                color = (0, 0, 255) if rank == 0 and accepted else (0, 175, 255)
                for shift in (-visual_width, 0, visual_width):
                    draw_x = x + shift
                    if draw_x + w < 0 or draw_x >= visual_width:
                        continue
                    cv2.rectangle(image, (draw_x, y), (draw_x + w, y + h), color, 2)
                    cv2.putText(image, f"{name} {rank + 1} {score:.2f}", (max(0, draw_x), max(16, y - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
            state = ("accepted" if accepted else "ambiguous") if proposals else "missing"
            title = (f"label frame {label_frame} | t={label_frame / 10:.1f}s | "
                     f"target {azimuth:+d} deg ({_bearing_label(azimuth)}) | source {source} | {name} {state}")
            cv2.rectangle(image, (0, 0), (visual_width, 30), (25, 25, 25), -1)
            cv2.putText(image, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(image)
            evidence.append({
                "frame": label_frame, "time_seconds": label_frame / 10,
                "target_azimuth_deg": azimuth, "target_elevation_deg": elevation,
                "source": source, "target_x_fraction": target_x / visual_width,
                "video_pts": time, "association": state,
                "proposals": [{"score": score, "box": list(box)} for score, box in proposals],
            })
        if len(panels) != len(frames):
            raise ValueError("Video does not span every selected label frame")
    sheet = np.concatenate(panels, axis=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, jpeg = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError(f"Could not write {output}")
    output.write_bytes(jpeg.tobytes())
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/archives"))
    parser.add_argument("--recording", default="fold4_room15_mix008")
    parser.add_argument("--frames", type=int, nargs="+", default=DEFAULT_FRAMES)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--visual-width", type=int, default=960)
    parser.add_argument("--detector", choices=("hog", "torchvision"), default="hog")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output is None:
        short = args.recording.split("_", 1)[-1]
        suffix = "_coco" if args.detector == "torchvision" else ""
        args.output = Path("outputs/audit") / (short + "_three_points" + suffix + ".jpg")
    evidence = make_contact_sheet(args.archives, args.recording, tuple(args.frames),
                                   args.output, args.visual_width, args.detector, args.device)
    for item in evidence:
        print(item)


if __name__ == "__main__":
    main()
