"""Extract independent, offline audio and visual observations from STARSS23 ZIPs.

Visual proposals use either OpenCV's built-in HOG SVM or frozen Torchvision COCO weights.
The panorama centre is provisionally forward and image-left is positive. A
person proposal is a proxy for a bearing; it does not identify a speaker.
"""

import hashlib
import math
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy import fft
from scipy.signal import resample_poly

from .acoustics import MicScan, mic_positions
from .detector import WEIGHT_NAME, coco_candidates, frozen_person_model, panorama_pad


FEATURE_NAMES = (
    "sin_geom", "cos_geom", "detector_score_tanh", "association_gap_tanh",
    "box_width", "box_height", "box_center_y", "mean_gray", "std_gray",
    *(f"gradient_bin_{i}" for i in range(8)),
)
CONDITIONS = ("clean", "noise", "occlusion", "both")
# Ranked person proposals kept per frame, so association can be revisited without decoding again.
MAX_CANDIDATES = 8
DEFAULTS = {
    "detector": "hog", "detector_device": "cpu",
    "coco_min_score": 0.65, "coco_min_gap": 0.008, "coco_input_scale": 1.0,
    "visual_width": 960, "visual_offset_deg": 0.0,
    "visual_min_score": 0.20, "visual_min_gap": 0.25,
    "observation_anchor": "bin_end",
    "audio_window_seconds": 0.20, "audio_min_margin": 0.025,
    "noise_id": "n120", "noise_seed": 37, "mix_to_noise_db": 5.0,
    "noise_layout": "rotors", "rotor_elevation_deg": 30.0,
    "occlusion_seed": 73, "occlusion_fraction": 0.25,
}


def panorama_bearing(x_fraction, offset_deg):
    angle = (0.5 - x_fraction) * 2 * np.pi + np.deg2rad(offset_deg)
    return (angle + np.pi) % (2 * np.pi) - np.pi


def masked_bearing(angle, mask_start, opt):
    """Whether a bearing lies inside the occluded panorama sector (False without a mask)."""
    x = (0.5 - (angle - np.deg2rad(opt["visual_offset_deg"])) / (2 * np.pi)) % 1
    return np.isfinite(angle) & (((x - mask_start) % 1) < opt["occlusion_fraction"])


def _anchor(opt):
    """Label frame f is the bin [0.1 f, 0.1 (f + 1)) s; observe up to its end or its start."""
    return {"bin_end": 1, "bin_start": 0}[opt["observation_anchor"]]


def _rng(recording, purpose, seed):
    digest = hashlib.sha256(f"{recording}|{purpose}|{seed}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _read_audio(archive, member):
    with zipfile.ZipFile(archive) as z, z.open(member) as f:
        return sf.read(f, dtype="float32", always_2d=True)


def _plane_waves(sources, azimuths, elevation, sample_rate):
    """Render equal-gain far-field sources at the four capsules with free-field delays."""
    length = sources.shape[1]
    n_fft = fft.next_fast_len(length, real=True)
    hz = fft.rfftfreq(n_fft, 1 / sample_rate)
    look = np.stack([np.cos(elevation) * np.cos(azimuths), np.cos(elevation) * np.sin(azimuths),
                     np.full(len(azimuths), np.sin(elevation))], axis=1)
    # A capsule nearer the source receives the wavefront earlier, as in MicScan.
    delays = -(mic_positions() @ look.T) / 343
    spectra = fft.rfft(sources.astype(np.float32, copy=False), n_fft, axis=1)
    field = np.empty((length, 4), dtype=np.float32)
    for mic in range(4):
        shifted = sum(spectrum * np.exp(-2j * np.pi * hz * delay).astype(np.complex64)
                      for spectrum, delay in zip(spectra, delays[mic]))
        field[:, mic] = fft.irfft(shifted, n_fft)[:length]
    return field


def _interference(archives, recording, audio, sample_rate, opt):
    source = opt["noise_id"]
    if source not in {f"n{i}" for i in range(116, 123)}:
        raise ValueError(f"Unknown AVQ noise ID {source!r}; expected n116 through n122")
    path = archives / "AVQ" / "all_drone_noises.zip"
    with zipfile.ZipFile(path) as z:
        matches = [m for m in z.namelist() if Path(m).name == source + ".wav"]
    if len(matches) != 1:
        raise ValueError(f"Expected one {source}.wav inside {path}, found {len(matches)}")
    noise, orig_rate = _read_audio(path, matches[0])
    if noise.shape[1] != 1:
        raise ValueError("AVQ perturbation requires mono audio")
    gcd = math.gcd(orig_rate, sample_rate)
    noise = resample_poly(noise[:, 0], sample_rate // gcd, orig_rate // gcd)
    rng = _rng(recording, "noise", opt["noise_seed"])
    offset = int(rng.integers(len(noise)))
    if opt["noise_layout"] == "identical":
        # One waveform copied to every capsule has zero delay on all pairs: no physical
        # direction, so it mostly thins acoustic output. Kept only as a reference layout.
        yaw = np.nan
        field = np.resize(np.roll(noise, -offset), len(audio))[:, None]
    else:
        # Four rotor arms 90 degrees apart, each radiating a different stretch of the
        # same ego-noise recording, give the interference a consistent delay pattern.
        yaw = float(rng.uniform(0, 360))
        sources = np.stack([np.resize(np.roll(noise, -(offset + rotor * len(noise) // 4)), len(audio))
                            for rotor in range(4)])
        field = _plane_waves(sources, np.deg2rad(yaw + 45 + 90 * np.arange(4)),
                             np.deg2rad(opt["rotor_elevation_deg"]), sample_rate)
    noise_power = np.einsum("ij,ij->", field, field, dtype=np.float64) / field.size
    if noise_power <= 0:
        raise ValueError(f"{source}.wav has zero energy")
    scene_power = np.einsum("ij,ij->", audio, audio, dtype=np.float64) / audio.size
    gain = np.sqrt(scene_power / noise_power) * 10 ** (-opt["mix_to_noise_db"] / 20)
    return field * np.float32(gain), offset, gain, yaw


def _sound_observations(audio, sample_rate, frame_ids, opt, interference=None):
    scan = MicScan(sample_rate, opt["audio_min_margin"])
    samples_per_window = round(opt["audio_window_seconds"] * sample_rate)
    shift = _anchor(opt)
    angle = np.full(len(frame_ids), np.nan, dtype=np.float32)
    margin = np.zeros(len(frame_ids), dtype=np.float32)
    for k, frame in enumerate(frame_ids):
        end = (int(frame) + shift) * sample_rate // 10
        start = end - samples_per_window
        if start < 0:
            continue
        chunk = audio[start:end]
        if interference is not None:
            chunk = chunk + interference[start:end]
        angle[k], margin[k] = scan.estimate(chunk)
    return {"audio": angle, "audio_margin": margin}


def _video_pts(video_path):
    # Sorting packet presentation timestamps recovers display order even with B frames.
    args = ["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(video_path)]
    try:
        result = subprocess.run(args, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("Install FFmpeg and make ffprobe available on PATH") from exc
    pts = np.sort(np.array([float(row.split(",")[0]) for row in result.stdout.splitlines()
                            if row.strip()], dtype=np.float64))
    if pts.size < 2 or not np.isfinite(pts).all() or np.any(np.diff(pts) <= 0):
        raise ValueError(f"Video requires distinct, finite presentation timestamps: {video_path}")
    return pts


def _mask(image, x_fraction, width_fraction):
    out = image.copy()
    height, width = out.shape[:2]
    start = int(x_fraction * width) % width
    stop = start + round(width_fraction * width)
    region = out[height // 5:4 * height // 5]
    region[:, start:min(stop, width)] = 127
    if stop > width:
        region[:, :stop - width] = 127
    return out


def _new_vision(length):
    values = {key: np.full(length, np.nan, np.float32)
              for key in ("geom", "video_pts", "detector_score", "association_gap", "box_x", "box_y", "box_w", "box_h")}
    values["box_count"] = np.zeros(length, dtype=np.int16)
    values["x"] = np.zeros((length, len(FEATURE_NAMES)), dtype=np.float32)
    for key in ("cand_geom", "cand_score", "cand_association"):
        values[key] = np.full((length, MAX_CANDIDATES), np.nan, np.float32)
    values["cand_x"] = np.zeros((length, MAX_CANDIDATES, len(FEATURE_NAMES)), dtype=np.float32)
    return values


def _make_detector(archives, opt):
    if opt["detector"] == "torchvision":
        # STARSS23 panoramas are 2:1; scale 1 feeds the padded frame without resampling.
        width, scale = opt["visual_width"], opt["coco_input_scale"]
        return frozen_person_model((Path(archives).parent / "weights" / WEIGHT_NAME).resolve(),
                                   opt["detector_device"], round(scale * width / 2),
                                   round(scale * (width + 2 * panorama_pad(width))))
    if opt["detector"] != "hog":
        raise ValueError(f"Unknown detector {opt['detector']!r}")
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def _hog_candidates(hog, image, threshold):
    height, width = image.shape[:2]
    top, bottom = height // 8, 15 * height // 16
    pad = min(width // 4, 180)
    belt = cv2.copyMakeBorder(image[top:bottom], 0, 0, pad, pad, cv2.BORDER_WRAP)
    boxes, scores = hog.detectMultiScale(belt, hitThreshold=0.0, winStride=(8, 8),
                                        padding=(8, 8), scale=1.07, groupThreshold=1)
    # Keep a single panorama period. The padded image also makes seam crops contiguous.
    return sorted(((float(score), (int(x)-pad, int(y)+top, int(w), int(h)))
                   for (x, y, w, h), score in zip(boxes, scores)
                   if pad <= x + w / 2 < pad + width and score >= threshold), reverse=True)


def _crop(image, x, y, w, h):
    strip = image[y:y+h]
    if 0 <= x and x + w <= image.shape[1]:
        return strip[:, x:x+w]
    return np.take(strip, np.arange(x, x+w), axis=1, mode="wrap")


def _head_activity(image, previous, box):
    if previous is None:
        return 0.0
    x, y, w, h = box
    roi = (x + w // 5, y + h // 14, max(1, 3 * w // 5), max(1, h // 3))
    a = cv2.cvtColor(_crop(image, *roi), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(_crop(previous, *roi), cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(a, b).ravel()
    count = max(1, len(diff) // 5)
    return np.partition(diff, len(diff) - count)[-count:].mean() / 255


def _box_features(image, box, angle, score, gap):
    x, y, w, h = box
    height, width = image.shape[:2]
    crop = cv2.cvtColor(_crop(image, x, y, w, h), cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(crop, (32, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    bins = np.floor(np.mod(np.arctan2(gy, gx), np.pi) * 8 / np.pi).astype(int) % 8
    histogram = np.bincount(bins.ravel(), weights=np.hypot(gx, gy).ravel(), minlength=8)
    histogram /= max(histogram.sum(), 1e-9)
    return [np.sin(angle), np.cos(angle), np.tanh(score), np.tanh(gap),
            w/width, h/height, (y + h / 2) / height, gray.mean(), gray.std(), *histogram]


def _detect(detector, image, idx, output, opt, previous=None):
    height, width = image.shape[:2]
    if opt["detector"] == "torchvision":
        boxes = coco_candidates(detector, image, opt["detector_device"], opt["coco_min_score"])
        ranked = sorted(((_head_activity(image, previous, box) + 0.05*score, score, box)
                         for score, box in boxes), reverse=True)
        threshold = opt["coco_min_gap"]
    else:
        ranked = [(score, score, box) for score, box in
                  _hog_candidates(detector, image, opt["visual_min_score"])]
        threshold = opt["visual_min_gap"]
    candidates = [(score, box) for _, score, box in ranked]
    output["box_count"][idx] = len(candidates)
    if not candidates:
        return candidates
    # Every ranked proposal is stored with the same descriptor as the accepted one.
    # Its gap is measured against the strongest other proposal, so only rank 0 can be positive.
    strengths = [strength for strength, _, _ in ranked]
    for k, (strength, score, (x, y, w, h)) in enumerate(ranked[:MAX_CANDIDATES]):
        rival = max((s for j, s in enumerate(strengths) if j != k), default=-np.inf)
        angle = panorama_bearing((x + w / 2) / width, opt["visual_offset_deg"])
        output["cand_geom"][idx, k] = angle
        output["cand_score"][idx, k] = score
        output["cand_association"][idx, k] = strength
        output["cand_x"][idx, k] = _box_features(image, (x, y, w, h), angle, score, strength - rival)
    score, (x, y, w, h) = candidates[0]
    gap = strengths[0] - strengths[1] if len(strengths) > 1 else np.inf
    output["detector_score"][idx] = score
    output["association_gap"][idx] = gap
    if gap < threshold or (len(ranked) > 1 and opt["detector"] == "torchvision" and previous is None):
        return candidates
    output["geom"][idx] = output["cand_geom"][idx, 0]
    for name, value in zip(("box_x", "box_y", "box_w", "box_h"),
                           ((x + w / 2) / width, (y + h / 2) / height, w/width, h/height)):
        output[name][idx] = value
    output["x"][idx] = output["cand_x"][idx, 0]
    return candidates


def video_frames(path, frames, width, with_history, shift=0):
    """Yield the latest displayed frame at each observation time (label frame + shift)."""
    pts = _video_pts(path)
    times = (np.asarray(frames) + shift) / 10.0
    last_end = pts[-1] + np.median(np.diff(pts))
    target = np.searchsorted(pts, times, side="right") - 1
    target[times >= last_end] = -1
    prior = np.searchsorted(pts, times - 0.2, side="right") - 1 if with_history else target.copy()
    needed = set(target) | set(prior)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open {path} using FFmpeg")
    cache = {}
    current = -1
    try:
        for i, (t, p) in enumerate(zip(target, prior)):
            if t < 0:
                continue
            for stale in [n for n in cache if n < p]:
                del cache[stale]
            while current < t:
                if not cap.grab():
                    raise ValueError(f"Video ended before frame {t} in {path}")
                current += 1
                if current in needed:
                    ok, raw = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Cannot decode frame {current} in {path}")
                    cache[current] = cv2.resize(raw, (width, round(raw.shape[0]*width/raw.shape[1])),
                                                interpolation=cv2.INTER_AREA)
            yield i, float(pts[t]), cache[t], cache.get(p) if with_history else None
    finally:
        cap.release()


def _visual_observations(archives, member, frames, use_clear, use_mask, opt, mask_start):
    variants = {masked: _new_vision(len(frames)) for masked, use in
                ((False, use_clear), (True, use_mask)) if use}
    detector = _make_detector(archives, opt)
    video_archive = archives / "STARSS23" / "video_dev.zip"
    with tempfile.TemporaryDirectory(prefix="starss23-video-") as tmp:
        path = Path(tmp) / "recording.mp4"
        with zipfile.ZipFile(video_archive) as z, z.open(member) as src, path.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        for i, t, image, previous in video_frames(path, frames, opt["visual_width"],
                                                  opt["detector"] == "torchvision", _anchor(opt)):
            for masked, obs in variants.items():
                sample = _mask(image, mask_start, opt["occlusion_fraction"]) if masked else image
                history = previous
                if masked and history is not None:
                    history = _mask(history, mask_start, opt["occlusion_fraction"])
                obs["video_pts"][i] = t
                _detect(detector, sample, i, obs, opt, history)
    return variants


def extract_recording(archives: Path, record: dict, *, step_frames: int, max_seconds: float | None,
                      conditions: list[str], settings: dict) -> dict[str, dict[str, np.ndarray]]:
    """Sample the 100 ms label grid using only media up to each observation time.

    With the default bin_end anchor, label frame f is observed from the waveform window
    that ends at 0.1 (f + 1) s and the latest frame displayed by then, so the observation
    covers the annotated bin without looking past it. Returned per-condition arrays are
    read-only inputs by convention; shared observation arrays guarantee the untouched
    modality is identical across conditions. Missing angle observations are NaN, and
    corresponding visual inputs are zero.
    """
    if isinstance(step_frames, bool) or not isinstance(step_frames, int) or step_frames <= 0:
        raise ValueError("step_frames must be a positive integer")
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    if not conditions or set(conditions) - set(CONDITIONS) or len(set(conditions)) != len(conditions):
        raise ValueError(f"Choose unique conditions from {CONDITIONS}")
    unknown = settings.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown extractor settings: {sorted(unknown)}")
    opt = {**DEFAULTS, **settings}
    for key in ("visual_offset_deg", "visual_min_score", "visual_min_gap", "mix_to_noise_db",
                "coco_input_scale", "rotor_elevation_deg"):
        if not np.isfinite(opt[key]):
            raise ValueError(f"{key} must be finite")
    if (not isinstance(opt["visual_width"], int) or opt["visual_width"] < 384
            or not 0 < opt["occlusion_fraction"] <= 1 or not 0 <= opt["audio_min_margin"] <= 1
            or not 0 <= opt["coco_min_score"] <= 1 or not 0 <= opt["coco_min_gap"] <= 1
            or not 0 < opt["coco_input_scale"] <= 4 or not -90 < opt["rotor_elevation_deg"] < 90
            or opt["observation_anchor"] not in ("bin_end", "bin_start")
            or opt["noise_layout"] not in ("rotors", "identical")
            or not 512 / 24000 <= opt["audio_window_seconds"] <= 5 or opt["visual_min_gap"] < 0):
        raise ValueError(f"Invalid observation settings: {opt}")
    starss = Path(archives) / "STARSS23"
    recording = record["recording"]
    audio, sample_rate = _read_audio(starss / "mic_dev.zip", record["audio_member"])
    if sample_rate != 24000 or audio.shape[1] != 4:
        raise ValueError(f"{recording} has {sample_rate} Hz and {audio.shape[1]} MIC channels")
    end = len(audio) / sample_rate
    if max_seconds is not None:
        end = min(end, max_seconds)
    frames = np.arange(0, math.ceil(end * 10), step_frames, dtype=np.int32)
    clean_audio, noisy_audio = bool(set(conditions) & {"clean", "occlusion"}), bool(
        set(conditions) & {"noise", "both"})
    audio_cache = {}
    gain = offset = 0
    yaw = np.nan
    if clean_audio:
        audio_cache[False] = _sound_observations(audio, sample_rate, frames, opt)
    if noisy_audio:
        interference, offset, gain, yaw = _interference(Path(archives), recording, audio, sample_rate, opt)
        audio_cache[True] = _sound_observations(audio, sample_rate, frames, opt, interference)
    mask_start = _rng(recording, "mask", opt["occlusion_seed"]).random()
    vision_cache = _visual_observations(
        Path(archives), record["video_member"], frames,
        bool(set(conditions) & {"clean", "noise"}), bool(set(conditions) & {"occlusion", "both"}),
        opt, mask_start)
    output = {}
    for condition in conditions:
        noisy, masked = condition in ("noise", "both"), condition in ("occlusion", "both")
        output[condition] = {
            "frame": frames, **audio_cache[noisy], **vision_cache[masked],
            "noise_gain": np.full(len(frames), gain if noisy else 0, dtype=np.float32),
            "noise_offset_sample": np.full(len(frames), offset if noisy else -1, dtype=np.int32),
            "noise_yaw_deg": np.full(len(frames), yaw if noisy else np.nan, dtype=np.float32),
            "mask_start_fraction": np.full(len(frames), mask_start if masked else np.nan, dtype=np.float32),
        }
    return output
