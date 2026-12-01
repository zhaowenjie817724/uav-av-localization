"""Cache unlabelled per-recording observations. Labels are joined after extraction."""

import hashlib
import platform
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
import scipy
import soundfile
import torch
import torchvision

from . import acoustics, detector, features
from .dataset import RELEASE, fingerprint, read_labels, write_file


@lru_cache
def extractor_identity():
    return {"implementation": {
        Path(mod.__file__).name: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
        for mod in (acoustics, detector, features)
    }, "numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "soundfile": soundfile.__version__, "platform": platform.system()}


def required_conditions(folds, cfg):
    """Recording -> conditions any fold will request: perturbations only where it is tested."""
    needs = {}
    for fold in folds.values():
        for role, recordings in fold.items():
            wanted = cfg["conditions"] if role == "test" else ["clean"]
            for recording in recordings:
                needs.setdefault(recording, set()).update(wanted)
    return {rec: [c for c in cfg["conditions"] if c in wanted] for rec, wanted in sorted(needs.items())}


class Observations:
    def __init__(self, archives, root, records, cfg):
        self.archives, self.root, self.records, self.cfg = archives, root, records, cfg
        self.cache_hits = 0
        self.extracted = 0

    def settings(self, recording):
        pool = self.cfg["noise_ids"]
        idx = int(fingerprint(recording)[:8], 16) % len(pool)
        return {**features.DEFAULTS, **self.cfg["features"], "noise_id": pool[idx]}

    def __call__(self, recording, conditions):
        rec, settings = self.records[recording], self.settings(recording)
        key = fingerprint([RELEASE, extractor_identity(), self.cfg["step_frames"],
                           self.cfg["max_seconds"], settings, rec["audio_member"], rec["video_member"]])
        directory = self.root / "data/processed/features" / recording / key[:20]
        missing = [c for c in conditions if not (directory / f"{c}.npz").is_file()]
        cached = {}
        for c in conditions:
            if c not in missing:
                try:
                    with np.load(directory / f"{c}.npz", allow_pickle=False) as archive:
                        cached[c] = dict(archive)
                    self.cache_hits += 1
                except (ValueError, OSError, EOFError, BadZipFile):
                    missing.append(c)
        if missing:
            print(f"Extract {recording} [{', '.join(missing)}]", flush=True)
            new = features.extract_recording(self.archives, rec, step_frames=self.cfg["step_frames"],
                                             max_seconds=self.cfg["max_seconds"], conditions=missing,
                                             settings=settings)
            for c, data in new.items():
                write_file(directory / f"{c}.npz", lambda f: np.savez_compressed(f, **data), binary=True)
                cached[c] = data
            self.extracted += len(new)
        with ZipFile(self.archives / "STARSS23/metadata_dev.zip") as archive:
            with archive.open(rec["label_member"]) as stream:
                targets, others = read_labels(stream)
        result = {}
        for c in conditions:
            data = cached[c]
            frames = data["frame"]
            target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frames], dtype=np.float64)
            # Label-derived strata are attached here, never stored with the observations.
            result[c] = {**data, "target": target,
                         "concurrent_event": np.array([int(f) in others for f in frames], dtype=bool),
                         "target_masked": features.masked_bearing(target, data["mask_start_fraction"], settings),
                         "feature_key": key[:20],
                         "noise_id": settings["noise_id"] if c in ("noise", "both") else "",
                         "mix_to_noise_db": settings["mix_to_noise_db"] if c in ("noise", "both") else "",
                         "occlusion_fraction": settings["occlusion_fraction"] if c in ("occlusion", "both") else ""}
        return result
