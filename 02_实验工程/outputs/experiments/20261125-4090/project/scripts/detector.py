"""Acquire and run the frozen COCO person detector for indoor video experiments."""

import argparse
import hashlib
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


WEIGHT_NAME = "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"
WEIGHT_URL = "https://download.pytorch.org/models/" + WEIGHT_NAME
HASH_PREFIX = "907ea3f9"


def weight_digest(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if not digest.startswith(HASH_PREFIX):
        raise ValueError(f"Invalid COCO_V1 weights in {path}: SHA-256 {digest}")
    return digest


def fetch(weights_dir):
    from torch.hub import download_url_to_file

    weights_dir.mkdir(parents=True, exist_ok=True)
    path = weights_dir / WEIGHT_NAME
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=weights_dir, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            download_url_to_file(WEIGHT_URL, str(staging), hash_prefix=HASH_PREFIX,
                                 progress=sys.stderr.isatty())
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)
    return path, weight_digest(path)


def panorama_pad(width):
    """Columns wrapped onto each side so that a person on the seam stays contiguous."""
    return width // 6


@lru_cache(maxsize=2)
def frozen_person_model(weights_file, device, min_size=320, max_size=640):
    """Frozen COCO_V1 detector. The sizes set the resolution the network actually sees.

    The builder's defaults (320, 640) halve a 1280x480 padded panorama, which loses
    distant people; pass the padded frame size to run at native resolution.
    """
    import torch
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
    from torchvision.ops import nms

    if not weights_file.is_file():
        raise FileNotFoundError(f"Missing {weights_file}. Run python -m scripts.detector --fetch")
    weight_digest(weights_file)
    device = torch.device(device)
    try:
        boxes = torch.tensor([[0., 0., 2., 2.]], device=device)
        nms(boxes, torch.ones(1, device=device), .5)
    except (RuntimeError, AssertionError, NotImplementedError) as exc:
        raise RuntimeError(f"Torchvision NMS on {device} is unavailable. Install matching torch and "
                           "torchvision builds, or use detector_device=cpu.") from exc
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None,
                                                  min_size=min_size, max_size=max_size)
    model.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def coco_candidates(model, image, device, threshold):
    """Use a circularly padded panorama, retaining a single period of box centres."""
    import torch

    height, width = image.shape[:2]
    pad = panorama_pad(width)
    # The centre of every reported box lies on the unpadded panorama.
    padded = cv2.copyMakeBorder(image, 0, 0, pad, pad, cv2.BORDER_WRAP)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        x = torch.from_numpy(rgb).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255
        result = model([x])[0]
        keep = (result["labels"] == 1) & (result["scores"] >= threshold)
        boxes = result["boxes"][keep].cpu().numpy()
        scores = result["scores"][keep].cpu().numpy()
    candidates = []
    for (x0, y0, x1, y1), score in zip(boxes, scores):
        if not pad <= (x0 + x1) / 2 < pad + width:
            continue
        left, right = int(np.floor(x0)) - pad, int(np.ceil(x1)) - pad
        top, bottom = max(0, int(np.floor(y0))), min(height, int(np.ceil(y1)))
        if right > left and bottom > top:
            candidates.append((float(score), (left, top, right - left, bottom - top)))
    return sorted(candidates, reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", required=True, help="Fetch or verify COCO_V1 weights")
    parser.add_argument("--weights-dir", type=Path, default=Path("data/weights"))
    args = parser.parse_args()
    path, digest = fetch(args.weights_dir)
    print(f"{path} SHA-256 {digest}")


if __name__ == "__main__":
    main()
