"""Run the unmodified Sony AV-SELD baseline under mmdet 3 and keep raw outputs.

Usage (inside the baseline checkout): python run_baseline.py <seld.py arguments>
"""
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import mmdet
import object_detection
from mmdet.apis import inference_detector, init_detector
from mmdet.utils import register_all_modules

CONFIG = os.path.join(os.path.dirname(mmdet.__file__), ".mim/configs/yolox/yolox_tiny_8xb8-300e_coco.py")
CHECKPOINT = glob.glob("./mmdetection/yolox_tiny_8x8_300e_coco_*.pth")[0]


def init(self):
    self._n_box, self._len_dist, self._thresh_conf = 6, 36, 0.10
    register_all_modules()
    self._model = init_detector(CONFIG, CHECKPOINT, device="cuda:0")


def img2box(self, img_in):
    found = inference_detector(self._model, img_in[:, :, [2, 1, 0]]).pred_instances
    order = torch.argsort(found.scores, descending=True, stable=True)
    keep = order[(found.labels[order] == 0) & (found.scores[order] > self._thresh_conf)][:self._n_box]
    box_out = np.zeros((self._n_box, 4))
    box_out[:len(keep)] = found.bboxes[keep].cpu().numpy() / [360, 180, 360, 180]
    return box_out


object_detection.ObjectDetection.__init__ = init
object_detection.ObjectDetection.img2box = img2box

import seld_predictor

save_df = seld_predictor.SELDDetector.save_df


def save_with_raw(self, pred_path):
    raw = self._raw_output_array[:, :, :2]              # tracks, xyz, speech classes, net frames
    frames = raw.shape[-1] // 10
    mean = raw[..., :frames * 10].reshape(3, 3, 2, frames, 10).mean(-1)
    folder, name = os.path.split(pred_path)              # upstream scoring reads every file beside the CSVs
    os.makedirs(folder + "_speech", exist_ok=True)
    np.save(os.path.join(folder + "_speech", name[:-4] + ".npy"), mean.astype(np.float32))
    save_df(self, pred_path)


seld_predictor.SELDDetector.save_df = save_with_raw

import seld
import util.args
from util.args import get_args

util.args.model_monitor_path = str                    # upstream returns None for a custom directory

torch.manual_seed(get_args().random_seed)
torch.cuda.manual_seed_all(get_args().random_seed)
seld.main()
