"""run_baseline.py without upstream's slow label tensor, which only feeds the reported loss."""
import os
import runpy
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
import wav_convertor


def blank_label(self, wav_path, duration):
    lead = (self._frame_len_in_train - self._hop_frame_len) // 2
    frames = round(duration * 100) + 1 + lead + self._frame_len_in_train
    return np.zeros((6, 3, self._args.class_num, frames), dtype="float32")


wav_convertor.WavConvertor.wav_path2label = blank_label
runpy.run_path("run_baseline.py", run_name="__main__")
