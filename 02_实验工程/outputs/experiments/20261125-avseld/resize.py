"""The baseline's resize_video.main_per_take, applied to every video in parallel."""
import glob
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.getcwd())
from resize_video import main_per_take


def one(src):
    dst = src.replace("/video_dev/", "/video_360x180_dev/")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        main_per_take(src, dst + ".tmp.mp4", 360)
        os.replace(dst + ".tmp.mp4", dst)
    return dst


if __name__ == "__main__":
    files = sorted(glob.glob("./data_dcase2023_task3/video_dev/*/*.mp4"))
    with Pool(12) as pool:
        for done in pool.imap_unordered(one, files):
            print(done, flush=True)
    print("resized", len(files))
