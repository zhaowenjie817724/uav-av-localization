"""Export baseline YOLOX-tiny person bearings on the frozen filter time grid.

Runs in the baseline environment, independently of the feature-extraction Python environment.
It uses no labels and leaves empty detections as NaN rather than converting padding into people.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import mmdet
from mmdet.apis import init_detector,inference_detector
from mmdet.utils import register_all_modules


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('development','eval'),required=True)
    for name in ('work','project','returned','checkpoint'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    index=args.returned/'eval-index.csv' if args.stage=='eval' else args.project/'data/processed/recordings.csv'
    with index.open(encoding='utf-8',newline='') as stream:
        records=list(csv.DictReader(stream))
    register_all_modules()
    model=init_detector(str(Path(mmdet.__file__).parent/'.mim/configs/yolox/yolox_tiny_8xb8-300e_coco.py'),
                        str(args.checkpoint),device='cuda:0')
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for row in records:
        rec=row['recording']
        if args.stage=='development' and int(row['n_single_speech_frames'])<=0:
            continue
        if args.stage=='eval':
            cache=args.returned/'eval-features'/rec
        else:
            cache,=(args.project/'data/processed/features'/rec).iterdir()
        with np.load(cache/'clean.npz',allow_pickle=False) as a:
            frames=a['frame']
        for condition in ('clean','occlusion'):
            out=args.returned/'yolox'/('eval' if args.stage=='eval' else 'dev')/condition/f'{rec}.npz'
            if out.exists():
                raise FileExistsError(out)
            video=args.work/'media'/args.stage/condition/'video_360x180'/f'{rec}.mp4'
            result=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                                   'packet=pts_time','-of','csv=p=0',str(video)],text=True,capture_output=True,
                                  check=True,timeout=60)
            pts=np.sort(np.array([float(x.split(',')[0]) for x in result.stdout.splitlines() if x.strip()]))
            if len(pts)<2 or not np.isfinite(pts).all() or np.any(np.diff(pts)<=0):
                raise ValueError('Invalid video presentation timestamps')
            requested=(frames+1)/10.
            indices=np.searchsorted(pts,requested,side='right')-1
            indices[requested>=pts[-1]+np.median(np.diff(pts))]=-1
            cand=np.full((len(frames),6),np.nan,dtype=np.float32)
            cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG)
            try:
                if not cap.isOpened():
                    raise ValueError(f'Cannot open {video}')
                for i,frame in enumerate(indices):
                    if frame<0:
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame))
                    ok,image=cap.read()
                    if not ok:
                        raise ValueError(f'Cannot decode {video} frame {frame}')
                    found=inference_detector(model,image).pred_instances
                    order=torch.argsort(found.scores,descending=True,stable=True)
                    keep=order[(found.labels[order]==0)&(found.scores[order]>.10)][:6]
                    box=found.bboxes[keep].cpu().numpy()
                    centre=(box[:,0]+box[:,2])/(2*image.shape[1])
                    cand[i,:len(box)]=((.5-centre)*2*np.pi+np.pi)%(2*np.pi)-np.pi
            finally:
                cap.release()
            out.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(out,frame=frames,cand_geom=cand)
        print('YOLOX',rec,flush=True)
    torch.cuda.synchronize()
    report=dict(seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (args.returned/f'yolox-{args.stage}-timing.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
