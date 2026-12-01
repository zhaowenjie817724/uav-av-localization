"""Media-only adapters and reproducible baseline perturbations; no label access.

The baseline consumes its original resized video. Occlusion is applied to those decoded pixels
and encoded losslessly; noise never changes video. Float WAV output never clips added noise.
"""
import math
import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import soundfile as sf

import frozen
from scripts import features


def members(archive, suffix):
    result={}
    with ZipFile(archive) as z:
        for name in z.namelist():
            path=PurePosixPath(name)
            if path.suffix.lower()==suffix:
                if path.stem in result:
                    raise ValueError(f'Duplicate media stem: {path.stem}')
                result[path.stem]=name
    return result


def evaluation_index(archives, expected=79):
    audio=members(archives/'mic_eval.zip','.wav')
    video=members(archives/'video_eval.zip','.mp4')
    if set(audio)!=set(video) or len(audio)!=expected:
        raise ValueError(f'Expected {expected} matching audio/video pairs, received {len(audio)}/{len(video)}')
    if any(not frozen.re.fullmatch(r'mix_?\d+',rec) for rec in audio):
        raise ValueError('Unexpected evaluation recording names')
    return [dict(recording=rec,audio_member=audio[rec],video_member=video[rec]) for rec in sorted(audio)]


def link(source, target):
    source,target=Path(source).resolve(),Path(target)
    if not source.exists():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if target.resolve()==source or os.path.samefile(source,target):
            return
        raise FileExistsError(target)
    try:
        os.link(source,target)
    except OSError:
        if source.is_dir():
            target.symlink_to(source,target_is_directory=True)
        else:
            shutil.copy2(source,target)


def extraction_view(destination, eval_archives, development_archives):
    """Use the frozen extractor unchanged, with media archive aliases in a separate directory."""
    destination=Path(destination)
    link(eval_archives/'mic_eval.zip',destination/'archives/STARSS23/mic_dev.zip')
    link(eval_archives/'video_eval.zip',destination/'archives/STARSS23/video_dev.zip')
    link(development_archives/'AVQ/all_drone_noises.zip',destination/'archives/AVQ/all_drone_noises.zip')
    from scripts.detector import WEIGHT_NAME
    link(development_archives.parent/'weights'/WEIGHT_NAME,destination/'weights'/WEIGHT_NAME)
    return destination/'archives'


def noisy_audio(archives, recording, audio, sample_rate, opt):
    noise,offset,gain,yaw=features._interference(archives,recording,audio,sample_rate,opt)
    return audio+noise,dict(offset_sample=offset,gain=float(gain),yaw_deg=float(yaw),
                           scene_to_added_noise_db=opt['mix_to_noise_db'],noise_id=opt['noise_id'])


def masked_video(source, destination, recording, opt):
    """Losslessly mask the baseline's decoded CFR video, preserving frame count and timestamps."""
    if destination.exists():
        raise FileExistsError(destination)
    pts=features._video_pts(source)
    cap=cv2.VideoCapture(str(source),cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f'Cannot decode video: {source}')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps<=0 or abs(pts[0])>1e-5 or not np.allclose(pts,np.arange(len(pts))/fps,atol=1e-4,rtol=0):
        cap.release()
        raise ValueError('Only a zero-origin constant-frame-rate input can be rendered without timing changes')
    width,height=(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
    mask_start=features._rng(recording,'mask',opt['occlusion_seed']).random()
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.stem+'.partial.mp4')
    log=destination.with_suffix('.ffmpeg.log')
    args=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','bgr24',
          '-s',f'{width}x{height}','-r',f'{fps:.9f}','-i','pipe:0','-an','-c:v','libx264rgb','-crf','0',
          '-preset','fast','-pix_fmt','bgr24',str(temporary)]
    count=0
    try:
        with log.open('wb') as err:
            process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=err)
            try:
                while True:
                    ok,image=cap.read()
                    if not ok:
                        break
                    process.stdin.write(features._mask(image,mask_start,opt['occlusion_fraction']).tobytes())
                    count+=1
                process.stdin.close()
                if process.wait(timeout=60):
                    raise RuntimeError(f'Video encoder failed: {log}')
            except BaseException:
                process.kill()
                process.wait(timeout=10)
                raise
    finally:
        cap.release()
    rendered=features._video_pts(temporary)
    if count!=len(pts) or not np.allclose(rendered,pts,atol=1e-4,rtol=0):
        raise ValueError('Rendered video changed presentation timestamps')
    temporary.replace(destination)
    return dict(frames=count,mask_start=float(mask_start),width=width,height=height)


def render(archives, audio_archive, audio_member, video360, recording, destination, opt):
    """Create clean/noise/occlusion/both inputs. Each audio/video modality is reused byte for byte."""
    audio,rate=features._read_audio(audio_archive,audio_member)
    if rate!=24000 or audio.shape[1]!=4:
        raise ValueError('Expected 24 kHz, four-channel STARSS23 MIC audio')
    if not np.isfinite(audio).all():
        raise ValueError('Non-finite input waveform')
    paths={c:destination/c/'mic'/f'{recording}.wav' for c in frozen.CONDITIONS}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(f'Media already rendered: {recording}')
    for c in ('clean','noise'):
        paths[c].parent.mkdir(parents=True,exist_ok=True)
    mixed,metadata=noisy_audio(archives,recording,audio,rate,opt)
    if not np.isfinite(mixed).all():
        raise ValueError('Non-finite perturbed waveform')
    sf.write(paths['clean'],audio,rate,subtype='FLOAT')
    sf.write(paths['noise'],mixed,rate,subtype='FLOAT')
    link(paths['clean'],paths['occlusion'])
    link(paths['noise'],paths['both'])
    videos={c:destination/c/'video_360x180'/f'{recording}.mp4' for c in frozen.CONDITIONS}
    link(video360,videos['clean'])
    link(video360,videos['noise'])
    metadata['video']=masked_video(video360,videos['occlusion'],recording,opt)
    link(videos['occlusion'],videos['both'])
    metadata.update(recording=recording,audio_samples=len(audio),sample_rate=rate,
                    waveform_sha256={c:frozen.sha256(p) for c,p in paths.items()},
                    video_sha256={c:frozen.sha256(p) for c,p in videos.items()})
    return paths,metadata
